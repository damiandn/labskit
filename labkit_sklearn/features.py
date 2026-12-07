"""Labkit pixel feature extraction in Python (2D, 3D, RGB, and multichannel)."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from sklearn.base import BaseEstimator, TransformerMixin

from ._kernels import (
    ChannelFeatureContext,
    box_max,
    box_mean,
    box_min,
    box_variance,
    box_window_size,
    gabor_2d_yx,
    gauss3_halfkernelsize,
    hyper_ellipsoid_footprint_yx,
    lipschitz_2d_yx,
    revamputils_derive_xy_2d,
    separable_gauss,
    structure_tensor_eigenvalues,
    symmetric_eigenvalues_2d,
    symmetric_eigenvalues_3d,
)


def _fmt_java_double(val: float) -> str:
    """Format a float the way Java's `Double.toString(double)` formats standard sigmas."""
    f = float(val)
    if f.is_integer() and abs(f) < 1e7:
        return f"{int(f)}.0"
    return str(f)


def _normalize_feature_class_name(class_name: str) -> str:
    """Port of `FeatureSetting.updateDeprecatedPackageNames`."""
    if class_name.startswith("net.imglib2.trainable_segmention.pixel_feature.filter"):
        return class_name.replace(
            "net.imglib2.trainable_segmention.pixel_feature.filter",
            "sc.fiji.labkit.pixel_classification.pixel_feature.filter.deprecated",
            1,
        )
    if class_name.startswith("net.imglib2.trainable_segmentation.pixel_feature.filter"):
        return class_name.replace(
            "net.imglib2.trainable_segmentation.pixel_feature.filter",
            "sc.fiji.labkit.pixel_classification.pixel_feature.filter",
            1,
        )
    return class_name


@dataclass(frozen=True)
class GlobalSettingsConfig:
    """Parsed representation of Labkit's `GlobalSettings`."""

    channel_setting: str  # "SINGLE", "RGB8", "RGB" (deprecated), or "MULTIPLE_<N>"
    num_dimensions: int  # 2 or 3
    sigmas: tuple[float, ...]
    pixel_size_xyz: tuple[float, ...]  # In Labkit/ImgLib2 order: (X, Y) or (X, Y, Z)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GlobalSettingsConfig:
        channel_setting = str(d.get("channelSetting", "SINGLE"))
        num_dimensions = int(d.get("numDimensions", 2))
        raw_sigmas = d.get("sigmas", [1.0, 2.0, 4.0, 8.0])
        sigmas = tuple(float(s) for s in raw_sigmas)
        raw_ps = d.get("pixelSize")
        if raw_ps is None:
            pixel_size_xyz = tuple(1.0 for _ in range(num_dimensions))
        else:
            pixel_size_xyz = tuple(float(p) for p in raw_ps)
            if len(pixel_size_xyz) != num_dimensions:
                raise ValueError(
                    f"pixelSize length {len(pixel_size_xyz)} != numDimensions {num_dimensions}"
                )
        return cls(
            channel_setting=channel_setting,
            num_dimensions=num_dimensions,
            sigmas=sigmas,
            pixel_size_xyz=pixel_size_xyz,
        )

    @property
    def pixel_size_yx(self) -> tuple[float, ...]:
        """Pixel size in NumPy `(Y, X)` or `(Z, Y, X)` spatial order."""
        return self.pixel_size_xyz[::-1]

    @property
    def channel_names(self) -> list[str]:
        if self.channel_setting == "SINGLE":
            return [""]
        if self.channel_setting in ("RGB8", "RGB"):
            return ["red", "green", "blue"]
        if self.channel_setting.startswith("MULTIPLE_"):
            n = int(self.channel_setting.split("_", 1)[1])
            return [f"channel{i + 1}" for i in range(n)]
        raise ValueError(f"Unsupported Labkit channelSetting: {self.channel_setting!r}")

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    @property
    def scale_rgb_01(self) -> bool:
        """Legacy `"RGB"` scales channels by `1 / 255.0`; modern `"RGB8"` does not."""
        return self.channel_setting == "RGB"


class BaseFeatureOp(ABC):
    """Abstract base class for single-channel feature operations on `(Y, X)` or `(Z, Y, X)`."""

    def __init__(self, globals_cfg: GlobalSettingsConfig) -> None:
        self.globals = globals_cfg

    @abstractmethod
    def attribute_labels(self) -> list[str]:
        """Unprefixed feature attribute names matching Labkit's `FeatureOp.attributeLabels()`."""

    @abstractmethod
    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        """Compute list of `float32` feature arrays matching `ctx.original.shape`."""

    def halo_yx(self) -> tuple[int, ...]:
        """Required spatial halo padding `(pad_y, pad_x)` or `(pad_z, pad_y, pad_x)` for exact block processing."""
        return tuple(0 for _ in range(self.globals.num_dimensions))


def _gauss_halo_yx(sigma: float, pixel_size_yx: Sequence[float], extra: int = 0) -> tuple[int, ...]:
    if sigma <= 0.0:
        return tuple(extra for _ in pixel_size_yx)
    return tuple(
        (gauss3_halfkernelsize(sigma / p) - 1) + extra for p in pixel_size_yx
    )


class GroupFeatureOp(BaseFeatureOp):
    """Composite feature operation expanding into multiple single feature ops."""

    def __init__(self, globals_cfg: GlobalSettingsConfig, children: list[BaseFeatureOp]) -> None:
        super().__init__(globals_cfg)
        self.children = children

    def attribute_labels(self) -> list[str]:
        labels: list[str] = []
        for child in self.children:
            labels.extend(child.attribute_labels())
        return labels

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        outputs: list[np.ndarray] = []
        for child in self.children:
            outputs.extend(child.apply(ctx))
        return outputs

    def halo_yx(self) -> tuple[int, ...]:
        ndim = self.globals.num_dimensions
        if not self.children:
            return tuple(0 for _ in range(ndim))
        halos = [c.halo_yx() for c in self.children]
        return tuple(max(h[d] for h in halos) for d in range(ndim))


# ---------------------------------------------------------------------------
# Modern Labkit Feature Operations
# ---------------------------------------------------------------------------


class IdentityFeatureOp(BaseFeatureOp):
    def attribute_labels(self) -> list[str]:
        return ["original"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        return [ctx.original.copy()]


class SingleGaussianBlurOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"gaussian blur sigma={_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        return [ctx.gauss(self.sigma).astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma, self.globals.pixel_size_yx, extra=0)


class SingleDoG2Op(BaseFeatureOp):
    def __init__(
        self, globals_cfg: GlobalSettingsConfig, sigma1: float = 1.0, sigma2: float = 2.0
    ) -> None:
        super().__init__(globals_cfg)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)

    def attribute_labels(self) -> list[str]:
        return [
            f"difference of gaussians sigma1={_fmt_java_double(self.sigma1)} sigma2={_fmt_java_double(self.sigma2)}"
        ]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        g1 = ctx.gauss(self.sigma1).astype(np.float32)
        g2 = ctx.gauss(self.sigma2).astype(np.float32)
        return [g1 - g2]

    def halo_yx(self) -> tuple[int, ...]:
        h1 = _gauss_halo_yx(self.sigma1, self.globals.pixel_size_yx)
        h2 = _gauss_halo_yx(self.sigma2, self.globals.pixel_size_yx)
        return tuple(max(a, b) for a, b in zip(h1, h2))


class SingleGaussianGradientMagnitudeOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"gaussian gradient magnitude sigma={_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        ndim = self.globals.num_dimensions
        acc = np.zeros(ctx.original.shape, dtype=np.float64)
        for d in range(ndim):
            orders = [1 if i == d else 0 for i in range(ndim)]
            gd = ctx.derived_gauss(self.sigma, orders)
            acc += gd * gd
        return [np.sqrt(acc).astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma, self.globals.pixel_size_yx, extra=2)


class SingleLaplacianOfGaussianOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"laplacian of gaussian sigma={_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        ndim = self.globals.num_dimensions
        acc = np.zeros(ctx.original.shape, dtype=np.float64)
        for d in range(ndim):
            orders = [2 if i == d else 0 for i in range(ndim)]
            acc += ctx.derived_gauss(self.sigma, orders)
        return [acc.astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma, self.globals.pixel_size_yx, extra=2)


class SingleHessianEigenvaluesOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        names = (
            ("largest", "smallest")
            if self.globals.num_dimensions == 2
            else ("largest", "middle", "smallest")
        )
        s_str = _fmt_java_double(self.sigma)
        return [f"hessian - {name} eigenvalue sigma={s_str}" for name in names]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        ndim = self.globals.num_dimensions
        if ndim == 2:
            d00 = ctx.derived_gauss(self.sigma, (2, 0))
            d01 = ctx.derived_gauss(self.sigma, (1, 1))
            d11 = ctx.derived_gauss(self.sigma, (0, 2))
            l_ev, s_ev = symmetric_eigenvalues_2d(d00, d01, d11)
            return [l_ev, s_ev]
        elif ndim == 3:
            a11 = ctx.derived_gauss(self.sigma, (2, 0, 0))
            a12 = ctx.derived_gauss(self.sigma, (1, 1, 0))
            a13 = ctx.derived_gauss(self.sigma, (1, 0, 1))
            a22 = ctx.derived_gauss(self.sigma, (0, 2, 0))
            a23 = ctx.derived_gauss(self.sigma, (0, 1, 1))
            a33 = ctx.derived_gauss(self.sigma, (0, 0, 2))
            e_l, e_m, e_s = symmetric_eigenvalues_3d(a11, a12, a13, a22, a23, a33)
            return [e_l, e_m, e_s]
        raise ValueError(f"Hessian supports 2D or 3D, got {ndim}D.")

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma, self.globals.pixel_size_yx, extra=2)


class SingleStructureTensorOp(BaseFeatureOp):
    def __init__(
        self,
        globals_cfg: GlobalSettingsConfig,
        sigma: float = 1.0,
        integration_scale: float = 1.0,
    ) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)
        self.integration_scale = float(integration_scale)

    def attribute_labels(self) -> list[str]:
        names = (
            ("largest", "smallest")
            if self.globals.num_dimensions == 2
            else ("largest", "middle", "smallest")
        )
        s_str = _fmt_java_double(self.sigma)
        i_str = _fmt_java_double(self.integration_scale)
        return [
            f"structure tensor - {name} eigenvalue sigma={s_str} integrationScale={i_str}"
            for name in names
        ]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        return structure_tensor_eigenvalues(
            ctx.original,
            ctx.pixel_size,
            sigma=self.sigma,
            integration_scale=self.integration_scale,
        )

    def halo_yx(self) -> tuple[int, ...]:
        h_g = _gauss_halo_yx(self.sigma, self.globals.pixel_size_yx, extra=1)
        h_i = _gauss_halo_yx(self.integration_scale, self.globals.pixel_size_yx, extra=0)
        return tuple(a + b for a, b in zip(h_g, h_i))


class SingleBoxStatOp(BaseFeatureOp):
    def __init__(
        self, globals_cfg: GlobalSettingsConfig, kind: str, radius: float = 1.0
    ) -> None:
        super().__init__(globals_cfg)
        self.kind = kind  # "min", "max", "mean", "variance"
        self.radius = float(radius)

    def attribute_labels(self) -> list[str]:
        return [f"{self.kind} filter radius={_fmt_java_double(self.radius)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        ws = box_window_size(self.radius, ctx.pixel_size)
        if self.kind == "min":
            return [box_min(ctx.original, ws)]
        if self.kind == "max":
            return [box_max(ctx.original, ws)]
        if self.kind == "mean":
            return [box_mean(ctx.original, ws)]
        if self.kind == "variance":
            return [box_variance(ctx.original, ws)]
        raise ValueError(f"Unknown box statistic kind: {self.kind!r}")

    def halo_yx(self) -> tuple[int, ...]:
        ws = box_window_size(self.radius, self.globals.pixel_size_yx)
        return tuple(w // 2 for w in ws)


# ---------------------------------------------------------------------------
# Legacy / Deprecated Labkit Feature Operations (for full backward compatibility)
# ---------------------------------------------------------------------------


class DeprecatedSingleGaussOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"Gaussian_blur_{_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        return [ctx.gauss(self.sigma * 0.4).astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma * 0.4, self.globals.pixel_size_yx)


class DeprecatedSingleDoGOp(BaseFeatureOp):
    def __init__(
        self, globals_cfg: GlobalSettingsConfig, sigma1: float = 2.0, sigma2: float = 4.0
    ) -> None:
        super().__init__(globals_cfg)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)

    def attribute_labels(self) -> list[str]:
        return [
            f"Difference_of_gaussians_{_fmt_java_double(self.sigma1)}_{_fmt_java_double(self.sigma2)}"
        ]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        # Matches `in.gauss(sigma2 * 0.4)` minus `in.gauss(sigma1 * 0.4)` in float32
        g_a = ctx.gauss(self.sigma2 * 0.4).astype(np.float32)
        g_b = ctx.gauss(self.sigma1 * 0.4).astype(np.float32)
        return [g_a - g_b]

    def halo_yx(self) -> tuple[int, ...]:
        h1 = _gauss_halo_yx(self.sigma1 * 0.4, self.globals.pixel_size_yx)
        h2 = _gauss_halo_yx(self.sigma2 * 0.4, self.globals.pixel_size_yx)
        return tuple(max(a, b) for a, b in zip(h1, h2))


class DeprecatedSingleGradientOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"Gradient_filter_{_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        ndim = self.globals.num_dimensions
        acc = np.zeros(ctx.original.shape, dtype=np.float64)
        for d in range(ndim):
            orders = [1 if i == d else 0 for i in range(ndim)]
            gd = ctx.derived_gauss(self.sigma * 0.4, orders)
            acc += gd * gd
        return [np.sqrt(acc).astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma * 0.4, self.globals.pixel_size_yx, extra=2)


class DeprecatedSingleSobelGradientOp(BaseFeatureOp):
    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 0.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        return [f"Sobel_filter_{_fmt_java_double(self.sigma)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        if self.globals.num_dimensions != 2:
            raise ValueError("Deprecated Sobel gradient only supports 2D.")
        padded = np.pad(ctx.original, pad_width=1, mode="edge")
        s = 0.4 * self.sigma
        blurred = separable_gauss(padded, (s, s), output_dtype=np.float32)
        dx, dy = revamputils_derive_xy_2d(blurred)
        dx_c = dx[1:-1, 1:-1].astype(np.float64)
        dy_c = dy[1:-1, 1:-1].astype(np.float64)
        return [np.sqrt(dx_c * dx_c + dy_c * dy_c).astype(np.float32)]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma * 0.4, (1.0, 1.0), extra=2)


class DeprecatedSingleHessian2DOp(BaseFeatureOp):
    _SUFFIXES = (
        "",
        "_Trace",
        "_Determinant",
        "_Eigenvalue_1",
        "_Eigenvalue_2",
        "_Orientation",
        "_Square_Eigenvalue_Difference",
        "_Normalized_Eigenvalue_Difference",
    )

    def __init__(self, globals_cfg: GlobalSettingsConfig, sigma: float = 1.0) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)

    def attribute_labels(self) -> list[str]:
        s_str = _fmt_java_double(self.sigma)
        return [f"Hessian{suf}_{s_str}" for suf in self._SUFFIXES]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        if self.globals.num_dimensions != 2:
            raise ValueError("Deprecated SingleHessianFeature only supports 2D.")
        padded = np.pad(ctx.original, pad_width=2, mode="edge")
        s = 0.4 * self.sigma
        blurred = separable_gauss(padded, (s, s), output_dtype=np.float32)
        dx, dy = revamputils_derive_xy_2d(blurred)
        dx_1 = dx[1:-1, 1:-1]
        dy_1 = dy[1:-1, 1:-1]
        dxx_full, dxy_full = revamputils_derive_xy_2d(dx_1)
        _, dyy_full = revamputils_derive_xy_2d(dy_1)

        # Match SingleHessianFeature.java line 118: `(dyy, dxy, dxx) -> (s_xx, s_xy, s_yy)`
        s_xx = dyy_full[1:-1, 1:-1].astype(np.float32)
        s_xy = dxy_full[1:-1, 1:-1].astype(np.float32)
        s_yy = dxx_full[1:-1, 1:-1].astype(np.float32)

        s_xx64 = s_xx.astype(np.float64)
        s_xy64 = s_xy.astype(np.float64)
        s_yy64 = s_yy.astype(np.float64)

        hess_mod = np.sqrt(s_xx64 * s_xx64 + s_xy64 * s_xy64 + s_yy64 * s_yy64).astype(np.float32)
        trace = (s_xx + s_yy).astype(np.float32)
        trace64 = trace.astype(np.float64)
        det = (s_xx * s_yy - s_xy * s_xy).astype(np.float32)

        diff64 = s_xx64 - s_yy64
        rad = 4.0 * s_xy64 * s_xy64 + diff64 * diff64
        # Match exact parenthesization in SingleHessianFeature.java lines 140-144: `sqrt(rad / 2.0)`
        eig1 = (trace64 / 2.0 + np.sqrt(rad / 2.0)).astype(np.float32)
        eig2 = (trace64 / 2.0 - np.sqrt(rad / 2.0)).astype(np.float32)

        denom = np.sqrt(rad)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.clip(diff64 / denom, -1.0, 1.0)
            acos_val = np.arccos(ratio)
            orient64 = np.where(s_xy64 < 0.0, -0.5 * acos_val, 0.5 * acos_val)
        orient = np.where(np.isnan(orient64) | (denom == 0.0), 0.0, orient64).astype(np.float32)

        sq_ev_diff = (trace64 * trace64 * rad).astype(np.float32)
        norm_ev_diff = rad.astype(np.float32)
        return [hess_mod, trace, det, eig1, eig2, orient, sq_ev_diff, norm_ev_diff]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma * 0.4, (1.0, 1.0), extra=3)


class DeprecatedSingleHessian3DOp(BaseFeatureOp):
    def __init__(
        self,
        globals_cfg: GlobalSettingsConfig,
        sigma: float = 4.0,
        absolute_values: bool = True,
    ) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)
        self.absolute_values = bool(absolute_values)

    def attribute_labels(self) -> list[str]:
        s_str = _fmt_java_double(self.sigma)
        abs_str = "true" if self.absolute_values else "false"
        return [
            f"Hessian_{name}_{s_str}_{abs_str}"
            for name in ("largest", "middle", "smallest")
        ]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        if self.globals.num_dimensions != 3:
            raise ValueError("Deprecated SingleHessian3DFeature only supports 3D.")
        padded = np.pad(ctx.original, pad_width=2, mode="edge")
        s = 0.4 * self.sigma
        blurred = separable_gauss(padded, (s, s, s), output_dtype=np.float32)
        k1 = np.array([0.5, 0.0, -0.5], dtype=np.float64)

        def grad1(arr: np.ndarray, axis: int) -> np.ndarray:
            return ndimage.convolve1d(arr.astype(np.float64), k1, axis=axis, mode="nearest").astype(
                np.float32
            )

        # In (Z, Y, X), symmetric eigenvalues are invariant to permutation of (X, Y, Z)
        d0 = grad1(blurred, 0)[1:-1, 1:-1, 1:-1]
        d1 = grad1(blurred, 1)[1:-1, 1:-1, 1:-1]
        d2 = grad1(blurred, 2)[1:-1, 1:-1, 1:-1]

        c = (slice(1, -1), slice(1, -1), slice(1, -1))
        a00 = grad1(d0, 0)[c]
        a01 = grad1(d0, 1)[c]
        a02 = grad1(d0, 2)[c]
        a11 = grad1(d1, 1)[c]
        a12 = grad1(d1, 2)[c]
        a22 = grad1(d2, 2)[c]

        e_l, e_m, e_s = symmetric_eigenvalues_3d(
            a00, a01, a02, a11, a12, a22, absolute_values=self.absolute_values
        )
        return [e_l, e_m, e_s]

    def halo_yx(self) -> tuple[int, ...]:
        return _gauss_halo_yx(self.sigma * 0.4, (1.0, 1.0, 1.0), extra=3)


class DeprecatedSingleGaborOp(BaseFeatureOp):
    def __init__(
        self,
        globals_cfg: GlobalSettingsConfig,
        sigma: float = 1.0,
        gamma: float = 1.0,
        psi: float = 0.0,
        frequency: float = 2.0,
        n_angles: int = 10,
        legacy_normalize: bool = False,
    ) -> None:
        super().__init__(globals_cfg)
        self.sigma = float(sigma)
        self.gamma = float(gamma)
        self.psi = float(psi)
        self.frequency = float(frequency)
        self.n_angles = int(n_angles)
        self.legacy_normalize = bool(legacy_normalize)

    def attribute_labels(self) -> list[str]:
        psi_idx = int(self.psi / (math.pi / 4.0))
        details = f"_{_fmt_java_double(self.sigma)}_{_fmt_java_double(self.gamma)}_{psi_idx}_{_fmt_java_double(self.frequency)}"
        return [f"Gabor_1{details}", f"Gabor_2{details}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        if self.globals.num_dimensions != 2:
            raise ValueError("Deprecated Gabor feature only supports 2D.")
        g_max, g_min = gabor_2d_yx(
            ctx.original,
            sigma=self.sigma,
            gamma=self.gamma,
            psi=self.psi,
            frequency=self.frequency,
            n_angles=self.n_angles,
            legacy_normalize=self.legacy_normalize,
        )
        return [g_max, g_min]

    def halo_yx(self) -> tuple[int, ...]:
        sigma_x = self.sigma
        sigma_y = self.sigma / self.gamma
        larger = max(1, int(sigma_x) if sigma_x > sigma_y else int(sigma_y))
        r = (6 * larger + 1) // 2
        return (r, r)


class DeprecatedSingleLipschitzOp(BaseFeatureOp):
    def __init__(
        self, globals_cfg: GlobalSettingsConfig, slope: float = 5.0, border: int = 50
    ) -> None:
        super().__init__(globals_cfg)
        self.slope = float(slope)
        self.border = int(border)

    def attribute_labels(self) -> list[str]:
        return [f"Lipschitz_true_true_{_fmt_java_double(self.slope)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        if self.globals.num_dimensions != 2:
            raise ValueError("Deprecated Lipschitz feature only supports 2D.")
        return [lipschitz_2d_yx(ctx.original, ctx.pixel_size, self.slope, self.border)]

    def halo_yx(self) -> tuple[int, ...]:
        py, px = self.globals.pixel_size_yx
        return (int(math.ceil(self.border / py)), int(math.ceil(self.border / px)))


class DeprecatedSingleSphereStatOp(BaseFeatureOp):
    def __init__(
        self, globals_cfg: GlobalSettingsConfig, radius: float = 1.0, operation: str = "Mean"
    ) -> None:
        super().__init__(globals_cfg)
        self.radius = float(radius)
        self.operation = str(operation)

    def attribute_labels(self) -> list[str]:
        return [f"{self.operation}_{_fmt_java_double(self.radius)}"]

    def apply(self, ctx: ChannelFeatureContext) -> list[np.ndarray]:
        radii_xyz = [self.radius / p for p in self.globals.pixel_size_xyz]
        fp = hyper_ellipsoid_footprint_yx(radii_xyz)
        orig = ctx.original
        n = int(fp.sum())
        if self.operation == "Minimum":
            return [ndimage.minimum_filter(orig, footprint=fp, mode="nearest").astype(np.float32)]
        if self.operation == "Maximum":
            return [ndimage.maximum_filter(orig, footprint=fp, mode="nearest").astype(np.float32)]
        if self.operation == "Median":
            return [ndimage.median_filter(orig, footprint=fp, mode="nearest").astype(np.float32)]
        if self.operation == "Mean":
            s = ndimage.convolve(orig.astype(np.float64), fp.astype(np.float64), mode="nearest")
            return [(s / float(n)).astype(np.float32)]
        if self.operation == "Variance":
            if n <= 1:
                return [np.zeros_like(orig, dtype=np.float32)]
            orig64 = orig.astype(np.float64)
            w = fp.astype(np.float64)
            s1 = ndimage.convolve(orig64, w, mode="nearest")
            s2 = ndimage.convolve(orig64 * orig64, w, mode="nearest")
            mean = s1 / float(n)
            var = (s2 - float(n) * mean * mean) / float(n - 1)
            return [np.maximum(0.0, var).astype(np.float32)]
        raise ValueError(f"Unsupported SphereShapedFeature operation: {self.operation!r}")

    def halo_yx(self) -> tuple[int, ...]:
        return tuple(max(0, int(self.radius / p)) for p in self.globals.pixel_size_yx)


# ---------------------------------------------------------------------------
# Factory mapping JSON `ops` entries to BaseFeatureOp instances
# ---------------------------------------------------------------------------

_PKG = "sc.fiji.labkit.pixel_classification.pixel_feature.filter"


def build_feature_op(op_dict: dict[str, Any], globals_cfg: GlobalSettingsConfig) -> BaseFeatureOp:
    """Instantiate a `BaseFeatureOp` from a single element of `"features"["ops"]`."""
    raw_cls = str(op_dict["class"])
    cls_name = _normalize_feature_class_name(raw_cls)
    sigmas = globals_cfg.sigmas
    sigmas_with_zero = (0.0, *sigmas)

    def _p(key: str, default: Any) -> Any:
        val = op_dict.get(key)
        return default if val is None else val

    # 1. Identity
    if cls_name in (f"{_PKG}.identity.IdentityFeature", f"{_PKG}.deprecated.identity.IdendityFeature"):
        return IdentityFeatureOp(globals_cfg)

    # 2. Modern Gaussian blur
    if cls_name == f"{_PKG}.gauss.SingleGaussianBlurFeature":
        return SingleGaussianBlurOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.gauss.GaussianBlurFeature":
        return GroupFeatureOp(globals_cfg, [SingleGaussianBlurOp(globals_cfg, s) for s in sigmas])

    # 3. Modern Difference of Gaussians (dog2)
    if cls_name == f"{_PKG}.dog2.SingleDifferenceOfGaussiansFeature":
        return SingleDoG2Op(
            globals_cfg,
            sigma1=float(_p("sigma1", 1.0)),
            sigma2=float(_p("sigma2", 2.0)),
        )
    if cls_name == f"{_PKG}.dog2.DifferenceOfGaussiansFeature":
        children = [
            SingleDoG2Op(globals_cfg, s1, s2)
            for s1 in sigmas
            for s2 in sigmas
            if s1 < s2
        ]
        return GroupFeatureOp(globals_cfg, children)

    # 4. Modern Gaussian gradient magnitude
    if cls_name == f"{_PKG}.gradient.SingleGaussianGradientMagnitudeFeature":
        return SingleGaussianGradientMagnitudeOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.gradient.GaussianGradientMagnitudeFeature":
        return GroupFeatureOp(
            globals_cfg, [SingleGaussianGradientMagnitudeOp(globals_cfg, s) for s in sigmas]
        )

    # 5. Modern Laplacian of Gaussian
    if cls_name == f"{_PKG}.laplacian.SingleLaplacianOfGaussianFeature":
        return SingleLaplacianOfGaussianOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.laplacian.LaplacianOfGaussianFeature":
        return GroupFeatureOp(
            globals_cfg, [SingleLaplacianOfGaussianOp(globals_cfg, s) for s in sigmas]
        )

    # 6. Modern Hessian eigenvalues (group includes sigma = 0.0)
    if cls_name == f"{_PKG}.hessian.SingleHessianEigenvaluesFeature":
        return SingleHessianEigenvaluesOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.hessian.HessianEigenvaluesFeature":
        return GroupFeatureOp(
            globals_cfg, [SingleHessianEigenvaluesOp(globals_cfg, s) for s in sigmas_with_zero]
        )

    # 7. Modern Structure Tensor eigenvalues
    if cls_name == f"{_PKG}.structure.SingleStructureTensorEigenvaluesFeature":
        return SingleStructureTensorOp(
            globals_cfg,
            sigma=float(_p("sigma", 1.0)),
            integration_scale=float(_p("integrationScale", 1.0)),
        )
    if cls_name == f"{_PKG}.structure.StructureTensorEigenvaluesFeature":
        children = [
            SingleStructureTensorOp(globals_cfg, sigma=s, integration_scale=int_scale)
            for s in sigmas
            for int_scale in (1.0, 3.0)
        ]
        return GroupFeatureOp(globals_cfg, children)

    # 8. Modern Box Statistics (Min, Max, Mean, Variance)
    for stat_cls, kind in (
        ("SingleMinFeature", "min"),
        ("SingleMaxFeature", "max"),
        ("SingleMeanFeature", "mean"),
        ("SingleVarianceFeature", "variance"),
    ):
        if cls_name == f"{_PKG}.stats.{stat_cls}":
            return SingleBoxStatOp(globals_cfg, kind=kind, radius=float(_p("radius", 1.0)))

    for group_cls, kind in (
        ("MinFeature", "min"),
        ("MaxFeature", "max"),
        ("MeanFeature", "mean"),
        ("VarianceFeature", "variance"),
    ):
        if cls_name == f"{_PKG}.stats.{group_cls}":
            return GroupFeatureOp(
                globals_cfg, [SingleBoxStatOp(globals_cfg, kind=kind, radius=s) for s in sigmas]
            )

    # 9. Deprecated Gauss
    if cls_name == f"{_PKG}.deprecated.gauss.SingleGaussFeature":
        return DeprecatedSingleGaussOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.deprecated.gauss.GaussFeature":
        return GroupFeatureOp(
            globals_cfg, [DeprecatedSingleGaussOp(globals_cfg, s) for s in sigmas]
        )

    # 10. Deprecated DoG (pairs have sigma1 > sigma2)
    if cls_name == f"{_PKG}.deprecated.dog.SingleDifferenceOfGaussiansFeature":
        return DeprecatedSingleDoGOp(
            globals_cfg,
            sigma1=float(_p("sigma1", 2.0)),
            sigma2=float(_p("sigma2", 4.0)),
        )
    if cls_name == f"{_PKG}.deprecated.dog.DifferenceOfGaussiansFeature":
        children = [
            DeprecatedSingleDoGOp(globals_cfg, s1, s2)
            for s1 in sigmas
            for s2 in sigmas
            if s2 < s1
        ]
        return GroupFeatureOp(globals_cfg, children)

    # 11. Deprecated Gradient & Sobel
    if cls_name == f"{_PKG}.deprecated.gradient.SingleGradientFeature":
        return DeprecatedSingleGradientOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.deprecated.gradient.GradientFeature":
        return GroupFeatureOp(
            globals_cfg, [DeprecatedSingleGradientOp(globals_cfg, s) for s in sigmas_with_zero]
        )
    if cls_name == f"{_PKG}.deprecated.gradient.SingleSobelGradientFeature":
        return DeprecatedSingleSobelGradientOp(globals_cfg, sigma=float(_p("sigma", 0.0)))
    if cls_name == f"{_PKG}.deprecated.gradient.SobelGradientFeature":
        return GroupFeatureOp(
            globals_cfg, [DeprecatedSingleSobelGradientOp(globals_cfg, s) for s in sigmas_with_zero]
        )

    # 12. Deprecated Hessian 2D & 3D
    if cls_name == f"{_PKG}.deprecated.hessian.SingleHessianFeature":
        return DeprecatedSingleHessian2DOp(globals_cfg, sigma=float(_p("sigma", 1.0)))
    if cls_name == f"{_PKG}.deprecated.hessian.HessianFeature":
        return GroupFeatureOp(
            globals_cfg, [DeprecatedSingleHessian2DOp(globals_cfg, s) for s in sigmas_with_zero]
        )
    if cls_name == f"{_PKG}.deprecated.hessian.SingleHessian3DFeature":
        return DeprecatedSingleHessian3DOp(
            globals_cfg,
            sigma=float(_p("sigma", 4.0)),
            absolute_values=bool(_p("absoluteValues", True)),
        )
    if cls_name == f"{_PKG}.deprecated.hessian.Hessian3DFeature":
        abs_val = bool(_p("absoluteValues", True))
        return GroupFeatureOp(
            globals_cfg,
            [DeprecatedSingleHessian3DOp(globals_cfg, s, abs_val) for s in sigmas],
        )

    # 13. Deprecated Gabor
    if cls_name == f"{_PKG}.deprecated.gabor.SingleGaborFeature":
        return DeprecatedSingleGaborOp(
            globals_cfg,
            sigma=float(_p("sigma", 1.0)),
            gamma=float(_p("gamma", 1.0)),
            psi=float(_p("psi", 0.0)),
            frequency=float(_p("frequency", 2.0)),
            n_angles=int(_p("nAngles", 10)),
            legacy_normalize=bool(_p("legacyNormalize", False)),
        )
    if cls_name == f"{_PKG}.deprecated.gabor.GaborFeature":
        leg_norm = bool(_p("legacyNormalize", False))
        children: list[BaseFeatureOp] = []
        n_angles = 10
        for i in range(2):
            gamma = 1.0
            while gamma >= 0.25:
                psi = math.pi / 2.0 * i
                children.append(
                    DeprecatedSingleGaborOp(globals_cfg, 1.0, gamma, psi, 2.0, n_angles, leg_norm)
                )
                gamma /= 2.0
        for i in range(2):
            sigma = 2.0
            while sigma <= 4.0:
                gamma = 1.0
                while gamma <= 2.0:
                    for freq in (2, 3):
                        psi = math.pi / 2.0 * i
                        children.append(
                            DeprecatedSingleGaborOp(
                                globals_cfg, sigma, gamma, psi, float(freq), n_angles, leg_norm
                            )
                        )
                    gamma *= 2.0
                sigma *= 2.0
        return GroupFeatureOp(globals_cfg, children)

    # 14. Deprecated Lipschitz
    if cls_name == f"{_PKG}.deprecated.lipschitz.SingleLipschitzFeature":
        return DeprecatedSingleLipschitzOp(
            globals_cfg,
            slope=float(_p("slope", 5.0)),
            border=int(_p("border", 50)),
        )
    if cls_name == f"{_PKG}.deprecated.lipschitz.LipschitzFeature":
        border = int(_p("border", 50))
        return GroupFeatureOp(
            globals_cfg,
            [DeprecatedSingleLipschitzOp(globals_cfg, slope=s, border=border) for s in (5, 10, 15, 20, 25)],
        )

    # 15. Deprecated SphereShapedFeature
    if cls_name == f"{_PKG}.deprecated.stats.SingleSphereShapedFeature":
        return DeprecatedSingleSphereStatOp(
            globals_cfg,
            radius=float(_p("radius", 1.0)),
            operation=str(_p("operation", "Mean")),
        )
    if cls_name == f"{_PKG}.deprecated.stats.SphereShapedFeature":
        op_str = str(_p("operation", "Mean"))
        return GroupFeatureOp(
            globals_cfg,
            [DeprecatedSingleSphereStatOp(globals_cfg, radius=s, operation=op_str) for s in sigmas],
        )

    raise ValueError(f"Unsupported Labkit FeatureOp class: {raw_cls!r}")


# ---------------------------------------------------------------------------
# High-Level Feature Extractor
# ---------------------------------------------------------------------------


class LabkitFeatureExtractor(TransformerMixin, BaseEstimator):
    """Extracts pixel feature stacks matching a Labkit `.classifier` feature configuration."""

    def __init__(
        self,
        features_config: dict[str, Any],
        *,
        use_gpu: bool = False,
        useGPU: bool | None = None,
    ) -> None:
        self.features_config = features_config
        self.raw_config = features_config
        self.use_gpu = bool(useGPU if useGPU is not None else use_gpu)
        self.useGPU = self.use_gpu
        self.globals = GlobalSettingsConfig.from_dict(features_config["globals"])
        self.ops: list[BaseFeatureOp] = [
            build_feature_op(op_dict, self.globals)
            for op_dict in features_config.get("ops", [])
        ]

        # Build feature names in Labkit's interleaved channel order (`FeatureCalculator.prepend`)
        base_labels: list[str] = []
        for op in self.ops:
            base_labels.extend(op.attribute_labels())

        ch_names = self.globals.channel_names
        self._feature_names: list[str] = [
            f"{ch}_{lbl}" if ch else lbl
            for lbl in base_labels
            for ch in ch_names
        ]
        self._n_base_features = len(base_labels)

    @classmethod
    def from_classifier(
        cls,
        classifier_source: str | Path | dict[str, Any],
        *,
        use_gpu: bool = False,
        useGPU: bool | None = None,
    ) -> LabkitFeatureExtractor:
        """Create a `LabkitFeatureExtractor` from a `.classifier` file path or parsed JSON dict."""
        if isinstance(classifier_source, dict):
            data = classifier_source
        else:
            with Path(classifier_source).open("r", encoding="utf-8") as f:
                data = json.load(f)
        features_cfg = data["features"] if "features" in data else data
        return cls(features_cfg, use_gpu=use_gpu, useGPU=useGPU)

    def set_use_gpu(self, use_gpu: bool) -> LabkitFeatureExtractor:
        """Enable or disable CuPy GPU acceleration by default on this extractor."""
        self.use_gpu = bool(use_gpu)
        self.useGPU = self.use_gpu
        return self

    @property
    def num_dimensions(self) -> int:
        return self.globals.num_dimensions

    @property
    def channel_setting(self) -> str:
        return self.globals.channel_setting

    @property
    def n_channels(self) -> int:
        return self.globals.n_channels

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def halo_yx(self) -> tuple[int, ...]:
        """Required spatial halo `(pad_y, pad_x)` or `(pad_z, pad_y, pad_x)` for seamless tiled extraction."""
        ndim = self.num_dimensions
        if not self.ops:
            return tuple(0 for _ in range(ndim))
        halos = [op.halo_yx() for op in self.ops]
        return tuple(max(h[d] for h in halos) for d in range(ndim))

    def _infer_axes(self, shape: tuple[int, ...]) -> str:
        ndim = len(shape)
        model_dim = self.num_dimensions
        n_ch = self.n_channels

        if self.channel_setting == "SINGLE":
            if model_dim == 2:
                if ndim == 2:
                    return "YX"
                if ndim == 3:
                    return "ZYX"  # 2D classifier applied slice-by-slice on 3D stack
            elif model_dim == 3:
                if ndim == 3:
                    return "ZYX"
                if ndim == 4:
                    return "TZYX"
            raise ValueError(
                f"Cannot infer axes for shape {shape} with SINGLE-channel {model_dim}D Labkit model. "
                f"Pass `axes=` explicitly."
            )

        # RGB / RGB8 or MULTIPLE_<N>
        is_rgb = self.channel_setting in ("RGB8", "RGB")
        if model_dim == 2:
            if ndim == 3:
                if is_rgb:
                    if shape[-1] == 3:
                        return "YXC"
                    if shape[0] == 3:
                        return "CYX"
                else:
                    if shape[0] == n_ch and shape[-1] != n_ch:
                        return "CYX"
                    if shape[-1] == n_ch and shape[0] != n_ch:
                        return "YXC"
                    if shape[0] == n_ch:
                        return "CYX"
            elif ndim == 4:
                # 3D stack (or time series) of 2D multichannel images
                if is_rgb and shape[-1] == 3:
                    return "ZYXC"
                if shape[1] == n_ch:
                    return "ZCYX"
                if shape[0] == n_ch:
                    return "CZYX"
                if shape[-1] == n_ch:
                    return "ZYXC"
        elif model_dim == 3:
            if ndim == 4:
                if is_rgb and shape[-1] == 3:
                    return "ZYXC"
                if shape[0] == n_ch and shape[-1] != n_ch and shape[1] != n_ch:
                    return "CZYX"
                if shape[1] == n_ch and shape[0] != n_ch and shape[-1] != n_ch:
                    return "ZCYX"
                if shape[-1] == n_ch and shape[0] != n_ch and shape[1] != n_ch:
                    return "ZYXC"
                if shape[1] == n_ch:
                    return "ZCYX"
                if shape[0] == n_ch:
                    return "CZYX"
                if shape[-1] == n_ch:
                    return "ZYXC"

        raise ValueError(
            f"Cannot infer axes for image shape {shape} (expected {n_ch} channels, {model_dim}D spatial). "
            f"Pass `axes=` explicitly (e.g. 'YX', 'ZYX', 'CYX', 'YXC', 'CZYX', 'ZCYX', 'ZYXC')."
        )

    def _extract_core_spatial_yx(self, channels_yx: list[np.ndarray]) -> np.ndarray:
        """Compute `(*spatial_yx_shape, n_features)` for one 2D `(Y, X)` or 3D `(Z, Y, X)` frame."""
        if len(channels_yx) != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels for {self.channel_setting}, got {len(channels_yx)}"
            )
        spatial_shape = channels_yx[0].shape
        out = np.empty(spatial_shape + (self.n_features,), dtype=np.float32)

        scale_factor = np.float32(1.0 / 255.0) if self.globals.scale_rgb_01 else None
        n_ch = self.n_channels
        ps_yx = self.globals.pixel_size_yx

        for ch_idx, ch_arr in enumerate(channels_yx):
            ch_f32 = np.asarray(ch_arr, dtype=np.float32)
            if scale_factor is not None:
                ch_f32 = ch_f32 * scale_factor
            ctx = ChannelFeatureContext(ch_f32, ps_yx)
            feat_offset = 0
            for op in self.ops:
                op_arrays = op.apply(ctx)
                for arr in op_arrays:
                    # Interleaved channel order: feature `feat_offset` for channel `ch_idx`
                    # goes to index `feat_offset * n_ch + ch_idx`
                    out[..., feat_offset * n_ch + ch_idx] = arr
                    feat_offset += 1
        return out

    def extract_features(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        use_gpu: bool | None = None,
        useGPU: bool | None = None,
    ) -> np.ndarray:
        """Compute pixel features for `image`, returning `(*spatial_output_shape, n_features)` float32.

        Spatial axes in the returned array preserve the spatial axis order of `image`!
        For example:
        - `(Y, X)` -> `(Y, X, n_features)`
        - `(Z, Y, X)` -> `(Z, Y, X, n_features)` (either native 3D or slice-by-slice 2D!)
        - `(C, Y, X)` or `(Y, X, C)` -> `(Y, X, n_features)`
        - `(C, Z, Y, X)`, `(Z, C, Y, X)`, or `(Z, Y, X, C)` -> `(Z, Y, X, n_features)`
        """
        gpu_flag = useGPU if useGPU is not None else use_gpu
        if gpu_flag or (gpu_flag is None and getattr(self, "use_gpu", False)):
            from .gpu_features import extract_features_gpu

            return extract_features_gpu(self, image, axes=axes)

        arr = np.asarray(image)
        ax = (axes or self._infer_axes(arr.shape)).upper()
        if len(ax) != arr.ndim:
            raise ValueError(f"axes={ax!r} length does not match image.ndim={arr.ndim}")
        if len(set(ax)) != len(ax):
            raise ValueError(f"Duplicate axis characters in axes={ax!r}")

        # Separate channel axis if present
        has_c = "C" in ax
        if self.channel_setting == "SINGLE" and has_c:
            c_idx = ax.index("C")
            if arr.shape[c_idx] != 1:
                raise ValueError(
                    f"Model has channelSetting='SINGLE' but C axis has size {arr.shape[c_idx]}"
                )
            arr = np.squeeze(arr, axis=c_idx)
            ax = ax.replace("C", "")
            has_c = False
        elif self.channel_setting != "SINGLE" and not has_c:
            raise ValueError(
                f"Model requires {self.n_channels} channels ({self.channel_setting}), "
                f"but axes={ax!r} has no 'C' axis."
            )

        if has_c:
            c_idx = ax.index("C")
            if arr.shape[c_idx] != self.n_channels:
                raise ValueError(
                    f"Channel axis 'C' has size {arr.shape[c_idx]}, expected {self.n_channels}"
                )
            # Move C to axis 0; remaining axes are purely spatial/batch
            arr_c_first = np.moveaxis(arr, c_idx, 0)
            spatial_ax = ax[:c_idx] + ax[c_idx + 1 :]
        else:
            arr_c_first = arr[np.newaxis, ...]
            spatial_ax = ax

        model_dim = self.num_dimensions
        target_spatial_chars = ("Y", "X") if model_dim == 2 else ("Z", "Y", "X")
        for ch_char in ("Y", "X") if model_dim == 2 else ("Z", "Y", "X"):
            if ch_char not in spatial_ax:
                raise ValueError(
                    f"Missing required spatial axis {ch_char!r} in axes={ax!r} for {model_dim}D model."
                )

        batch_axes = [c for c in spatial_ax if c not in target_spatial_chars]

        # Permute `arr_c_first` from `(C, *spatial_ax)` -> `(*batch_axes, C, *target_spatial_chars)`
        src_order = "C" + spatial_ax
        internal_order = "".join(batch_axes) + "C" + "".join(target_spatial_chars)
        perm_to_internal = [src_order.index(c) for c in internal_order]
        work = np.transpose(arr_c_first, perm_to_internal)

        batch_shape = work.shape[: len(batch_axes)]
        core_spatial_shape = work.shape[len(batch_axes) + 1 :]

        if not batch_axes:
            channels_yx = [work[c] for c in range(self.n_channels)]
            feat_internal = self._extract_core_spatial_yx(channels_yx)
        else:
            # Slice-by-slice over batch dimensions (e.g. Z slices for a 2D model, or T frames)
            flat_batches = work.reshape((-1, self.n_channels) + core_spatial_shape)
            feat_slices = [
                self._extract_core_spatial_yx([frame[c] for c in range(self.n_channels)])
                for frame in flat_batches
            ]
            feat_internal = np.stack(feat_slices, axis=0).reshape(
                batch_shape + core_spatial_shape + (self.n_features,)
            )

        # Permute spatial dimensions back to match the caller's original `spatial_ax` order!
        cur_spatial_order = "".join(batch_axes) + "".join(target_spatial_chars)
        if cur_spatial_order != spatial_ax:
            perm_back = [cur_spatial_order.index(c) for c in spatial_ax] + [len(spatial_ax)]
            feat_internal = np.transpose(feat_internal, perm_back)

        return feat_internal

    def fit(self, X: Any = None, y: Any = None) -> LabkitFeatureExtractor:
        """No-op `fit` for compatibility with `sklearn.pipeline.Pipeline`."""
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        use_gpu: bool | None = None,
        useGPU: bool | None = None,
    ) -> np.ndarray:
        """Extract features and return a 2D `(n_pixels, n_features)` float32 matrix for scikit-learn."""
        feat_stack = self.extract_features(image, axes=axes, use_gpu=use_gpu, useGPU=useGPU)
        return feat_stack.reshape(-1, self.n_features)
