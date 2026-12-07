"""Parallel CuPy GPU feature extraction mirroring `LabkitFeatureExtractor` without modifying CPU code."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .features import (
    BaseFeatureOp,
    DeprecatedSingleDoGOp,
    DeprecatedSingleGaborOp,
    DeprecatedSingleGaussOp,
    DeprecatedSingleGradientOp,
    DeprecatedSingleHessian2DOp,
    DeprecatedSingleHessian3DOp,
    DeprecatedSingleLipschitzOp,
    DeprecatedSingleSobelGradientOp,
    DeprecatedSingleSphereStatOp,
    GroupFeatureOp,
    IdentityFeatureOp,
    SingleBoxStatOp,
    SingleDoG2Op,
    SingleGaussianBlurOp,
    SingleGaussianGradientMagnitudeOp,
    SingleHessianEigenvaluesOp,
    SingleLaplacianOfGaussianOp,
    SingleStructureTensorOp,
)
from .gpu_kernels import (
    GpuChannelFeatureContext,
    box_max_gpu,
    box_mean_gpu,
    box_min_gpu,
    box_variance_gpu,
    box_window_size,
    gabor_2d_yx_gpu,
    get_cupy,
    lipschitz_2d_yx_gpu,
    revamputils_derive_xy_2d_gpu,
    separable_gauss_gpu,
    sphere_stat_gpu,
    structure_tensor_eigenvalues_gpu,
    symmetric_eigenvalues_2d_gpu,
    symmetric_eigenvalues_3d_gpu,
)

if TYPE_CHECKING:
    from .features import LabkitFeatureExtractor


def apply_op_gpu(op: BaseFeatureOp, ctx: GpuChannelFeatureContext) -> list[Any]:
    """Evaluate a `BaseFeatureOp` on GPU using `GpuChannelFeatureContext`."""
    cp = ctx.cp

    if isinstance(op, GroupFeatureOp):
        outputs: list[Any] = []
        for child in op.children:
            outputs.extend(apply_op_gpu(child, ctx))
        return outputs

    if isinstance(op, IdentityFeatureOp):
        return [ctx.original.copy()]

    if isinstance(op, SingleGaussianBlurOp):
        return [ctx.gauss(op.sigma).astype(cp.float32)]

    if isinstance(op, SingleDoG2Op):
        g1 = ctx.gauss(op.sigma1).astype(cp.float32)
        g2 = ctx.gauss(op.sigma2).astype(cp.float32)
        return [g1 - g2]

    if isinstance(op, SingleGaussianGradientMagnitudeOp):
        ndim = op.globals.num_dimensions
        acc = cp.zeros(ctx.original.shape, dtype=cp.float64)
        for d in range(ndim):
            orders = [1 if i == d else 0 for i in range(ndim)]
            gd = ctx.derived_gauss(op.sigma, orders)
            acc += gd * gd
        return [cp.sqrt(acc).astype(cp.float32)]

    if isinstance(op, SingleLaplacianOfGaussianOp):
        ndim = op.globals.num_dimensions
        acc = cp.zeros(ctx.original.shape, dtype=cp.float64)
        for d in range(ndim):
            orders = [2 if i == d else 0 for i in range(ndim)]
            acc += ctx.derived_gauss(op.sigma, orders)
        return [acc.astype(cp.float32)]

    if isinstance(op, SingleHessianEigenvaluesOp):
        ndim = op.globals.num_dimensions
        if ndim == 2:
            d00 = ctx.derived_gauss(op.sigma, (2, 0))
            d01 = ctx.derived_gauss(op.sigma, (1, 1))
            d11 = ctx.derived_gauss(op.sigma, (0, 2))
            l_ev, s_ev = symmetric_eigenvalues_2d_gpu(d00, d01, d11)
            return [l_ev, s_ev]
        if ndim == 3:
            a11 = ctx.derived_gauss(op.sigma, (2, 0, 0))
            a12 = ctx.derived_gauss(op.sigma, (1, 1, 0))
            a13 = ctx.derived_gauss(op.sigma, (1, 0, 1))
            a22 = ctx.derived_gauss(op.sigma, (0, 2, 0))
            a23 = ctx.derived_gauss(op.sigma, (0, 1, 1))
            a33 = ctx.derived_gauss(op.sigma, (0, 0, 2))
            e_l, e_m, e_s = symmetric_eigenvalues_3d_gpu(a11, a12, a13, a22, a23, a33)
            return [e_l, e_m, e_s]
        raise ValueError(f"Hessian supports 2D or 3D, got {ndim}D.")

    if isinstance(op, SingleStructureTensorOp):
        return structure_tensor_eigenvalues_gpu(
            ctx.original,
            ctx.pixel_size,
            sigma=op.sigma,
            integration_scale=op.integration_scale,
        )

    if isinstance(op, SingleBoxStatOp):
        ws = box_window_size(op.radius, ctx.pixel_size)
        if op.kind == "min":
            return [box_min_gpu(ctx.original, ws)]
        if op.kind == "max":
            return [box_max_gpu(ctx.original, ws)]
        if op.kind == "mean":
            return [box_mean_gpu(ctx.original, ws)]
        if op.kind == "variance":
            return [box_variance_gpu(ctx.original, ws)]
        raise ValueError(f"Unknown box statistic kind: {op.kind!r}")

    # --- Legacy / Deprecated FeatureOps ---

    if isinstance(op, DeprecatedSingleGaussOp):
        return [ctx.gauss(op.sigma * 0.4).astype(cp.float32)]

    if isinstance(op, DeprecatedSingleDoGOp):
        g_a = ctx.gauss(op.sigma2 * 0.4).astype(cp.float32)
        g_b = ctx.gauss(op.sigma1 * 0.4).astype(cp.float32)
        return [g_a - g_b]

    if isinstance(op, DeprecatedSingleGradientOp):
        ndim = op.globals.num_dimensions
        acc = cp.zeros(ctx.original.shape, dtype=cp.float64)
        for d in range(ndim):
            orders = [1 if i == d else 0 for i in range(ndim)]
            gd = ctx.derived_gauss(op.sigma * 0.4, orders)
            acc += gd * gd
        return [cp.sqrt(acc).astype(cp.float32)]

    if isinstance(op, DeprecatedSingleSobelGradientOp):
        if op.globals.num_dimensions != 2:
            raise ValueError("Deprecated Sobel gradient only supports 2D.")
        padded = cp.pad(ctx.original, pad_width=1, mode="edge")
        s = 0.4 * op.sigma
        blurred = separable_gauss_gpu(padded, (s, s), output_dtype=cp.float32)
        dx, dy = revamputils_derive_xy_2d_gpu(blurred)
        dx_c = dx[1:-1, 1:-1].astype(cp.float64)
        dy_c = dy[1:-1, 1:-1].astype(cp.float64)
        return [cp.sqrt(dx_c * dx_c + dy_c * dy_c).astype(cp.float32)]

    if isinstance(op, DeprecatedSingleHessian2DOp):
        if op.globals.num_dimensions != 2:
            raise ValueError("Deprecated SingleHessianFeature only supports 2D.")
        padded = cp.pad(ctx.original, pad_width=2, mode="edge")
        s = 0.4 * op.sigma
        blurred = separable_gauss_gpu(padded, (s, s), output_dtype=cp.float32)
        dx, dy = revamputils_derive_xy_2d_gpu(blurred)
        dx_1 = dx[1:-1, 1:-1]
        dy_1 = dy[1:-1, 1:-1]
        dxx_full, dxy_full = revamputils_derive_xy_2d_gpu(dx_1)
        _, dyy_full = revamputils_derive_xy_2d_gpu(dy_1)

        s_xx = dyy_full[1:-1, 1:-1].astype(cp.float32)
        s_xy = dxy_full[1:-1, 1:-1].astype(cp.float32)
        s_yy = dxx_full[1:-1, 1:-1].astype(cp.float32)

        s_xx64 = s_xx.astype(cp.float64)
        s_xy64 = s_xy.astype(cp.float64)
        s_yy64 = s_yy.astype(cp.float64)

        hess_mod = cp.sqrt(s_xx64 * s_xx64 + s_xy64 * s_xy64 + s_yy64 * s_yy64).astype(cp.float32)
        trace = (s_xx + s_yy).astype(cp.float32)
        trace64 = trace.astype(cp.float64)
        det = (s_xx * s_yy - s_xy * s_xy).astype(cp.float32)

        diff64 = s_xx64 - s_yy64
        rad = 4.0 * s_xy64 * s_xy64 + diff64 * diff64
        eig1 = (trace64 / 2.0 + cp.sqrt(rad / 2.0)).astype(cp.float32)
        eig2 = (trace64 / 2.0 - cp.sqrt(rad / 2.0)).astype(cp.float32)

        denom = cp.sqrt(rad)
        safe_denom = cp.where(denom == 0.0, 1.0, denom)
        ratio = cp.clip(diff64 / safe_denom, -1.0, 1.0)
        acos_val = cp.arccos(ratio)
        orient64 = cp.where(s_xy64 < 0.0, -0.5 * acos_val, 0.5 * acos_val)
        orient = cp.where(cp.isnan(orient64) | (denom == 0.0), 0.0, orient64).astype(cp.float32)

        sq_ev_diff = (trace64 * trace64 * rad).astype(cp.float32)
        norm_ev_diff = rad.astype(cp.float32)
        return [hess_mod, trace, det, eig1, eig2, orient, sq_ev_diff, norm_ev_diff]

    if isinstance(op, DeprecatedSingleHessian3DOp):
        if op.globals.num_dimensions != 3:
            raise ValueError("Deprecated SingleHessian3DFeature only supports 3D.")
        _, cp_ndimage, _ = get_cupy()
        padded = cp.pad(ctx.original, pad_width=2, mode="edge")
        s = 0.4 * op.sigma
        blurred = separable_gauss_gpu(padded, (s, s, s), output_dtype=cp.float32)
        k1 = cp.asarray([0.5, 0.0, -0.5], dtype=cp.float64)

        def grad1(arr: Any, axis: int) -> Any:
            return cp_ndimage.convolve1d(arr.astype(cp.float64), k1, axis=axis, mode="nearest").astype(
                cp.float32
            )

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

        e_l, e_m, e_s = symmetric_eigenvalues_3d_gpu(
            a00, a01, a02, a11, a12, a22, absolute_values=op.absolute_values
        )
        return [e_l, e_m, e_s]

    if isinstance(op, DeprecatedSingleGaborOp):
        if op.globals.num_dimensions != 2:
            raise ValueError("Deprecated Gabor feature only supports 2D.")
        g_max, g_min = gabor_2d_yx_gpu(
            ctx.original,
            sigma=op.sigma,
            gamma=op.gamma,
            psi=op.psi,
            frequency=op.frequency,
            n_angles=op.n_angles,
            legacy_normalize=op.legacy_normalize,
        )
        return [g_max, g_min]

    if isinstance(op, DeprecatedSingleLipschitzOp):
        if op.globals.num_dimensions != 2:
            raise ValueError("Deprecated Lipschitz feature only supports 2D.")
        return [lipschitz_2d_yx_gpu(ctx.original, ctx.pixel_size, op.slope, op.border)]

    if isinstance(op, DeprecatedSingleSphereStatOp):
        radii_xyz = [op.radius / p for p in op.globals.pixel_size_xyz]
        return [sphere_stat_gpu(ctx.original, radii_xyz, op.operation)]

    raise TypeError(f"Unsupported FeatureOp on GPU: {type(op).__name__}")


def _extract_core_spatial_yx_gpu_f_first(
    extractor: LabkitFeatureExtractor,
    channels_yx: list[Any],
) -> Any:
    """Compute `(n_features, *spatial_yx_shape)` float32 CuPy array in VRAM.

    Storing `(n_features, *spatial)` avoids strided scatter writes during feature
    generation AND gives 100% warp-coalesced reads in the CUDA random forest kernel!
    """
    cp, _, _ = get_cupy()
    if len(channels_yx) != extractor.n_channels:
        raise ValueError(
            f"Expected {extractor.n_channels} channels for {extractor.channel_setting}, "
            f"got {len(channels_yx)}"
        )
    spatial_shape = channels_yx[0].shape
    out = cp.empty((extractor.n_features,) + spatial_shape, dtype=cp.float32)

    scale_factor = cp.float32(1.0 / 255.0) if extractor.globals.scale_rgb_01 else None
    n_ch = extractor.n_channels
    ps_yx = extractor.globals.pixel_size_yx

    for ch_idx, ch_arr in enumerate(channels_yx):
        ch_gpu = cp.asarray(ch_arr, dtype=cp.float32)
        if scale_factor is not None:
            ch_gpu = ch_gpu * scale_factor
        ctx = GpuChannelFeatureContext(ch_gpu, ps_yx)
        feat_offset = 0
        for op in extractor.ops:
            op_arrays = apply_op_gpu(op, ctx)
            for arr in op_arrays:
                out[feat_offset * n_ch + ch_idx] = arr
                feat_offset += 1
        del ctx  # Release intermediate per-channel caches immediately
    return out


def extract_features_gpu_f_first(
    extractor: LabkitFeatureExtractor,
    image: Any,
    *,
    axes: str | None = None,
) -> Any:
    """Extract features on GPU and return a `(n_features, *spatial_output_shape)` float32 CuPy array."""
    cp, _, _ = get_cupy()
    # Keep input as numpy/cupy without forcing extra host copy if already cupy
    is_cp = isinstance(image, cp.ndarray)
    arr = image if is_cp else np.asarray(image)
    ax = (axes or extractor._infer_axes(arr.shape)).upper()
    if len(ax) != arr.ndim:
        raise ValueError(f"axes={ax!r} length does not match image.ndim={arr.ndim}")
    if len(set(ax)) != len(ax):
        raise ValueError(f"Duplicate axis characters in axes={ax!r}")

    xp = cp if is_cp else np
    has_c = "C" in ax
    if extractor.channel_setting == "SINGLE" and has_c:
        c_idx = ax.index("C")
        if arr.shape[c_idx] != 1:
            raise ValueError(
                f"Model has channelSetting='SINGLE' but C axis has size {arr.shape[c_idx]}"
            )
        arr = xp.squeeze(arr, axis=c_idx)
        ax = ax.replace("C", "")
        has_c = False
    elif extractor.channel_setting != "SINGLE" and not has_c:
        raise ValueError(
            f"Model requires {extractor.n_channels} channels ({extractor.channel_setting}), "
            f"but axes={ax!r} has no 'C' axis."
        )

    if has_c:
        c_idx = ax.index("C")
        if arr.shape[c_idx] != extractor.n_channels:
            raise ValueError(
                f"Channel axis 'C' has size {arr.shape[c_idx]}, expected {extractor.n_channels}"
            )
        arr_c_first = xp.moveaxis(arr, c_idx, 0)
        spatial_ax = ax[:c_idx] + ax[c_idx + 1 :]
    else:
        arr_c_first = arr[None, ...]
        spatial_ax = ax

    model_dim = extractor.num_dimensions
    target_spatial_chars = ("Y", "X") if model_dim == 2 else ("Z", "Y", "X")
    for ch_char in target_spatial_chars:
        if ch_char not in spatial_ax:
            raise ValueError(
                f"Missing required spatial axis {ch_char!r} in axes={ax!r} for {model_dim}D model."
            )

    batch_axes = [c for c in spatial_ax if c not in target_spatial_chars]
    src_order = "C" + spatial_ax
    internal_order = "".join(batch_axes) + "C" + "".join(target_spatial_chars)
    perm_to_internal = [src_order.index(c) for c in internal_order]
    work = xp.transpose(arr_c_first, perm_to_internal)

    batch_shape = work.shape[: len(batch_axes)]
    core_spatial_shape = work.shape[len(batch_axes) + 1 :]

    if not batch_axes:
        channels_yx = [work[c] for c in range(extractor.n_channels)]
        feat_f_first = _extract_core_spatial_yx_gpu_f_first(extractor, channels_yx)
    else:
        flat_batches = work.reshape((-1, extractor.n_channels) + core_spatial_shape)
        feat_slices = [
            _extract_core_spatial_yx_gpu_f_first(
                extractor, [frame[c] for c in range(extractor.n_channels)]
            )
            for frame in flat_batches
        ]
        # Stack along axis 1 -> `(n_features, n_batches, *core_spatial_shape)`
        feat_f_first = cp.stack(feat_slices, axis=1).reshape(
            (extractor.n_features,) + batch_shape + core_spatial_shape
        )

    cur_spatial_order = "".join(batch_axes) + "".join(target_spatial_chars)
    if cur_spatial_order != spatial_ax:
        perm_back = [0] + [1 + cur_spatial_order.index(c) for c in spatial_ax]
        feat_f_first = cp.transpose(feat_f_first, perm_back)

    return feat_f_first


def extract_features_gpu(
    extractor: LabkitFeatureExtractor,
    image: Any,
    *,
    axes: str | None = None,
    as_cupy: bool = False,
) -> Any:
    """Extract features on GPU and return `(*spatial_shape, n_features)` float32 (NumPy by default, or CuPy)."""
    cp, _, _ = get_cupy()
    feat_f_first = extract_features_gpu_f_first(extractor, image, axes=axes)
    feat_f_last = cp.ascontiguousarray(cp.moveaxis(feat_f_first, 0, -1))
    if as_cupy:
        return feat_f_last
    return cp.asnumpy(feat_f_last)
