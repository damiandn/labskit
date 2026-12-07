"""Low-level numerical kernels matching ImgLib2 and labkit-pixel-classification."""

from __future__ import annotations

import math
import sys
from typing import Sequence

import numpy as np
from scipy import ndimage, signal


def gauss3_halfkernelsize(sigma: float) -> int:
    """Exact port of `net.imglib2.algorithm.gauss3.Gauss3.halfkernelsize`."""
    return max(2, int(3.0 * sigma + 0.5) + 1)


def gauss3_halfkernel(sigma: float) -> np.ndarray:
    """Exact port of `net.imglib2.algorithm.gauss3.Gauss3.halfkernel(sigma, size, true)`."""
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)

    size = gauss3_halfkernelsize(sigma)
    two_sq_sigma = 2.0 * (sigma * sigma)
    kernel = np.empty(size, dtype=np.float64)
    kernel[0] = 1.0
    x = np.arange(1, size, dtype=np.float64)
    kernel[1:] = np.exp(-(x * x) / two_sq_sigma)

    # smoothEdge(kernel)
    length = size
    slope = sys.float_info.max
    r = length
    while r > length // 2:
        r -= 1
        dist = float(length - r)
        a = float(kernel[r]) / (dist * dist)
        if a < slope:
            slope = a
        else:
            r += 1
            break
    for idx in range(r + 1, length):
        dist = float(length - idx)
        kernel[idx] = slope * (dist * dist)

    # normalizeHalfkernel(kernel)
    total = (0.5 * float(kernel[0]) + float(kernel[1:].sum())) * 2.0
    kernel /= total
    return kernel


def gauss3_kernel1d(sigma: float) -> np.ndarray:
    """Full 1D symmetric Gaussian kernel matching ImgLib2's Gauss3."""
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    half = gauss3_halfkernel(sigma)
    return np.concatenate([half[:0:-1], half])


def separable_gauss(
    image: np.ndarray,
    sigmas: Sequence[float],
    *,
    output_dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Apply ImgLib2 Gauss3 separable convolution with border clamping (`Views.extendBorder`)."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != len(sigmas):
        raise ValueError(f"Image ndim ({arr.ndim}) != len(sigmas) ({len(sigmas)})")

    out = arr
    for axis, s in enumerate(sigmas):
        if s > 0.0:
            k = gauss3_kernel1d(float(s))
            out = ndimage.convolve1d(out, k, axis=axis, mode="nearest")
    if out is arr and np.dtype(output_dtype) == np.float64:
        return out.copy()
    return out.astype(output_dtype, copy=False)


# Finite-difference kernels matching FeatureInput.SIMPLE_KERNELS:
# order 1: centralAsymmetric(0.5, 0, -0.5) -> 0.5 * (f[x+1] - f[x-1])
# order 2: centralAsymmetric(1, -2, 1)     -> f[x+1] - 2*f[x] + f[x-1]
_SIMPLE_KERNEL_1 = np.array([0.5, 0.0, -0.5], dtype=np.float64)
_SIMPLE_KERNEL_2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)


class ChannelFeatureContext:
    """Per-channel cache of Gaussian blurs and finite-difference derivatives.

    Exact counterpart to `sc.fiji.labkit.pixel_classification.pixel_feature.filter.FeatureInput`.
    Note: `original` is in spatial axis order (e.g. `(Y, X)` or `(Z, Y, X)`), and
    `pixel_size` MUST be in the matching spatial axis order.
    """

    def __init__(self, original: np.ndarray, pixel_size: Sequence[float]) -> None:
        self.original: np.ndarray = np.asarray(original, dtype=np.float32)
        self.ndim: int = self.original.ndim
        self.pixel_size: tuple[float, ...] = tuple(float(p) for p in pixel_size)
        if len(self.pixel_size) != self.ndim:
            raise ValueError(
                f"pixel_size length {len(self.pixel_size)} != channel ndim {self.ndim}"
            )
        self._extended_original_f64: np.ndarray | None = None
        self._extended_gauss_cache: dict[float, np.ndarray] = {}
        self._derivative_cache: dict[tuple[float, tuple[int, ...]], np.ndarray] = {}

    def _get_extended_original(self) -> np.ndarray:
        if self._extended_original_f64 is None:
            # Matches `Intervals.expand(target, 2)` on `Views.extendBorder(original)`
            self._extended_original_f64 = np.pad(
                self.original.astype(np.float64), pad_width=2, mode="edge"
            )
        return self._extended_original_f64

    def _crop2(self, arr: np.ndarray) -> np.ndarray:
        slices = tuple(slice(2, -2) for _ in range(self.ndim))
        return arr[slices]

    def extended_gauss(self, sigma: float) -> np.ndarray:
        """Return float64 Gaussian-blurred image on the 2-pixel-expanded interval."""
        sigma = float(sigma)
        cached = self._extended_gauss_cache.get(sigma)
        if cached is not None:
            return cached

        ext = self._get_extended_original()
        if sigma == 0.0:
            res = ext.copy()
        else:
            scaled_sigmas = [sigma / p for p in self.pixel_size]
            res = separable_gauss(ext, scaled_sigmas, output_dtype=np.float64)
        self._extended_gauss_cache[sigma] = res
        return res

    def gauss(self, sigma: float) -> np.ndarray:
        """Return float64 Gaussian-blurred image on the target interval."""
        return self._crop2(self.extended_gauss(sigma))

    def derived_gauss(self, sigma: float, orders: Sequence[int]) -> np.ndarray:
        """Exact port of `FeatureInput.derivedGauss(sigma, orders)`."""
        sigma = float(sigma)
        orders_tup = tuple(int(o) for o in orders)
        if len(orders_tup) != self.ndim:
            raise ValueError(f"orders length {len(orders_tup)} != ndim {self.ndim}")
        if all(o == 0 for o in orders_tup):
            return self.gauss(sigma)

        key = (sigma, orders_tup)
        cached = self._derivative_cache.get(key)
        if cached is not None:
            return cached

        cur = self.extended_gauss(sigma)
        for axis, order in enumerate(orders_tup):
            if order == 0:
                continue
            elif order == 1:
                k = _SIMPLE_KERNEL_1 * (self.pixel_size[axis] ** -1)
            elif order == 2:
                k = _SIMPLE_KERNEL_2 * (self.pixel_size[axis] ** -2)
            else:
                raise ValueError(f"Unsupported derivative order: {order}")
            cur = ndimage.convolve1d(cur, k, axis=axis, mode="nearest")

        res = self._crop2(cur).copy()
        self._derivative_cache[key] = res
        return res


def symmetric_eigenvalues_2d(
    a_xx: np.ndarray, a_xy: np.ndarray, a_yy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(largest, smallest)` float32 eigenvalues of a 2x2 real symmetric matrix field."""
    trace = a_xx + a_yy
    diff = a_xx - a_yy
    disc = np.sqrt(4.0 * a_xy * a_xy + diff * diff)
    largest = (0.5 * (trace + disc)).astype(np.float32)
    smallest = (0.5 * (trace - disc)).astype(np.float32)
    return largest, smallest


def symmetric_eigenvalues_3d(
    a11: np.ndarray,
    a12: np.ndarray,
    a13: np.ndarray,
    a22: np.ndarray,
    a23: np.ndarray,
    a33: np.ndarray,
    *,
    absolute_values: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(largest, middle, smallest)` float32 eigenvalues of a 3x3 symmetric matrix field."""
    shape = a11.shape
    mat = np.empty(shape + (3, 3), dtype=np.float64)
    mat[..., 0, 0] = a11
    mat[..., 0, 1] = a12
    mat[..., 0, 2] = a13
    mat[..., 1, 0] = a12
    mat[..., 1, 1] = a22
    mat[..., 1, 2] = a23
    mat[..., 2, 0] = a13
    mat[..., 2, 1] = a23
    mat[..., 2, 2] = a33

    # eigvalsh returns eigenvalues in ascending order: e[..., 0] <= e[..., 1] <= e[..., 2]
    evals = np.linalg.eigvalsh(mat)
    if absolute_values:
        evals = np.sort(np.abs(evals), axis=-1)
    largest = evals[..., 2].astype(np.float32)
    middle = evals[..., 1].astype(np.float32)
    smallest = evals[..., 0].astype(np.float32)
    return largest, middle, smallest


def structure_tensor_eigenvalues(
    original: np.ndarray,
    pixel_size: Sequence[float],
    sigma: float,
    integration_scale: float,
) -> list[np.ndarray]:
    """Exact port of `SingleStructureTensorEigenvaluesFeature`."""
    ndim = original.ndim
    int_sigmas = [float(integration_scale) / float(p) for p in pixel_size]
    int_radii = [
        (gauss3_halfkernelsize(s) - 1) if s > 0.0 else 0 for s in int_sigmas
    ]
    # Expand by int_radii + 1 so central difference has exact Gaussian values on derivativeInterval
    pad_widths = [(r + 1, r + 1) for r in int_radii]
    padded = np.pad(np.asarray(original, dtype=np.float64), pad_widths, mode="edge")

    gauss_sigmas = [float(sigma) / float(p) for p in pixel_size]
    blurred = separable_gauss(padded, gauss_sigmas, output_dtype=np.float64)

    # Compute central difference on derivativeInterval (cropped by 1 voxel on each side)
    deriv_slices = tuple(slice(1, -1) for _ in range(ndim))
    grads: list[np.ndarray] = []
    for d in range(ndim):
        k = _SIMPLE_KERNEL_1 / float(pixel_size[d])
        gd = ndimage.convolve1d(blurred, k, axis=d, mode="nearest")[deriv_slices]
        grads.append(gd)

    def blur_product(prod: np.ndarray) -> np.ndarray:
        out = separable_gauss(prod, int_sigmas, output_dtype=np.float64)
        crop = tuple(
            slice(r, out.shape[d] - r) if r > 0 else slice(None)
            for d, r in enumerate(int_radii)
        )
        return out[crop]

    if ndim == 2:
        gx, gy = grads
        j_xx = blur_product(gx * gx)
        j_xy = blur_product(gx * gy)
        j_yy = blur_product(gy * gy)
        l_ev, s_ev = symmetric_eigenvalues_2d(j_xx, j_xy, j_yy)
        return [l_ev, s_ev]
    elif ndim == 3:
        g0, g1, g2 = grads
        j00 = blur_product(g0 * g0)
        j01 = blur_product(g0 * g1)
        j02 = blur_product(g0 * g2)
        j11 = blur_product(g1 * g1)
        j12 = blur_product(g1 * g2)
        j22 = blur_product(g2 * g2)
        e_l, e_m, e_s = symmetric_eigenvalues_3d(j00, j01, j02, j11, j12, j22)
        return [e_l, e_m, e_s]
    else:
        raise ValueError(f"Structure tensor supports 2D or 3D, got {ndim}D.")


def box_window_size(radius: float, pixel_size: Sequence[float]) -> tuple[int, ...]:
    """Exact port of `AbstractSingleStatisticFeature.getWindowSize()`."""
    return tuple(1 + 2 * max(0, int(float(radius) / float(p))) for p in pixel_size)


def box_min(original: np.ndarray, window_size: Sequence[int]) -> np.ndarray:
    if math.prod(window_size) <= 1:
        return np.asarray(original, dtype=np.float32).copy()
    return ndimage.minimum_filter(
        np.asarray(original, dtype=np.float32), size=window_size, mode="nearest"
    )


def box_max(original: np.ndarray, window_size: Sequence[int]) -> np.ndarray:
    if math.prod(window_size) <= 1:
        return np.asarray(original, dtype=np.float32).copy()
    return ndimage.maximum_filter(
        np.asarray(original, dtype=np.float32), size=window_size, mode="nearest"
    )


def _box_sum_f64(arr: np.ndarray, window_size: Sequence[int]) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    for axis, w in enumerate(window_size):
        if w > 1:
            k = np.ones(w, dtype=np.float64)
            out = ndimage.convolve1d(out, k, axis=axis, mode="nearest")
    return out


def box_mean(original: np.ndarray, window_size: Sequence[int]) -> np.ndarray:
    n = math.prod(window_size)
    if n <= 1:
        return np.asarray(original, dtype=np.float32).copy()
    s = _box_sum_f64(original, window_size)
    return (s / float(n)).astype(np.float32)


def box_variance(original: np.ndarray, window_size: Sequence[int]) -> np.ndarray:
    """Exact port of `SingleVarianceFeature` (sample variance with `n - 1` denominator)."""
    orig_f32 = np.asarray(original, dtype=np.float32)
    n = math.prod(window_size)
    if n <= 1:
        return np.zeros_like(orig_f32, dtype=np.float32)
    mean_f32 = (_box_sum_f64(orig_f32, window_size) / float(n)).astype(np.float32)
    sq_f32 = orig_f32 * orig_f32
    sum_sq_f32 = _box_sum_f64(sq_f32, window_size).astype(np.float32)
    a = np.float32(1.0 / (n - 1))
    b = np.float32(float(n) / (n - 1))
    return (sum_sq_f32 * a - (mean_f32 * mean_f32) * b).astype(np.float32)


# --- Legacy / Deprecated filter helpers ---


def revamputils_derive_xy_2d(image_yx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of `RevampUtils.deriveX` and `RevampUtils.deriveY` on a `(Y, X)` float32 array.

    In ImgLib2 `(X, Y)`:
      deriveX: kernel `[1, 0, -1]` along X, `[1, 2, 1]` along Y
      deriveY: kernel `[1, 2, 1]` along X, `[1, 0, -1]` along Y
    """
    kx_diff = np.array([1.0, 0.0, -1.0], dtype=np.float64)
    k_smooth = np.array([1.0, 2.0, 1.0], dtype=np.float64)
    arr = np.asarray(image_yx, dtype=np.float64)
    dx = ndimage.convolve1d(
        ndimage.convolve1d(arr, kx_diff, axis=1, mode="nearest"),
        k_smooth,
        axis=0,
        mode="nearest",
    ).astype(np.float32)
    dy = ndimage.convolve1d(
        ndimage.convolve1d(arr, k_smooth, axis=1, mode="nearest"),
        kx_diff,
        axis=0,
        mode="nearest",
    ).astype(np.float32)
    return dx, dy


def gabor_2d_yx(
    original_yx: np.ndarray,
    sigma: float,
    gamma: float,
    psi: float,
    frequency: float,
    n_angles: int,
    legacy_normalize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of `SingleGaborFeature` on a `(Y, X)` array."""
    sigma_x = float(sigma)
    sigma_y = float(sigma) / float(gamma)
    larger_sigma = max(1, int(sigma_x) if sigma_x > sigma_y else int(sigma_y))
    filter_size = 6 * larger_sigma + 1
    middle = round(filter_size // 2)  # integer division in Java: `filterSizeX / 2`

    coords = np.arange(-middle, middle + 1, dtype=np.float64)
    # Grid in (Y, X) order: y along axis 0, x along axis 1
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    sigma_x2 = sigma_x * sigma_x
    sigma_y2 = sigma_y * sigma_y
    norm_factor = 1.0 / (2.0 * math.pi * sigma_x * sigma_y)
    rotation_angle = math.pi / float(n_angles)

    padded = np.pad(np.asarray(original_yx, dtype=np.float32), pad_width=middle, mode="edge")
    max_proj = np.full(original_yx.shape, -np.inf, dtype=np.float32)
    min_proj = np.full(original_yx.shape, np.inf, dtype=np.float32)

    for i in range(n_angles):
        theta = rotation_angle * i
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x_prime = xx * cos_t + yy * sin_t
        y_prime = yy * cos_t - xx * sin_t
        a = norm_factor * np.exp(-0.5 * (x_prime * x_prime / sigma_x2 + y_prime * y_prime / sigma_y2))
        c = np.cos(2.0 * math.pi * (frequency * x_prime) / float(filter_size) + psi)
        kernel = (a * c).astype(np.float32)

        conv = signal.fftconvolve(padded, kernel, mode="valid").astype(np.float32)
        if legacy_normalize:
            mean_val = np.float32(conv.mean(dtype=np.float64))
            # ImageJ Ops stats().stdDev uses sample standard deviation (ddof=1)
            std_val = float(conv.std(dtype=np.float64, ddof=1))
            inv_std = np.float32(1.0 if std_val == 0.0 else 1.0 / std_val)
            conv = (conv - mean_val) * inv_std

        np.maximum(max_proj, conv, out=max_proj)
        np.minimum(min_proj, conv, out=min_proj)

    return max_proj, min_proj


def lipschitz_2d_yx(
    original_yx: np.ndarray,
    pixel_size_yx: Sequence[float],
    slope: float,
    border: int,
) -> np.ndarray:
    """Exact port of `SingleLipschitzFeature` + `ConeMorphology` on a `(Y, X)` array."""
    py, px = float(pixel_size_yx[0]), float(pixel_size_yx[1])
    border_y = int(math.ceil(border / py))
    border_x = int(math.ceil(border / px))
    slope_y = float(slope) * py
    slope_x = float(slope) * px

    tmp = np.pad(
        np.asarray(original_yx, dtype=np.float32),
        pad_width=((border_y, border_y), (border_x, border_x)),
        mode="edge",
    )
    h, w = tmp.shape

    # RectangleShape(1, true) in ImgLib2 (X, Y) iterates y in [-1, 0, 1], x in [-1, 0, 1] skipping (0, 0)
    for ty in (-1, 0, 1):
        for tx in (-1, 0, 1):
            if tx == 0 and ty == 0:
                continue
            combined_slope = np.float32(math.hypot(tx * slope_x, ty * slope_y))
            # Sequential in-place sweep matching ConeMorphology.oneRun + invertDirections:
            # Note `invertDirections` in Java returns on the FIRST negative translation axis from
            # highest ImgLib2 dim (Y=1, then X=0).
            # In (Y, X): center at (y, x) is updated from neighbor at (y - ty, x - tx)
            # Let's execute the exact 1D recursive sweeps!
            if ty == 0:
                # Pure horizontal sweep along X
                if tx > 0:
                    for x in range(1, w):
                        tmp[:, x] = np.maximum(tmp[:, x], tmp[:, x - 1] - combined_slope)
                else:
                    for x in range(w - 2, -1, -1):
                        tmp[:, x] = np.maximum(tmp[:, x], tmp[:, x + 1] - combined_slope)
            else:
                y_range = range(1, h) if ty > 0 else range(h - 2, -1, -1)
                x_src = slice(0, w - 1) if tx > 0 else (slice(1, w) if tx < 0 else slice(0, w))
                x_dst = slice(1, w) if tx > 0 else (slice(0, w - 1) if tx < 0 else slice(0, w))
                for y in y_range:
                    tmp[y, x_dst] = np.maximum(tmp[y, x_dst], tmp[y - ty, x_src] - combined_slope)

    cropped = tmp[
        border_y : border_y + original_yx.shape[0],
        border_x : border_x + original_yx.shape[1],
    ]
    return (np.float32(255.0) + np.asarray(original_yx, dtype=np.float32) - cropped).astype(
        np.float32
    )


def hyper_ellipsoid_footprint_yx(radii_imglib2_xyz: Sequence[float]) -> np.ndarray:
    """Exact port of `HyperEllipsoidNeighborhood` mask, returned in NumPy `(Y, X)` or `(Z, Y, X)` order."""
    n = len(radii_imglib2_xyz)
    radii_f = [float(r) for r in radii_imglib2_xyz]
    radii_i = [int(r) for r in radii_f]  # Java `(long) radii[i]` truncation toward zero
    shape_xyz = tuple(2 * ri + 1 for ri in radii_i)
    mask_xyz = np.zeros(shape_xyz, dtype=bool)

    if any(ri == 0 and rf == 0.0 for ri, rf in zip(radii_i, radii_f)):
        # Handle zero-radius edge cases cleanly via recursive bounds matching LocalCursor
        pass

    if n == 2:
        rx_f, ry_f = radii_f
        rx_i, ry_i = radii_i
        ratio = (rx_f / ry_f) if ry_f != 0.0 else 0.0
        for py in range(-ry_i, ry_i + 1):
            val = ry_f * ry_f - py * py
            rad_x = int(ratio * math.sqrt(max(0.0, val))) if ry_f != 0.0 else rx_i
            rad_x = min(rad_x, rx_i)
            mask_xyz[rx_i - rad_x : rx_i + rad_x + 1, ry_i + py] = True
        return mask_xyz.T  # (X, Y) -> (Y, X)
    elif n == 3:
        rx_f, ry_f, rz_f = radii_f
        rx_i, ry_i, rz_i = radii_i
        ratio_xy = (rx_f / ry_f) if ry_f != 0.0 else 0.0
        ratio_yz = (ry_f / rz_f) if rz_f != 0.0 else 0.0
        for pz in range(-rz_i, rz_i + 1):
            rad_y_f = ratio_yz * math.sqrt(max(0.0, rz_f * rz_f - pz * pz)) if rz_f != 0.0 else ry_f
            rad_y_i = min(int(rad_y_f), ry_i)
            for py in range(-rad_y_i, rad_y_i + 1):
                rad_x_f = (
                    ratio_xy * math.sqrt(max(0.0, rad_y_f * rad_y_f - py * py))
                    if ry_f != 0.0
                    else rx_f
                )
                rad_x_i = min(int(rad_x_f), rx_i)
                mask_xyz[rx_i - rad_x_i : rx_i + rad_x_i + 1, ry_i + py, rz_i + pz] = True
        return np.transpose(mask_xyz, (2, 1, 0))  # (X, Y, Z) -> (Z, Y, X)
    else:
        raise ValueError(f"HyperEllipsoid supports 2D or 3D, got {n}D.")
