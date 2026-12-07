"""Parallel CuPy GPU numerical kernels matching ImgLib2 and labkit-pixel-classification."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._kernels import (
    box_window_size,
    gauss3_halfkernelsize,
    gauss3_kernel1d,
    hyper_ellipsoid_footprint_yx,
)


def _prepare_cupy_cache_dir() -> None:
    """Ensure CuPy has a writable kernel cache directory (e.g. in restricted sandboxes/containers)."""
    if "CUPY_CACHE_DIR" in os.environ:
        return
    default_dir = Path.home() / ".cupy"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe = default_dir / ".write_test"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "labkit_sklearn_cupy_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["CUPY_CACHE_DIR"] = str(fallback)


def get_cupy() -> tuple[Any, Any, Any]:
    """Lazily import and validate `(cupy, cupyx.scipy.ndimage, cupyx.scipy.signal)`."""
    _prepare_cupy_cache_dir()
    try:
        import cupy as cp
        from cupyx.scipy import ndimage as cp_ndimage
        from cupyx.scipy import signal as cp_signal
    except ImportError as exc:
        raise ImportError(
            "GPU acceleration (`use_gpu=True`) requires CuPy with CUDA libraries. "
            "Install it with: `pip install 'cupy-cuda12x[ctk]'` (or `pip install -e './python[gpu]'`)."
        ) from exc

    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise RuntimeError(f"CuPy could not access an NVIDIA CUDA GPU: {exc}") from exc
    if n_devices <= 0:
        raise RuntimeError("No CUDA-capable NVIDIA GPU detected (device count is 0).")
    return cp, cp_ndimage, cp_signal


_CUBIC_EIG3D_CUDA_SRC = r"""
extern "C" __global__
void symmetric_eigvalsh_3d(
    const double* __restrict__ a11_arr,
    const double* __restrict__ a12_arr,
    const double* __restrict__ a13_arr,
    const double* __restrict__ a22_arr,
    const double* __restrict__ a23_arr,
    const double* __restrict__ a33_arr,
    float* __restrict__ out_large,
    float* __restrict__ out_middle,
    float* __restrict__ out_small,
    const long long n_elems,
    const int abs_values
) {
    const long long idx = (long long)blockDim.x * (long long)blockIdx.x + (long long)threadIdx.x;
    if (idx >= n_elems) return;

    const double a11 = a11_arr[idx];
    const double a12 = a12_arr[idx];
    const double a13 = a13_arr[idx];
    const double a22 = a22_arr[idx];
    const double a23 = a23_arr[idx];
    const double a33 = a33_arr[idx];

    if (!isfinite(a11) || !isfinite(a12) || !isfinite(a13) ||
        !isfinite(a22) || !isfinite(a23) || !isfinite(a33)) {
        out_large[idx] = nanf("");
        out_middle[idx] = nanf("");
        out_small[idx] = nanf("");
        return;
    }

    // Characteristic polynomial: x^3 + b2 * x^2 + b1 * x + b0 == 0
    // Exact port of EigenValuesSymmetric3D.java + CubicEquation.java
    const double b2 = -(a11 + a22 + a33);
    const double b1 = a11 * a22 + a11 * a33 + a22 * a33 - a12 * a12 - a13 * a13 - a23 * a23;
    const double b0 = a11 * (a23 * a23 - a22 * a33) + a22 * a13 * a13 + a33 * a12 * a12
                      - 2.0 * a12 * a13 * a23;

    const double s = (1.0 / 3.0) * b2;
    double q = (2.0 * s * s - b1) * s + b0;
    double p = b1 - b2 * s;

    // solveDepressed(q, p, roots)
    long long bits_q = __double_as_longlong(q);
    long long bits_p = __double_as_longlong(p);
    long long e0 = (((bits_q >> 52) & 0x7ffLL) - 1023LL) / 3LL;
    long long e1 = (((bits_p >> 52) & 0x7ffLL) - 1023LL) / 2LL;
    long long emax = e0 > e1 ? e0 : e1;
    if (emax < -20LL) emax = -20LL;
    const long long e = -1LL - emax;

    const double scale_factor = __longlong_as_double((-e + 1023LL) << 52);
    const double scale_p = __longlong_as_double((2LL * e + 1023LL) << 52);
    const double scale_q = __longlong_as_double((3LL * e + 1023LL) << 52);
    p *= scale_p;
    q *= scale_q;

    // findRoot(q, p) via Halley's method with iteration cap
    double h = 0.0;
    if (q != 0.0) {
        const double aq = fabs(q);
        const double ap = fabs(p);
        const double w = (aq > ap ? aq : ap) + 1.0;
        const double tol = ldexp(1.0, -50) * w;
        h = (q > 0.0) ? -w : w;
        for (int iter = 0; iter < 64; ++iter) {
            const double x2 = h * h;
            const double y = (x2 + p) * h + q;
            const double dy = 3.0 * x2 + p;
            const double denom = dy * dy - 3.0 * y * h;
            if (denom == 0.0) break;
            const double dx = (y * dy) / denom;
            h -= dx;
            if (fabs(dx) <= tol) break;
        }
    }

    // solve_quadratic(h * h + p, h, roots)
    const double half_h = 0.5 * h;
    double dis = half_h * half_h - (h * h + p);
    dis = (dis > 0.0) ? sqrt(dis) : 0.0;
    double r0 = -half_h - dis;
    double r1 = -half_h + dis;
    double r2 = h;

    if (r1 > r2) { double t = r1; r1 = r2; r2 = t; }
    if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }

    r0 = r0 * scale_factor - s;
    r1 = r1 * scale_factor - s;
    r2 = r2 * scale_factor - s;

    if (abs_values) {
        r0 = fabs(r0);
        r1 = fabs(r1);
        r2 = fabs(r2);
        if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }
        if (r1 > r2) { double t = r1; r1 = r2; r2 = t; }
        if (r0 > r1) { double t = r0; r0 = r1; r1 = t; }
    }

    out_large[idx] = (float)r2;
    out_middle[idx] = (float)r1;
    out_small[idx] = (float)r0;
}
"""

_LIPSCHITZ_SWEEP_CUDA_SRC = r"""
extern "C" __global__
void cone_sweep_x(float* tmp, const int h, const int w, const int dir_x, const float slope) {
    const int y = blockDim.x * blockIdx.x + threadIdx.x;
    if (y >= h) return;
    float* row = tmp + (long long)y * w;
    if (dir_x > 0) {
        for (int x = 1; x < w; ++x) {
            float cand = row[x - 1] - slope;
            if (cand > row[x]) row[x] = cand;
        }
    } else {
        for (int x = w - 2; x >= 0; --x) {
            float cand = row[x + 1] - slope;
            if (cand > row[x]) row[x] = cand;
        }
    }
}

extern "C" __global__
void cone_step_y_row(
    float* tmp,
    const int w,
    const int y,
    const int prev_y,
    const int tx,
    const float slope
) {
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    if (x >= w) return;
    const int src_x = x - tx;
    if (src_x < 0 || src_x >= w) return;
    const float cand = tmp[(long long)prev_y * w + src_x] - slope;
    float* dst = &tmp[(long long)y * w + x];
    if (cand > *dst) *dst = cand;
}
"""

_CACHED_EIG3D_KERNEL: Any = None
_CACHED_SWEEP_X_KERNEL: Any = None
_CACHED_STEP_Y_KERNEL: Any = None


def _get_eig3d_kernel(cp: Any) -> Any:
    global _CACHED_EIG3D_KERNEL
    if _CACHED_EIG3D_KERNEL is None:
        _CACHED_EIG3D_KERNEL = cp.RawKernel(_CUBIC_EIG3D_CUDA_SRC, "symmetric_eigvalsh_3d")
    return _CACHED_EIG3D_KERNEL


def _get_lipschitz_kernels(cp: Any) -> tuple[Any, Any]:
    global _CACHED_SWEEP_X_KERNEL, _CACHED_STEP_Y_KERNEL
    if _CACHED_SWEEP_X_KERNEL is None:
        _CACHED_SWEEP_X_KERNEL = cp.RawKernel(_LIPSCHITZ_SWEEP_CUDA_SRC, "cone_sweep_x")
        _CACHED_STEP_Y_KERNEL = cp.RawKernel(_LIPSCHITZ_SWEEP_CUDA_SRC, "cone_step_y_row")
    return _CACHED_SWEEP_X_KERNEL, _CACHED_STEP_Y_KERNEL


def separable_gauss_gpu(
    image_gpu: Any,
    sigmas: Sequence[float],
    *,
    output_dtype: Any = np.float64,
) -> Any:
    """Apply ImgLib2 Gauss3 separable convolution on GPU (`mode='nearest'`)."""
    cp, cp_ndimage, _ = get_cupy()
    arr = cp.asarray(image_gpu, dtype=cp.float64)
    if arr.ndim != len(sigmas):
        raise ValueError(f"Image ndim ({arr.ndim}) != len(sigmas) ({len(sigmas)})")

    out = arr
    for axis, s in enumerate(sigmas):
        if s > 0.0:
            k_gpu = cp.asarray(gauss3_kernel1d(float(s)), dtype=cp.float64)
            out = cp_ndimage.convolve1d(out, k_gpu, axis=axis, mode="nearest")
    if out is arr and cp.dtype(output_dtype) == cp.float64:
        return out.copy()
    return out.astype(output_dtype, copy=False)


class GpuChannelFeatureContext:
    """GPU counterpart to `ChannelFeatureContext`, caching blurred & derived arrays in VRAM."""

    def __init__(self, original_gpu: Any, pixel_size: Sequence[float]) -> None:
        cp, cp_ndimage, _ = get_cupy()
        self.cp = cp
        self.cp_ndimage = cp_ndimage
        self.original = cp.asarray(original_gpu, dtype=cp.float32)
        self.ndim: int = self.original.ndim
        self.pixel_size: tuple[float, ...] = tuple(float(p) for p in pixel_size)
        if len(self.pixel_size) != self.ndim:
            raise ValueError(
                f"pixel_size length {len(self.pixel_size)} != channel ndim {self.ndim}"
            )
        self._extended_original_f64: Any = None
        self._extended_gauss_cache: dict[float, Any] = {}
        self._derivative_cache: dict[tuple[float, tuple[int, ...]], Any] = {}
        self._k1_base = cp.asarray([0.5, 0.0, -0.5], dtype=cp.float64)
        self._k2_base = cp.asarray([1.0, -2.0, 1.0], dtype=cp.float64)

    def _get_extended_original(self) -> Any:
        if self._extended_original_f64 is None:
            self._extended_original_f64 = self.cp.pad(
                self.original.astype(self.cp.float64), pad_width=2, mode="edge"
            )
        return self._extended_original_f64

    def _crop2(self, arr: Any) -> Any:
        slices = tuple(slice(2, -2) for _ in range(self.ndim))
        return arr[slices]

    def extended_gauss(self, sigma: float) -> Any:
        sigma = float(sigma)
        cached = self._extended_gauss_cache.get(sigma)
        if cached is not None:
            return cached

        ext = self._get_extended_original()
        if sigma == 0.0:
            res = ext.copy()
        else:
            scaled_sigmas = [sigma / p for p in self.pixel_size]
            res = separable_gauss_gpu(ext, scaled_sigmas, output_dtype=self.cp.float64)
        self._extended_gauss_cache[sigma] = res
        return res

    def gauss(self, sigma: float) -> Any:
        return self._crop2(self.extended_gauss(sigma))

    def derived_gauss(self, sigma: float, orders: Sequence[int]) -> Any:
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
                k = self._k1_base * (self.pixel_size[axis] ** -1)
            elif order == 2:
                k = self._k2_base * (self.pixel_size[axis] ** -2)
            else:
                raise ValueError(f"Unsupported derivative order: {order}")
            cur = self.cp_ndimage.convolve1d(cur, k, axis=axis, mode="nearest")

        res = self._crop2(cur).copy()
        self._derivative_cache[key] = res
        return res


def symmetric_eigenvalues_2d_gpu(a_xx: Any, a_xy: Any, a_yy: Any) -> tuple[Any, Any]:
    """Return `(largest, smallest)` float32 eigenvalues on GPU."""
    cp, _, _ = get_cupy()
    trace = a_xx + a_yy
    diff = a_xx - a_yy
    disc = cp.sqrt(4.0 * a_xy * a_xy + diff * diff)
    largest = (0.5 * (trace + disc)).astype(cp.float32)
    smallest = (0.5 * (trace - disc)).astype(cp.float32)
    return largest, smallest


def symmetric_eigenvalues_3d_gpu(
    a11: Any,
    a12: Any,
    a13: Any,
    a22: Any,
    a23: Any,
    a33: Any,
    *,
    absolute_values: bool = False,
) -> tuple[Any, Any, Any]:
    """Return `(largest, middle, smallest)` float32 3x3 symmetric eigenvalues on GPU."""
    cp, _, _ = get_cupy()
    c11 = cp.ascontiguousarray(a11, dtype=cp.float64)
    c12 = cp.ascontiguousarray(a12, dtype=cp.float64)
    c13 = cp.ascontiguousarray(a13, dtype=cp.float64)
    c22 = cp.ascontiguousarray(a22, dtype=cp.float64)
    c23 = cp.ascontiguousarray(a23, dtype=cp.float64)
    c33 = cp.ascontiguousarray(a33, dtype=cp.float64)

    shape = c11.shape
    n_elems = int(c11.size)
    out_l = cp.empty(shape, dtype=cp.float32)
    out_m = cp.empty(shape, dtype=cp.float32)
    out_s = cp.empty(shape, dtype=cp.float32)

    if n_elems > 0:
        ker = _get_eig3d_kernel(cp)
        threads = 256
        blocks = (n_elems + threads - 1) // threads
        ker(
            (blocks,),
            (threads,),
            (
                c11,
                c12,
                c13,
                c22,
                c23,
                c33,
                out_l,
                out_m,
                out_s,
                np.int64(n_elems),
                np.int32(1 if absolute_values else 0),
            ),
        )
    return out_l, out_m, out_s


def structure_tensor_eigenvalues_gpu(
    original_gpu: Any,
    pixel_size: Sequence[float],
    sigma: float,
    integration_scale: float,
) -> list[Any]:
    """GPU port of `SingleStructureTensorEigenvaluesFeature`."""
    cp, cp_ndimage, _ = get_cupy()
    ndim = original_gpu.ndim
    int_sigmas = [float(integration_scale) / float(p) for p in pixel_size]
    int_radii = [(gauss3_halfkernelsize(s) - 1) if s > 0.0 else 0 for s in int_sigmas]
    pad_widths = [(r + 1, r + 1) for r in int_radii]
    padded = cp.pad(cp.asarray(original_gpu, dtype=cp.float64), pad_widths, mode="edge")

    gauss_sigmas = [float(sigma) / float(p) for p in pixel_size]
    blurred = separable_gauss_gpu(padded, gauss_sigmas, output_dtype=cp.float64)

    k1_base = cp.asarray([0.5, 0.0, -0.5], dtype=cp.float64)
    deriv_slices = tuple(slice(1, -1) for _ in range(ndim))
    grads: list[Any] = []
    for d in range(ndim):
        k = k1_base / float(pixel_size[d])
        gd = cp_ndimage.convolve1d(blurred, k, axis=d, mode="nearest")[deriv_slices]
        grads.append(gd)

    def blur_product(prod: Any) -> Any:
        out = separable_gauss_gpu(prod, int_sigmas, output_dtype=cp.float64)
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
        l_ev, s_ev = symmetric_eigenvalues_2d_gpu(j_xx, j_xy, j_yy)
        return [l_ev, s_ev]
    elif ndim == 3:
        g0, g1, g2 = grads
        j00 = blur_product(g0 * g0)
        j01 = blur_product(g0 * g1)
        j02 = blur_product(g0 * g2)
        j11 = blur_product(g1 * g1)
        j12 = blur_product(g1 * g2)
        j22 = blur_product(g2 * g2)
        e_l, e_m, e_s = symmetric_eigenvalues_3d_gpu(j00, j01, j02, j11, j12, j22)
        return [e_l, e_m, e_s]
    raise ValueError(f"Structure tensor supports 2D or 3D, got {ndim}D.")


def box_min_gpu(original_gpu: Any, window_size: Sequence[int]) -> Any:
    cp, cp_ndimage, _ = get_cupy()
    if math.prod(window_size) <= 1:
        return cp.asarray(original_gpu, dtype=cp.float32).copy()
    return cp_ndimage.minimum_filter(
        cp.asarray(original_gpu, dtype=cp.float32), size=window_size, mode="nearest"
    )


def box_max_gpu(original_gpu: Any, window_size: Sequence[int]) -> Any:
    cp, cp_ndimage, _ = get_cupy()
    if math.prod(window_size) <= 1:
        return cp.asarray(original_gpu, dtype=cp.float32).copy()
    return cp_ndimage.maximum_filter(
        cp.asarray(original_gpu, dtype=cp.float32), size=window_size, mode="nearest"
    )


def _box_sum_f64_gpu(arr_gpu: Any, window_size: Sequence[int]) -> Any:
    cp, cp_ndimage, _ = get_cupy()
    out = cp.asarray(arr_gpu, dtype=cp.float64)
    for axis, w in enumerate(window_size):
        if w > 1:
            k = cp.ones(w, dtype=cp.float64)
            out = cp_ndimage.convolve1d(out, k, axis=axis, mode="nearest")
    return out


def box_mean_gpu(original_gpu: Any, window_size: Sequence[int]) -> Any:
    cp, _, _ = get_cupy()
    n = math.prod(window_size)
    if n <= 1:
        return cp.asarray(original_gpu, dtype=cp.float32).copy()
    s = _box_sum_f64_gpu(original_gpu, window_size)
    return (s / float(n)).astype(cp.float32)


def box_variance_gpu(original_gpu: Any, window_size: Sequence[int]) -> Any:
    cp, _, _ = get_cupy()
    orig_f32 = cp.asarray(original_gpu, dtype=cp.float32)
    n = math.prod(window_size)
    if n <= 1:
        return cp.zeros_like(orig_f32, dtype=cp.float32)
    mean_f32 = (_box_sum_f64_gpu(orig_f32, window_size) / float(n)).astype(cp.float32)
    sq_f32 = orig_f32 * orig_f32
    sum_sq_f32 = _box_sum_f64_gpu(sq_f32, window_size).astype(cp.float32)
    a = np.float32(1.0 / (n - 1))
    b = np.float32(float(n) / (n - 1))
    return (sum_sq_f32 * a - (mean_f32 * mean_f32) * b).astype(cp.float32)


# --- Legacy / Deprecated GPU helpers ---


def revamputils_derive_xy_2d_gpu(image_yx_gpu: Any) -> tuple[Any, Any]:
    cp, cp_ndimage, _ = get_cupy()
    kx_diff = cp.asarray([1.0, 0.0, -1.0], dtype=cp.float64)
    k_smooth = cp.asarray([1.0, 2.0, 1.0], dtype=cp.float64)
    arr = cp.asarray(image_yx_gpu, dtype=cp.float64)
    dx = cp_ndimage.convolve1d(
        cp_ndimage.convolve1d(arr, kx_diff, axis=1, mode="nearest"),
        k_smooth,
        axis=0,
        mode="nearest",
    ).astype(cp.float32)
    dy = cp_ndimage.convolve1d(
        cp_ndimage.convolve1d(arr, k_smooth, axis=1, mode="nearest"),
        kx_diff,
        axis=0,
        mode="nearest",
    ).astype(cp.float32)
    return dx, dy


def gabor_2d_yx_gpu(
    original_yx_gpu: Any,
    sigma: float,
    gamma: float,
    psi: float,
    frequency: float,
    n_angles: int,
    legacy_normalize: bool,
) -> tuple[Any, Any]:
    cp, _, cp_signal = get_cupy()
    sigma_x = float(sigma)
    sigma_y = float(sigma) / float(gamma)
    larger_sigma = max(1, int(sigma_x) if sigma_x > sigma_y else int(sigma_y))
    filter_size = 6 * larger_sigma + 1
    middle = round(filter_size // 2)

    coords = np.arange(-middle, middle + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    sigma_x2 = sigma_x * sigma_x
    sigma_y2 = sigma_y * sigma_y
    norm_factor = 1.0 / (2.0 * math.pi * sigma_x * sigma_y)
    rotation_angle = math.pi / float(n_angles)

    padded = cp.pad(cp.asarray(original_yx_gpu, dtype=cp.float32), pad_width=middle, mode="edge")
    max_proj = cp.full(original_yx_gpu.shape, -cp.inf, dtype=cp.float32)
    min_proj = cp.full(original_yx_gpu.shape, cp.inf, dtype=cp.float32)

    for i in range(n_angles):
        theta = rotation_angle * i
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x_prime = xx * cos_t + yy * sin_t
        y_prime = yy * cos_t - xx * sin_t
        a = norm_factor * np.exp(-0.5 * (x_prime * x_prime / sigma_x2 + y_prime * y_prime / sigma_y2))
        c = np.cos(2.0 * math.pi * (frequency * x_prime) / float(filter_size) + psi)
        kernel_gpu = cp.asarray((a * c).astype(np.float32))

        conv = cp_signal.fftconvolve(padded, kernel_gpu, mode="valid").astype(cp.float32)
        if legacy_normalize:
            mean_val = np.float32(float(conv.astype(cp.float64).mean()))
            std_val = float(conv.astype(cp.float64).std(ddof=1))
            inv_std = np.float32(1.0 if std_val == 0.0 else 1.0 / std_val)
            conv = (conv - mean_val) * inv_std

        cp.maximum(max_proj, conv, out=max_proj)
        cp.minimum(min_proj, conv, out=min_proj)

    return max_proj, min_proj


def lipschitz_2d_yx_gpu(
    original_yx_gpu: Any,
    pixel_size_yx: Sequence[float],
    slope: float,
    border: int,
) -> Any:
    cp, _, _ = get_cupy()
    py, px = float(pixel_size_yx[0]), float(pixel_size_yx[1])
    border_y = int(math.ceil(border / py))
    border_x = int(math.ceil(border / px))
    slope_y = float(slope) * py
    slope_x = float(slope) * px

    tmp = cp.ascontiguousarray(
        cp.pad(
            cp.asarray(original_yx_gpu, dtype=cp.float32),
            pad_width=((border_y, border_y), (border_x, border_x)),
            mode="edge",
        )
    )
    h, w = tmp.shape
    sweep_x_ker, step_y_ker = _get_lipschitz_kernels(cp)
    threads = 256

    for ty in (-1, 0, 1):
        for tx in (-1, 0, 1):
            if tx == 0 and ty == 0:
                continue
            combined_slope = np.float32(math.hypot(tx * slope_x, ty * slope_y))
            if ty == 0:
                blocks_h = (h + threads - 1) // threads
                sweep_x_ker((blocks_h,), (threads,), (tmp, np.int32(h), np.int32(w), np.int32(tx), combined_slope))
            else:
                blocks_w = (w + threads - 1) // threads
                y_range = range(1, h) if ty > 0 else range(h - 2, -1, -1)
                for y in y_range:
                    step_y_ker(
                        (blocks_w,),
                        (threads,),
                        (tmp, np.int32(w), np.int32(y), np.int32(y - ty), np.int32(tx), combined_slope),
                    )

    cropped = tmp[
        border_y : border_y + original_yx_gpu.shape[0],
        border_x : border_x + original_yx_gpu.shape[1],
    ]
    return (cp.float32(255.0) + cp.asarray(original_yx_gpu, dtype=cp.float32) - cropped).astype(
        cp.float32
    )


def sphere_stat_gpu(
    original_gpu: Any,
    radii_xyz: Sequence[float],
    operation: str,
) -> Any:
    cp, cp_ndimage, _ = get_cupy()
    fp_np = hyper_ellipsoid_footprint_yx(radii_xyz)
    fp_gpu = cp.asarray(fp_np)
    orig = cp.asarray(original_gpu, dtype=cp.float32)
    n = int(fp_np.sum())
    if operation == "Minimum":
        return cp_ndimage.minimum_filter(orig, footprint=fp_gpu, mode="nearest").astype(cp.float32)
    if operation == "Maximum":
        return cp_ndimage.maximum_filter(orig, footprint=fp_gpu, mode="nearest").astype(cp.float32)
    if operation == "Median":
        return cp_ndimage.median_filter(orig, footprint=fp_gpu, mode="nearest").astype(cp.float32)
    if operation == "Mean":
        s = cp_ndimage.convolve(orig.astype(cp.float64), fp_gpu.astype(cp.float64), mode="nearest")
        return (s / float(n)).astype(cp.float32)
    if operation == "Variance":
        if n <= 1:
            return cp.zeros_like(orig, dtype=cp.float32)
        orig64 = orig.astype(cp.float64)
        w = fp_gpu.astype(cp.float64)
        s1 = cp_ndimage.convolve(orig64, w, mode="nearest")
        s2 = cp_ndimage.convolve(orig64 * orig64, w, mode="nearest")
        mean = s1 / float(n)
        var = (s2 - float(n) * mean * mean) / float(n - 1)
        return cp.maximum(0.0, var).astype(cp.float32)
    raise ValueError(f"Unsupported SphereShapedFeature operation: {operation!r}")


__all__ = [
    "GpuChannelFeatureContext",
    "box_max_gpu",
    "box_mean_gpu",
    "box_min_gpu",
    "box_variance_gpu",
    "box_window_size",
    "gabor_2d_yx_gpu",
    "get_cupy",
    "lipschitz_2d_yx_gpu",
    "revamputils_derive_xy_2d_gpu",
    "separable_gauss_gpu",
    "sphere_stat_gpu",
    "structure_tensor_eigenvalues_gpu",
    "symmetric_eigenvalues_2d_gpu",
    "symmetric_eigenvalues_3d_gpu",
]
