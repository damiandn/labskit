"""Parallel CUDA random forest inference engine for converted scikit-learn RandomForestClassifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .gpu_kernels import get_cupy
from .rf_converter import LabkitRandomForestClassifier

_RF_CUDA_SRC = r"""
extern "C" __global__
void rf_predict_proba_fn_fast(
    const float* __restrict__ X_fn,
    const int* __restrict__ tree_offsets,
    const int* __restrict__ left_children,
    const int* __restrict__ right_children,
    const int* __restrict__ features,
    const double* __restrict__ thresholds,
    const unsigned char* __restrict__ missing_left,
    const double* __restrict__ leaf_values,
    float* __restrict__ out_proba_cn,
    const long long n_pixels,
    const int n_trees,
    const int n_classes,
    const int normalize_sum
) {
    const long long pix = (long long)blockDim.x * (long long)blockIdx.x + (long long)threadIdx.x;
    if (pix >= n_pixels) return;

    double acc[16];
    for (int c = 0; c < n_classes; ++c) {
        acc[c] = 0.0;
    }

    for (int t = 0; t < n_trees; ++t) {
        int node = tree_offsets[t];
        while (left_children[node] != -1) {
            const int f = features[node];
            const float val = X_fn[(long long)f * n_pixels + pix];
            int go_left;
            if (isnan(val)) {
                go_left = (int)missing_left[node];
            } else {
                go_left = ((double)val <= thresholds[node]) ? 1 : 0;
            }
            node = go_left ? left_children[node] : right_children[node];
        }
        const long long base = (long long)node * n_classes;
        for (int c = 0; c < n_classes; ++c) {
            acc[c] += leaf_values[base + c];
        }
    }

    if (normalize_sum) {
        double s = 0.0;
        for (int c = 0; c < n_classes; ++c) s += acc[c];
        const double inv = (s > 0.0) ? (1.0 / s) : 0.0;
        for (int c = 0; c < n_classes; ++c) {
            out_proba_cn[(long long)c * n_pixels + pix] = (float)(acc[c] * inv);
        }
    } else {
        const double inv = 1.0 / (double)n_trees;
        for (int c = 0; c < n_classes; ++c) {
            out_proba_cn[(long long)c * n_pixels + pix] = (float)(acc[c] * inv);
        }
    }
}

extern "C" __global__
void rf_predict_fn_fast(
    const float* __restrict__ X_fn,
    const int* __restrict__ tree_offsets,
    const int* __restrict__ left_children,
    const int* __restrict__ right_children,
    const int* __restrict__ features,
    const double* __restrict__ thresholds,
    const unsigned char* __restrict__ missing_left,
    const double* __restrict__ leaf_values,
    int* __restrict__ out_class_idx,
    const long long n_pixels,
    const int n_trees,
    const int n_classes
) {
    const long long pix = (long long)blockDim.x * (long long)blockIdx.x + (long long)threadIdx.x;
    if (pix >= n_pixels) return;

    double acc[16];
    for (int c = 0; c < n_classes; ++c) {
        acc[c] = 0.0;
    }

    for (int t = 0; t < n_trees; ++t) {
        int node = tree_offsets[t];
        while (left_children[node] != -1) {
            const int f = features[node];
            const float val = X_fn[(long long)f * n_pixels + pix];
            int go_left;
            if (isnan(val)) {
                go_left = (int)missing_left[node];
            } else {
                go_left = ((double)val <= thresholds[node]) ? 1 : 0;
            }
            node = go_left ? left_children[node] : right_children[node];
        }
        const long long base = (long long)node * n_classes;
        for (int c = 0; c < n_classes; ++c) {
            acc[c] += leaf_values[base + c];
        }
    }

    int best_c = 0;
    double best_v = acc[0];
    for (int c = 1; c < n_classes; ++c) {
        if (acc[c] > best_v) {
            best_v = acc[c];
            best_c = c;
        }
    }
    out_class_idx[pix] = best_c;
}

extern "C" __global__
void rf_predict_proba_fn_generic(
    const float* __restrict__ X_fn,
    const int* __restrict__ tree_offsets,
    const int* __restrict__ left_children,
    const int* __restrict__ right_children,
    const int* __restrict__ features,
    const double* __restrict__ thresholds,
    const unsigned char* __restrict__ missing_left,
    const double* __restrict__ leaf_values,
    float* __restrict__ out_proba_cn,
    const long long n_pixels,
    const int n_trees,
    const int n_classes,
    const int normalize_sum
) {
    const long long pix = (long long)blockDim.x * (long long)blockIdx.x + (long long)threadIdx.x;
    if (pix >= n_pixels) return;

    for (int c = 0; c < n_classes; ++c) {
        out_proba_cn[(long long)c * n_pixels + pix] = 0.0f;
    }

    for (int t = 0; t < n_trees; ++t) {
        int node = tree_offsets[t];
        while (left_children[node] != -1) {
            const int f = features[node];
            const float val = X_fn[(long long)f * n_pixels + pix];
            int go_left;
            if (isnan(val)) {
                go_left = (int)missing_left[node];
            } else {
                go_left = ((double)val <= thresholds[node]) ? 1 : 0;
            }
            node = go_left ? left_children[node] : right_children[node];
        }
        const long long base = (long long)node * n_classes;
        for (int c = 0; c < n_classes; ++c) {
            out_proba_cn[(long long)c * n_pixels + pix] += (float)leaf_values[base + c];
        }
    }

    if (normalize_sum) {
        double s = 0.0;
        for (int c = 0; c < n_classes; ++c) {
            s += (double)out_proba_cn[(long long)c * n_pixels + pix];
        }
        const float inv = (s > 0.0) ? (float)(1.0 / s) : 0.0f;
        for (int c = 0; c < n_classes; ++c) {
            out_proba_cn[(long long)c * n_pixels + pix] *= inv;
        }
    } else {
        const float inv = 1.0f / (float)n_trees;
        for (int c = 0; c < n_classes; ++c) {
            out_proba_cn[(long long)c * n_pixels + pix] *= inv;
        }
    }
}
"""

_CACHED_RF_KERNELS: tuple[Any, Any, Any] | None = None


def _get_rf_kernels(cp: Any) -> tuple[Any, Any, Any]:
    global _CACHED_RF_KERNELS
    if _CACHED_RF_KERNELS is None:
        k_proba_fast = cp.RawKernel(_RF_CUDA_SRC, "rf_predict_proba_fn_fast")
        k_pred_fast = cp.RawKernel(_RF_CUDA_SRC, "rf_predict_fn_fast")
        k_proba_gen = cp.RawKernel(_RF_CUDA_SRC, "rf_predict_proba_fn_generic")
        _CACHED_RF_KERNELS = (k_proba_fast, k_pred_fast, k_proba_gen)
    return _CACHED_RF_KERNELS


class GpuRandomForestEngine:
    """Packs a fitted `sklearn.ensemble.RandomForestClassifier` into VRAM for CUDA evaluation."""

    def __init__(self, estimator: RandomForestClassifier) -> None:
        cp, _, _ = get_cupy()
        self.cp = cp
        self.n_features: int = int(estimator.n_features_in_)
        self.classes_: np.ndarray = np.asarray(estimator.classes_)
        self.n_classes: int = len(self.classes_)
        self.n_trees: int = len(estimator.estimators_)
        self.normalize_sum: bool = isinstance(estimator, LabkitRandomForestClassifier)

        offsets_list: list[int] = []
        left_list: list[np.ndarray] = []
        right_list: list[np.ndarray] = []
        feat_list: list[np.ndarray] = []
        thresh_list: list[np.ndarray] = []
        miss_list: list[np.ndarray] = []
        val_list: list[np.ndarray] = []

        running_offset = 0
        for dt in estimator.estimators_:
            state = dt.tree_.__getstate__()
            nodes = state["nodes"]
            vals = np.asarray(state["values"][:, 0, : self.n_classes], dtype=np.float64)
            n_nodes = len(nodes)

            offsets_list.append(running_offset)
            lc = np.asarray(nodes["left_child"], dtype=np.int32)
            rc = np.asarray(nodes["right_child"], dtype=np.int32)
            lc = np.where(lc >= 0, lc + running_offset, -1).astype(np.int32)
            rc = np.where(rc >= 0, rc + running_offset, -1).astype(np.int32)

            ft = np.asarray(nodes["feature"], dtype=np.int32)
            th = np.asarray(nodes["threshold"], dtype=np.float64)
            if "missing_go_to_left" in (nodes.dtype.names or ()):
                ml = np.asarray(nodes["missing_go_to_left"], dtype=np.uint8)
            else:
                ml = np.zeros(n_nodes, dtype=np.uint8)

            left_list.append(lc)
            right_list.append(rc)
            feat_list.append(ft)
            thresh_list.append(th)
            miss_list.append(ml)
            val_list.append(vals)
            running_offset += n_nodes

        self.tree_offsets_gpu = cp.asarray(np.asarray(offsets_list, dtype=np.int32))
        self.left_children_gpu = cp.asarray(np.concatenate(left_list))
        self.right_children_gpu = cp.asarray(np.concatenate(right_list))
        self.features_gpu = cp.asarray(np.concatenate(feat_list))
        self.thresholds_gpu = cp.asarray(np.concatenate(thresh_list))
        self.missing_left_gpu = cp.asarray(np.concatenate(miss_list))
        self.leaf_values_gpu = cp.asarray(
            np.ascontiguousarray(np.concatenate(val_list, axis=0), dtype=np.float64)
        )

    def predict_proba_f_first_gpu(self, features_f_first_gpu: Any) -> Any:
        """Evaluate class probabilities on a `(n_features, *spatial)` CuPy array.

        Returns a `(n_classes, *spatial)` float32 CuPy array in VRAM.
        """
        cp = self.cp
        if features_f_first_gpu.shape[0] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features on axis 0, got {features_f_first_gpu.shape[0]}"
            )
        spatial_shape = features_f_first_gpu.shape[1:]
        n_pixels = int(np.prod(spatial_shape))
        X_fn = cp.ascontiguousarray(
            features_f_first_gpu.reshape(self.n_features, n_pixels), dtype=cp.float32
        )
        out_cn = cp.empty((self.n_classes, n_pixels), dtype=cp.float32)

        if n_pixels > 0:
            k_proba_fast, _, k_proba_gen = _get_rf_kernels(cp)
            threads = 256
            blocks = (n_pixels + threads - 1) // threads
            ker = k_proba_fast if self.n_classes <= 16 else k_proba_gen
            ker(
                (blocks,),
                (threads,),
                (
                    X_fn,
                    self.tree_offsets_gpu,
                    self.left_children_gpu,
                    self.right_children_gpu,
                    self.features_gpu,
                    self.thresholds_gpu,
                    self.missing_left_gpu,
                    self.leaf_values_gpu,
                    out_cn,
                    np.int64(n_pixels),
                    np.int32(self.n_trees),
                    np.int32(self.n_classes),
                    np.int32(1 if self.normalize_sum else 0),
                ),
            )
        return out_cn.reshape((self.n_classes,) + spatial_shape)

    def predict_indices_f_first_gpu(self, features_f_first_gpu: Any) -> Any:
        """Evaluate argmax class indices (`0 .. n_classes - 1`) on `(n_features, *spatial)` in VRAM.

        Returns a `(*spatial,)` int32 CuPy array in VRAM.
        """
        cp = self.cp
        if features_f_first_gpu.shape[0] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features on axis 0, got {features_f_first_gpu.shape[0]}"
            )
        spatial_shape = features_f_first_gpu.shape[1:]
        n_pixels = int(np.prod(spatial_shape))

        if self.n_classes > 16:
            proba_cn = self.predict_proba_f_first_gpu(features_f_first_gpu)
            return cp.argmax(proba_cn, axis=0).astype(cp.int32)

        X_fn = cp.ascontiguousarray(
            features_f_first_gpu.reshape(self.n_features, n_pixels), dtype=cp.float32
        )
        out_idx = cp.empty(n_pixels, dtype=cp.int32)
        if n_pixels > 0:
            _, k_pred_fast, _ = _get_rf_kernels(cp)
            threads = 256
            blocks = (n_pixels + threads - 1) // threads
            k_pred_fast(
                (blocks,),
                (threads,),
                (
                    X_fn,
                    self.tree_offsets_gpu,
                    self.left_children_gpu,
                    self.right_children_gpu,
                    self.features_gpu,
                    self.thresholds_gpu,
                    self.missing_left_gpu,
                    self.leaf_values_gpu,
                    out_idx,
                    np.int64(n_pixels),
                    np.int32(self.n_trees),
                    np.int32(self.n_classes),
                ),
            )
        return out_idx.reshape(spatial_shape)

    def predict_proba(self, X: Any, *, as_cupy: bool = False) -> Any:
        """Evaluate `(n_samples, n_features)` tabular array on GPU."""
        cp = self.cp
        X_gpu = cp.asarray(X, dtype=cp.float32)
        if X_gpu.ndim != 2 or X_gpu.shape[1] != self.n_features:
            raise ValueError(f"Expected 2D array of shape (n_samples, {self.n_features}), got {X_gpu.shape}")
        X_fn = cp.ascontiguousarray(X_gpu.T)
        proba_cn = self.predict_proba_f_first_gpu(X_fn)
        proba_nc = cp.ascontiguousarray(proba_cn.T)
        return proba_nc if as_cupy else cp.asnumpy(proba_nc)

    def predict(self, X: Any, *, as_cupy: bool = False) -> Any:
        """Predict class labels for `(n_samples, n_features)` tabular array on GPU."""
        cp = self.cp
        X_gpu = cp.asarray(X, dtype=cp.float32)
        if X_gpu.ndim != 2 or X_gpu.shape[1] != self.n_features:
            raise ValueError(f"Expected 2D array of shape (n_samples, {self.n_features}), got {X_gpu.shape}")
        X_fn = cp.ascontiguousarray(X_gpu.T)
        idx_gpu = self.predict_indices_f_first_gpu(X_fn)
        if as_cupy and np.array_equal(self.classes_, np.arange(self.n_classes)):
            return idx_gpu
        idx_np = cp.asnumpy(idx_gpu)
        mapped = self.classes_[idx_np]
        return cp.asarray(mapped) if as_cupy else mapped
