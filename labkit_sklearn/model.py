"""High-level Python API for loading and running Fiji Labkit classifiers with scikit-learn."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .features import LabkitFeatureExtractor
from .rf_converter import (
    LabkitRandomForestClassifier,
    build_sklearn_random_forest,
    convert_classifier_to_sklearn,
    parse_fast_random_forest,
)


def _iter_slices_with_halo(
    spatial_shape: tuple[int, ...],
    block_shape: tuple[int, ...],
    halo: tuple[int, ...],
):
    """Yield `(out_slices, read_slices, crop_slices)` for exact halo-overlapped block processing."""
    ranges = [
        range(0, dim_len, blk_len)
        for dim_len, blk_len in zip(spatial_shape, block_shape)
    ]
    for starts in itertools.product(*ranges):
        out_slices = []
        read_slices = []
        crop_slices = []
        for d, start in enumerate(starts):
            dim_len = spatial_shape[d]
            stop = min(dim_len, start + block_shape[d])
            h = halo[d]
            read_start = max(0, start - h)
            read_stop = min(dim_len, stop + h)
            crop_start = start - read_start
            crop_stop = crop_start + (stop - start)

            out_slices.append(slice(start, stop))
            read_slices.append(slice(read_start, read_stop))
            crop_slices.append(slice(crop_start, crop_stop))
        yield tuple(out_slices), tuple(read_slices), tuple(crop_slices)


class LabkitModel:
    """End-to-end Labkit pixel classifier backed by scikit-learn's `RandomForestClassifier`.

    Attributes
    ----------
    estimator : RandomForestClassifier
        The converted scikit-learn random forest classifier (`LabkitRandomForestClassifier`
        by default, or vanilla `RandomForestClassifier` when `pure_sklearn=True`).
    feature_extractor : LabkitFeatureExtractor
        The Python feature extractor matching the `.classifier` `"features"` recipe.
    class_names : list[str]
        Ordered class label names (e.g. `['background', 'foreground']`).
    feature_names : list[str]
        Ordered pixel feature names matching the columns expected by `estimator`.
    """

    def __init__(
        self,
        estimator: RandomForestClassifier,
        feature_extractor: LabkitFeatureExtractor,
        class_names: Sequence[str],
        *,
        use_gpu: bool = False,
        useGPU: bool | None = None,
    ) -> None:
        if feature_extractor.n_features != estimator.n_features_in_:
            raise ValueError(
                f"Feature count mismatch: feature_extractor produces {feature_extractor.n_features} "
                f"features, but estimator expects {estimator.n_features_in_}."
            )
        weka_names = getattr(estimator, "labkit_feature_names_", None)
        if weka_names and list(weka_names) != feature_extractor.feature_names:
            raise ValueError(
                "Feature name ordering mismatch between feature extractor and serialized Weka forest:\n"
                f"  extractor: {feature_extractor.feature_names[:5]}...\n"
                f"  weka:      {list(weka_names)[:5]}..."
            )
        self.estimator = estimator
        self.feature_extractor = feature_extractor
        self.class_names = list(class_names)
        self._use_gpu = bool(useGPU if useGPU is not None else use_gpu)
        self._gpu_rf_engine: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Never serialize live CuPy device pointers in pickle/joblib files
        state["_gpu_rf_engine"] = None
        return state

    @property
    def use_gpu(self) -> bool:
        return bool(getattr(self, "_use_gpu", False))

    @use_gpu.setter
    def use_gpu(self, value: bool) -> None:
        self._use_gpu = bool(value)

    @property
    def useGPU(self) -> bool:
        return self.use_gpu

    @useGPU.setter
    def useGPU(self, value: bool) -> None:
        self.use_gpu = value

    def set_use_gpu(self, use_gpu: bool) -> LabkitModel:
        """Enable or disable CuPy GPU acceleration by default on this model."""
        self.use_gpu = bool(use_gpu)
        return self

    def _resolve_gpu_flag(self, use_gpu: bool | None, useGPU: bool | None) -> bool:
        explicit = useGPU if useGPU is not None else use_gpu
        if explicit is not None:
            return bool(explicit)
        return self.use_gpu

    def _get_gpu_rf_engine(self) -> Any:
        engine = getattr(self, "_gpu_rf_engine", None)
        if engine is None:
            from .gpu_rf import GpuRandomForestEngine

            engine = GpuRandomForestEngine(self.estimator)
            self._gpu_rf_engine = engine
        return engine

    @classmethod
    def from_file(
        cls,
        classifier_path: str | Path,
        *,
        use_string_classes: bool = False,
        pure_sklearn: bool = False,
        n_jobs: int | None = None,
        use_gpu: bool = False,
        useGPU: bool | None = None,
    ) -> LabkitModel:
        """Load a Labkit `.classifier` file into a ready-to-run `LabkitModel`."""
        with Path(classifier_path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(
            data,
            use_string_classes=use_string_classes,
            pure_sklearn=pure_sklearn,
            n_jobs=n_jobs,
            use_gpu=use_gpu,
            useGPU=useGPU,
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        use_string_classes: bool = False,
        pure_sklearn: bool = False,
        n_jobs: int | None = None,
        use_gpu: bool = False,
        useGPU: bool | None = None,
    ) -> LabkitModel:
        """Construct a `LabkitModel` from a parsed `.classifier` JSON dictionary."""
        class_names = list(data["classNames"])
        extractor = LabkitFeatureExtractor(data["features"], use_gpu=use_gpu, useGPU=useGPU)
        parsed_rf = parse_fast_random_forest(
            data["classifier"], class_names_override=class_names
        )
        estimator = build_sklearn_random_forest(
            parsed_rf,
            use_string_classes=use_string_classes,
            pure_sklearn=pure_sklearn,
            n_jobs=n_jobs,
        )
        return cls(
            estimator=estimator,
            feature_extractor=extractor,
            class_names=class_names,
            use_gpu=use_gpu,
            useGPU=useGPU,
        )

    @property
    def feature_names(self) -> list[str]:
        return self.feature_extractor.feature_names

    @property
    def n_features(self) -> int:
        return self.feature_extractor.n_features

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_dimensions(self) -> int:
        return self.feature_extractor.num_dimensions

    @property
    def channel_setting(self) -> str:
        return self.feature_extractor.channel_setting

    def extract_features(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        use_gpu: bool | None = None,
        useGPU: bool | None = None,
    ) -> np.ndarray:
        """Compute `(*spatial_shape, n_features)` float32 feature array for `image`."""
        flag = self._resolve_gpu_flag(use_gpu, useGPU)
        return self.feature_extractor.extract_features(image, axes=axes, use_gpu=flag)

    def _resolve_spatial_and_halo(
        self, image: np.ndarray, axes: str | None
    ) -> tuple[np.ndarray, str, tuple[int, ...], tuple[int, ...], int | None]:
        arr = np.asarray(image)
        ax = (axes or self.feature_extractor._infer_axes(arr.shape)).upper()
        c_idx = ax.index("C") if "C" in ax else None
        spatial_ax = ax.replace("C", "")
        spatial_shape = tuple(
            arr.shape[i] for i, ch in enumerate(ax) if ch != "C"
        )

        # Map `feature_extractor.halo_yx()` onto `spatial_ax`
        halo_yx = self.feature_extractor.halo_yx()
        target_chars = ("Y", "X") if self.num_dimensions == 2 else ("Z", "Y", "X")
        halo_map = dict(zip(target_chars, halo_yx))
        # Batch axes (e.g. Z slices on a 2D model) need 0 halo!
        spatial_halo = tuple(halo_map.get(ch, 0) for ch in spatial_ax)
        return arr, ax, spatial_shape, spatial_halo, c_idx

    def _slice_input_block(
        self,
        arr: np.ndarray,
        c_idx: int | None,
        read_slices: tuple[slice, ...],
    ) -> np.ndarray:
        if c_idx is None:
            return arr[read_slices]
        full_slices = list(read_slices)
        full_slices.insert(c_idx, slice(None))
        return arr[tuple(full_slices)]

    def _normalize_block_shape(
        self,
        block_shape: int | str | dict[str, int] | Sequence[int | None],
        arr_shape: tuple[int, ...],
        ax: str,
        spatial_shape: tuple[int, ...],
        c_idx: int | None,
    ) -> tuple[int, ...]:
        spatial_ax = ax.replace("C", "")
        n_spatial = len(spatial_shape)

        if isinstance(block_shape, str):
            if block_shape.lower() == "auto":
                defaults = {"Z": 32, "T": 1, "Y": 512 if n_spatial == 2 else 256, "X": 512 if n_spatial == 2 else 256}
                return tuple(min(spatial_shape[i], defaults.get(ch, 256)) for i, ch in enumerate(spatial_ax))
            raise ValueError(f"Unsupported block_shape string: {block_shape!r} (expected 'auto').")

        if block_shape is True:
            defaults = {"Z": 32, "T": 1, "Y": 512 if n_spatial == 2 else 256, "X": 512 if n_spatial == 2 else 256}
            return tuple(min(spatial_shape[i], defaults.get(ch, 256)) for i, ch in enumerate(spatial_ax))

        if isinstance(block_shape, (int, np.integer)):
            val = int(block_shape)
            if val <= 0:
                raise ValueError(f"Scalar block_shape must be positive, got {block_shape}")
            return tuple(min(s, val) for s in spatial_shape)

        if isinstance(block_shape, dict):
            out_dict: list[int] = []
            for i, ch in enumerate(spatial_ax):
                v = block_shape.get(ch, block_shape.get(ch.lower()))
                if v is None or int(v) == -1:
                    out_dict.append(spatial_shape[i])
                elif int(v) <= 0:
                    raise ValueError(f"block_shape[{ch!r}] must be positive, got {v}")
                else:
                    out_dict.append(int(v))
            return tuple(out_dict)

        raw = list(block_shape)

        if len(raw) == n_spatial:
            selected = raw
        elif c_idx is not None and len(raw) == len(arr_shape) and raw[c_idx] in (None, -1, arr_shape[c_idx]):
            # Caller passed `block_shape` matching `image.shape` with None/-1/C on the channel axis
            selected = raw[:c_idx] + raw[c_idx + 1 :]
        elif len(raw) == 3 and spatial_ax in ("YX", "XY"):
            # Caller passed a 3D `(block_z, block_y, block_x)` tuple in a generic 2D/3D pipeline
            # on a 2D image (`(Y, X)`, `(Y, X, C)`, or `(C, Y, X)`): drop the leading Z block size.
            selected = raw[1:] if spatial_ax == "YX" else [raw[2], raw[1]]
        else:
            example_spatial = tuple(min(256, s) for s in spatial_shape)
            ch_note = (
                f" and C={arr_shape[c_idx]} channels (channels are not tiled)"
                if c_idx is not None
                else ""
            )
            raise ValueError(
                f"block_shape={tuple(block_shape)} could not be matched to image of shape {arr_shape} "
                f"(inferred axes={ax!r}: {n_spatial} spatial dimensions {spatial_ax!r}={spatial_shape}{ch_note}). "
                f"Pass a {n_spatial}D spatial block_shape such as {example_spatial}, an int, or 'auto'."
            )

        normalized: list[int] = []
        for d, val in enumerate(selected):
            if val is None or int(val) == -1:
                normalized.append(spatial_shape[d])
            elif int(val) <= 0:
                raise ValueError(f"block_shape entries must be positive (or None/-1), got {block_shape}")
            else:
                normalized.append(int(val))
        return tuple(normalized)

    def _predict_proba_gpu(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        channel_axis: int = 0,
        block_shape: int | str | dict[str, int] | Sequence[int | None] | None = None,
    ) -> np.ndarray:
        from .gpu_features import extract_features_gpu_f_first
        from .gpu_kernels import get_cupy

        cp, _, _ = get_cupy()
        engine = self._get_gpu_rf_engine()
        arr, ax, spatial_shape, spatial_halo, c_idx = self._resolve_spatial_and_halo(image, axes)

        if block_shape is None:
            feats_gpu = extract_features_gpu_f_first(self.feature_extractor, arr, axes=ax)
            probs_c_first_gpu = engine.predict_proba_f_first_gpu(feats_gpu)
            probs_c_first = cp.asnumpy(probs_c_first_gpu)
        else:
            blk = self._normalize_block_shape(
                block_shape, arr.shape, ax, spatial_shape, c_idx
            )
            probs_c_first = np.empty((self.n_classes,) + spatial_shape, dtype=np.float32)
            for out_sl, read_sl, crop_sl in _iter_slices_with_halo(
                spatial_shape, blk, spatial_halo
            ):
                sub_img = self._slice_input_block(arr, c_idx, read_sl)
                sub_feats_gpu = extract_features_gpu_f_first(self.feature_extractor, sub_img, axes=ax)
                cropped_feats_gpu = sub_feats_gpu[(slice(None),) + crop_sl]
                sub_probs_gpu = engine.predict_proba_f_first_gpu(cropped_feats_gpu)
                probs_c_first[(slice(None),) + out_sl] = cp.asnumpy(sub_probs_gpu)

        if channel_axis == 0:
            return probs_c_first
        return np.moveaxis(probs_c_first, 0, channel_axis)

    def _predict_gpu(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        block_shape: int | str | dict[str, int] | Sequence[int | None] | None = None,
        output_dtype: np.dtype | type | None = None,
    ) -> np.ndarray:
        from .gpu_features import extract_features_gpu_f_first
        from .gpu_kernels import get_cupy

        cp, _, _ = get_cupy()
        engine = self._get_gpu_rf_engine()
        arr, ax, spatial_shape, spatial_halo, c_idx = self._resolve_spatial_and_halo(image, axes)
        classes = self.estimator.classes_
        classes_dtype = classes.dtype
        identity_classes = np.issubdtype(classes_dtype, np.integer) and np.array_equal(
            classes, np.arange(self.n_classes)
        )

        if output_dtype is None:
            if np.issubdtype(classes_dtype, np.integer) and self.n_classes <= 256:
                out_dt = np.dtype(np.uint8)
            else:
                out_dt = classes_dtype
        else:
            out_dt = np.dtype(output_dtype)

        if block_shape is None:
            feats_gpu = extract_features_gpu_f_first(self.feature_extractor, arr, axes=ax)
            idx_gpu = engine.predict_indices_f_first_gpu(feats_gpu)
            if identity_classes:
                return cp.asnumpy(idx_gpu.astype(out_dt, copy=False))
            idx_np = cp.asnumpy(idx_gpu)
            return classes[idx_np].astype(out_dt, copy=False)

        blk = self._normalize_block_shape(
            block_shape, arr.shape, ax, spatial_shape, c_idx
        )
        seg = np.empty(spatial_shape, dtype=out_dt)
        for out_sl, read_sl, crop_sl in _iter_slices_with_halo(
            spatial_shape, blk, spatial_halo
        ):
            sub_img = self._slice_input_block(arr, c_idx, read_sl)
            sub_feats_gpu = extract_features_gpu_f_first(self.feature_extractor, sub_img, axes=ax)
            cropped_feats_gpu = sub_feats_gpu[(slice(None),) + crop_sl]
            sub_idx_gpu = engine.predict_indices_f_first_gpu(cropped_feats_gpu)
            if identity_classes:
                seg[out_sl] = cp.asnumpy(sub_idx_gpu.astype(out_dt, copy=False))
            else:
                seg[out_sl] = classes[cp.asnumpy(sub_idx_gpu)].astype(out_dt, copy=False)
        return seg

    def predict_proba(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        channel_axis: int = 0,
        block_shape: int | str | dict[str, int] | Sequence[int | None] | None = None,
        use_gpu: bool | None = None,
        useGPU: bool | None = None,
    ) -> np.ndarray:
        """Predict per-pixel class probabilities (`float32`), matching Labkit's Probability Map.

        Parameters
        ----------
        image : np.ndarray
            Input 2D or 3D image (grayscale, RGB, or multichannel; 8/16/32-bit or float).
        axes : str or None, default=None
            Optional axis string (e.g. `'YX'`, `'ZYX'`, `'CYX'`, `'YXC'`, `'CZYX'`, `'ZCYX'`).
            Inferred automatically when omitted.
        channel_axis : int, default=0
            Where to place the class probability axis in the output array.
            `0` (default) returns `(n_classes, *spatial_shape)`, matching TIFF probability maps
            saved by Fiji/Labkit when read via `tifffile.imread`.
            `-1` returns `(*spatial_shape, n_classes)`.
        block_shape : int, 'auto', dict, sequence of int/None, or None, default=None
            Optional spatial tile/chunk size matching the spatial dimensions of `image`
            (e.g. `(256, 256)` for 2D or 2D multichannel `(C, Y, X)`, and `(32, 256, 256)`
            for 3D `(Z, Y, X)` or `(Z, C, Y, X)`) for bounded-memory halo-padded inference.
        use_gpu, useGPU : bool or None, default=None
            If True, runs both feature extraction and random forest inference on GPU via CuPy.
            Defaults to `self.use_gpu`.
        """
        if self._resolve_gpu_flag(use_gpu, useGPU):
            return self._predict_proba_gpu(
                image, axes=axes, channel_axis=channel_axis, block_shape=block_shape
            )

        arr, ax, spatial_shape, spatial_halo, c_idx = self._resolve_spatial_and_halo(image, axes)

        if block_shape is None:
            feats = self.feature_extractor.extract_features(arr, axes=ax)
            flat_X = feats.reshape(-1, self.n_features)
            probs = self.estimator.predict_proba(flat_X).astype(np.float32)
            probs_spatial_last = probs.reshape(spatial_shape + (self.n_classes,))
        else:
            blk = self._normalize_block_shape(
                block_shape, arr.shape, ax, spatial_shape, c_idx
            )
            probs_spatial_last = np.empty(spatial_shape + (self.n_classes,), dtype=np.float32)
            for out_sl, read_sl, crop_sl in _iter_slices_with_halo(
                spatial_shape, blk, spatial_halo
            ):
                sub_img = self._slice_input_block(arr, c_idx, read_sl)
                sub_feats = self.feature_extractor.extract_features(sub_img, axes=ax)
                cropped_feats = sub_feats[crop_sl + (slice(None),)]
                sub_probs = self.estimator.predict_proba(
                    cropped_feats.reshape(-1, self.n_features)
                ).astype(np.float32)
                probs_spatial_last[out_sl + (slice(None),)] = sub_probs.reshape(
                    cropped_feats.shape[:-1] + (self.n_classes,)
                )

        if channel_axis == -1 or channel_axis == probs_spatial_last.ndim - 1:
            return probs_spatial_last
        return np.moveaxis(probs_spatial_last, -1, channel_axis)

    def predict(
        self,
        image: np.ndarray,
        *,
        axes: str | None = None,
        block_shape: int | str | dict[str, int] | Sequence[int | None] | None = None,
        output_dtype: np.dtype | type | None = None,
        use_gpu: bool | None = None,
        useGPU: bool | None = None,
    ) -> np.ndarray:
        """Segment `image` into class labels of shape `(*spatial_shape,)`.

        By default (when `use_string_classes=False` and `n_classes <= 256`), returns a
        `uint8` label array with values `0 .. n_classes - 1`, matching Labkit's
        `SegmentImageWithLabkitPlugin`.
        """
        if self._resolve_gpu_flag(use_gpu, useGPU):
            return self._predict_gpu(
                image, axes=axes, block_shape=block_shape, output_dtype=output_dtype
            )

        arr, ax, spatial_shape, spatial_halo, c_idx = self._resolve_spatial_and_halo(image, axes)
        classes_dtype = self.estimator.classes_.dtype

        if output_dtype is None:
            if np.issubdtype(classes_dtype, np.integer) and self.n_classes <= 256:
                out_dt = np.dtype(np.uint8)
            else:
                out_dt = classes_dtype
        else:
            out_dt = np.dtype(output_dtype)

        if block_shape is None:
            feats = self.feature_extractor.extract_features(arr, axes=ax)
            preds = self.estimator.predict(feats.reshape(-1, self.n_features))
            return preds.astype(out_dt, copy=False).reshape(spatial_shape)

        blk = self._normalize_block_shape(
            block_shape, arr.shape, ax, spatial_shape, c_idx
        )
        seg = np.empty(spatial_shape, dtype=out_dt)
        for out_sl, read_sl, crop_sl in _iter_slices_with_halo(
            spatial_shape, blk, spatial_halo
        ):
            sub_img = self._slice_input_block(arr, c_idx, read_sl)
            sub_feats = self.feature_extractor.extract_features(sub_img, axes=ax)
            cropped_feats = sub_feats[crop_sl + (slice(None),)]
            sub_preds = self.estimator.predict(cropped_feats.reshape(-1, self.n_features))
            seg[out_sl] = sub_preds.astype(out_dt, copy=False).reshape(cropped_feats.shape[:-1])
        return seg

    def save_sklearn_classifier(self, output_path: str | Path, **joblib_kwargs: Any) -> Path:
        """Save the underlying `scikit-learn` `RandomForestClassifier` with `joblib.dump`."""
        out = Path(output_path)
        joblib.dump(self.estimator, out, **joblib_kwargs)
        return out

    def save(self, output_path: str | Path, **joblib_kwargs: Any) -> Path:
        """Save the complete `LabkitModel` (feature extractor + sklearn classifier) with `joblib.dump`."""
        out = Path(output_path)
        joblib.dump(self, out, **joblib_kwargs)
        return out


# Convenience top-level functions
LabkitClassifier = LabkitModel


def load_labkit_model(
    classifier_path: str | Path,
    *,
    use_string_classes: bool = False,
    pure_sklearn: bool = False,
    n_jobs: int | None = None,
    use_gpu: bool = False,
    useGPU: bool | None = None,
) -> LabkitModel:
    """Load a Labkit `.classifier` file into an end-to-end `LabkitModel`."""
    return LabkitModel.from_file(
        classifier_path,
        use_string_classes=use_string_classes,
        pure_sklearn=pure_sklearn,
        n_jobs=n_jobs,
        use_gpu=use_gpu,
        useGPU=useGPU,
    )


def load_feature_extractor(
    classifier_source: str | Path | dict[str, Any],
    *,
    use_gpu: bool = False,
    useGPU: bool | None = None,
) -> LabkitFeatureExtractor:
    """Load a `LabkitFeatureExtractor` from a Labkit `.classifier` file or JSON dict."""
    return LabkitFeatureExtractor.from_classifier(
        classifier_source, use_gpu=use_gpu, useGPU=useGPU
    )


def save_as_sklearn(
    classifier_path: str | Path,
    output_path: str | Path,
    *,
    use_string_classes: bool = False,
    pure_sklearn: bool = False,
    n_jobs: int | None = None,
    **joblib_kwargs: Any,
) -> RandomForestClassifier:
    """Convert a Labkit `.classifier` file to a scikit-learn `RandomForestClassifier` and save via `joblib`."""
    rf = convert_classifier_to_sklearn(
        classifier_path,
        use_string_classes=use_string_classes,
        pure_sklearn=pure_sklearn,
        n_jobs=n_jobs,
    )
    joblib.dump(rf, Path(output_path), **joblib_kwargs)
    return rf
