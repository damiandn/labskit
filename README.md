# `labskit`

Load, convert, and run Fiji **[Labkit](https://imagej.net/plugins/labkit)** (`.classifier`) random forest pixel classification models directly in Python using `scikit-learn` and optional `CuPy` GPU acceleration—with **no JVM, ImageJ, or Fiji installation required**.

WARNING: This repo is not completley tested. Confirm that your classifier results match on a test image before using. Use at your own risk.

---

## Example: Fiji Labkit vs. Python (`scikit-learn` CPU & `CuPy` GPU)

| Raw Image | Fiji Labkit (Reference) |
| :---: | :---: |
| ![Raw microscopy image](ims/raw.png) | ![Fiji Labkit segmentation](ims/labkit.png) |
| **`labkit-sklearn` — CPU (`2,286 ms`)** | **`labkit-sklearn` — GPU (`377 ms`, 6.1× faster)** |
| ![Python CPU scikit-learn segmentation](ims/cpu.png) | ![Python GPU CuPy segmentation](ims/gpu.png) |

### Quantitative Parity & Runtime Comparison

Comparison across all **344,064 pixels** of a 4-class multichannel segmentation model trained in Fiji Labkit and executed in Python via `labkit-sklearn`:

| Class / Metric | Fiji Labkit | Python CPU (`scikit-learn`) | Python GPU (`CuPy`) | Δ Python vs. Labkit |
| :--- | ---: | ---: | ---: | ---: |
| **Background** (px) | 45,396 | 45,395 | 45,395 | -1 px (-0.002%) |
| **Class 1** (px) | 7,956 | 7,952 | 7,952 | -4 px (-0.050%) |
| **Class 2** (px) | 28,407 | 28,415 | 28,415 | +8 px (+0.028%) |
| **Class 3** (px) | 262,305 | 262,302 | 262,302 | -3 px (-0.001%) |
| **Total Pixels** | **344,064** | **344,064** | **344,064** | **>99.99% agreement** |
| **Inference Time** | — | **2,286 ms** | **377 ms** | **6.1× GPU speedup** |

> Single-digit boundary pixel differences (`≤ 8` pixels out of `344,064`) arise solely from `float32` floating-point associativity differences between JVM/ImgLib2 and C/CUDA filter convolutions on trees split right at the decision boundary; CPU and GPU Python outputs match identically across all classes.

---

## Key Features

- **Direct `.classifier` → `scikit-learn` conversion**: Deserializes Labkit's Java `FastRandomForest` into a fitted `sklearn.ensemble.RandomForestClassifier` supporting `.predict()`, `.predict_proba()`, `sklearn.pipeline.Pipeline`, and `joblib` persistence.
- **Pixel-accurate feature extraction**: Reproduces ImgLib2's `Gauss3` edge-smoothed kernels, finite-difference Gaussian derivatives, border clamping (`Views.extendBorder`), channel interleaving, and anisotropic voxel scaling (`pixelSize`).
- **Optional CUDA GPU acceleration (`useGPU=True`)**: Parallel `CuPy` filter kernels and custom CUDA decision-tree evaluation run the entire feature extraction + random forest pipeline directly in VRAM while keeping the default CPU `scikit-learn` path untouched.
- **2D, 3D, and Multichannel Microscopy**: Supports `8`-, `16`-, `32`-bit integer and floating-point images across 2D (`YX`), 3D (`ZYX`), multichannel (`CYX`, `YXC`, `CZYX`, `ZCYX`, `ZYXC`), and RGB (`RGB8` and legacy `RGB`), plus automatic slice-by-slice execution when applying a 2D classifier to a 3D stack.
- **Complete filter coverage**: Supports all modern Labkit filters (Original/Identity, Gaussian Blur, Difference of Gaussians, Gaussian Gradient Magnitude, Laplacian of Gaussian, Hessian Eigenvalues, Structure Tensor Eigenvalues, and Min/Max/Mean/Variance) as well as legacy/deprecated filters (Gabor, Lipschitz, Sobel, Sphere-shaped statistics, and legacy Hessian/DoG/Gauss).
- **Bounded-memory tiled inference**: Optional `block_shape` parameter automatically pads tiles with the exact filter halo radius so large 2D images and 3D volumes can be segmented without seam artifacts.

---

## Installation

From inside the `python/` directory:

```bash
# CPU only (NumPy + SciPy + scikit-learn):
pip install -e .

# With NVIDIA CUDA GPU acceleration (CuPy + bundled CUDA 12 runtime/NVRTC wheels):
pip install -e ".[gpu]"

# Or with uv:
uv sync --extra gpu
```

---

## Python API Quickstart

### 1. End-to-End Image Segmentation & Probability Maps

```python
import tifffile
from labkit_sklearn import load_labkit_model

# Load both the feature extractor and scikit-learn RandomForestClassifier
model = load_labkit_model("my_model.classifier", n_jobs=-1)

image = tifffile.imread("microscopy_stack.tif")  # e.g. (Z, Y, X) or (C, Z, Y, X) uint16

# Segment into integer class indices (0 .. n_classes - 1), matching Labkit
segmentation = model.predict(image)

# Compute float32 probability map: shape (n_classes, *spatial_shape) by default,
# or (*spatial_shape, n_classes) with channel_axis=-1
probabilities = model.predict_proba(image)

# Optional: bounded-memory halo-padded block processing over spatial dimensions
segmentation_tiled = model.predict(image, block_shape=(32, 256, 256))

# Optional: NVIDIA GPU acceleration via CuPy (either per-call or at model load time)
segmentation_gpu = model.predict(image, useGPU=True)
probabilities_gpu = model.predict_proba(image, useGPU=True, block_shape=(32, 256, 256))

# Or enable GPU by default on the loaded model:
gpu_model = load_labkit_model("my_model.classifier", useGPU=True)
segmentation_gpu = gpu_model.predict(image)
```

### 2. Convert Only the Classifier to `scikit-learn`

If you want the standalone `sklearn.ensemble.RandomForestClassifier` object (for example to inspect feature importances/trees, plug into a custom `scikit-learn` pipeline, or save via `joblib`):

```python
import joblib
from labkit_sklearn import convert_classifier, load_feature_extractor

# Convert to a fitted sklearn RandomForestClassifier
rf = convert_classifier("my_model.classifier", n_jobs=-1)
print(rf.labkit_class_names_)    # e.g. ['background', 'class 1', 'class 2', 'class 3']
print(rf.labkit_feature_names_)  # ordered feature names expected in X

# Extract tabular (n_pixels, n_features) float32 matrix for scikit-learn
extractor = load_feature_extractor("my_model.classifier")
X = extractor.transform(image)

y_pred = rf.predict(X)
y_proba = rf.predict_proba(X)

# Persist with joblib
joblib.dump(rf, "rf_sklearn.joblib")
```

> **Tip (`pure_sklearn=True`)**: By default, `convert_classifier` returns a `LabkitRandomForestClassifier` (a direct subclass of `sklearn.ensemble.RandomForestClassifier`) that preserves Weka `FastRandomForest`'s non-unit leaf vote weights so `predict_proba` matches Labkit within `float32` machine epsilon (`~1e-7`). If you want to unpickle the saved estimator in an environment where `labkit_sklearn` is **not** installed, pass `pure_sklearn=True` to return an unsubclassed `sklearn.ensemble.RandomForestClassifier`.

### 3. Axis Conventions

When `axes=None` (default), `labkit-sklearn` infers standard Python/microscopy `tifffile` axis orders automatically:

- **2D single-channel**: `(Y, X)` → `"YX"`, or `(Z, Y, X)` → `"ZYX"` (applied slice-by-slice along `Z`)
- **3D single-channel**: `(Z, Y, X)` → `"ZYX"`
- **2D multichannel**: `(C, Y, X)` → `"CYX"` or `(Y, X, C)` → `"YXC"`
- **3D multichannel**: `(C, Z, Y, X)` → `"CZYX"`, `(Z, C, Y, X)` → `"ZCYX"`, or `(Z, Y, X, C)` → `"ZYXC"`

Whenever channel dimensions could be ambiguous (for instance, a 3-slice Z-stack with 3 channels), pass `axes=` explicitly (e.g. `model.predict(img, axes="ZCYX")`).
