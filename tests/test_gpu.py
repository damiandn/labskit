"""GPU parity tests comparing parallel CuPy kernels against Labkit ground truth and CPU."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
import tifffile

from labkit_sklearn import GpuRandomForestEngine, LabkitFeatureExtractor, load_labkit_model
from labkit_sklearn.gpu_kernels import get_cupy

try:
    cupy, _, _ = get_cupy()
except (ImportError, RuntimeError) as _gpu_exc:
    pytest.skip(f"CuPy GPU unavailable: {_gpu_exc}", allow_module_level=True)

RESOURCES_DIR = Path(__file__).resolve().parents[2] / "src" / "test" / "resources"
_PKG = "sc.fiji.labkit.pixel_classification.pixel_feature.filter"


@pytest.mark.parametrize("name", ["blobs", "leaf"])
def test_gpu_ground_truth_and_cpu_parity(name: str) -> None:
    img = tifffile.imread(RESOURCES_DIR / f"{name}.tif")
    gt_prob = tifffile.imread(RESOURCES_DIR / f"{name}_probability_map.tif")
    gt_seg = tifffile.imread(RESOURCES_DIR / f"{name}_segmentation.tif")

    model = load_labkit_model(RESOURCES_DIR / f"{name}.classifier")

    cpu_prob = model.predict_proba(img, useGPU=False)
    cpu_seg = model.predict(img, useGPU=False)

    gpu_prob = model.predict_proba(img, useGPU=True)
    gpu_seg = model.predict(img, useGPU=True)

    np.testing.assert_allclose(gpu_prob, gt_prob, rtol=0, atol=5e-7)
    np.testing.assert_allclose(gpu_prob, cpu_prob, rtol=0, atol=5e-7)
    np.testing.assert_array_equal(gpu_seg, gt_seg)
    np.testing.assert_array_equal(gpu_seg, cpu_seg)

    # Verify tiled `block_shape` on GPU (including 3D tuple on 2D RGB image)
    tiled_gpu_prob = model.predict_proba(img, block_shape=(32, 180, 200), useGPU=True)
    tiled_gpu_seg = model.predict(img, block_shape=(32, 180, 200), useGPU=True)
    np.testing.assert_allclose(tiled_gpu_prob, gpu_prob, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(tiled_gpu_seg, gpu_seg)


def test_gpu_all_modern_filters_2d_and_anisotropic_3d_match_cpu() -> None:
    for ndim, shape, ps in [
        (2, (32, 36), [1.0, 1.5]),
        (3, (14, 18, 20), [1.0, 1.25, 2.5]),
    ]:
        cfg = {
            "globals": {
                "channelSetting": "MULTIPLE_2",
                "numDimensions": ndim,
                "sigmas": [1.0, 2.0, 4.0],
                "pixelSize": ps,
            },
            "ops": [
                {"class": f"{_PKG}.identity.IdentityFeature"},
                {"class": f"{_PKG}.gauss.GaussianBlurFeature"},
                {"class": f"{_PKG}.dog2.DifferenceOfGaussiansFeature"},
                {"class": f"{_PKG}.gradient.GaussianGradientMagnitudeFeature"},
                {"class": f"{_PKG}.laplacian.LaplacianOfGaussianFeature"},
                {"class": f"{_PKG}.hessian.HessianEigenvaluesFeature"},
                {"class": f"{_PKG}.structure.StructureTensorEigenvaluesFeature"},
                {"class": f"{_PKG}.stats.MinFeature"},
                {"class": f"{_PKG}.stats.MaxFeature"},
                {"class": f"{_PKG}.stats.MeanFeature"},
                {"class": f"{_PKG}.stats.VarianceFeature"},
            ],
        }
        ext = LabkitFeatureExtractor(cfg)
        rng = np.random.default_rng(42 + ndim)
        img = rng.integers(0, 4095, size=(2,) + shape, dtype=np.uint16)

        f_cpu = ext.extract_features(img, useGPU=False)
        f_gpu = ext.extract_features(img, useGPU=True)
        assert f_gpu.shape == f_cpu.shape
        assert f_gpu.dtype == np.float32
        np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-5, atol=1e-4)


def test_gpu_all_legacy_deprecated_filters_2d_and_3d_match_cpu() -> None:
    cfg_2d = {
        "globals": {
            "channelSetting": "SINGLE",
            "numDimensions": 2,
            "sigmas": [1.0, 2.0],
            "pixelSize": [1.0, 1.5],
        },
        "ops": [
            {"class": f"{_PKG}.deprecated.identity.IdendityFeature"},
            {"class": f"{_PKG}.deprecated.gauss.GaussFeature"},
            {"class": f"{_PKG}.deprecated.dog.DifferenceOfGaussiansFeature"},
            {"class": f"{_PKG}.deprecated.gradient.GradientFeature"},
            {"class": f"{_PKG}.deprecated.gradient.SobelGradientFeature"},
            {"class": f"{_PKG}.deprecated.hessian.HessianFeature"},
            {"class": f"{_PKG}.deprecated.gabor.SingleGaborFeature", "sigma": 1.0, "gamma": 0.5, "psi": 0.0, "frequency": 2.0, "nAngles": 4, "legacyNormalize": False},
            {"class": f"{_PKG}.deprecated.gabor.SingleGaborFeature", "sigma": 1.0, "gamma": 0.5, "psi": 1.5707963267948966, "frequency": 2.0, "nAngles": 4, "legacyNormalize": True},
            {"class": f"{_PKG}.deprecated.lipschitz.LipschitzFeature", "border": 8},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Minimum"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Maximum"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Mean"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Median"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Variance"},
        ],
    }
    ext2d = LabkitFeatureExtractor(cfg_2d)
    rng = np.random.default_rng(77)
    img2d = rng.uniform(5.0, 250.0, size=(28, 30)).astype(np.float32)
    np.testing.assert_allclose(
        ext2d.extract_features(img2d, useGPU=True),
        ext2d.extract_features(img2d, useGPU=False),
        rtol=1e-4,
        atol=5e-4,
    )

    cfg_3d = {
        "globals": {
            "channelSetting": "SINGLE",
            "numDimensions": 3,
            "sigmas": [1.0, 2.0],
            "pixelSize": [1.0, 1.0, 2.0],
        },
        "ops": [
            {"class": f"{_PKG}.deprecated.hessian.Hessian3DFeature", "absoluteValues": True},
            {"class": f"{_PKG}.deprecated.hessian.SingleHessian3DFeature", "sigma": 2.0, "absoluteValues": False},
            {"class": f"{_PKG}.deprecated.stats.SingleSphereShapedFeature", "radius": 2.0, "operation": "Variance"},
        ],
    }
    ext3d = LabkitFeatureExtractor(cfg_3d)
    img3d = rng.uniform(0.0, 500.0, size=(12, 14, 16)).astype(np.float32)
    np.testing.assert_allclose(
        ext3d.extract_features(img3d, useGPU=True),
        ext3d.extract_features(img3d, useGPU=False),
        rtol=1e-4,
        atol=5e-4,
    )


def test_gpu_api_flags_string_classes_and_joblib_roundtrip(tmp_path: Path) -> None:
    # Model loaded with `useGPU=True` runs on GPU by default and allows `useGPU=False` override
    model_gpu = load_labkit_model(RESOURCES_DIR / "blobs.classifier", useGPU=True)
    assert model_gpu.useGPU is True
    assert model_gpu.use_gpu is True

    img = tifffile.imread(RESOURCES_DIR / "blobs.tif")
    seg_gpu_default = model_gpu.predict(img)
    seg_cpu_override = model_gpu.predict(img, useGPU=False)
    np.testing.assert_array_equal(seg_gpu_default, seg_cpu_override)

    # Saving after GPU initialization cleanly strips live CuPy pointers and reloads safely
    saved = model_gpu.save(tmp_path / "gpu_model.joblib")
    reloaded = joblib.load(saved)
    assert reloaded._gpu_rf_engine is None
    np.testing.assert_array_equal(reloaded.predict(img), seg_gpu_default)

    # String classes & pure_sklearn modes also work identically on GPU
    model_str = load_labkit_model(
        RESOURCES_DIR / "blobs.classifier", use_string_classes=True, pure_sklearn=True
    )
    np.testing.assert_array_equal(
        model_str.predict(img, useGPU=True),
        model_str.predict(img, useGPU=False),
    )
    np.testing.assert_allclose(
        model_str.predict_proba(img, useGPU=True),
        model_str.predict_proba(img, useGPU=False),
        atol=5e-7,
    )

    # Direct tabular `GpuRandomForestEngine`
    engine = GpuRandomForestEngine(model_gpu.estimator)
    X = model_gpu.feature_extractor.transform(img, useGPU=True)
    np.testing.assert_allclose(
        engine.predict_proba(X), model_gpu.estimator.predict_proba(X), atol=5e-7
    )
    np.testing.assert_array_equal(engine.predict(X), model_gpu.estimator.predict(X))
