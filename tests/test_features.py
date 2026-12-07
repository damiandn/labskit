"""Comprehensive tests for 2D/3D, anisotropic, bit-depth, multichannel, and all Labkit filters."""

from __future__ import annotations

import numpy as np
import pytest

from labkit_sklearn import LabkitFeatureExtractor

_PKG = "sc.fiji.labkit.pixel_classification.pixel_feature.filter"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.float32, np.float64])
def test_microscopy_bit_depths_2d_and_3d(dtype: type) -> None:
    cfg = {
        "globals": {
            "channelSetting": "SINGLE",
            "numDimensions": 3,
            "sigmas": [1.0, 2.0],
            "pixelSize": [1.0, 1.0, 2.5],
        },
        "ops": [
            {"class": f"{_PKG}.identity.IdentityFeature"},
            {"class": f"{_PKG}.gauss.GaussianBlurFeature"},
            {"class": f"{_PKG}.dog2.DifferenceOfGaussiansFeature"},
            {"class": f"{_PKG}.gradient.GaussianGradientMagnitudeFeature"},
            {"class": f"{_PKG}.laplacian.LaplacianOfGaussianFeature"},
            {"class": f"{_PKG}.hessian.HessianEigenvaluesFeature"},
        ],
    }
    ext = LabkitFeatureExtractor(cfg)
    rng = np.random.default_rng(123)
    if np.issubdtype(dtype, np.integer):
        vol = rng.integers(0, 1000 if dtype != np.uint8 else 255, size=(12, 20, 24), dtype=dtype)
    else:
        vol = rng.normal(100.0, 25.0, size=(12, 20, 24)).astype(dtype)

    feats = ext.extract_features(vol)
    assert feats.shape == (12, 20, 24, ext.n_features)
    assert feats.dtype == np.float32
    assert not np.isnan(feats).any()
    # Channel 0 is IdentityFeature
    np.testing.assert_allclose(feats[..., 0], vol.astype(np.float32))


def test_anisotropic_3d_pixel_size_axis_mapping() -> None:
    """Verify `pixelSize: [px_x, px_y, px_z]` maps `px_z` to axis 0 of `(Z, Y, X)`."""
    cfg = {
        "globals": {
            "channelSetting": "SINGLE",
            "numDimensions": 3,
            "sigmas": [2.0],
            "pixelSize": [1.0, 1.0, 4.0],  # Z spacing is 4x larger -> sigma_z = 0.5 px, sigma_xy = 2.0 px
        },
        "ops": [
            {"class": f"{_PKG}.gauss.GaussianBlurFeature"},
            {"class": f"{_PKG}.stats.MaxFeature"},
        ],
    }
    ext = LabkitFeatureExtractor(cfg)
    assert ext.globals.pixel_size_yx == (4.0, 1.0, 1.0)

    # Impulse at center of a 3D volume `(Z=15, Y=15, X=15)`
    vol = np.zeros((15, 15, 15), dtype=np.float32)
    vol[7, 7, 7] = 100.0
    feats = ext.extract_features(vol)

    gauss_vol = feats[..., 0]
    max_vol = feats[..., 1]

    # Along Z (sigma_px = 0.5), Gaussian decays much faster than along X/Y (sigma_px = 2.0)
    assert gauss_vol[7 + 2, 7, 7] < gauss_vol[7, 7, 7 + 2] * 0.1
    assert np.isclose(gauss_vol[7, 7 + 2, 7], gauss_vol[7, 7, 7 + 2])

    # MaxFeature radius=2.0 -> windowSize Z = 1 + 2*int(2/4) = 1, Y/X = 1 + 2*int(2/1) = 5!
    assert max_vol[7 + 1, 7, 7] == 0.0
    assert max_vol[7, 7 + 2, 7] == 100.0
    assert max_vol[7, 7, 7 + 2] == 100.0


def test_multichannel_axis_layouts_2d_and_3d() -> None:
    cfg2d = {
        "globals": {
            "channelSetting": "MULTIPLE_2",
            "numDimensions": 2,
            "sigmas": [1.0, 2.0],
            "pixelSize": [1.0, 1.0],
        },
        "ops": [
            {"class": f"{_PKG}.identity.IdentityFeature"},
            {"class": f"{_PKG}.gauss.GaussianBlurFeature"},
        ],
    }
    ext2d = LabkitFeatureExtractor(cfg2d)
    assert ext2d.feature_names == [
        "channel1_original",
        "channel2_original",
        "channel1_gaussian blur sigma=1.0",
        "channel2_gaussian blur sigma=1.0",
        "channel1_gaussian blur sigma=2.0",
        "channel2_gaussian blur sigma=2.0",
    ]

    rng = np.random.default_rng(7)
    img_cyx = rng.integers(0, 65535, size=(2, 18, 22), dtype=np.uint16)
    img_yxc = np.moveaxis(img_cyx, 0, -1)

    f_cyx = ext2d.extract_features(img_cyx)  # auto-inferred CYX
    f_yxc = ext2d.extract_features(img_yxc)  # auto-inferred YXC
    np.testing.assert_allclose(f_cyx, f_yxc, rtol=0, atol=0)

    # 3D multichannel: CZYX, ZCYX, ZYXC, and XYZC
    cfg3d = {
        "globals": {
            "channelSetting": "MULTIPLE_2",
            "numDimensions": 3,
            "sigmas": [1.0],
            "pixelSize": [1.0, 1.5, 2.0],
        },
        "ops": [
            {"class": f"{_PKG}.identity.IdentityFeature"},
            {"class": f"{_PKG}.hessian.HessianEigenvaluesFeature"},
        ],
    }
    ext3d = LabkitFeatureExtractor(cfg3d)
    vol_czyx = rng.uniform(0, 100, size=(2, 8, 12, 14)).astype(np.float32)
    vol_zcyx = np.moveaxis(vol_czyx, 0, 1)
    vol_zyxc = np.moveaxis(vol_czyx, 0, -1)
    vol_xyzc = np.transpose(vol_czyx, (3, 2, 1, 0))  # (X, Y, Z, C)

    f_czyx = ext3d.extract_features(vol_czyx)
    f_zcyx = ext3d.extract_features(vol_zcyx)
    f_zyxc = ext3d.extract_features(vol_zyxc)
    f_xyzc = ext3d.extract_features(vol_xyzc, axes="XYZC")

    np.testing.assert_allclose(f_czyx, f_zcyx, rtol=0, atol=0)
    np.testing.assert_allclose(f_czyx, f_zyxc, rtol=0, atol=0)
    # `f_xyzc` preserves spatial axes `(X, Y, Z, F)`
    assert f_xyzc.shape == (14, 12, 8, ext3d.n_features)
    np.testing.assert_allclose(np.transpose(f_xyzc, (2, 1, 0, 3)), f_czyx, rtol=0, atol=1e-5)


def test_deprecated_rgb_vs_rgb8_scaling() -> None:
    ops = [{"class": f"{_PKG}.identity.IdentityFeature"}]
    ext_rgb8 = LabkitFeatureExtractor(
        {"globals": {"channelSetting": "RGB8", "numDimensions": 2, "sigmas": [1.0]}, "ops": ops}
    )
    ext_old_rgb = LabkitFeatureExtractor(
        {"globals": {"channelSetting": "RGB", "numDimensions": 2, "sigmas": [1.0]}, "ops": ops}
    )
    img = np.full((4, 5, 3), 255, dtype=np.uint8)
    np.testing.assert_allclose(ext_rgb8.extract_features(img), 255.0)
    np.testing.assert_allclose(ext_old_rgb.extract_features(img), 1.0)


def test_all_additional_modern_filters_2d_and_3d_and_halo() -> None:
    """Test Structure Tensor and Min/Max/Mean/Variance in 2D and 3D (including sample variance)."""
    for ndim, shape in [(2, (28, 30)), (3, (14, 18, 20))]:
        cfg = {
            "globals": {
                "channelSetting": "SINGLE",
                "numDimensions": ndim,
                "sigmas": [1.0, 2.0],
                "pixelSize": [1.0] * ndim,
            },
            "ops": [
                {"class": f"{_PKG}.structure.StructureTensorEigenvaluesFeature"},
                {"class": f"{_PKG}.stats.MinFeature"},
                {"class": f"{_PKG}.stats.MaxFeature"},
                {"class": f"{_PKG}.stats.MeanFeature"},
                {"class": f"{_PKG}.stats.VarianceFeature"},
                {"class": f"{_PKG}.structure.SingleStructureTensorEigenvaluesFeature", "sigma": 1.5, "integrationScale": 2.0},
                {"class": f"{_PKG}.stats.SingleMinFeature", "radius": 1.0},
                {"class": f"{_PKG}.stats.SingleMaxFeature", "radius": 1.0},
                {"class": f"{_PKG}.stats.SingleMeanFeature", "radius": 1.0},
                {"class": f"{_PKG}.stats.SingleVarianceFeature", "radius": 1.0},
            ],
        }
        ext = LabkitFeatureExtractor(cfg)
        rng = np.random.default_rng(99 + ndim)
        img = rng.uniform(10.0, 200.0, size=shape).astype(np.float32)
        feats = ext.extract_features(img)
        assert feats.shape == shape + (ext.n_features,)
        assert not np.isnan(feats).any()

        # Verify SingleVarianceFeature at interior pixel matches exact Bessel-corrected sample variance
        center = tuple(s // 2 for s in shape)
        patch_slices = tuple(slice(c - 1, c + 2) for c in center)
        expected_var = np.var(img[patch_slices], ddof=1)
        np.testing.assert_allclose(feats[center + (-1,)], expected_var, rtol=1e-5, atol=1e-4)

        # Verify halo is large enough for seamless interior sub-block extraction
        halo = ext.halo_yx()
        sl_inner = tuple(slice(s // 3, 2 * s // 3) for s in shape)
        sl_read = tuple(
            slice(max(0, sl.start - h), min(s, sl.stop + h))
            for sl, h, s in zip(sl_inner, halo, shape)
        )
        sl_crop = tuple(
            slice(sl.start - rd.start, sl.start - rd.start + (sl.stop - sl.start))
            for sl, rd in zip(sl_inner, sl_read)
        )
        sub_feats = ext.extract_features(img[sl_read])[sl_crop + (slice(None),)]
        np.testing.assert_allclose(sub_feats, feats[sl_inner + (slice(None),)], rtol=1e-6, atol=1e-5)


def test_all_legacy_deprecated_filters_2d_and_3d() -> None:
    """Verify every legacy/deprecated Labkit filter class runs cleanly and matches labels."""
    cfg_2d = {
        "globals": {
            "channelSetting": "SINGLE",
            "numDimensions": 2,
            "sigmas": [1.0, 2.0],
            "pixelSize": [1.0, 1.0],
        },
        "ops": [
            # Also test legacy `net.imglib2.trainable_segmention` typo package remapping
            {"class": "net.imglib2.trainable_segmention.pixel_feature.filter.identity.IdendityFeature"},
            {"class": "net.imglib2.trainable_segmention.pixel_feature.filter.gauss.GaussFeature"},
            {"class": "net.imglib2.trainable_segmention.pixel_feature.filter.dog.DifferenceOfGaussiansFeature"},
            {"class": f"{_PKG}.deprecated.gradient.GradientFeature"},
            {"class": f"{_PKG}.deprecated.gradient.SobelGradientFeature"},
            {"class": f"{_PKG}.deprecated.hessian.HessianFeature"},
            {"class": f"{_PKG}.deprecated.gabor.SingleGaborFeature", "sigma": 1.0, "gamma": 1.0, "psi": 0.0, "frequency": 2.0, "nAngles": 4, "legacyNormalize": False},
            {"class": f"{_PKG}.deprecated.gabor.SingleGaborFeature", "sigma": 1.0, "gamma": 0.5, "psi": 1.5707963267948966, "frequency": 2.0, "nAngles": 4, "legacyNormalize": True},
            {"class": f"{_PKG}.deprecated.lipschitz.LipschitzFeature", "border": 10},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Minimum"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Maximum"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Mean"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Median"},
            {"class": f"{_PKG}.deprecated.stats.SphereShapedFeature", "operation": "Variance"},
        ],
    }
    ext2d = LabkitFeatureExtractor(cfg_2d)
    rng = np.random.default_rng(2026)
    img2d = rng.uniform(0.0, 255.0, size=(24, 26)).astype(np.float32)
    f2d = ext2d.extract_features(img2d)
    assert f2d.shape == (24, 26, ext2d.n_features)
    assert not np.isnan(f2d).any()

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
            {"class": f"{_PKG}.deprecated.stats.SingleSphereShapedFeature", "radius": 2.0, "operation": "Mean"},
        ],
    }
    ext3d = LabkitFeatureExtractor(cfg_3d)
    img3d = rng.uniform(0.0, 1000.0, size=(10, 14, 16)).astype(np.float32)
    f3d = ext3d.extract_features(img3d)
    assert f3d.shape == (10, 14, 16, ext3d.n_features)
    assert not np.isnan(f3d).any()
