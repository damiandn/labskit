"""End-to-end ground-truth parity tests against Fiji Labkit test resources."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from labkit_sklearn import load_labkit_model

RESOURCES_DIR = Path(__file__).resolve().parents[2] / "src" / "test" / "resources"


def test_blobs_ground_truth_parity() -> None:
    img = tifffile.imread(RESOURCES_DIR / "blobs.tif")
    gt_prob = tifffile.imread(RESOURCES_DIR / "blobs_probability_map.tif")
    gt_seg = tifffile.imread(RESOURCES_DIR / "blobs_segmentation.tif")

    model = load_labkit_model(RESOURCES_DIR / "blobs.classifier")
    assert model.class_names == ["background", "foreground"]
    assert model.num_dimensions == 2
    assert model.channel_setting == "SINGLE"
    assert model.n_features == 7

    pred_prob = model.predict_proba(img)
    pred_seg = model.predict(img)

    assert pred_prob.shape == gt_prob.shape
    assert pred_prob.dtype == np.float32
    assert pred_seg.shape == gt_seg.shape
    assert pred_seg.dtype == np.uint8

    np.testing.assert_allclose(pred_prob, gt_prob, rtol=0, atol=5e-7)
    np.testing.assert_array_equal(pred_seg, gt_seg)


def test_leaf_rgb_ground_truth_parity() -> None:
    img = tifffile.imread(RESOURCES_DIR / "leaf.tif")
    gt_prob = tifffile.imread(RESOURCES_DIR / "leaf_probability_map.tif")
    gt_seg = tifffile.imread(RESOURCES_DIR / "leaf_segmentation.tif")

    model = load_labkit_model(RESOURCES_DIR / "leaf.classifier")
    assert model.class_names == ["background", "foreground"]
    assert model.num_dimensions == 2
    assert model.channel_setting == "RGB8"
    assert model.n_features == 87

    pred_prob = model.predict_proba(img)
    pred_seg = model.predict(img)

    assert pred_prob.shape == gt_prob.shape
    assert pred_prob.dtype == np.float32
    assert pred_seg.shape == gt_seg.shape

    np.testing.assert_allclose(pred_prob, gt_prob, rtol=0, atol=5e-7)
    np.testing.assert_array_equal(pred_seg, gt_seg)


@pytest.mark.parametrize("name", ["blobs", "leaf"])
def test_tiled_block_inference_matches_full_inference(name: str) -> None:
    img = tifffile.imread(RESOURCES_DIR / f"{name}.tif")
    model = load_labkit_model(RESOURCES_DIR / f"{name}.classifier")

    full_prob = model.predict_proba(img)
    full_seg = model.predict(img)

    tiled_prob = model.predict_proba(img, block_shape=(97, 113))
    tiled_seg = model.predict(img, block_shape=(97, 113))

    np.testing.assert_allclose(tiled_prob, full_prob, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(tiled_seg, full_seg)


def test_multichannel_2d_cyx_and_yxc_block_shape_variants() -> None:
    """Verify `(Y, X, 3)` and `(3, Y, X)` 3-channel 2D images (e.g. `hela-cells.tif`) handle all `block_shape` forms."""
    img_yxc = tifffile.imread(RESOURCES_DIR / "leaf.tif")  # (446, 507, 3), like planar-contig `hela-cells.tif`
    img_cyx = np.moveaxis(img_yxc, -1, 0)  # (3, 446, 507)
    model = load_labkit_model(RESOURCES_DIR / "leaf.classifier")

    full_seg = model.predict(img_yxc)
    assert full_seg.shape == (446, 507)

    # 1. 2D spatial block_shape=(200, 256) on both YXC and CYX
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape=(200, 256)), full_seg)
    np.testing.assert_array_equal(model.predict(img_cyx, block_shape=(200, 256)), full_seg)

    # 2. Generic 3D `(block_z, block_y, block_x)` tuple `(32, 200, 256)` reused on 2D YXC, CYX, and YX!
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape=(32, 200, 256)), full_seg)
    np.testing.assert_array_equal(model.predict(img_cyx, block_shape=(32, 200, 256)), full_seg)

    # 3. Array-ndim block_shape with None / -1 / C=3 on the channel axis
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape=(200, 256, None)), full_seg)
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape=(200, 256, 3)), full_seg)
    np.testing.assert_array_equal(model.predict(img_cyx, block_shape=(None, 200, 256)), full_seg)
    np.testing.assert_array_equal(model.predict(img_cyx, block_shape=(3, 200, 256)), full_seg)

    # 4. Scalar int, 'auto', and axis-dict block_shape
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape=256), full_seg)
    np.testing.assert_array_equal(model.predict(img_yxc, block_shape="auto"), full_seg)
    np.testing.assert_array_equal(
        model.predict(img_yxc, block_shape={"Z": 32, "Y": 200, "X": 256}), full_seg
    )


def test_2d_model_applied_to_3d_stack_slices() -> None:
    """Verify 2D classifier runs slice-by-slice on a 3D `(Z, Y, X)` volume, matching Labkit."""
    img2d = tifffile.imread(RESOURCES_DIR / "blobs.tif")
    stack3d = np.stack([img2d, np.flipud(img2d), np.fliplr(img2d)], axis=0)

    model = load_labkit_model(RESOURCES_DIR / "blobs.classifier")
    seg3d = model.predict(stack3d)
    prob3d = model.predict_proba(stack3d)

    assert seg3d.shape == stack3d.shape
    assert prob3d.shape == (2,) + stack3d.shape

    for z in range(stack3d.shape[0]):
        np.testing.assert_array_equal(seg3d[z], model.predict(stack3d[z]))
        np.testing.assert_allclose(prob3d[:, z], model.predict_proba(stack3d[z]), atol=1e-7)

    # Also verify channel_axis=-1 option
    prob_last = model.predict_proba(stack3d, channel_axis=-1)
    assert prob_last.shape == stack3d.shape + (2,)
    np.testing.assert_array_equal(np.moveaxis(prob_last, -1, 0), prob3d)
