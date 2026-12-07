"""Unit tests for Java FastRandomForest deserialization and scikit-learn conversion."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import is_classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

from labkit_sklearn import (
    LabkitRandomForestClassifier,
    TreeNodeData,
    ParsedFastRandomForest,
    build_sklearn_random_forest,
    convert_classifier,
    load_labkit_model,
    save_as_sklearn,
)

RESOURCES_DIR = Path(__file__).resolve().parents[2] / "src" / "test" / "resources"


def test_convert_classifier_is_sklearn_random_forest() -> None:
    rf = convert_classifier(RESOURCES_DIR / "blobs.classifier")
    assert isinstance(rf, RandomForestClassifier)
    assert isinstance(rf, LabkitRandomForestClassifier)
    assert is_classifier(rf)
    assert rf.n_estimators == 100
    assert rf.n_features_in_ == 7
    assert list(rf.classes_) == [0, 1]
    assert rf.labkit_class_names_ == ["background", "foreground"]
    assert len(rf.labkit_feature_names_) == 7


def test_no_sklearn_feature_names_warning_on_numpy_arrays() -> None:
    rf = convert_classifier(RESOURCES_DIR / "blobs.classifier")
    X = np.zeros((10, 7), dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = rf.predict(X)
        _ = rf.predict_proba(X)
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert user_warnings == []


def test_string_classes_and_pure_sklearn_modes(tmp_path: Path) -> None:
    rf_str = convert_classifier(
        RESOURCES_DIR / "blobs.classifier", use_string_classes=True
    )
    X = np.zeros((8, 7), dtype=np.float32)
    preds = rf_str.predict(X)
    assert preds.dtype.kind in ("U", "S", "O")
    assert set(preds).issubset({"background", "foreground"})

    rf_pure = save_as_sklearn(
        RESOURCES_DIR / "blobs.classifier",
        tmp_path / "pure_rf.joblib",
        pure_sklearn=True,
    )
    assert type(rf_pure) is RandomForestClassifier
    reloaded = joblib.load(tmp_path / "pure_rf.joblib")
    assert type(reloaded) is RandomForestClassifier
    probs = reloaded.predict_proba(X)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_joblib_persistence_and_sklearn_pipeline(tmp_path: Path) -> None:
    model = load_labkit_model(RESOURCES_DIR / "blobs.classifier")
    saved_path = model.save(tmp_path / "full_model.joblib")
    reloaded = joblib.load(saved_path)

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(32, 32), dtype=np.uint8)
    np.testing.assert_array_equal(model.predict(img), reloaded.predict(img))

    # Verify compatibility inside a standard scikit-learn Pipeline
    check_is_fitted(model.estimator)
    check_is_fitted(model.feature_extractor)
    pipe_tabular = Pipeline([("noop", FunctionTransformer()), ("rf", model.estimator)])
    X = model.feature_extractor.transform(img)
    np.testing.assert_array_equal(pipe_tabular.predict(X), model.estimator.predict(X))

    pipe_end_to_end = Pipeline([("features", model.feature_extractor), ("rf", model.estimator)])
    np.testing.assert_array_equal(
        pipe_end_to_end.predict(img).reshape(img.shape), model.predict(img)
    )


def test_exact_float32_strict_less_than_split_and_nan_routing() -> None:
    """Verify `< float32(threshold)` goes left while `==`, `>`, and `NaN` go right."""
    thresh = 12.3456789
    t32 = np.float32(thresh)
    below = np.nextafter(t32, np.float32(-np.inf))
    above = np.nextafter(t32, np.float32(np.inf))

    root = TreeNodeData(
        attribute=0,
        threshold=thresh,
        left=TreeNodeData(-1, float("nan"), None, None, np.array([2.0, 0.0])),
        right=TreeNodeData(-1, float("nan"), None, None, np.array([0.0, 1.5])),
        class_probs=None,
    )
    parsed = ParsedFastRandomForest(
        trees=[root],
        feature_names=["f0"],
        class_names=["c0", "c1"],
        n_features=1,
        n_classes=2,
        max_depth_setting=0,
        k_value=1,
        random_seed=1,
    )
    rf = build_sklearn_random_forest(parsed)

    X = np.array([[below], [t32], [above], [np.nan]], dtype=np.float32)
    preds = rf.predict(X)
    probs = rf.predict_proba(X)

    # below -> left (class 0); exact t32, above, NaN -> right (class 1)
    np.testing.assert_array_equal(preds, [0, 1, 1, 1])
    np.testing.assert_allclose(probs[:, 0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(probs[:, 1], [0.0, 1.0, 1.0, 1.0])
