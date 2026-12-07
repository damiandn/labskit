"""Deserialize Labkit's Java FastRandomForest and convert to scikit-learn."""

from __future__ import annotations

import base64
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import javaobj.v2 as javaobj
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree._tree import Tree


@dataclass(frozen=True)
class TreeNodeData:
    """Intermediate representation of a single FastRandomTree node."""

    attribute: int  # -1 for leaf nodes
    threshold: float  # NaN for leaf nodes
    left: TreeNodeData | None  # smallerChild: value < float32(threshold)
    right: TreeNodeData | None  # biggerChild: value >= float32(threshold)
    class_probs: np.ndarray | None  # float64 array of shape (n_classes,) at leaves


@dataclass(frozen=True)
class ParsedFastRandomForest:
    """Extracted contents of a serialized hr.irb.fastRandomForest.FastRandomForest."""

    trees: list[TreeNodeData]
    feature_names: list[str]
    class_names: list[str]
    n_features: int
    n_classes: int
    max_depth_setting: int
    k_value: int
    random_seed: int


def _labkit_threshold_to_sklearn(split_point: float) -> float:
    """Convert Labkit/Weka strict `<` float32 threshold to sklearn `<=` float64 threshold.

    In Labkit's CpuRandomForestCore, features and thresholds are float32 and a sample
    goes left iff `float32(x) < float32(split_point)`.
    In scikit-learn's Cython Tree, input features are cast to float32 and then compared
    in float64 against a float64 threshold: `float64(float32(x)) <= threshold_f64`.

    Because float64 has 52 mantissa bits vs float32's 23, `np.nextafter(float64(t32), -inf)`
    lies strictly between `t32` and the next smaller float32 value across the entire finite
    IEEE-754 float32 range, making `<=` bit-exact with `<` for all float32 inputs.
    """
    t32 = float(np.float32(split_point))
    if math.isnan(t32):
        return -2.0
    if math.isinf(t32):
        if t32 > 0:
            # x < +inf is True for all finite float32 and -inf, False only for +inf
            return float(np.finfo(np.float32).max)
        else:
            # x < -inf is False for all float32 values
            return -math.inf
    return float(np.nextafter(np.float64(t32), -math.inf))


def _extract_tree_node(java_tree: Any, n_classes_hint: int | None = None) -> TreeNodeData:
    """Recursively convert a deserialized hr.irb.fastRandomForest.FastRandomTree."""
    attr = int(java_tree.m_Attribute)
    if attr < 0:
        raw_probs = java_tree.m_ClassProbs
        if raw_probs is None:
            if n_classes_hint is None:
                raise ValueError("Leaf node has null m_ClassProbs and unknown class count.")
            probs = np.full(n_classes_hint, 1.0 / n_classes_hint, dtype=np.float64)
        else:
            # Match CpuRandomForestCore which casts leaf probabilities to float32
            probs = np.asarray(list(raw_probs), dtype=np.float32).astype(np.float64)
        return TreeNodeData(
            attribute=-1,
            threshold=math.nan,
            left=None,
            right=None,
            class_probs=probs,
        )

    threshold = float(java_tree.m_SplitPoint)
    successors = java_tree.m_Successors
    if successors is None or len(successors) != 2:
        raise ValueError(f"Expected 2 child nodes for split on attribute {attr}, got {successors}")
    left = _extract_tree_node(successors[0], n_classes_hint)
    right = _extract_tree_node(successors[1], n_classes_hint)
    return TreeNodeData(
        attribute=attr,
        threshold=threshold,
        left=left,
        right=right,
        class_probs=None,
    )


def parse_fast_random_forest(
    classifier_b64: str | bytes,
    class_names_override: Sequence[str] | None = None,
) -> ParsedFastRandomForest:
    """Deserialize Base64-encoded Weka FastRandomForest bytes into Python structures."""
    raw_bytes = (
        base64.b64decode(classifier_b64)
        if isinstance(classifier_b64, str)
        else bytes(classifier_b64)
    )
    rf_java = javaobj.loads(raw_bytes)

    # Extract feature names and class names from Weka Instances header (m_Info)
    info = getattr(rf_java, "m_Info", None)
    feature_names: list[str] = []
    weka_class_names: list[str] = []
    if info is not None:
        class_index = int(getattr(info, "m_ClassIndex", -1))
        attributes = list(getattr(info, "m_Attributes", []))
        if class_index < 0:
            class_index = len(attributes) - 1
        for idx, attr in enumerate(attributes):
            name = str(getattr(attr, "m_Name", f"feature_{idx}"))
            if idx == class_index:
                attr_info = getattr(attr, "m_AttributeInfo", None)
                values = getattr(attr_info, "m_Values", None) if attr_info is not None else None
                if values is not None:
                    weka_class_names = [str(v) for v in values]
            else:
                feature_names.append(name)

    class_names = (
        list(class_names_override)
        if class_names_override is not None
        else weka_class_names
    )

    bagger = getattr(rf_java, "m_bagger", None)
    if bagger is None or getattr(bagger, "m_Classifiers", None) is None:
        raise ValueError("Serialized FastRandomForest does not contain trained trees (m_bagger is empty).")

    java_trees = list(bagger.m_Classifiers)
    n_classes_hint = len(class_names) if class_names else None
    trees = [_extract_tree_node(jt, n_classes_hint) for jt in java_trees]

    # Infer n_classes from first leaf if class_names wasn't available
    if not class_names:
        cur = trees[0]
        while cur.attribute >= 0 and cur.left is not None:
            cur = cur.left
        n_classes = len(cur.class_probs) if cur.class_probs is not None else 2
        class_names = [f"class_{i}" for i in range(n_classes)]
    else:
        n_classes = len(class_names)

    n_features = len(feature_names) if feature_names else int(getattr(rf_java, "m_numFeatures", 0))
    max_depth_setting = int(getattr(rf_java, "m_MaxDepth", 0))
    k_value = int(getattr(rf_java, "m_KValue", 0))
    random_seed = int(getattr(rf_java, "m_randomSeed", 1))

    return ParsedFastRandomForest(
        trees=trees,
        feature_names=feature_names,
        class_names=class_names,
        n_features=n_features,
        n_classes=n_classes,
        max_depth_setting=max_depth_setting,
        k_value=k_value,
        random_seed=random_seed,
    )


def _count_nodes_and_depth(node: TreeNodeData) -> tuple[int, int]:
    if node.attribute < 0 or node.left is None or node.right is None:
        return 1, 0
    left_count, left_depth = _count_nodes_and_depth(node.left)
    right_count, right_depth = _count_nodes_and_depth(node.right)
    return 1 + left_count + right_count, 1 + max(left_depth, right_depth)


def _gini_from_probs(probs: np.ndarray) -> float:
    total = float(probs.sum())
    if total <= 0.0:
        return 0.0
    p = probs / total
    return float(max(0.0, 1.0 - float(np.dot(p, p))))


def _build_tree_state(
    root: TreeNodeData,
    n_classes: int,
    nodes_dtype: np.dtype,
    normalize_leaf_probs: bool = False,
) -> dict[str, Any]:
    """Build the state dict accepted by `sklearn.tree._tree.Tree.__setstate__`."""
    node_count, max_depth = _count_nodes_and_depth(root)
    nodes = np.zeros(node_count, dtype=nodes_dtype)
    values = np.zeros((node_count, 1, n_classes), dtype=np.float64)
    has_missing_field = "missing_go_to_left" in (nodes_dtype.names or ())

    next_idx = 0

    def populate(node: TreeNodeData) -> int:
        nonlocal next_idx
        idx = next_idx
        next_idx += 1

        if node.attribute < 0 or node.left is None or node.right is None:
            probs = np.asarray(node.class_probs, dtype=np.float64)
            if probs.shape != (n_classes,):
                raise ValueError(f"Leaf class_probs shape {probs.shape} != ({n_classes},)")
            if normalize_leaf_probs:
                s = float(probs.sum())
                if s > 0:
                    probs = probs / s
            nodes[idx]["left_child"] = -1
            nodes[idx]["right_child"] = -1
            nodes[idx]["feature"] = -2
            nodes[idx]["threshold"] = -2.0
            nodes[idx]["impurity"] = _gini_from_probs(probs)
            nodes[idx]["n_node_samples"] = 1
            nodes[idx]["weighted_n_node_samples"] = 1.0
            if has_missing_field:
                nodes[idx]["missing_go_to_left"] = 0
            values[idx, 0, :] = probs
            return idx

        left_idx = populate(node.left)
        right_idx = populate(node.right)

        avg_probs = 0.5 * (values[left_idx, 0, :] + values[right_idx, 0, :])
        w_samples = (
            float(nodes[left_idx]["weighted_n_node_samples"])
            + float(nodes[right_idx]["weighted_n_node_samples"])
        )
        n_samples = int(nodes[left_idx]["n_node_samples"]) + int(nodes[right_idx]["n_node_samples"])

        nodes[idx]["left_child"] = left_idx
        nodes[idx]["right_child"] = right_idx
        nodes[idx]["feature"] = int(node.attribute)
        nodes[idx]["threshold"] = _labkit_threshold_to_sklearn(node.threshold)
        nodes[idx]["impurity"] = _gini_from_probs(avg_probs)
        nodes[idx]["n_node_samples"] = n_samples
        nodes[idx]["weighted_n_node_samples"] = w_samples
        if has_missing_field:
            # In Java, `NaN < threshold` is False, routing NaNs to the right child
            nodes[idx]["missing_go_to_left"] = 0
        values[idx, 0, :] = avg_probs
        return idx

    populate(root)
    return {
        "max_depth": max_depth,
        "node_count": node_count,
        "nodes": nodes,
        "values": values,
    }


class LabkitRandomForestClassifier(RandomForestClassifier):
    """`sklearn.ensemble.RandomForestClassifier` subclass with Weka/Labkit vote normalization.

    In Labkit's `FastRandomForest` (`CpuRandomForestCore`), leaf nodes carry weighted
    vote distributions whose sums are not constrained to 1.0, and final class
    probabilities are normalized across the summed forest votes:
    `P(c | x) = sum_t v_{t,c}(x) / sum_k sum_t v_{t,k}(x)`.
    """

    def predict_proba(self, X: Any) -> np.ndarray:
        proba = super().predict_proba(X)
        if isinstance(proba, list):
            out = []
            for p in proba:
                row_sums = p.sum(axis=1, keepdims=True)
                row_sums = np.where(row_sums > 0, row_sums, 1.0)
                out.append(p / row_sums)
            return out
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        return proba / row_sums


def build_sklearn_random_forest(
    parsed_rf: ParsedFastRandomForest,
    *,
    use_string_classes: bool = False,
    pure_sklearn: bool = False,
    n_jobs: int | None = None,
) -> RandomForestClassifier:
    """Construct a fitted `sklearn.ensemble.RandomForestClassifier` from a ParsedFastRandomForest.

    Parameters
    ----------
    parsed_rf : ParsedFastRandomForest
        Parsed Weka FastRandomForest representation.
    use_string_classes : bool, default=False
        If False (default), `rf.classes_` is `np.arange(n_classes, dtype=np.int64)` so
        `rf.predict(X)` returns integer class indices matching Labkit segmentation masks.
        If True, `rf.classes_` uses the string class names (e.g. `['background', 'foreground']`).
    pure_sklearn : bool, default=False
        If False (default), returns a `LabkitRandomForestClassifier` (a subclass of
        `RandomForestClassifier`) that preserves FastRandomForest's exact leaf weights
        and normalizes summed forest votes to match Labkit's probability maps to ~1e-7.
        If True, returns an unsubclassed `sklearn.ensemble.RandomForestClassifier` with
        per-leaf normalized probabilities (useful if unpickling without `labkit_sklearn`).
    n_jobs : int or None, default=None
        Number of parallel jobs configured on the returned `RandomForestClassifier`.

    Returns
    -------
    RandomForestClassifier
        A fitted scikit-learn RandomForestClassifier supporting `.predict()`,
        `.predict_proba()`, and `pickle` / `joblib` serialization. Also exposes metadata
        attributes `labkit_class_names_` and `labkit_feature_names_`.
    """
    n_features = parsed_rf.n_features
    n_classes = parsed_rf.n_classes
    n_trees = len(parsed_rf.trees)
    if n_features <= 0:
        raise ValueError(f"n_features must be >= 1, got {n_features}")
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")

    classes = (
        np.asarray(parsed_rf.class_names)
        if use_string_classes
        else np.arange(n_classes, dtype=np.int64)
    )

    # Fit a minimal 1-tree template RandomForestClassifier so all sklearn internal
    # fitted attributes and Cython node dtypes match the installed scikit-learn version.
    X_dummy = np.zeros((n_classes, n_features), dtype=np.float32)
    for c in range(n_classes):
        X_dummy[c, 0] = float(c)
    y_dummy = classes.copy()

    rf_cls = RandomForestClassifier if pure_sklearn else LabkitRandomForestClassifier
    rf = rf_cls(
        n_estimators=1,
        max_depth=parsed_rf.max_depth_setting if parsed_rf.max_depth_setting > 0 else None,
        random_state=parsed_rf.random_seed,
        n_jobs=n_jobs,
    )
    rf.fit(X_dummy, y_dummy)
    rf.n_estimators = n_trees

    template_dt: DecisionTreeClassifier = rf.estimators_[0]
    nodes_dtype = template_dt.tree_.__getstate__()["nodes"].dtype
    n_classes_arr = np.array([n_classes], dtype=np.intp)

    # Check if older scikit-learn (<1.4) normalizes per-tree inside DecisionTreeClassifier.predict_proba.
    # In sklearn >=1.4, DecisionTreeClassifier.predict_proba returns raw `tree_.predict(X)` values directly,
    # allowing LabkitRandomForestClassifier to preserve non-unit leaf weights when pure_sklearn=False.
    estimators: list[DecisionTreeClassifier] = []
    for tree_data in parsed_rf.trees:
        dt = copy.copy(template_dt)
        tree_obj = Tree(n_features, n_classes_arr, 1)
        state = _build_tree_state(
            tree_data,
            n_classes,
            nodes_dtype,
            normalize_leaf_probs=pure_sklearn,
        )
        tree_obj.__setstate__(state)
        dt.tree_ = tree_obj
        dt.max_depth = state["max_depth"]
        estimators.append(dt)

    rf.estimators_ = estimators
    # Attach Labkit metadata without setting `feature_names_in_` so passing NumPy
    # arrays to `rf.predict(X)` does not trigger sklearn DataFrame UserWarnings.
    rf.labkit_class_names_ = list(parsed_rf.class_names)
    rf.labkit_feature_names_ = list(parsed_rf.feature_names)
    return rf


def convert_classifier_to_sklearn(
    classifier_source: str | Path | dict[str, Any],
    *,
    use_string_classes: bool = False,
    pure_sklearn: bool = False,
    n_jobs: int | None = None,
) -> RandomForestClassifier:
    """Load a Labkit `.classifier` file (or parsed JSON dict) and return a fitted sklearn RandomForestClassifier."""
    if isinstance(classifier_source, dict):
        data = classifier_source
    else:
        path = Path(classifier_source)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

    if "classifier" not in data:
        raise KeyError("Missing 'classifier' key in Labkit classifier JSON.")
    class_names = data.get("classNames")
    parsed = parse_fast_random_forest(data["classifier"], class_names_override=class_names)
    return build_sklearn_random_forest(
        parsed,
        use_string_classes=use_string_classes,
        pure_sklearn=pure_sklearn,
        n_jobs=n_jobs,
    )
