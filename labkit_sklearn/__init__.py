"""Convert and run Fiji Labkit (.classifier) models in Python with scikit-learn."""

from .features import GlobalSettingsConfig, LabkitFeatureExtractor
from .gpu_features import extract_features_gpu
from .gpu_rf import GpuRandomForestEngine
from .model import (
    LabkitClassifier,
    LabkitModel,
    load_feature_extractor,
    load_labkit_model,
    save_as_sklearn,
)
from .rf_converter import (
    LabkitRandomForestClassifier,
    ParsedFastRandomForest,
    TreeNodeData,
    build_sklearn_random_forest,
    convert_classifier_to_sklearn,
    parse_fast_random_forest,
)

convert_classifier = convert_classifier_to_sklearn

__all__ = [
    "GlobalSettingsConfig",
    "GpuRandomForestEngine",
    "LabkitClassifier",
    "LabkitFeatureExtractor",
    "LabkitModel",
    "LabkitRandomForestClassifier",
    "ParsedFastRandomForest",
    "TreeNodeData",
    "build_sklearn_random_forest",
    "convert_classifier",
    "convert_classifier_to_sklearn",
    "extract_features_gpu",
    "load_feature_extractor",
    "load_labkit_model",
    "parse_fast_random_forest",
    "save_as_sklearn",
]

__version__ = "0.1.0"
