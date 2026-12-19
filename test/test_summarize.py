import numpy as np
import pandas as pd

from rca.eval.metrics import classification
from rca.eval.summarize import _report, aggregate


def test_aggregation_keeps_protocols_separate():
    fold_metrics = pd.DataFrame([
        {"fold": "cv0", "protocol": "cv", "method": "M", "metric": "macro_f1", "value": 0.6},
        {"fold": "cv1", "protocol": "cv", "method": "M", "metric": "macro_f1", "value": 0.8},
        {"fold": "cv0", "protocol": "cv", "method": "M", "metric": "acc", "value": 1.0},
        {"fold": "cv1", "protocol": "cv", "method": "M", "metric": "acc", "value": 0.5},
        {"fold": "lozo_A", "protocol": "lozo", "method": "M", "metric": "macro_f1", "value": 0.3},
        {"fold": "lozo_A", "protocol": "lozo", "method": "M", "metric": "acc", "value": 0.5},
    ])
    raw = {
        "cv0": {"y": np.array([0, 1]), "episode": np.array([1, 2]), "methods": {"M": {"proba": np.eye(11)[[0, 1]]}}},
        "cv1": {"y": np.array([0, 1]), "episode": np.array([3, 4]), "methods": {"M": {"proba": np.eye(11)[[0, 0]]}}},
        "lozo_A": {"y": np.array([0, 1]), "episode": np.array([5, 6]), "methods": {"M": {"proba": np.eye(11)[[0, 0]]}}},
    }
    summary = aggregate(fold_metrics, raw)
    assert set(summary.protocol) == {"cv", "lozo"}
    cv = summary[(summary.protocol == "cv") & (summary.metric == "macro_f1")].iloc[0]
    assert cv["mean"] == 0.7
    assert cv["folds"] == 2
    acc = summary[(summary.protocol == "cv") & (summary.metric == "acc")].iloc[0]
    assert acc["ci95_low"] <= acc["ci95_high"]


def test_classification_metrics_handle_present_classes():
    result = classification(np.eye(11)[[0, 1]], np.array([0, 1]))
    assert result["acc"] == 1
    assert result["macro_f1"] == 1


def test_report_compares_proposed_method_with_baselines():
    fold_metrics = pd.DataFrame([
        {"fold": "cv0", "protocol": "cv", "method": "RG-RCA (full)", "metric": "macro_f1", "value": 0.6},
        {"fold": "cv0", "protocol": "cv", "method": "Baseline", "metric": "macro_f1", "value": 0.7},
    ])
    raw = {"cv0": {"y": np.array([0]), "episode": np.array([1]), "methods": {}}}
    summary = pd.DataFrame([
        {"protocol": "cv", "method": "RG-RCA (full)", "metric": "macro_f1", "mean": 0.6, "std": 0.0, "folds": 1},
        {"protocol": "cv", "method": "Baseline", "metric": "macro_f1", "mean": 0.7, "std": 0.0, "folds": 1},
    ])
    assert "do not establish a classification advantage" in _report(summary, fold_metrics, raw)
