"""Evaluation metrics: classification, calibration, selective prediction, retrieval quality, cluster bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from rca.config import CAUSE_TO_FAMILY_IDX, N_CAUSES

FAM = np.array(CAUSE_TO_FAMILY_IDX)


def classification(proba: np.ndarray, y: np.ndarray) -> dict[str, float]:
    top = proba.argmax(1)
    top3 = np.argsort(-proba, axis=1)[:, :3]
    return {"acc": float((top == y).mean()),
            "macro_f1": float(f1_score(y, top, average="macro", labels=np.unique(y), zero_division=0)),
            "family_acc": float((FAM[top] == FAM[y]).mean()),
            "top3": float((top3 == y[:, None]).any(1).mean())}


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def brier(proba: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(N_CAUSES)[y]
    return float(((proba - onehot) ** 2).sum(1).mean())


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(proba[np.arange(len(y)), y] + 1e-6).mean())


def reliability(conf: np.ndarray, correct: np.ndarray, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return [(float(conf[idx == b].mean()), float(correct[idx == b].mean()), int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Selective prediction: accuracy among the `coverage` fraction of most-confident diagnoses."""
    order = np.argsort(-conf, kind="stable")
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    return np.arange(1, len(conf) + 1) / len(conf), acc


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better); risk = 1 - selective accuracy."""
    _, acc = risk_coverage(conf, correct)
    return float((1 - acc).mean())


def retrieval_quality(nn_cause: np.ndarray, y: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    """nn_cause: (N, K) causes of retrieved cases, best first. P@k at cause / family level and graded nDCG@k
    (relevance 2 = same cause, 1 = same family, 0 = otherwise)."""
    out = {}
    same = nn_cause == y[:, None]
    fam = FAM[nn_cause] == FAM[y][:, None]
    rel = 2 * same + (fam & ~same)
    for k in ks:
        k = min(k, nn_cause.shape[1])
        out[f"P@{k}_cause"] = float(same[:, :k].mean())
        out[f"P@{k}_family"] = float(fam[:, :k].mean())
        disc = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = (rel[:, :k] * disc).sum(1)
        idcg = (2.0 * disc).sum()  # ideal ranking: k cases all of the right cause
        out[f"nDCG@{k}"] = float((dcg / idcg).mean())
    return out


def pooled_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s, l = scores.ravel(), labels.ravel().astype(int)
    return float(roc_auc_score(l, s)) if 0 < l.sum() < len(l) else float("nan")


def per_query_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    vals = [roc_auc_score(l, s) for s, l in zip(scores, labels.astype(int)) if 0 < l.sum() < len(l)]
    return float(np.mean(vals)) if vals else float("nan")


def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Mean of `values` with a percentile CI from resampling whole episodes (windows within an episode are not independent)."""
    ug, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=values.astype(float))
    c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ug), size=(n, len(ug)))
    est = s[draws].sum(1) / c[draws].sum(1)
    return float(values.mean()), float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean difference a-b with a cluster-bootstrap CI and the share of resamples where a <= b."""
    ug, inv = np.unique(groups, return_inverse=True)
    d = a.astype(float) - b.astype(float)
    s, c = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ug), size=(n, len(ug)))
    est = s[draws].sum(1) / c[draws].sum(1)
    return float(d.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975)), float((est <= 0).mean())
