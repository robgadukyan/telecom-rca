"""Text modality: rule-based alarms from KPI deviations + a label-free LSA text encoder.

Alarms are generated from deviation-from-normal descriptors only (no anomaly labels), mimicking the
threshold alarms an operator's observability stack would raise for a new incident.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from rca.config import CHANNELS
from rca.features import Featurizer

D = {n: i for i, n in enumerate(Featurizer.DESC)}
LEVEL_THR = 1.5      # |compressed deviation| ~ 3.5 sigma of normal variability
SPREAD_THR = 1.2     # std more than ~3.3x its normal value
TREND_THR = 1.0


def alarms_for(desc: np.ndarray) -> list[list[str]]:
    """desc: (N, C, D) descriptors -> alarm tokens per window, e.g. 'UL_BLER_HIGH'."""
    out: list[list[str]] = []
    for w in desc:
        toks = []
        for ci, ch in enumerate(CHANNELS):
            if ch.endswith("_Protocol"):
                continue
            dev, spread = w[ci, D["dev"]], w[ci, D["spread"]]
            late_minus_early = w[ci, D["dev_t3"]] - w[ci, D["dev_t1"]]
            if dev >= LEVEL_THR:
                toks.append(f"{ch}_HIGH")
            elif dev <= -LEVEL_THR:
                toks.append(f"{ch}_LOW")
            if spread >= SPREAD_THR:
                toks.append(f"{ch}_VOLATILE")
            if late_minus_early >= TREND_THR:
                toks.append(f"{ch}_RISING")
            elif late_minus_early <= -TREND_THR:
                toks.append(f"{ch}_FALLING")
        out.append(toks)
    return out


def case_text(description: str, alarms: list[str]) -> str:
    return description + " " + " ".join(alarms)


class TextEncoder:
    """TF-IDF -> LSA, L2-normalised. Fitted on unlabeled texts only."""

    def __init__(self, dim: int = 64) -> None:
        self.vec = TfidfVectorizer(token_pattern=r"[A-Za-z_]{3,}", ngram_range=(1, 2), min_df=3,
                                   sublinear_tf=True, max_features=20000)
        self.svd = TruncatedSVD(dim, random_state=0)
        self.dim = dim

    def fit(self, texts: list[str]) -> "TextEncoder":
        self.svd.fit(self.vec.fit_transform(texts))
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        z = self.svd.transform(self.vec.transform(texts))
        return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
