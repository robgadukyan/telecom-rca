"""Channel-level attribution for a diagnosis.

Two complementary attributions, both grounded in the retrieved cases:

* signature attribution (cheap, per-query, no model re-run):
    implicated[c]   KPI c is abnormal in the incident AND consistent with how the supporting cases show it
    llr[c]          channel-wise log-likelihood-ratio favouring the top hypothesis over the runner-up
    contradicts[c]  KPI c is abnormal in the supporting cases but looks normal in the incident (counter-evidence)
* occlusion attribution (faithful by construction): drop in the top hypothesis' probability when KPI c is
  replaced by its normal level and the full pipeline (featurise -> retrieve -> read) is re-run.
"""
from __future__ import annotations

import numpy as np

from rca.config import N_CH, NUMERIC_CHANNELS
from rca.reasoning.pipeline import RGRCA, Prediction
from rca.reasoning.reader import ABN
from rca.retrieval.index import Memory

N_NUM = len(NUMERIC_CHANNELS)  # protocol channels are excluded from attribution rankings


def signature_attribution(pred: Prediction, mem: Memory) -> dict[str, np.ndarray]:
    ev, r = pred.ev, np.arange(len(pred.proba))
    order = np.argsort(-pred.proba, axis=1)
    top, alt = order[:, 0], order[:, 1]
    q = ev.q_sig
    p_top, p_alt = ev.proto_sig[r, top], ev.proto_sig[r, alt]
    sd_top = mem.sig[ev.proto_idx[r, top]].std(1)
    sd_alt = mem.sig[ev.proto_idx[r, alt]].std(1)
    a_q = np.minimum(np.abs(q) / ABN, 1.0)
    a_top, a_alt = np.minimum(np.abs(p_top) / ABN, 1.0), np.minimum(np.abs(p_alt) / ABN, 1.0)
    z_top = (q - p_top) / (sd_top + 0.5)
    z_alt = (q - p_alt) / (sd_alt + 0.5)
    weight = np.maximum.reduce([a_q, a_top, a_alt])
    return {
        "implicated": a_q * np.exp(-0.5 * z_top ** 2),
        "llr": 0.5 * (z_alt ** 2 - z_top ** 2) * weight,
        "contradicts": np.clip(a_top - a_q, 0, None) * (1 - np.exp(-0.5 * z_top ** 2)),
        "magnitude": a_q,
        "z_top": z_top,
        "proto_top": p_top,
    }


def occlusion_attribution(model: RGRCA, rows: np.ndarray, base: Prediction | None = None) -> np.ndarray:
    """(N, C) drop in P(top hypothesis) when each KPI is individually neutralised and the pipeline re-run."""
    base = base or model.predict_rows(rows)
    r, top = np.arange(len(rows)), base.top
    p0 = base.proba[r, top]
    out = np.zeros((len(rows), N_CH))
    for c in range(N_NUM):
        mask = np.zeros((len(rows), N_CH), dtype=bool)
        mask[:, c] = True
        out[:, c] = p0 - model.predict(model.bank.neutralized_views(rows, mask)).proba[r, top]
    return out


def mask_top_channels(scores: np.ndarray, k: int, keep: bool = False) -> np.ndarray:
    """Boolean (N, C) mask of channels to neutralise: the top-k by score (deletion) or all but top-k (insertion)."""
    s = scores[:, :N_NUM]
    rank = np.argsort(-s, axis=1)[:, :k]
    sel = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(sel[:, :N_NUM], rank, True, axis=1)
    if keep:
        full = np.ones_like(sel)
        full[:, N_NUM:] = False        # protocol channels are never neutralised
        return full & ~sel
    return sel
