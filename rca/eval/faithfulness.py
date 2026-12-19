"""Faithfulness of channel attributions: do the KPIs we point at actually drive the diagnosis?

* Deletion: neutralise the k top-ranked KPIs (set to their normal level) and re-run the full pipeline; a faithful
  ranking makes the originally-predicted cause lose probability faster than random or reversed rankings.
* Insertion: keep only the k top-ranked KPIs (all others neutralised); a faithful ranking recovers the original
  prediction quickly.
* Plausibility: AUROC of the ranking against the benchmark's labelled `affected_kpis`.
"""
from __future__ import annotations

import numpy as np

from rca.config import N_CH
from rca.eval.metrics import per_query_auroc, pooled_auroc
from rca.reasoning.attribution import N_NUM, mask_top_channels
from rca.reasoning.pipeline import RGRCA, Prediction

KS = (1, 2, 3, 5, 8)


def curves(model: RGRCA, rows: np.ndarray, base: Prediction, scores: np.ndarray, ks=KS, keep: bool = False) -> dict[str, np.ndarray]:
    """Mean P(original top cause) and accuracy-vs-original-label retention after deleting/keeping the top-k KPIs."""
    r, top = np.arange(len(rows)), base.top
    p, same = [], []
    for k in ks:
        pr = model.predict(model.bank.neutralized_views(rows, mask_top_channels(scores, k, keep=keep)))
        p.append(pr.proba[r, top].mean())
        same.append((pr.top == top).mean())
    return {"p_top": np.array(p), "kept_pred": np.array(same)}


def faithfulness(model: RGRCA, rows: np.ndarray, base: Prediction, orderings: dict[str, np.ndarray], seed: int = 0,
                 n_random: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {"ks": list(KS), "p0": float(base.proba[np.arange(len(rows)), base.top].mean())}
    orderings = dict(orderings)
    for name, sc in list(orderings.items()):
        orderings[f"{name} (reversed)"] = -sc if name in ("occlusion", "implicated") else None
    orderings = {k: v for k, v in orderings.items() if v is not None}
    for name, sc in orderings.items():
        out[name] = {"deletion": curves(model, rows, base, sc), "insertion": curves(model, rows, base, sc, keep=True)}
    acc = {"deletion": [], "insertion": []}
    for _ in range(n_random):
        sc = rng.random((len(rows), N_CH))
        acc["deletion"].append(curves(model, rows, base, sc))
        acc["insertion"].append(curves(model, rows, base, sc, keep=True))
    out["random"] = {m: {k: np.mean([c[k] for c in v], axis=0) for k in v[0]} for m, v in acc.items()}
    return out


def plausibility(scores: dict[str, np.ndarray], affected: np.ndarray) -> dict[str, dict[str, float]]:
    """Agreement with the benchmark's affected-KPI annotation, on numeric channels only."""
    lab = affected[:, :N_NUM]
    return {k: {"pooled_auroc": pooled_auroc(v[:, :N_NUM], lab), "per_query_auroc": per_query_auroc(v[:, :N_NUM], lab)}
            for k, v in scores.items()}
