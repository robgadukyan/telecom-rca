"""Grounded explanation + remediation. Every sentence is assembled from computed evidence (retrieved cases, KPI
deviations, alarm tokens, contradiction checks) and the resolution text of the supporting incident tickets; nothing
is generated freely, so each claim can be traced to a case or a number."""
from __future__ import annotations

import numpy as np

from rca.config import CHANNELS, FAMILY_OF, NUMERIC_CHANNELS, ROOT_CAUSES, SHORT
from rca.reasoning.attribution import N_NUM, occlusion_attribution, signature_attribution
from rca.reasoning.pipeline import RGRCA, Prediction
from rca.reasoning.reader import ABN

HIGH, MEDIUM = 0.70, 0.40   # calibrated-confidence bands for operator action


def action_for(conf: float) -> str:
    if conf >= HIGH:
        return "act"
    return "review" if conf >= MEDIUM else "escalate"


def sigma_of(dev: float) -> float:
    """Signed deviations are sign*log1p(|z|) of the context-normal z-score; invert to a z-score."""
    return float(np.sign(dev) * np.expm1(abs(dev)))


def describe_channel(ch: str, dev: float) -> str:
    z = sigma_of(dev)
    return f"{ch} {z:+.0f}\u03c3" if abs(z) >= 10 else f"{ch} {z:+.1f}\u03c3"


def diagnose_rows(model: RGRCA, rows: np.ndarray, pred: Prediction | None = None, occlusion: bool = False,
                  top_k: int = 5, queries_known: bool = True) -> list[dict]:
    bank, mem = model.bank, model.mem
    pred = pred or model.predict_rows(rows)
    attr = signature_attribution(pred, mem)
    occ = occlusion_attribution(model, rows, pred) if occlusion else None
    return [explain_one(model, pred, attr, i, rows[i], None if occ is None else occ[i], top_k, queries_known)
            for i in range(len(rows))]


def explain_one(model: RGRCA, pred: Prediction, attr: dict, i: int, row: int, occ: np.ndarray | None,
                top_k: int = 5, queries_known: bool = True) -> dict:
    bank, mem, ev = model.bank, model.mem, pred.ev
    meta = bank.meta.iloc[row]
    order = np.argsort(-pred.proba[i])
    top, alt = int(order[0]), int(order[1])
    conf = float(pred.conf[i])
    views = bank.views
    q = ev.q_sig[i]

    # --- retrieved cases (grounding evidence) ---
    nbrs = []
    for j, s in zip(ev.nn_idx[i][:top_k], ev.nn_sim[i][:top_k]):
        r = int(mem.rows[j])
        m = bank.meta.iloc[r]
        nbrs.append({"row": r, "uid": int(m.uid), "episode": int(m.episode), "cause": ROOT_CAUSES[mem.y[j]],
                     "short": SHORT[ROOT_CAUSES[mem.y[j]]], "similarity": float(s), "zone": m.zone,
                     "application": m.application, "supports_top": bool(mem.y[j] == top)})
    k = ev.nn_idx.shape[1]
    n_support = int((mem.y[ev.nn_idx[i]] == top).sum())
    best = next((n for n in nbrs if n["supports_top"]), None)

    # --- channels ---
    imp, llr, contra = attr["implicated"][i], attr["llr"][i], attr["contradicts"][i]
    channels = []
    for c, ch in enumerate(CHANNELS):
        channels.append({"channel": ch, "deviation": float(q[c]), "sigma": sigma_of(float(q[c])),
                         "implicated": float(imp[c]), "llr": float(llr[c]), "contradicts": float(contra[c]),
                         "expected_deviation": float(attr["proto_top"][i][c]),
                         "occlusion": None if occ is None else float(occ[c])})
    num = [c for c in channels[:N_NUM]]
    ranked = sorted(num, key=lambda c: -c["implicated"])
    key = [c for c in ranked if c["implicated"] > 0.45][:4] or ranked[:2]
    counter = sorted((c for c in num if c["contradicts"] > 0.35), key=lambda c: -c["contradicts"])[:3]
    sep = sorted((c for c in num if c["llr"] < -0.4), key=lambda c: c["llr"])[:2]   # channels that favour the runner-up

    # --- explanation text ---
    cause, alt_cause = ROOT_CAUSES[top], ROOT_CAUSES[alt]
    ticket = bank.tickets.get(cause, {})
    parts = [f"Most likely root cause: {cause} ({FAMILY_OF[cause]}), calibrated confidence {conf:.0%}."]
    ref = f"{n_support} of the {k} closest resolved incidents share this cause"
    if best:
        ref += f"; the closest ({best['zone']}, {best['application']}, similarity {best['similarity']:.2f}) is incident #{best['uid']}"
    parts.append(ref + ".")
    if key:
        parts.append("Key KPI evidence, consistent with those cases (deviation from this context's normal): " + "; ".join(describe_channel(c["channel"], c["deviation"]) for c in key) + ".")
    if views.alarms[row]:
        parts.append("Alarms raised: " + ", ".join(views.alarms[row][:6]) + ".")
    if counter:
        parts.append("Counter-evidence: supporting cases show " + ", ".join(c["channel"] for c in counter) +
                     " abnormal but it looks normal here.")
    margin = float(pred.proba[i, top] - pred.proba[i, alt])
    alt_txt = f"Runner-up: {alt_cause} ({pred.proba[i, alt]:.0%})"
    if sep:
        alt_txt += "; " + ", ".join(c["channel"] for c in sep) + " point toward it"
    parts.append(alt_txt + ".")
    act = action_for(conf)
    if act == "escalate":
        parts.append(f"Confidence is low: escalate to an engineer with both candidates ({SHORT[cause]} / {SHORT[alt_cause]}).")
    elif act == "review":
        parts.append("Confidence is moderate: verify the key KPIs above before applying the fix.")
    if ticket.get("Resolution"):
        parts.append("Suggested remediation (from the supporting cases' resolution tickets): " + ticket["Resolution"])

    out = {
        "row": int(row), "uid": int(meta.uid), "episode": int(meta.episode),
        "context": {"zone": meta.zone, "application": meta.application, "mobility": meta.mobility,
                    "congestion": meta.congestion, "scenario": meta.scenario},
        "truth": ROOT_CAUSES[bank.y[row]] if queries_known else None,
        "hypotheses": [{"cause": ROOT_CAUSES[int(h)], "short": SHORT[ROOT_CAUSES[int(h)]],
                        "family": FAMILY_OF[ROOT_CAUSES[int(h)]], "p": float(pred.proba[i, h]),
                        "vote": float(pred.vote[i, h]), "max_similarity": float(ev.feats[i, h, 1]),
                        "contradiction": float(ev.feats[i, h, 6])} for h in order[:top_k]],
        "confidence": conf, "action": act, "margin": margin,
        "neighbors": nbrs, "channels": channels, "alarms": views.alarms[row],
        "key_channels": [c["channel"] for c in key], "counter_evidence": [c["channel"] for c in counter],
        "remediation": {"issue": ticket.get("Issue"), "symptoms": ticket.get("Symptoms"),
                        "root_cause": ticket.get("Root Cause"), "resolution": ticket.get("Resolution")},
        "explanation": " ".join(parts),
    }
    return out
