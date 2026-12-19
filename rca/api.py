"""FastAPI service for held-out TelecomTS cases and custom KPI-window inference."""
from __future__ import annotations

import math
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from rca.config import CHANNELS, N_CAUSES, NUMERIC_CHANNELS, RESULTS_DIR, ROOT, ROOT_CAUSES
from rca.data.bank import compute_views
from rca.reasoning.attribution import signature_attribution
from rca.reasoning.explain import action_for, sigma_of

PUBLIC_DIR = ROOT / "public"
DEFAULT_ARTIFACT = Path(os.environ.get("RCA_ARTIFACT", RESULTS_DIR / "demo_model.pkl"))

app = FastAPI(
    title="Retrieval-Grounded Telecom RCA",
    description="Leakage-safe, retrieval-grounded root-cause analysis over TelecomTS KPI windows.",
    version="0.1.0",
)
app.state.bundle = None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    return value


def _load_bundle() -> dict:
    bundle = app.state.bundle
    if bundle is not None:
        return bundle
    if not DEFAULT_ARTIFACT.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"No trained demo model at {DEFAULT_ARTIFACT}. Train one with "
                   "`python -m rca.train_demo --fold lozo_A`.",
        )
    with DEFAULT_ARTIFACT.open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle.get("format_version") != 1 or "model" not in bundle or "demo_uids" not in bundle:
        raise RuntimeError(f"Unsupported or incomplete model artifact: {DEFAULT_ARTIFACT}")
    app.state.bundle = bundle
    return bundle


def _window_from_payload(payload: dict) -> np.ndarray:
    raw = payload.get("window")
    if isinstance(raw, dict):
        missing = [channel for channel in CHANNELS if channel not in raw]
        extra = sorted(set(raw) - set(CHANNELS))
        if missing or extra:
            raise HTTPException(status_code=422, detail={"missing_channels": missing, "unknown_channels": extra})
        try:
            window = np.stack([np.asarray(raw[channel], dtype=np.float32) for channel in CHANNELS], axis=1)
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"Invalid per-channel series: {error}") from error
    else:
        try:
            window = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"Invalid KPI window: {error}") from error
    if window.shape != (128, len(CHANNELS)):
        raise HTTPException(
            status_code=422,
            detail=f"`window` must have shape (128, {len(CHANNELS)}) in this channel order: {CHANNELS}",
        )
    if not np.isfinite(window).all():
        raise HTTPException(status_code=422, detail="`window` must contain only finite numbers")
    return window


def _inference_views(model, window: np.ndarray, payload: dict):
    context = payload.get("context", {})
    if context is None:
        context = {}
    if not isinstance(context, dict):
        raise HTTPException(status_code=422, detail="`context` must be an object")
    description = payload.get("description", "")
    if not isinstance(description, str):
        raise HTTPException(status_code=422, detail="`description` must be text")
    metadata = pd.DataFrame([{
        "zone": context.get("zone"),
        "application": context.get("application", "File"),
        "mobility": context.get("mobility", "No"),
        "congestion": context.get("congestion", "No"),
        "description": description[:2000],
        "anomaly_start": 0,
        "anomaly_end": 127,
    }])
    return compute_views(model.bank.fz, model.bank.te, window[None], metadata)


def _analysis(model, views) -> dict:
    prediction = model.predict(views)
    attribution = signature_attribution(prediction, model.mem)
    order = np.argsort(-prediction.proba[0])
    top = int(order[0])
    ev = prediction.ev
    k = ev.nn_idx.shape[1]
    neighbors = []
    for memory_idx, similarity in zip(ev.nn_idx[0][:5], ev.nn_sim[0][:5]):
        case_row = int(model.mem.rows[memory_idx])
        case = model.bank.meta.iloc[case_row]
        cause = model.bank.y[case_row]
        neighbors.append({
            "uid": int(case.uid),
            "cause": ROOT_CAUSES[int(cause)],
            "similarity": float(similarity),
            "zone": case.zone,
            "application": case.application,
            "description": case.description,
        })

    channels = []
    for index, name in enumerate(CHANNELS):
        channels.append({
            "channel": name,
            "deviation": float(ev.q_sig[0, index]),
            "sigma": sigma_of(float(ev.q_sig[0, index])),
            "implicated": float(attribution["implicated"][0, index]),
            "contrast": float(attribution["llr"][0, index]),
            "contradicts": float(attribution["contradicts"][0, index]),
        })
    numeric = channels[:len(NUMERIC_CHANNELS)]
    key_channels = sorted(numeric, key=lambda item: item["implicated"], reverse=True)[:4]

    cause = ROOT_CAUSES[top]
    ticket = model.bank.tickets.get(cause, {})
    support = sum(int(model.mem.y[idx] == top) for idx in ev.nn_idx[0])
    confidence = float(prediction.conf[0])
    explanation = (
        f"Most likely cause: {cause} (model probability {prediction.proba[0, top]:.0%}; "
        f"calibrated confidence {confidence:.0%}). "
        f"{support} of the {k} closest retrieved cases have this cause. "
        "Highest-attribution KPIs (deviation from context-normal): "
        + ", ".join(f"{item['channel']} {item['sigma']:+.1f}σ" for item in key_channels)
        + "."
    )
    if ticket.get("Resolution"):
        explanation += " Suggested next step from incident tickets: " + ticket["Resolution"]

    hypotheses = [{
        "cause": ROOT_CAUSES[int(index)],
        "probability": float(prediction.proba[0, index]),
        "retrieval_vote": float(prediction.vote[0, index]),
    } for index in order[:5]]
    return _json_safe({
        "hypotheses": hypotheses,
        "confidence": confidence,
        "action": action_for(confidence),
        "explanation": explanation,
        "key_channels": key_channels,
        "channels": channels,
        "retrieved_cases": neighbors,
        "remediation": {
            "issue": ticket.get("Issue"),
            "symptoms": ticket.get("Symptoms"),
            "root_cause": ticket.get("Root Cause"),
            "resolution": ticket.get("Resolution"),
        },
        "retrieval_text_weight": float(1.0 - model.alpha),
    })


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PUBLIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/styles.css", include_in_schema=False)
def styles():
    return FileResponse(PUBLIC_DIR / "styles.css", media_type="text/css", headers={"Cache-Control": "no-store"})


@app.get("/app.js", include_in_schema=False)
def script():
    return FileResponse(PUBLIC_DIR / "app.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    bundle = app.state.bundle
    result: dict[str, Any] = {
        "status": "ready" if app.state.bundle is not None or DEFAULT_ARTIFACT.is_file() else "training_required",
        "artifact": str(DEFAULT_ARTIFACT),
    }
    if bundle is not None:
        result["fold"] = bundle["fold"]
        # Derived from the model so artifacts saved with the earlier mislabeled value report correctly.
        result["training"] = {**bundle.get("training", {}),
                              "retrieval_text_weight": float(1.0 - bundle["model"].alpha)}
    return result


@app.get("/api/schema")
def schema():
    return {
        "window_shape": [128, len(CHANNELS)],
        "channels": CHANNELS,
        "numeric_channels": NUMERIC_CHANNELS,
        "root_causes": ROOT_CAUSES,
        "context_fields": ["zone", "application", "mobility", "congestion"],
        "description": "Optional operator notes; maximum 2000 characters.",
        "hypothesis_count": N_CAUSES,
    }


@app.get("/api/demo/cases")
def demo_cases(limit: int = Query(default=30, ge=1, le=100), offset: int = Query(default=0, ge=0)):
    bundle = _load_bundle()
    bank = bundle["model"].bank
    uids = bundle["demo_uids"]
    items = []
    for uid in uids[offset:offset + limit]:
        row = bank.uid_to_row[int(uid)]
        meta = bank.meta.iloc[row]
        items.append({
            "uid": int(uid),
            "zone": meta.zone,
            "application": meta.application,
            "start_time": meta.start_time,
        })
    return _json_safe({"items": items, "total": len(uids), "fold": bundle["fold"]})


@app.get("/api/demo/cases/{uid}")
def demo_case(uid: int):
    bundle = _load_bundle()
    if uid not in set(bundle["demo_uids"]):
        raise HTTPException(status_code=404, detail="Case is not part of this held-out demo fold")
    model = bundle["model"]
    row = model.bank.uid_to_row[uid]
    meta = model.bank.meta.iloc[row]
    window = model.bank.windows[row]
    views = model.bank.views.take([row])
    series_channels = ["RSRP", "DL_BLER", "UL_SNR", "PRB_Utilization_DL", "DL_NumberOfPackets"]
    indices = [CHANNELS.index(name) for name in series_channels]
    return _json_safe({
        "uid": uid,
        "context": {
            "zone": meta.zone,
            "application": meta.application,
            "mobility": meta.mobility,
            "congestion": meta.congestion,
        },
        "description": meta.description,
        "window": window.tolist(),
        "chart": {name: window[:, index].tolist() for name, index in zip(series_channels, indices)},
        "chart_channels": series_channels,
        "analysis": _analysis(model, views),
    })


@app.post("/api/analyze")
def analyze(payload: dict):
    bundle = _load_bundle()
    window = _window_from_payload(payload)
    views = _inference_views(bundle["model"], window, payload)
    result = _analysis(bundle["model"], views)
    chart_channels = ["RSRP", "DL_BLER", "UL_SNR", "PRB_Utilization_DL", "DL_NumberOfPackets"]
    chart = {name: window[:, CHANNELS.index(name)].tolist() for name in chart_channels}
    return _json_safe({"analysis": result, "chart": chart, "chart_channels": chart_channels})
