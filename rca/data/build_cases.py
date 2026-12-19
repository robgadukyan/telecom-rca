"""Parse TelecomTS chunked.jsonl files into a structured case base.

Outputs (in data/processed):
  windows.npy   float32 (N, 128, 18)  raw (un-normalised, absolute-scale) KPI windows
  meta.parquet  one row per window: scenario labels, anomaly annotations, ticket, episode id
  tickets.json  parsed troubleshooting tickets (one per root cause)
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rca.config import (CATEGORICAL_CHANNELS, CHANNELS, NUMERIC_CHANNELS, PROC_DIR, PROTOCOL_CODE,
                        RAW_DIR, WINDOW)

SECTIONS = ["Issue", "Symptoms", "Root Cause", "Resolution"]
_SEC_RE = re.compile(
    r"\*\*(Issue|Symptoms|Root Cause|Resolution):\*\*\s*(.*?)"
    r"(?=(?:\n|\s)-?\s*\*\*(?:Issue|Symptoms|Root Cause|Resolution):\*\*|\Z)",
    re.S,
)


def parse_ticket(text: str) -> dict[str, str]:
    out = {name: "" for name in SECTIONS}
    for name, body in _SEC_RE.findall(text or ""):
        out[name] = " ".join(body.replace("\n", " ").replace("- ", " ").split()).strip()
    return out


def window_array(kpis: dict) -> np.ndarray:
    cols = [np.asarray(kpis[ch], dtype=np.float32) for ch in NUMERIC_CHANNELS]
    cols += [np.asarray([PROTOCOL_CODE.get(v, 0) for v in kpis[ch]], dtype=np.float32) for ch in CATEGORICAL_CHANNELS]
    arr = np.stack(cols, axis=1)
    assert arr.shape == (WINDOW, len(CHANNELS)), arr.shape
    return arr


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def scenario_key(path: Path) -> tuple[str, str, str]:
    """(kind, scenario, application) from the folder layout."""
    rel = path.relative_to(RAW_DIR).parts[:-2]  # drop processed/chunked.jsonl
    kind, app = rel[0], rel[-1]
    scenario = "/".join(rel[:-1])
    return kind, scenario, "YouTube" if app.lower() == "youtube" else app


def assign_episodes(meta: pd.DataFrame) -> pd.Series:
    """Windows of one anomaly episode overlap in time; cluster them (gap > 1 s starts a new one)."""
    episode = pd.Series(-1, index=meta.index, dtype=int)
    anom = meta[meta.kind == "anomalous"].copy()
    anom["t0"] = anom.start_time.map(_ts)
    anom["t1"] = anom.end_time.map(_ts)
    next_id = 0
    for _, grp in anom.groupby(["scenario", "application", "cause"]):
        run_end = None
        for idx, row in grp.sort_values("t0").iterrows():
            if run_end is None or row.t0 > run_end + 1.0:
                next_id += 1
                run_end = row.t1
            else:
                run_end = max(run_end, row.t1)
            episode.loc[idx] = next_id - 1
    return episode


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    arrays: list[np.ndarray] = []
    records: list[dict] = []
    tickets: dict[str, dict] = {}

    for path in sorted(RAW_DIR.glob("**/chunked.jsonl")):
        kind, scenario, app = scenario_key(path)
        with open(path) as fh:
            for row_no, line in enumerate(fh):
                r = json.loads(line)
                an, lab = r["anomalies"], r["labels"]
                cause = an["type"] if an["exists"] else None
                if cause and cause not in tickets:
                    tickets[cause] = parse_ticket(an["troubleshooting_tickets"]) | {"raw": an["troubleshooting_tickets"]}
                arrays.append(window_array(r["KPIs"]))
                dur = an.get("anomaly_duration") or {}
                records.append({
                    "kind": kind, "scenario": scenario, "application": app,
                    "zone": lab.get("zone"), "mobility": lab.get("mobility"), "congestion": lab.get("congestion"),
                    "source": str(path.relative_to(RAW_DIR)), "row": row_no,
                    "start_time": r["start_time"], "end_time": r["end_time"],
                    "description": r["description"],
                    "cause": cause,
                    "anomaly_start": dur.get("start", -1) if an["exists"] else -1,
                    "anomaly_end": dur.get("end", -1) if an["exists"] else -1,
                    "affected_kpis": json.dumps(an["affected_kpis"]) if an["exists"] else "[]",
                })
        print(f"parsed {path.relative_to(RAW_DIR)}  ({row_no + 1} windows)")

    windows = np.stack(arrays).astype(np.float32)
    meta = pd.DataFrame(records)
    meta["episode"] = assign_episodes(meta)
    meta["uid"] = np.arange(len(meta))

    np.save(PROC_DIR / "windows.npy", windows)
    meta.to_parquet(PROC_DIR / "meta.parquet", index=False)
    (PROC_DIR / "tickets.json").write_text(json.dumps(tickets, indent=2))

    n_anom = int((meta.kind == "anomalous").sum())
    print(f"\n{len(meta)} windows ({n_anom} anomalous, {meta.episode.max() + 1} episodes) -> {PROC_DIR}")
    print(f"windows.npy: {windows.shape} {windows.nbytes / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
