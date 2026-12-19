# Retrieval-Grounded Telecom Root-Cause Analysis

An end-to-end research prototype for diagnosing TelecomTS incidents by retrieving structurally similar historical cases, comparing KPI evidence, and producing a calibrated, operator-readable explanation. It is designed to test the research claims in the proposal—not to present a production telecom fault-management system.

## What is implemented

- TelecomTS data download and conversion into aligned 128-sample, 18-channel case windows.
- Case memory with incident metadata, KPI traces, threshold-derived alarms, and ticket text.
- Scale-aware, context-aware, and per-window shape representations; fold preprocessing is fitted on normal windows only and excludes held-out LOZO-zone normals.
- Channel-token time-series encoder, supervised contrastive training, hard-negative mining, and text-alignment objective.
- Similar-case retrieval, contradiction-aware hypothesis reader, and held-out confidence calibration.
- Channel attribution, optional full-pipeline occlusion tests, ticket-grounded remediation, and baselines.
- Episode-grouped cross-validation and leave-one-zone-out evaluation to reduce near-duplicate leakage.
- FastAPI inference service and operator dashboard over held-out real data.

## Quick start

Python 3.10+ is required. Install the project and dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,reports]"
```

Download and process TelecomTS:

```bash
make data
```

Preprocessing writes `data/processed/windows.npy`, `meta.parquet`, and `tickets.json`. The generated case-bank cache is local and can be rebuilt with:

```bash
python -c "from rca.data.bank import CaseBank; b=CaseBank.build(cache=False); print(f'{b.n} anomalous cases')"
```

Train a retrieval model on the training portion of a leakage-aware split, calibrate on its validation portion, and save a demo bundle. `lozo_A` keeps one zone/application group entirely held out for demonstration:

```bash
python -m rca.train_demo --fold lozo_A --artifact results/demo_model.pkl
```

Start the app:

```bash
uvicorn rca.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The UI displays held-out incidents, retrieved cases, channel evidence, calibrated confidence, and remediation text. Interactive API documentation is at <http://127.0.0.1:8000/docs>.

The API also accepts a new numeric KPI window:

```bash
python - <<'PY'
import json
import numpy as np
import urllib.request

window = np.zeros((128, 18)).tolist()
payload = json.dumps({
    "window": window,
    "context": {"zone": "A", "application": "File"},
    "description": "operator incident notes",
}).encode()
request = urllib.request.Request(
    "http://127.0.0.1:8000/api/analyze",
    data=payload,
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(request).read().decode())
PY
```

The `window` must be a finite `(128, 18)` array in the order listed by `rca.config.CHANNELS`. The endpoint rejects incorrect dimensions or missing/non-finite values. Each incoming request must use the KPI units and preprocessing conventions of TelecomTS.

The exact channel order and request context fields are also available at `/api/schema`.

## Reproducible evaluation

Run one fold first:

```bash
python -m rca.eval.run_experiments --fold cv0 --threads 2 --faith 50 --fast
```

The `--fast` option skips the temporal-CNN ablation. Omit it for the complete ablation set. Folds are `cv0`–`cv4` and `lozo_A`–`lozo_C`. Each run writes predictions and faithfulness outputs under `results/folds/`. For a study, run all folds with the same seed and configuration, then aggregate the saved results with:

```bash
python -m rca.eval.summarize --input results/folds --output results/report
```

Key metrics include accuracy, macro-F1, family accuracy, top-3 accuracy, Brier score, negative log-likelihood, ECE, retrieval P@k/nDCG, and episode-cluster bootstrap intervals. Explanation faithfulness uses full-pipeline KPI deletion/insertion interventions and comparison against random/reversed orderings.

Current results across all 5 episode-grouped CV folds and all 3 LOZO folds are in [`results/report/report.md`](results/report/report.md). In this run, RG-RCA (full) macro-F1 is 0.546 on CV versus 0.570 for the strongest conventional baseline, and 0.279 on LOZO versus 0.385 for the strongest baseline. The prototype therefore does **not** show a classification win yet; its current value is the retrieval/evidence pipeline and the testable research hypotheses, with generalization and retrieval quality as open work.

Focused tests:

```bash
pytest
```

`make reproduce` runs data preparation, all grouped CV/LOZO folds (fast ablation set), report aggregation, and demo training. It is intentionally a long-running research workflow; use the individual targets above when iterating.

## Data used

The prototype uses [TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS) and parses only its `chunked.jsonl` files. The 33 recordings yield 32,000 windows of 128 samples (12.8 s at 10 Hz) and 18 channels: 16 numeric KPIs plus the uplink and downlink protocol.

- **Normal traffic:** 21 recordings and 30,765 windows from zones A/B/C (with and without congestion) and mobile users, each with File, Twitch, and YouTube traffic. These windows are used only for fold preprocessing: robust scaling, context reference profiles, and the text vocabulary.
- **Diagnosis cases:** 1,235 anomalous windows labeled with 11 root causes. Ten causes come from synthetic-fault recordings in zones A/B/C (956 windows; 82 incidents, 6–11 per cause). Jamming comes from three separate jammer recordings, one per application (279 windows, all labeled zone A).

Model inputs are the KPI window, its scenario context (zone, application, mobility, congestion), the per-window description, and alarms synthesized from KPI deviations. The descriptions are machine-generated KPI summaries. A keyword audit found no fault names in them; generic terms such as "congestion" and "resource allocation" occur across many causes. Annotated affected KPIs are used only to evaluate explanations, and the one troubleshooting ticket kept per cause supplies remediation text, not model input. The cases come from only 85 independent sources (82 synthetic incidents and three jamming sessions), so per-class results rest on few incidents.

## Research design and interpretation

The anomaly split groups overlapping windows by incident episode; a time gap of more than 1 s starts a new episode. The three jammer recordings contain such gaps (one each in File and Twitch, two in YouTube), so they form seven episodes. Cross-validation can therefore place segments of one jamming session in both training and test, and the episode bootstrap treats those segments as independent, so CV Jamming scores may be optimistic and their intervals slightly narrow. All jammer windows are labeled zone A, so holding them out by zone would leave Jamming untrained in fold A and untested in folds B and C. Leave-one-zone-out instead assigns each jammer recording to one fold (File→A, Twitch→B, YouTube→C); in folds B and C, Jamming is tested on an unseen recording from a seen zone. In LOZO, normal-reference fitting excludes the held-out zone. The CV benchmark has no normal-window episode IDs, so its normal-only reference profiles use all normal windows. This is an explicit unsupervised/transductive assumption, not a fully inductive split.

The label taxonomy groups the benchmark's 11 fine-grained anomaly types into five operational families; the fine labels are preserved for prediction and reporting. Alarm text is synthesized from KPI deviations, while troubleshooting tickets come from the dataset. Explanations are assembled from model outputs and ticket fields rather than generated by an unconstrained language model.

Confidence is calibrated on held-out validation queries. It is an estimate on this benchmark and should not be interpreted as a guarantee of real-network risk. The initial prototype uses benchmark cases and rules, not operator telemetry; remediation is a reviewable suggestion and must not be executed automatically.

## Known scope limits

- Benchmark-derived cases and synthetic alarms are not a substitute for operator alarm/ticket streams.
- Text is represented by TF-IDF/LSA and aligned to the learned KPI embedding; no telecom LLM is required.
- Results must be reported across grouped folds with uncertainty; a single fold or held-out demo is not evidence of general superiority.
- The raw downloaded data is not committed. Follow the data-use terms of the source dataset.
