"""Run every method on one evaluation fold and store raw predictions + faithfulness measurements.

    python -m rca.eval.run_experiments --fold cv0 --threads 2

Folds: cv0..cv4 (episode-grouped, stratified 5-fold) and lozo_A/B/C (leave-one-radio-zone-out).
"""
from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
import torch

from rca.baselines import run_baselines
from rca.config import RESULTS_DIR
from rca.data import splits
from rca.data.bank import CaseBank
from rca.eval.faithfulness import faithfulness, plausibility
from rca.reasoning.attribution import occlusion_attribution, signature_attribution
from rca.reasoning.pipeline import RGRCA, PipelineConfig
from rca.reasoning.reader import CONTRADICTION
from rca.retrieval.train import TrainConfig, train_encoder

NAMES = {"full": "RG-RCA (full)", "shape_only": "RG-RCA: shape-only (no scale-awareness)",
         "no_channel": "RG-RCA: no channel interaction", "no_text": "RG-RCA: no text alignment",
         "no_hardneg": "RG-RCA: no hard negatives", "with_cnn": "RG-RCA: + temporal CNN branch"}
FULL, VOTE, NOCON, DIRECT = NAMES["full"], "RG-RCA: vote only (no reader)", "RG-RCA: no contradiction evidence", "Direct classifier (same encoder)"
FOLDS = [f"cv{i}" for i in range(5)] + [f"lozo_{z}" for z in "ABC"]


def find_fold(meta, name: str) -> dict:
    pool = splits.episode_cv(meta) if name.startswith("cv") else splits.leave_one_zone_out(meta)
    return next(f for f in pool if f["name"] == name)


def pack(pred, model) -> dict:
    nn = pred.ev.nn_idx[:, :10]
    return {"proba": pred.proba, "conf": pred.conf, "vote": pred.vote, "nn_cause": model.mem.y[nn],
            "nn_sim": pred.ev.nn_sim[:, :10], "alpha": model.alpha, "val_acc": model.val_acc,
            "reader_w": model.reader.weights() if model.reader is not None else None}


def run_fold(name: str, out_dir=RESULTS_DIR / "folds", n_faith: int = 150, variants=tuple(NAMES), seed: int = 0) -> dict:
    t0 = time.time()
    bank = CaseBank.build()
    fold = find_fold(bank.meta, name)
    fit_u, val_u = splits.fit_val(bank.meta, fold)
    bank.prepare_fold(fit_u, name)
    fit, val, te = bank.rows(fit_u), bank.rows(val_u), bank.rows(fold["test"])
    mem_rows = np.concatenate([fit, val])
    res = {"fold": name, "rows": te, "y": bank.y[te], "episode": bank.episode[te], "coverage": bank.coverage[te],
           "jam": bank.meta.scenario.iloc[te].str.startswith("anomalous/jammer").to_numpy(),
           "zone": bank.meta.zone.iloc[te].to_numpy(), "n_fit": len(fit), "n_val": len(val), "methods": {}}

    for k, p in run_baselines(bank, mem_rows, te, seed).items():
        res["methods"][k] = {"proba": p, "conf": p.max(1)}
    log(name, "baselines", t0)

    models: dict[str, RGRCA] = {}
    for v in variants:
        m = RGRCA(PipelineConfig(variant=v, train=TrainConfig(seed=seed))).fit(bank, fit, val)
        models[v] = m
        res["methods"][NAMES[v]] = pack(m.predict_rows(te), m)
        log(name, NAMES[v], t0)

    full = models["full"]
    m_vote = RGRCA(PipelineConfig(variant="full", use_reader=False)).fit(bank, fit, val, enc=full.enc)
    res["methods"][VOTE] = pack(m_vote.predict_rows(te), m_vote)
    m_nocon = RGRCA(PipelineConfig(variant="full", reader_drop=tuple(CONTRADICTION), calib_conflict=False)).fit(bank, fit, val, enc=full.enc)
    res["methods"][NOCON] = pack(m_nocon.predict_rows(te), m_nocon)

    enc = train_encoder(bank, fit, val, TrainConfig(variant="direct", seed=seed))
    logits = enc.embed(bank.views.take(te))["logits"]
    pr = np.exp(logits - logits.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    res["methods"][DIRECT] = {"proba": pr, "conf": pr.max(1)}
    log(name, "ablations", t0)

    # ---- attribution faithfulness for the full model ----
    base = full.predict_rows(te)
    sig = signature_attribution(base, full.mem)
    occ = occlusion_attribution(full, te, base)
    top = base.top
    class_aff = np.stack([bank.affected_mask[full.mem.rows[full.mem.y == c]].mean(0) if (full.mem.y == c).any() else np.zeros(18)
                          for c in range(11)])[top]
    scores = {"occlusion": occ, "implicated": sig["implicated"], "llr": sig["llr"], "magnitude only": sig["magnitude"],
              "predicted-class lookup": class_aff}
    res["faith_plaus"] = plausibility(scores, bank.affected_mask[te])
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(te), size=min(n_faith, len(te)), replace=False))
    sub_base = full.predict_rows(te[sub])
    res["faith"] = faithfulness(full, te[sub], sub_base, {k: v[sub] for k, v in scores.items() if k != "predicted-class lookup"}, seed)
    res["attr"] = {"occlusion": occ, "implicated": sig["implicated"], "llr": sig["llr"], "magnitude": sig["magnitude"]}
    res["seconds"] = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    log(name, "done", t0)
    return res


def log(fold: str, what: str, t0: float) -> None:
    print(f"[{fold}] {what:48s} {time.time() - t0:6.0f}s", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=FOLDS)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--faith", type=int, default=150)
    ap.add_argument("--fast", action="store_true", help="skip the slow CNN ablation")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run_fold(a.fold, n_faith=a.faith, variants=tuple(v for v in NAMES if not (a.fast and v == "with_cnn")))
