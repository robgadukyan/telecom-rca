"""Train and save a leakage-safe model bundle for the operator demo.

Example:
    python -m rca.train_demo --fold lozo_A --artifact results/demo_model.pkl
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import torch

from rca.config import RESULTS_DIR, ROOT_CAUSES
from rca.data import splits
from rca.data.bank import CaseBank
from rca.eval.run_experiments import FOLDS, find_fold
from rca.reasoning.pipeline import PipelineConfig, RGRCA
from rca.retrieval.train import TrainConfig


def train_demo(fold_name: str, artifact: Path, seed: int = 0, epochs: int = 100,
               threads: int = 2) -> dict:
    torch.set_num_threads(threads)
    started = time.time()
    bank = CaseBank.build()
    fold = find_fold(bank.meta, fold_name)
    fit_uids, val_uids = splits.fit_val(bank.meta, fold)
    bank.prepare_fold(fit_uids, fold_name)
    fit_rows, val_rows = bank.rows(fit_uids), bank.rows(val_uids)
    test_rows = bank.rows(fold["test"])

    train_cfg = TrainConfig(variant="full", seed=seed, epochs=epochs)
    model = RGRCA(PipelineConfig(variant="full", train=train_cfg)).fit(bank, fit_rows, val_rows)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format_version": 1,
        "fold": fold_name,
        "seed": seed,
        "root_causes": ROOT_CAUSES,
        "training": {
            "fit_rows": len(fit_rows),
            "validation_rows": len(val_rows),
            "heldout_rows": len(test_rows),
            "normal_preprocessing_rows": bank.preprocessing_normal_windows,
            "text_corpus_documents": bank.preprocessing_text_documents,
            "validation_accuracy": model.val_acc,
            "retrieval_text_weight": 1.0 - model.alpha,
        },
        "model": model,
        "demo_uids": bank.meta.iloc[test_rows].uid.astype(int).tolist(),
    }
    with artifact.open("wb") as stream:
        pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {fold_name} demo model to {artifact}")
    print(f"Fit={len(fit_rows)} validation={len(val_rows)} held-out demo={len(test_rows)}")
    print(f"Validation accuracy={model.val_acc:.3f}; retrieval weights KPI={model.alpha:.2f}, text={1.0 - model.alpha:.2f}")
    print(f"Elapsed={time.time() - started:.1f}s")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, default="lozo_A")
    parser.add_argument("--artifact", type=Path, default=RESULTS_DIR / "demo_model.pkl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    train_demo(args.fold, args.artifact, args.seed, args.epochs, args.threads)


if __name__ == "__main__":
    main()
