"""Leakage-aware evaluation splits.

Anomaly windows overlap heavily in time (stride 3.2 s vs 12.8 s window), so ~11 windows share one
physical episode. Splitting by window would leak near-duplicates between train and test; every split
here is grouped by *episode*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from rca.config import CAUSE_INDEX

JAMMER_APP_TO_FOLD = {"File": "A", "Twitch": "B", "YouTube": "C"}


def anomalous(meta: pd.DataFrame) -> pd.DataFrame:
    a = meta[meta.kind == "anomalous"].copy()
    a["y"] = a.cause.map(CAUSE_INDEX)
    return a


def normal_training_metadata(meta: pd.DataFrame, fold_name: str) -> pd.DataFrame:
    """Return normal windows available to fit fold preprocessing, excluding the held-out LOZO zone."""
    normal = meta[meta.kind == "normal"].copy()
    if fold_name.startswith("lozo_"):
        zone = fold_name.rsplit("_", 1)[-1]
        if zone not in {"A", "B", "C"}:
            raise ValueError(f"Unknown leave-one-zone-out fold: {fold_name}")
        normal = normal[normal.zone != zone]
    return normal


def episode_cv(meta: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> list[dict]:
    """Stratified, episode-grouped k-fold. Returns list of {name, train, test} with uid arrays."""
    a = anomalous(meta)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, te) in enumerate(sgkf.split(a.uid, a.y, groups=a.episode)):
        folds.append({"name": f"cv{k}", "train": a.uid.to_numpy()[tr], "test": a.uid.to_numpy()[te]})
    return folds


def leave_one_zone_out(meta: pd.DataFrame) -> list[dict]:
    """Hold out one whole radio zone (synthetic scenarios) plus one jamming application.

    Jamming exists only in three jammer recordings, all labelled zone A. Grouping them by that label would
    leave Jamming untrained in fold A and untested in B and C, so each recording (one per application) is
    assigned to one fold; no test recording is seen in training.
    """
    a = anomalous(meta)
    jam = a.scenario.str.startswith("anomalous/jammer")
    group = np.where(jam, a.application.map(JAMMER_APP_TO_FOLD), a.zone)
    zones = ("A", "B", "C")
    uid = a.uid.to_numpy()
    folds = []
    for z in zones:
        te = group == z
        val_zone = zones[(zones.index(z) + 1) % 3]  # model selection / calibration also faces an unseen zone
        va = group == val_zone
        folds.append({"name": f"lozo_{z}", "train": uid[~te], "test": uid[te],
                      "fit": uid[~te & ~va], "val": uid[va]})
    return folds


def fit_val(meta: pd.DataFrame, fold: dict) -> tuple[np.ndarray, np.ndarray]:
    """(fit, validation) uids of a fold: zone-held-out for LOZO, episode-grouped carve-out otherwise."""
    if "val" in fold:
        return fold["fit"], fold["val"]
    return inner_split(meta, fold["train"])


def inner_split(meta: pd.DataFrame, train_uids: np.ndarray, seed: int = 0, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Episode-grouped validation carve-out (~20%) from a training set."""
    a = anomalous(meta).set_index("uid").loc[train_uids]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(a.index, a.y, groups=a.episode))
    return train_uids[tr], train_uids[va]
