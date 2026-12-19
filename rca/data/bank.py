"""CaseBank: the structured incident case memory shared by every method and fold.

Per anomalous window it holds the raw KPI window, scenario metadata, rule-based alarms, text, descriptors,
model input planes, ticket content and the episode id used for leakage-safe splitting.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rca.config import CAUSE_INDEX, CAUSE_TO_FAMILY_IDX, CHANNELS, PROC_DIR, PROTOCOL_CODE
from rca.features import Featurizer
from rca.text import TextEncoder, alarms_for, case_text

PROTOS = sorted(set(PROTOCOL_CODE.values()))


@dataclass
class Views:
    """All model-ready representations of a set of windows (row-aligned)."""
    planes: dict[str, np.ndarray]   # name -> (N, C, T)
    desc: np.ndarray                # (N, C, D)
    glob: np.ndarray                # (N, 27) = segment(3) + absolute levels(18) + protocol fractions(6)
    flat: np.ndarray                # (N, F) flat handcrafted features
    alarms: list[list[str]]
    text: np.ndarray                # (N, text_dim) LSA embedding of description + alarms
    texts: list[str]

    def take(self, rows) -> "Views":
        rows = np.asarray(rows)
        return Views({k: v[rows] for k, v in self.planes.items()}, self.desc[rows], self.glob[rows], self.flat[rows],
                     [self.alarms[i] for i in rows], self.text[rows], [self.texts[i] for i in rows])


def compute_views(fz: Featurizer, te: TextEncoder, windows: np.ndarray, meta: pd.DataFrame) -> Views:
    planes = fz.views(windows, meta)
    desc, seg = fz.descriptors(windows, meta)
    flat, _ = fz.flat_features(windows, meta)
    absl = fz.absolute_level(windows)
    proto = np.stack([(windows[:, :, CHANNELS.index(ch)] == v).mean(axis=1)
                      for ch in ("UL_Protocol", "DL_Protocol") for v in PROTOS], axis=1).astype(np.float32)
    glob = np.concatenate([seg, absl, proto], axis=1).astype(np.float32)
    alarms = alarms_for(desc)
    texts = [case_text(d, a) for d, a in zip(meta.description, alarms)]
    return Views(planes, desc, glob, flat, alarms, te.transform(texts), texts)


class CaseBank:
    def __init__(self, meta: pd.DataFrame, windows: np.ndarray, views: Views, fz: Featurizer, te: TextEncoder,
                 tickets: dict) -> None:
        self.meta, self.windows, self.views, self.fz, self.te, self.tickets = meta, windows, views, fz, te, tickets
        self.y = meta.cause.map(CAUSE_INDEX).to_numpy()
        self.family = np.array(CAUSE_TO_FAMILY_IDX)[self.y]
        self.episode = meta.episode.to_numpy()
        self.uid_to_row = {int(u): i for i, u in enumerate(meta.uid)}
        self.affected = [set(json.loads(s)) for s in meta.affected_kpis]
        self.affected_mask = np.array([[c in s for c in CHANNELS] for s in self.affected])
        self.coverage = ((meta.anomaly_end - meta.anomaly_start + 1) / 128).to_numpy()
        # context metadata one-hot (zone / application), available to every method
        self.context = pd.get_dummies(meta[["zone", "application"]]).to_numpy().astype(np.float32)

    def rows(self, uids) -> np.ndarray:
        return np.array([self.uid_to_row[int(u)] for u in uids])

    @property
    def n(self) -> int:
        return len(self.meta)

    # ------------------------------------------------------------------ construction / caching
    @classmethod
    def build(cls, cache: bool = True) -> "CaseBank":
        cache_path = PROC_DIR / "bank.pkl"
        if cache and cache_path.exists():
            with open(cache_path, "rb") as fh:
                return cls(*pickle.load(fh))
        W = np.load(PROC_DIR / "windows.npy", mmap_mode="r")
        meta_all = pd.read_parquet(PROC_DIR / "meta.parquet")
        normal = meta_all[meta_all.kind == "normal"]
        fz = Featurizer().fit(np.asarray(W[normal.uid.to_numpy()]), normal)
        # label-free text statistics from all descriptions (normal + anomalous)
        te = TextEncoder().fit(meta_all.description.tolist())
        anom = meta_all[meta_all.kind == "anomalous"].reset_index(drop=True)
        windows = np.asarray(W[anom.uid.to_numpy()])
        views = compute_views(fz, te, windows, anom)
        tickets = json.loads((PROC_DIR / "tickets.json").read_text())
        parts = (anom, windows, views, fz, te, tickets)
        if cache:
            with open(cache_path, "wb") as fh:
                pickle.dump(parts, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return cls(*parts)

    def neutralized_views(self, rows, channel_mask: np.ndarray) -> Views:
        """Views of the given rows after setting selected channels (bool (n, C)) to their normal level."""
        rows = np.asarray(rows)
        meta = self.meta.iloc[rows]
        w = self.fz.neutralize(self.windows[rows], meta, channel_mask)
        return compute_views(self.fz, self.te, w, meta)

    def prepare_fold(self, fit_uids: np.ndarray, fold_name: str) -> "CaseBank":
        """Fit preprocessing without validation/test anomaly text or held-out LOZO-zone normals."""
        from rca.data.splits import normal_training_metadata

        all_meta = pd.read_parquet(PROC_DIR / "meta.parquet")
        normal = normal_training_metadata(all_meta, fold_name)
        if normal.empty:
            raise ValueError(f"No normal windows available to fit preprocessing for {fold_name}")
        all_windows = np.load(PROC_DIR / "windows.npy", mmap_mode="r")
        self.fz = Featurizer().fit(np.asarray(all_windows[normal.uid.to_numpy()]), normal)

        fit_meta = all_meta[all_meta.uid.isin(np.asarray(fit_uids))]
        corpus = normal.description.tolist() + fit_meta.description.tolist()
        self.te = TextEncoder().fit(corpus)
        self.views = compute_views(self.fz, self.te, self.windows, self.meta)
        self.preprocessing_fold = fold_name
        self.preprocessing_normal_windows = len(normal)
        self.preprocessing_text_documents = len(corpus)
        return self
