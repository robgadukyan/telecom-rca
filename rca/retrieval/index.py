"""Case memory: dense retrieval over resolved incidents with a combined KPI-embedding + text similarity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rca.features import Featurizer

SIG = Featurizer.DESC.index("seg_dev")  # signed deviation (in normal-variability units) inside the anomalous segment


@dataclass
class Memory:
    rows: np.ndarray      # CaseBank row ids of the stored cases
    z: np.ndarray         # (N, d) KPI-window embeddings (L2-normalised)
    t: np.ndarray         # (N, dt) text embeddings (L2-normalised)
    y: np.ndarray         # (N,) root-cause labels (the "resolution" attached to each case)
    episode: np.ndarray   # (N,) incident ids
    sig: np.ndarray       # (N, C) per-channel signed deviation signature of each case

    @classmethod
    def build(cls, bank, rows: np.ndarray, z: np.ndarray, text: np.ndarray) -> "Memory":
        return cls(rows, z, text, bank.y[rows], bank.episode[rows], bank.views.desc[rows][:, :, SIG])

    def __len__(self) -> int:
        return len(self.rows)

    def similarity(self, zq: np.ndarray, tq: np.ndarray, alpha: float) -> np.ndarray:
        """alpha * cos(KPI embedding) + (1 - alpha) * cos(text embedding)  ->  (Nq, N)."""
        s = alpha * (zq @ self.z.T)
        if alpha < 1.0:
            s = s + (1.0 - alpha) * (tq @ self.t.T)
        return s

    def search(self, sim: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k memory indices and similarities per query row of a precomputed similarity matrix."""
        k = min(k, sim.shape[1])
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(sim, part, 1).argsort(axis=1)[:, ::-1]
        idx = np.take_along_axis(part, order, 1)
        return idx, np.take_along_axis(sim, idx, 1)
