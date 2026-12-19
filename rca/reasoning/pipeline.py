"""RG-RCA: retrieval-grounded root-cause analysis, end to end.

fit():   train the incident encoder -> index a case memory -> fit the contradiction-aware reader and the
         confidence calibrator on held-out (episode-disjoint) queries -> add those queries to the memory.
predict(): embed incidents -> retrieve similar resolved cases -> read the evidence -> calibrated diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rca.config import N_CAUSES
from rca.data.bank import CaseBank, Views
from rca.reasoning.reader import (ConfidenceCalibrator, Evidence, EvidenceReader, evidence, oof_reader_probs)
from rca.retrieval.index import SIG, Memory
from rca.retrieval.train import VARIANTS, TrainConfig, TrainedEncoder, train_encoder


@dataclass
class PipelineConfig:
    variant: str = "full"
    train: TrainConfig = field(default_factory=TrainConfig)
    k: int = 10
    tau: float = 0.07
    alphas: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4)
    reader_drop: tuple[str, ...] = ()       # evidence features removed from the reader (ablation)
    use_reader: bool = True                 # False -> plain similarity-weighted vote
    calib_conflict: bool = True             # False -> calibrator without contradiction cues (ablation)

    def __post_init__(self) -> None:
        self.train.variant = self.variant


@dataclass
class Prediction:
    proba: np.ndarray        # (N, H) final distribution over root causes
    vote: np.ndarray         # (N, H) plain similarity-weighted vote (no reader)
    conf: np.ndarray         # (N,) calibrated probability that the top diagnosis is correct
    ev: Evidence
    sim: np.ndarray          # (N, |memory|) query-memory similarity
    z: np.ndarray            # (N, d) query embeddings

    @property
    def top(self) -> np.ndarray:
        return self.proba.argmax(1)


class RGRCA:
    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self.cfg = cfg or PipelineConfig()

    # ------------------------------------------------------------------------------------ training
    def fit(self, bank: CaseBank, fit_rows: np.ndarray, val_rows: np.ndarray,
            enc: TrainedEncoder | None = None) -> "RGRCA":
        c = self.cfg
        self.bank = bank
        v_fit, v_val = bank.views.take(fit_rows), bank.views.take(val_rows)
        self.enc: TrainedEncoder = enc or train_encoder(bank, fit_rows, val_rows, c.train)  # `enc`: reuse a trained encoder
        e_fit, e_val = self.enc.embed(v_fit), self.enc.embed(v_val)
        mem_fit = Memory.build(bank, fit_rows, e_fit["z"], v_fit.text)
        y_val, q_sig = bank.y[val_rows], v_val.desc[:, :, SIG]

        grid = c.alphas if VARIANTS[c.variant]["text"] else (1.0,)
        scores = {}
        for a in grid:
            ev = evidence(mem_fit.similarity(e_val["z"], v_val.text, a), mem_fit, q_sig, c.k, c.tau)
            scores[a] = float((ev.vote.argmax(1) == y_val).mean())
        self.alpha = max(grid, key=lambda a: (round(scores[a], 4), a))
        self.alpha_scores = scores

        ev = evidence(mem_fit.similarity(e_val["z"], v_val.text, self.alpha), mem_fit, q_sig, c.k, c.tau)
        make = lambda: EvidenceReader(drop=c.reader_drop)
        if c.use_reader:
            oof = oof_reader_probs(ev, y_val, bank.episode[val_rows], make)
            self.reader = make().fit(ev, y_val)
        else:
            oof = _norm(ev.vote)
            self.reader = None
        self.calib = ConfidenceCalibrator(c.calib_conflict).fit(oof, ev, oof.argmax(1) == y_val)
        self.val_acc = float((oof.argmax(1) == y_val).mean())

        both = np.concatenate([fit_rows, val_rows])
        self.mem = Memory.build(bank, both, np.concatenate([e_fit["z"], e_val["z"]]),
                                np.concatenate([v_fit.text, v_val.text]))
        return self

    # ------------------------------------------------------------------------------------ inference
    def predict(self, views: Views, k: int | None = None) -> Prediction:
        c = self.cfg
        e = self.enc.embed(views)
        sim = self.mem.similarity(e["z"], views.text, self.alpha)
        ev = evidence(sim, self.mem, views.desc[:, :, SIG], k or c.k, c.tau)
        vote = _norm(ev.vote)
        proba = self.reader.proba(ev) if self.reader is not None else vote
        return Prediction(proba, vote, self.calib.predict(proba, ev), ev, sim, e["z"])

    def predict_rows(self, rows: np.ndarray, **kw) -> Prediction:
        return self.predict(self.bank.views.take(rows), **kw)


def _norm(v: np.ndarray) -> np.ndarray:
    v = v + 1e-3
    return v / v.sum(1, keepdims=True)
