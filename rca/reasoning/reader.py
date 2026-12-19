"""Contradiction-aware evidence reader and calibrated confidence.

For a query incident and each candidate root cause h, the reader builds *evidence features* from the retrieved
cases (vote mass, similarity of the best supporter, competition from other causes) and from a channel-level
consistency check between the query and h's supporting cases (a hypothesis is contradicted when KPIs its
supporters show as abnormal look normal in the query, when the query has unexplained abnormal KPIs, or when
deviations point the opposite way). A small conditional-logit model turns these into a distribution over causes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from rca.config import N_CAUSES
from rca.retrieval.index import Memory

ABN = 1.5   # |signed deviation| treated as fully abnormal (~3.5 sigma of the context's normal variability)

FEATURES = ["log_vote", "max_sim", "mean_sim", "count_frac", "log_prior",          # retrieval evidence
            "conflict", "contra_z", "missing", "unexplained", "signflip"]            # contradiction evidence
CONTRADICTION = ["conflict", "contra_z", "missing", "unexplained", "signflip"]
F = {n: i for i, n in enumerate(FEATURES)}


@dataclass
class Evidence:
    feats: np.ndarray      # (Nq, H, F)
    valid: np.ndarray      # (Nq, H) hypothesis has at least one stored case
    nn_idx: np.ndarray     # (Nq, K) top-K memory indices
    nn_sim: np.ndarray     # (Nq, K)
    vote: np.ndarray       # (Nq, H) similarity-weighted vote mass over top-K
    proto_idx: np.ndarray  # (Nq, H, n_proto) memory indices of the closest cases of each hypothesis
    proto_sig: np.ndarray  # (Nq, H, C) mean signature of those cases
    q_sig: np.ndarray      # (Nq, C)


def evidence(sim: np.ndarray, mem: Memory, q_sig: np.ndarray, k: int = 10, tau: float = 0.07,
             n_proto: int = 5) -> Evidence:
    nq, C = sim.shape[0], q_sig.shape[1]
    H = N_CAUSES
    nn_idx, nn_sim = mem.search(sim, k)
    class_idx = [np.where(mem.y == h)[0] for h in range(H)]
    prior = np.array([max(len(ix), 1) for ix in class_idx], dtype=float)
    prior = np.log(prior / prior.sum())
    feats = np.zeros((nq, H, len(FEATURES)), dtype=np.float32)
    valid = np.array([len(ix) > 0 for ix in class_idx])[None].repeat(nq, 0)
    vote = np.zeros((nq, H))
    proto_idx = np.zeros((nq, H, n_proto), dtype=int)
    proto_sig = np.zeros((nq, H, C), dtype=np.float32)
    max_sim = np.full((nq, H), -1.0)

    for i in range(nq):
        w = np.exp((nn_sim[i] - nn_sim[i].max()) / tau)
        np.add.at(vote[i], mem.y[nn_idx[i]], w / w.sum())
        for h in range(H):
            ix = class_idx[h]
            if len(ix) == 0:
                continue
            s = sim[i, ix]
            top = ix[np.argsort(-s)[:n_proto]]
            proto_idx[i, h, :len(top)] = top
            proto_idx[i, h, len(top):] = top[-1]
            max_sim[i, h] = s.max()
            feats[i, h, F["mean_sim"]] = sim[i, top].mean()
            proto_sig[i, h] = mem.sig[top].mean(0)

    feats[:, :, F["max_sim"]] = max_sim
    feats[:, :, F["log_vote"]] = np.log(vote + 1e-3)
    feats[:, :, F["count_frac"]] = np.stack([(mem.y[nn_idx] == h).mean(1) for h in range(H)], axis=1)
    feats[:, :, F["log_prior"]] = prior[None]

    # --- contradiction evidence ---
    ms = np.where(valid, max_sim, -np.inf)
    for h in range(H):
        others = np.delete(ms, h, axis=1).max(1)
        feats[:, h, F["conflict"]] = others - max_sim[:, h]
    q = q_sig[:, None, :]                                           # (Nq, 1, C)
    p = proto_sig                                                   # (Nq, H, C)
    aq, ap = np.minimum(np.abs(q) / ABN, 1.0), np.minimum(np.abs(p) / ABN, 1.0)
    sd = np.stack([mem.sig[proto_idx[i]].std(1) for i in range(nq)])  # (Nq, H, C)
    z2 = np.minimum(((q - p) / (sd + 0.5)) ** 2, 9.0)
    wgt = np.maximum(aq, ap)
    feats[:, :, F["contra_z"]] = (wgt * z2).sum(-1) / (wgt.sum(-1) + 1e-3)
    feats[:, :, F["missing"]] = np.clip(ap - aq, 0, None).sum(-1) / (ap.sum(-1) + 1e-3)
    feats[:, :, F["unexplained"]] = np.clip(aq - ap, 0, None).sum(-1) / (aq.sum(-1) + 1e-3)
    flip = (np.sign(q) != np.sign(p)) & (np.abs(q) > 0.3) & (np.abs(p) > 0.3)
    feats[:, :, F["signflip"]] = (flip * np.minimum(aq, ap)).sum(-1) / (np.minimum(aq, ap).sum(-1) + 1e-3)
    feats = np.where(valid[:, :, None], feats, 0.0)
    return Evidence(feats, valid, nn_idx, nn_sim, vote, proto_idx, proto_sig, q_sig)


class EvidenceReader:
    """Conditional-logit over hypotheses: score_h = w . phi(q, h) + b_h, trained with L2 on a held-out query set."""

    def __init__(self, drop: tuple[str, ...] = (), l2: float = 0.3, l2_bias: float = 1e-1) -> None:
        self.cols = [i for i, n in enumerate(FEATURES) if n not in drop]
        self.l2, self.l2_bias = l2, l2_bias

    def _x(self, ev: Evidence) -> torch.Tensor:
        return torch.from_numpy((ev.feats[:, :, self.cols] - self.mu) / self.sd).float()

    def fit(self, ev: Evidence, y: np.ndarray) -> "EvidenceReader":
        sel = ev.feats[:, :, self.cols][ev.valid]
        self.mu, self.sd = sel.mean(0), sel.std(0) + 1e-3
        x, yt, mask = self._x(ev), torch.from_numpy(y).long(), torch.from_numpy(ev.valid)
        w = torch.zeros(len(self.cols), requires_grad=True)
        b = torch.zeros(N_CAUSES, requires_grad=True)
        with torch.no_grad():
            w[:] = 0.1
        opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = (x @ w + b).masked_fill(~mask, -1e9)
            loss = torch.nn.functional.cross_entropy(logits, yt) + self.l2 * (w ** 2).sum() + self.l2_bias * (b ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def logits(self, ev: Evidence) -> np.ndarray:
        return ((self._x(ev) @ self.w + self.b).masked_fill(~torch.from_numpy(ev.valid), -1e9)).numpy()

    def proba(self, ev: Evidence) -> np.ndarray:
        z = self.logits(ev)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def weights(self) -> dict[str, float]:
        return {FEATURES[c]: float(v) for c, v in zip(self.cols, self.w)}


def oof_reader_probs(ev: Evidence, y: np.ndarray, groups: np.ndarray, make, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold reader probabilities so the calibrator never sees probabilities from a model fit on the same query."""
    out = np.zeros((len(y), N_CAUSES))
    for tr, te in GroupKFold(min(n_splits, len(np.unique(groups)))).split(y, y, groups):
        r = make().fit(_take(ev, tr), y[tr])
        out[te] = r.proba(_take(ev, te))
    return out


def _take(ev: Evidence, ix: np.ndarray) -> Evidence:
    return Evidence(ev.feats[ix], ev.valid[ix], ev.nn_idx[ix], ev.nn_sim[ix], ev.vote[ix], ev.proto_idx[ix],
                    ev.proto_sig[ix], ev.q_sig[ix])


class ConfidenceCalibrator:
    """Logistic model P(diagnosis correct | confidence cues). `use_conflict=False` is the no-contradiction ablation."""

    def __init__(self, use_conflict: bool = True, C: float = 1.0) -> None:
        self.use_conflict, self.C = use_conflict, C

    def features(self, proba: np.ndarray, ev: Evidence) -> np.ndarray:
        top = proba.argmax(1)
        srt = np.sort(proba, axis=1)[:, ::-1]
        ent = -(proba * np.log(proba + 1e-9)).sum(1) / np.log(N_CAUSES)
        r = np.arange(len(top))
        cols = [np.log(srt[:, 0] + 1e-4), srt[:, 0] - srt[:, 1], ent, ev.feats[r, top, F["max_sim"]],
                ev.feats[r, top, F["count_frac"]]]
        if self.use_conflict:
            cols += [ev.feats[r, top, F["conflict"]], ev.feats[r, top, F["contra_z"]], ev.feats[r, top, F["missing"]],
                     ev.feats[r, top, F["unexplained"]]]
        return np.stack(cols, axis=1)

    def fit(self, proba: np.ndarray, ev: Evidence, correct: np.ndarray) -> "ConfidenceCalibrator":
        X = self.features(proba, ev)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.lr = LogisticRegression(C=self.C, max_iter=1000).fit((X - self.mu) / self.sd, correct.astype(int))
        return self

    def predict(self, proba: np.ndarray, ev: Evidence) -> np.ndarray:
        return self.lr.predict_proba((self.features(proba, ev) - self.mu) / self.sd)[:, 1]
