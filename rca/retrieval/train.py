"""Training of the incident retriever (supervised contrastive + hard-negative mining + text alignment)."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

from rca.config import N_CAUSES
from rca.data.bank import CaseBank, Views
from rca.features import Featurizer
from rca.retrieval.encoder import EncoderConfig, IncidentEncoder

GLOB_SEG, GLOB_ABS, GLOB_PROTO = [0, 1, 2], list(range(3, 21)), list(range(21, 27))

# Variant -> which inputs / mechanisms are active (proposal section 8 ablations).
VARIANTS = {
    "full":        dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=True, hard=True, text=True, head=False, conv=False),
    "with_cnn":    dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=True, hard=True, text=True, head=False, conv=True),
    "shape_only":  dict(planes=("shape",), desc=Featurizer.SHAPE_ONLY, glob=[0, 1], interact=True, hard=True, text=True, head=False, conv=False),
    "no_channel":  dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=False, hard=True, text=True, head=False, conv=False),
    "no_text":     dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=True, hard=True, text=False, head=False, conv=False),
    "no_hardneg":  dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=True, hard=False, text=True, head=False, conv=False),
    "direct":      dict(planes=("scale", "context", "shape"), desc=None, glob=None, interact=True, hard=False, text=False, head=True, conv=False),
}


@dataclass
class TrainConfig:
    variant: str = "full"
    epochs: int = 100
    P: int = 8
    K: int = 8
    lr: float = 2e-3
    wd: float = 2e-2
    tau: float = 0.1
    beta: float = 1.0
    lambda_text: float = 0.3
    channel_drop: float = 0.1
    noise: float = 0.05
    desc_noise: float = 0.0
    quantile: bool = False
    width: int = 48
    emb: int = 64
    eval_every: int = 4
    patience: int = 5
    seed: int = 0


class InputBuilder:
    """Selects and standardises the model inputs implied by a variant (optionally rank-Gaussianised)."""

    def __init__(self, spec: dict, quantile: bool = False) -> None:
        self.spec, self.quantile = spec, quantile
        self.desc_idx = spec["desc"] if spec["desc"] is not None else list(range(len(Featurizer.DESC)))
        self.glob_idx = spec["glob"] if spec["glob"] is not None else list(range(27))

    def fit(self, v: Views) -> "InputBuilder":
        d = v.desc[:, :, self.desc_idx]
        g = v.glob[:, self.glob_idx]
        if self.quantile:
            mk = lambda: QuantileTransformer(n_quantiles=100, output_distribution="normal", subsample=10**6, random_state=0)
            self.qd, self.qg = mk().fit(d.reshape(len(d), -1)), mk().fit(g)
        else:
            self.d_mu, self.d_sd = d.mean(0), d.std(0) + 1e-3
            self.g_mu, self.g_sd = g.mean(0), g.std(0) + 1e-3
        return self

    def __call__(self, v: Views) -> dict[str, torch.Tensor]:
        planes = np.stack([v.planes[p] for p in self.spec["planes"]], axis=2)  # (N, C, P, T)
        d, g = v.desc[:, :, self.desc_idx], v.glob[:, self.glob_idx]
        if self.quantile:
            desc, glob = self.qd.transform(d.reshape(len(d), -1)).reshape(d.shape), self.qg.transform(g)
        else:
            desc, glob = (d - self.d_mu) / self.d_sd, (g - self.g_mu) / self.g_sd
        return {"planes": torch.from_numpy(planes.astype(np.float32)),
                "desc": torch.from_numpy(np.clip(desc, -6, 6).astype(np.float32)),
                "glob": torch.from_numpy(np.clip(glob, -6, 6).astype(np.float32))}


class TrainedEncoder:
    def __init__(self, model: IncidentEncoder, builder: InputBuilder, variant: str) -> None:
        self.model, self.builder, self.variant = model, builder, variant

    @torch.no_grad()
    def embed(self, v: Views, batch: int = 256) -> dict[str, np.ndarray]:
        self.model.eval()
        x = self.builder(v)
        outs: dict[str, list] = {}
        for i in range(0, len(x["planes"]), batch):
            o = self.model(x["planes"][i:i + batch], x["desc"][i:i + batch], x["glob"][i:i + batch])
            for k, t in o.items():
                outs.setdefault(k, []).append(t.numpy())
        return {k: np.concatenate(v) for k, v in outs.items()}


def make_encoder_config(spec: dict, builder: InputBuilder, text_dim: int, width: int = 48, emb: int = 64) -> EncoderConfig:
    return EncoderConfig(planes=spec["planes"], n_desc=len(builder.desc_idx), n_global=len(builder.glob_idx),
                         interact=spec["interact"], head=spec["head"], text_dim=text_dim, n_classes=N_CAUSES,
                         use_conv=spec.get("conv", True), width=width, emb=emb)


# ---------------------------------------------------------------------------------------- batching
def confusability(z: np.ndarray, y: np.ndarray, ep: np.ndarray, k: int = 10) -> np.ndarray:
    """conf[a, b]: how often class b windows appear among the nearest other-episode neighbours of class a."""
    sim = z @ z.T
    sim[ep[:, None] == ep[None, :]] = -np.inf
    nn_idx = np.argsort(-sim, axis=1)[:, :k]
    conf = np.zeros((N_CAUSES, N_CAUSES))
    for i, nbrs in enumerate(nn_idx):
        for j in nbrs:
            if y[j] != y[i]:
                conf[y[i], y[j]] += 1
    return conf


def sample_batches(y, ep, n_batches, P, K, conf, rng):
    classes = np.unique(y)
    by_class = {c: np.where(y == c)[0] for c in classes}
    batches = []
    for _ in range(n_batches):
        if conf is not None and conf.sum() > 0:
            seed = rng.choice(classes)
            p = conf[seed][classes].astype(float)
            p[classes == seed] = 0
            p = (p + 0.05 * p.sum() / max(len(classes), 1) + 1e-6) if p.sum() > 0 else np.ones(len(classes))
            p[classes == seed] = 0
            extra = rng.choice(classes, size=min(P - 1, len(classes) - 1), replace=False, p=p / p.sum())
            chosen = np.concatenate([[seed], extra])
        else:
            chosen = rng.choice(classes, size=min(P, len(classes)), replace=False)
        idx = []
        for c in chosen:
            rows = by_class[c]
            eps = np.unique(ep[rows]); rng.shuffle(eps)
            picks = []
            while len(picks) < K:  # cycle over episodes so positives come from different incidents
                for e in eps:
                    cand = rows[ep[rows] == e]
                    picks.append(rng.choice(cand))
                    if len(picks) == K:
                        break
            idx.extend(picks)
        batches.append(np.array(idx))
    return batches


# ---------------------------------------------------------------------------------------- losses
def supcon_hard(z, y, ep, tau, beta):
    B = len(y)
    sim = z @ z.T
    eye = torch.eye(B, dtype=torch.bool)
    same = y[:, None] == y[None, :]
    pos = same & ~eye
    neg = ~same
    pos_w = pos.float() * (1 - 0.7 * (ep[:, None] == ep[None, :]).float())  # de-emphasise same-episode twins
    logw = torch.zeros_like(sim)
    if beta > 0:  # hard-negative reweighting: harder (more similar) negatives weigh more, mean weight = 1
        w = torch.exp(beta * sim.detach()) * neg
        w = w / (w.sum(1, keepdim=True) / neg.sum(1, keepdim=True).clamp(min=1)).clamp(min=1e-8)
        logw = torch.where(neg, torch.log(w.clamp(min=1e-8)), logw)
    logits = (sim / tau).masked_fill(eye, float("-inf"))
    denom = torch.logsumexp(logits + logw, dim=1, keepdim=True)
    logprob = logits - denom
    valid = pos_w.sum(1) > 0
    loss = -(pos_w * logprob.masked_fill(eye, 0)).sum(1) / pos_w.sum(1).clamp(min=1e-6)
    return loss[valid].mean()


def text_infonce(t_pred, t_true, ep, tau=0.1):
    logits = t_pred @ t_true.T / tau
    mask = (ep[:, None] == ep[None, :]) & ~torch.eye(len(ep), dtype=torch.bool)  # same-episode texts are not negatives
    logits = logits.masked_fill(mask, float("-inf"))
    tgt = torch.arange(len(ep))
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


# ---------------------------------------------------------------------------------------- training
def knn_accuracy(z_mem, y_mem, z_q, y_q, k=5):
    sim = z_q @ z_mem.T
    idx = np.argsort(-sim, axis=1)[:, :k]
    votes = np.zeros((len(z_q), N_CAUSES))
    for r in range(len(z_q)):
        np.add.at(votes[r], y_mem[idx[r]], np.exp(sim[r, idx[r]] / 0.1))
    return float((votes.argmax(1) == y_q).mean())


def train_encoder(bank: CaseBank, fit_rows: np.ndarray, val_rows: np.ndarray, cfg: TrainConfig) -> TrainedEncoder:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    spec = VARIANTS[cfg.variant]
    v_fit, v_val = bank.views.take(fit_rows), bank.views.take(val_rows)
    builder = InputBuilder(spec, cfg.quantile).fit(v_fit)
    model = IncidentEncoder(make_encoder_config(spec, builder, bank.te.dim, cfg.width, cfg.emb))
    x_fit, x_val = builder(v_fit), builder(v_val)
    y_fit, y_val = bank.y[fit_rows], bank.y[val_rows]
    ep_fit = bank.episode[fit_rows]
    t_fit = torch.from_numpy(v_fit.text)
    yt, ept = torch.from_numpy(y_fit), torch.from_numpy(ep_fit)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps_per_epoch = max(len(fit_rows) // (cfg.P * cfg.K), 4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch, pct_start=0.15)
    best, best_state, bad, conf = -1.0, None, 0, None

    for epoch in range(cfg.epochs):
        model.train()
        batches = sample_batches(y_fit, ep_fit, steps_per_epoch, cfg.P, cfg.K, conf if spec["hard"] else None, rng)
        for idx in batches:
            it = torch.from_numpy(idx)
            planes = x_fit["planes"][it]
            planes = planes + cfg.noise * torch.randn_like(planes)
            if rng.random() < 0.3:  # random temporal cut-out
                a = int(rng.integers(0, 100)); planes[..., a:a + int(rng.integers(8, 28))] = 0
            desc_b, glob_b = x_fit["desc"][it], x_fit["glob"][it]
            if cfg.desc_noise > 0:
                desc_b = desc_b + cfg.desc_noise * torch.randn_like(desc_b)
                glob_b = glob_b + cfg.desc_noise * torch.randn_like(glob_b)
            out = model(planes, desc_b, glob_b, channel_drop=cfg.channel_drop)
            if spec["head"]:
                loss = F.cross_entropy(out["logits"], yt[it], label_smoothing=0.1)
            else:
                loss = supcon_hard(out["z"], yt[it], ept[it], cfg.tau, cfg.beta if spec["hard"] else 0.0)
                if spec["text"]:
                    loss = loss + cfg.lambda_text * text_infonce(out["t"], t_fit[it], ept[it])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()

        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            enc = TrainedEncoder(model, builder, cfg.variant)
            e_fit, e_val = enc.embed(v_fit), enc.embed(v_val)
            if spec["head"]:
                score = float((e_val["logits"].argmax(1) == y_val).mean())
            else:
                score = knn_accuracy(e_fit["z"], y_fit, e_val["z"], y_val)
                if spec["hard"]:
                    conf = confusability(e_fit["z"], y_fit, ep_fit)
            if score > best:
                best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    model.load_state_dict(best_state)
    enc = TrainedEncoder(model, builder, cfg.variant)
    enc.val_score = best
    return enc
