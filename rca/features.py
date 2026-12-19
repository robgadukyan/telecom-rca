"""Scale-aware featurisation.

Everything here is fitted on *normal* windows only, so no anomaly label (and no anomalous test window)
influences the scaler or the context profiles.

Three views of a window are produced:
  scale    absolute magnitude, globally scaled per KPI (what a z-normalised view destroys)
  context  deviation from the normal behaviour of the same zone/application/mobility/congestion context
  shape    per-window z-normalised dynamics (the "normalised shape similarity" the proposal argues against)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from rca.config import CHANNELS, LOG_CHANNELS, N_CH, PROTOCOL_CODE

LOG_MASK = np.array([c in LOG_CHANNELS for c in CHANNELS])
EPS_FRAC = 0.02  # noise floor, as a fraction of a channel's global scale


def to_g(x: np.ndarray) -> np.ndarray:
    """Signed log1p on heavy-tailed channels, identity elsewhere. Works on (..., C)."""
    out = x.astype(np.float32, copy=True)
    out[..., LOG_MASK] = np.sign(x[..., LOG_MASK]) * np.log1p(np.abs(x[..., LOG_MASK]))
    return out


def from_g(g: np.ndarray) -> np.ndarray:
    out = g.astype(np.float32, copy=True)
    out[..., LOG_MASK] = np.sign(g[..., LOG_MASK]) * np.expm1(np.abs(g[..., LOG_MASK]))
    return out


def comp(z: np.ndarray, cap: float = 50.0) -> np.ndarray:
    """Sign-preserving log compression of z-scores so extreme deviations stay finite and comparable."""
    z = np.clip(z, -cap, cap)
    return np.sign(z) * np.log1p(np.abs(z))


def _ctx_key(row) -> tuple:
    return (row.zone, row.application, row.mobility, row.congestion)


class Featurizer:
    def __init__(self) -> None:
        self.mu = self.sigma = None
        self.profiles: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.app_profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.global_profile = None

    # ------------------------------------------------------------------ fit (normal data only)
    def fit(self, normal_windows: np.ndarray, normal_meta: pd.DataFrame) -> "Featurizer":
        g = to_g(normal_windows)
        flat = g.reshape(-1, N_CH)
        self.mu = np.median(flat, axis=0)
        iqr = np.subtract(*np.percentile(flat, [75, 25], axis=0)) / 1.349
        self.sigma = np.where(iqr > 1e-6, iqr, np.maximum(flat.std(axis=0), 1e-3)).astype(np.float32)
        self.eps = (EPS_FRAC * self.sigma).astype(np.float32)

        win_mean, win_std = g.mean(axis=1), g.std(axis=1)  # (N, C)
        keys = normal_meta.apply(_ctx_key, axis=1).to_numpy()
        for key in set(keys):
            sel = np.array([k == key for k in keys])
            self.profiles[key] = self._profile(win_mean[sel], win_std[sel])
        for app in normal_meta.application.unique():
            sel = (normal_meta.application == app).to_numpy()
            self.app_profiles[app] = self._profile(win_mean[sel], win_std[sel])
        self.global_profile = self._profile(win_mean, win_std)
        return self

    def _profile(self, win_mean: np.ndarray, win_std: np.ndarray):
        level_mu = win_mean.mean(axis=0)
        spread = win_std.mean(axis=0)
        total_sd = np.sqrt(win_mean.var(axis=0) + spread ** 2)
        return level_mu.astype(np.float32), np.maximum(total_sd, self.eps).astype(np.float32), spread.astype(np.float32)

    def profile_for(self, row) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = _ctx_key(row)
        if key in self.profiles:
            return self.profiles[key]
        # anomalies are recorded under stationary / no-congestion conditions; fall back gracefully
        alt = (row.zone, row.application, "No", "No")
        if alt in self.profiles:
            return self.profiles[alt]
        return self.app_profiles.get(row.application, self.global_profile)

    def profile_arrays(self, meta: pd.DataFrame):
        profs = [self.profile_for(r) for r in meta.itertuples()]
        return (np.stack([p[0] for p in profs]), np.stack([p[1] for p in profs]), np.stack([p[2] for p in profs]))

    # ------------------------------------------------------------------ views
    def views(self, windows: np.ndarray, meta: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return (N, C, T) float32 planes: scale, context, shape."""
        g = to_g(windows)
        ctx_mu, ctx_sd, _ = self.profile_arrays(meta)
        scale = np.clip((g - self.mu) / self.sigma, -10, 10)
        context = comp((g - ctx_mu[:, None, :]) / ctx_sd[:, None, :])
        m, s = g.mean(axis=1, keepdims=True), g.std(axis=1, keepdims=True)
        shape = np.clip((g - m) / (s + self.eps), -6, 6)
        return {k: v.transpose(0, 2, 1).astype(np.float32) for k, v in
                {"scale": scale, "context": context, "shape": shape}.items()}

    # ------------------------------------------------------------------ handcrafted per-channel descriptors
    DESC = ["dev", "dev_t1", "dev_t2", "dev_t3", "spread", "slope", "zeros", "peak",
            "trend_corr", "jump", "rough", "ac1", "zcr", "seg_dev", "seg_contrast"]
    # scale-free descriptors (what a per-window normalised "shape" view can express)
    SHAPE_ONLY = [i for i, n in enumerate(DESC) if n in ("trend_corr", "ac1", "zcr", "jump", "rough")]
    GLOBAL = ["seg_frac", "seg_start", "seg_energy"]

    def descriptors(self, windows: np.ndarray, meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel interpretable descriptors (N, C, D) and global anomaly-segment descriptors (N, 3).

        All deviation quantities are in units of the context's normal variability (sign-log compressed).
        """
        g = to_g(windows)
        ctx_mu, ctx_sd, ctx_spread = self.profile_arrays(meta)
        d = (g - ctx_mu[:, None, :]) / ctx_sd[:, None, :]  # (N, T, C)
        N, T, C = d.shape
        dcmp = comp(d)
        thirds = [d[:, i * T // 3:(i + 1) * T // 3].mean(axis=1) for i in range(3)]
        t = np.arange(T, dtype=np.float32) - (T - 1) / 2
        slope = (d * t[None, :, None]).mean(axis=1) / (t ** 2).mean()
        spread = np.log((g.std(axis=1) + self.eps) / (ctx_spread + self.eps))
        zeros = (windows == 0).mean(axis=1)
        peak = np.take_along_axis(d, np.abs(d).argmax(axis=1)[:, None, :], axis=1)[:, 0, :]
        dc = d - d.mean(axis=1, keepdims=True)
        trend_corr = (dc * t[None, :, None]).sum(1) / (np.sqrt((dc ** 2).sum(1) * (t ** 2).sum()) + 1e-6)
        diff = np.diff(d, axis=1)
        jump = comp(np.abs(diff).max(axis=1))
        rough = comp(diff.std(axis=1))
        ac1 = (dc[:, 1:] * dc[:, :-1]).sum(1) / ((dc ** 2).sum(1) + 1e-6)
        zcr = (np.diff(np.sign(dc), axis=1) != 0).mean(axis=1)

        # localise the anomalous segment from aggregate deviation energy, then describe it
        energy = uniform_filter1d(np.abs(dcmp).mean(axis=2), size=9, axis=1, mode="nearest")  # (N, T)
        lo, hi = energy.min(1, keepdims=True), energy.max(1, keepdims=True)
        mask = energy >= lo + 0.5 * (hi - lo)
        n_in = np.maximum(mask.sum(1, keepdims=True), 1)
        n_out = np.maximum((~mask).sum(1, keepdims=True), 1)
        inside = (dcmp * mask[:, :, None]).sum(1) / n_in
        outside = (dcmp * (~mask)[:, :, None]).sum(1) / n_out

        feats = [comp(d.mean(axis=1)), *[comp(x) for x in thirds], np.clip(spread, -6, 6), comp(slope), zeros,
                 comp(peak), trend_corr, jump, rough, ac1, zcr, inside, inside - outside]
        glob = np.concatenate([mask.mean(1, keepdims=True), mask.argmax(1)[:, None] / T, hi - lo], axis=1)
        return np.stack(feats, axis=2).astype(np.float32), glob.astype(np.float32)

    def flat_features(self, windows: np.ndarray, meta: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        desc, glob = self.descriptors(windows, meta)
        g = to_g(windows)
        absolute = np.clip((g.mean(axis=1) - self.mu) / self.sigma, -10, 10)  # scale-aware absolute level
        protos = sorted(set(PROTOCOL_CODE.values()))
        proto = [(windows[:, :, CHANNELS.index(ch)] == v).mean(axis=1) for ch in ("UL_Protocol", "DL_Protocol") for v in protos]
        X = np.concatenate([desc.reshape(len(desc), -1), absolute, np.stack(proto, axis=1), glob], axis=1)
        names = [f"{c}:{f}" for c in CHANNELS for f in self.DESC] + [f"{c}:abs" for c in CHANNELS] + \
                [f"{p}:frac{v}" for p in ("UL_Protocol", "DL_Protocol") for v in protos] + self.GLOBAL
        return X.astype(np.float32), names

    def absolute_level(self, windows: np.ndarray) -> np.ndarray:
        return np.clip((to_g(windows).mean(axis=1) - self.mu) / self.sigma, -10, 10).astype(np.float32)

    # ------------------------------------------------------------------ intervention used for faithfulness tests
    def neutralize(self, windows: np.ndarray, meta: pd.DataFrame, channels: np.ndarray) -> np.ndarray:
        """Replace selected channels with the context's normal level (a 'this KPI looks normal' intervention).

        channels: boolean mask (N, C) of channels to neutralise.
        """
        ctx_mu, _, _ = self.profile_arrays(meta)
        g = to_g(windows)
        g = np.where(channels[:, None, :], ctx_mu[:, None, :], g)
        return from_g(g)
