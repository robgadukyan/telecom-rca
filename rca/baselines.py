"""Non-retrieval and shallow-retrieval baselines, all trained on exactly the rows the RG-RCA memory sees."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rca.config import N_CAUSES
from rca.data.bank import CaseBank


def _full_proba(model, X, n=N_CAUSES) -> np.ndarray:
    p = np.zeros((len(X), n))
    p[:, model.classes_] = model.predict_proba(X)
    return p


def _knn_proba(sim: np.ndarray, y_mem: np.ndarray, k: int = 10, tau: float = 0.07) -> np.ndarray:
    idx = np.argsort(-sim, axis=1)[:, :k]
    out = np.full((len(sim), N_CAUSES), 1e-3)
    for r in range(len(sim)):
        w = np.exp((sim[r, idx[r]] - sim[r, idx[r]].max()) / tau)
        np.add.at(out[r], y_mem[idx[r]], w / w.sum())
    return out / out.sum(1, keepdims=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1).astype(np.float64)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def run_baselines(bank: CaseBank, mem_rows: np.ndarray, test_rows: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    """Returns {name: (N_test, 11) probability matrix}. `mem_rows` = every labelled training case."""
    V, y = bank.views, bank.y[mem_rows]
    out: dict[str, np.ndarray] = {}
    ctx_tr, ctx_te = bank.context[mem_rows], bank.context[test_rows]

    # --- tabular models on the same handcrafted scale-aware features (+ zone/application context) ---
    X_tr = np.concatenate([V.flat[mem_rows], ctx_tr], axis=1)
    X_te = np.concatenate([V.flat[test_rows], ctx_te], axis=1)
    sc = StandardScaler().fit(X_tr)
    out["LogReg (features)"] = _full_proba(LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X_tr), y), sc.transform(X_te))
    out["HistGB (features)"] = _full_proba(
        HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_depth=4, random_state=seed).fit(X_tr, y), X_te)
    out["RandForest (features)"] = _full_proba(
        RandomForestClassifier(300, n_jobs=8, random_state=seed).fit(X_tr, y), X_te)

    # --- nearest-neighbour retrieval on simpler representations (what a naive RAG-for-time-series would do) ---
    P_tr, P_te = V.take(mem_rows), V.take(test_rows)
    out["kNN raw shape (z-norm)"] = _knn_proba(_unit(P_te.planes["shape"]) @ _unit(P_tr.planes["shape"]).T, y)
    out["kNN raw scale"] = _knn_proba(_unit(P_te.planes["scale"]) @ _unit(P_tr.planes["scale"]).T, y)
    out["kNN features"] = _knn_proba(_unit(sc.transform(X_te)) @ _unit(sc.transform(X_tr)).T, y)

    # --- metadata only: zone / application context prior (exposes shortcuts in the benchmark) ---
    meta_tr = np.concatenate([ctx_tr, bank.meta.scenario.iloc[mem_rows].str.startswith("anomalous/jammer").to_numpy()[:, None]], 1)
    meta_te = np.concatenate([ctx_te, bank.meta.scenario.iloc[test_rows].str.startswith("anomalous/jammer").to_numpy()[:, None]], 1)
    out["Context only"] = _full_proba(LogisticRegression(C=1.0, max_iter=1000).fit(meta_tr, y), meta_te)

    prior = np.bincount(y, minlength=N_CAUSES) / len(y)
    out["Majority class"] = np.tile(prior, (len(test_rows), 1))
    return out
