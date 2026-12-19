"""Aggregate saved experiment folds into machine-readable tables and a short report.

Example:
    python -m rca.eval.summarize --input results/folds --output results/report
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from rca.eval.metrics import (
    aurc,
    brier,
    classification,
    cluster_bootstrap,
    ece,
    nll,
    retrieval_quality,
)


def collect(input_dir: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    files = sorted(input_dir.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"No fold result .pkl files found in {input_dir}")

    rows = []
    raw: dict[str, dict] = {}
    for path in files:
        with path.open("rb") as stream:
            fold = pickle.load(stream)
        name = str(fold["fold"])
        raw[name] = fold
        protocol = "cv" if name.startswith("cv") else "lozo"
        y = np.asarray(fold["y"])
        groups = np.asarray([f"{name}:{episode}" for episode in fold["episode"]])
        for method, result in fold["methods"].items():
            proba = np.asarray(result["proba"])
            confidence = np.asarray(result.get("conf", proba.max(1)))
            correct = proba.argmax(1) == y
            metrics = classification(proba, y)
            metrics.update({
                "brier": brier(proba, y),
                "nll": nll(proba, y),
                "ece": ece(confidence, correct),
                "aurc": aurc(confidence, correct),
            })
            if "nn_cause" in result:
                metrics.update(retrieval_quality(np.asarray(result["nn_cause"]), y))
            for metric, value in metrics.items():
                rows.append({
                    "fold": name,
                    "protocol": protocol,
                    "method": method,
                    "metric": metric,
                    "value": float(value),
                })
    return pd.DataFrame(rows), raw


def aggregate(fold_metrics: pd.DataFrame, raw: dict[str, dict]) -> pd.DataFrame:
    results = []
    for (protocol, method), group in fold_metrics.groupby(["protocol", "method"], sort=True):
        for metric, values in group.groupby("metric", sort=True):
            scores = values.value.to_numpy(dtype=float)
            row = {
                "protocol": protocol,
                "method": method,
                "metric": metric,
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                "folds": len(scores),
            }
            if metric == "acc":
                correct_values = []
                episodes = []
                for fold_name, fold in raw.items():
                    if ("cv" if fold_name.startswith("cv") else "lozo") != protocol:
                        continue
                    result = fold["methods"].get(method)
                    if result is None:
                        continue
                    correct_values.extend((np.asarray(result["proba"]).argmax(1) == np.asarray(fold["y"])).tolist())
                    episodes.extend([f"{fold_name}:{episode}" for episode in fold["episode"]])
                if correct_values:
                    _, row["ci95_low"], row["ci95_high"] = cluster_bootstrap(
                        np.asarray(correct_values), np.asarray(episodes), n=2000, seed=0
                    )
            results.append(row)
    return pd.DataFrame(results)


def _report(summary: pd.DataFrame, fold_metrics: pd.DataFrame, raw: dict[str, dict]) -> str:
    sections = [
        "# Telecom RCA experiment summary",
        "",
        "Generated from saved fold predictions. Scores summarize the runs present in the input directory; "
        "the report does not imply that missing folds have been completed.",
        "",
    ]
    for protocol in ("cv", "lozo"):
        folds = sorted(name for name in raw if ("cv" if name.startswith("cv") else "lozo") == protocol)
        sections.extend([f"## {protocol.upper()} protocol", "", f"Completed folds: {', '.join(folds) or 'none'}.", ""])
        subset = summary[(summary.protocol == protocol) & (summary.metric == "macro_f1")].sort_values("mean", ascending=False)
        if subset.empty:
            sections.extend(["No results for this protocol.", ""])
            continue
        sections.extend(["| Method | Macro-F1 (mean ± fold SD) | Accuracy | Episode-bootstrap 95% CI |",
                         "|---|---:|---:|---:|"])
        for row in subset.itertuples():
            accuracy = summary[(summary.protocol == protocol) & (summary.method == row.method) &
                               (summary.metric == "acc")]
            if accuracy.empty:
                acc_text = "—"
                ci_text = "—"
            else:
                a = accuracy.iloc[0]
                acc_text = f"{a['mean']:.3f}"
                ci_text = (f"[{a['ci95_low']:.3f}, {a['ci95_high']:.3f}]"
                           if pd.notna(a.get("ci95_low")) else "not available")
            sections.append(f"| {row.method} | {row.mean:.3f} ± {row.std:.3f} | {acc_text} | {ci_text} |")
        sections.append("")
        full = subset[subset.method == "RG-RCA (full)"]
        baselines = subset[~subset.method.str.startswith("RG-RCA")]
        if not full.empty and not baselines.empty:
            proposed = float(full.iloc[0]["mean"])
            strongest = baselines.iloc[0]
            sections.append(
                f"On these folds, RG-RCA (full) macro-F1 is {proposed:.3f}; "
                f"the strongest non-RG-RCA baseline is {strongest['method']} at {strongest['mean']:.3f}. "
                "These results do not establish a classification advantage for the proposed method."
            )
            sections.append("")
    sections.extend([
        "## Interpretation notes",
        "",
        "- Fold standard deviation is descriptive; confidence intervals resample complete incident episodes.",
        "- The CV and leave-one-zone-out protocols answer different generalization questions and should not be pooled.",
        "- The held-out interactive demo is illustrative; use the complete grouped-fold results for research claims.",
        "- Retrieval and calibration metrics are in `summary.csv` and `fold_metrics.csv`; explanation faithfulness measurements are stored with each fold result.",
        "",
    ])
    return "\n".join(sections)


def write_report(input_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_metrics, raw = collect(input_dir)
    summary = aggregate(fold_metrics, raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.json").write_text(summary.to_json(orient="records", indent=2))
    (output_dir / "report.md").write_text(_report(summary, fold_metrics, raw))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the optional plot.")
    else:
        for protocol in ("cv", "lozo"):
            data = summary[(summary.protocol == protocol) & (summary.metric == "macro_f1")]
            if data.empty:
                continue
            data = data.sort_values("mean")
            fig, ax = plt.subplots(figsize=(10, max(4, 0.34 * len(data))))
            ax.barh(data.method, data["mean"], xerr=data["std"], color="#315d8f", capsize=3)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Macro-F1 (fold mean ± standard deviation)")
            ax.set_title(f"{protocol.upper()} evaluation")
            fig.tight_layout()
            fig.savefig(output_dir / f"{protocol}_macro_f1.png", dpi=180)
            plt.close(fig)
    return fold_metrics, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/folds"))
    parser.add_argument("--output", type=Path, default=Path("results/report"))
    args = parser.parse_args()
    _, summary = write_report(args.input, args.output)
    print(summary.to_string(index=False))
    print(f"\nReport written to {args.output}")


if __name__ == "__main__":
    main()
