#!/usr/bin/env python3
"""Compute portfolio weight dispersion metrics from backtest selections."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["equal_fusion", "ic_weighted", "icir_weighted", "GRU", "FactorVAE_Plus"]
DISPLAY_NAMES = {
    "equal_fusion": "Equal Fusion",
    "ic_weighted": "IC Weighted",
    "icir_weighted": "ICIR Weighted",
    "GRU": "GRU",
    "FactorVAE_Plus": "FactorVAE Plus",
}


def daily_metrics(group: pd.DataFrame) -> dict[str, float]:
    weights = pd.to_numeric(group["目标权重"], errors="coerce")
    weights = weights[np.isfinite(weights) & (weights > 0)]
    if weights.empty:
        return {}

    weights = weights / weights.sum()
    n = len(weights)
    hhi = float(np.square(weights).sum())
    entropy = float(-(weights * np.log(weights)).sum())
    return {
        "selection_count": float(n),
        "hhi": hhi,
        "effective_stock_count": float(1.0 / hhi) if hhi > 0 else np.nan,
        "normalized_entropy": entropy / np.log(n) if n > 1 else 0.0,
        "top10_weight": float(weights.sort_values(ascending=False).head(10).sum()),
        "max_weight": float(weights.max()),
        "weight_std": float(weights.std(ddof=0)),
    }


def summarize_model(model_name: str) -> dict[str, float | str]:
    path = ROOT / "output" / model_name / "backtest" / "选股结果.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    required = {"选股日期", "目标权重"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    rows = []
    for _, group in df.groupby("选股日期", sort=True):
        metrics = daily_metrics(group)
        if metrics:
            rows.append(metrics)
    if not rows:
        raise ValueError(f"no valid target weights in {path}")

    daily = pd.DataFrame(rows)
    summary = daily.mean(numeric_only=True).to_dict()
    summary["model"] = DISPLAY_NAMES.get(model_name, model_name)
    summary["days"] = int(len(daily))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze target weight balance metrics.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "comparison"))
    args = parser.parse_args()

    rows = [summarize_model(model) for model in args.models]
    out = pd.DataFrame(rows)
    cols = [
        "model",
        "days",
        "selection_count",
        "effective_stock_count",
        "normalized_entropy",
        "hhi",
        "top10_weight",
        "max_weight",
        "weight_std",
    ]
    out = out[cols]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "weight_balance_metrics.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(out.to_markdown(index=False, floatfmt=".4f"))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
