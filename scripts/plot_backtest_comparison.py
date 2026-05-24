#!/usr/bin/env python3
"""Combine several backtest NAV files into one comparison chart."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_nav(model_name: str) -> pd.Series:
    nav_path = ROOT / "output" / model_name / "backtest" / "资金曲线.csv"
    if not nav_path.exists():
        raise FileNotFoundError(nav_path)
    df = pd.read_csv(nav_path, index_col=0)
    if "nav" not in df.columns:
        raise ValueError(f"{nav_path} does not contain nav column")
    s = df["nav"].dropna().astype(float)
    s.name = model_name
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot multiple backtest NAV curves.")
    parser.add_argument("--models", nargs="+", default=["equal_fusion", "ic_weighted", "icir_weighted", "GRU"])
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "comparison"))
    args = parser.parse_args()

    curves = [load_nav(name) for name in args.models]
    combined = pd.concat(curves, axis=1).sort_index()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_dir / "nav_comparison.csv")

    ax = combined.plot(figsize=(12, 6), linewidth=1.5)
    ax.set_title("Backtest NAV Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("NAV")
    ax.grid(True, alpha=0.25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_dir / "nav_comparison.png", dpi=160)
    plt.close(fig)
    print(f"saved {out_dir / 'nav_comparison.csv'}")
    print(f"saved {out_dir / 'nav_comparison.png'}")


if __name__ == "__main__":
    main()
