#!/usr/bin/env python3
"""Generate equal-weight, IC-weight, and ICIR-weight factor-fusion scores."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import default_config


METHOD_OUTPUT_NAMES = {
    "equal": "equal_fusion",
    "ic": "ic_weighted",
    "icir": "icir_weighted",
}


def resolve_columns(df: pd.DataFrame, label_col: str, num_features: int | None) -> list[str]:
    label_cols = [c for c in df.columns if str(c).startswith("LABEL")]
    env_cols = [c for c in df.columns if str(c).startswith(("month_", "year_"))]
    feature_cols = [c for c in df.columns if c not in label_cols and c not in env_cols]
    if label_col not in df.columns:
        raise ValueError(f"label column not found: {label_col}")
    if num_features is not None:
        feature_cols = feature_cols[:num_features]
    return feature_cols


def cross_sectional_zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    grouped = df[cols].groupby(level="datetime", sort=False)
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    out = (df[cols] - mean) / std
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def compute_daily_ic(df: pd.DataFrame, feature_cols: list[str], label_col: str) -> pd.DataFrame:
    rows = []
    dates = []
    needed = feature_cols + [label_col]
    for dt, group in df[needed].groupby(level="datetime", sort=True):
        x = group[feature_cols].astype(float)
        y = group[label_col].astype(float)
        y_std = y.std(ddof=0)
        if not np.isfinite(y_std) or y_std <= 0:
            rows.append(pd.Series(np.nan, index=feature_cols))
            dates.append(dt)
            continue
        x_std = x.std(axis=0, ddof=0).replace(0, np.nan)
        cov = x.sub(x.mean(axis=0), axis=1).mul(y - y.mean(), axis=0).mean(axis=0)
        rows.append(cov / (x_std * y_std))
        dates.append(dt)
    return pd.DataFrame(rows, index=pd.to_datetime(dates), columns=feature_cols)


def normalize_factor_weights(weights: pd.Series) -> pd.Series:
    weights = weights.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    denom = weights.abs().sum()
    if not np.isfinite(denom) or denom <= 0:
        return pd.Series(1.0 / len(weights), index=weights.index)
    return weights / denom


def get_factor_weights(
    method: str,
    date,
    feature_cols: list[str],
    daily_ic: pd.DataFrame | None,
    rolling_window: int,
    min_history: int,
) -> pd.Series:
    if method == "equal":
        return pd.Series(1.0 / len(feature_cols), index=feature_cols)

    hist = daily_ic.loc[daily_ic.index < pd.Timestamp(date)] if daily_ic is not None else pd.DataFrame()
    if rolling_window and rolling_window > 0:
        hist = hist.tail(rolling_window)
    if len(hist) < min_history:
        return pd.Series(1.0 / len(feature_cols), index=feature_cols)

    if method == "ic":
        weights = hist.mean(axis=0)
    elif method == "icir":
        weights = hist.mean(axis=0) / hist.std(axis=0, ddof=0).replace(0, np.nan)
    else:
        raise ValueError(f"unsupported method: {method}")

    return normalize_factor_weights(weights.reindex(feature_cols))


def save_method_outputs(
    method: str,
    scores: pd.Series,
    weight_rows: list[dict],
    output_root: Path,
) -> None:
    out_name = METHOD_OUTPUT_NAMES[method]
    out_dir = output_root / out_name
    scores_dir = out_dir / "scores"
    weights_dir = out_dir / "weights"
    scores_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    long_df = scores.rename("score").reset_index()
    long_df["datetime"] = pd.to_datetime(long_df["datetime"])
    score_matrix = long_df.pivot_table(
        index="datetime",
        columns="instrument",
        values="score",
        aggfunc="first",
    ).sort_index()
    score_matrix.to_pickle(scores_dir / "scores_from_model.pkl")
    score_matrix.to_csv(scores_dir / "scores_from_model.csv")

    if weight_rows:
        weights_df = pd.DataFrame(weight_rows)
        weights_df.to_csv(weights_dir / "factor_weights.csv", index=False)

    print(f"{method}: saved scores {score_matrix.shape} -> {scores_dir / 'scores_from_model.pkl'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate factor-fusion score matrices.")
    parser.add_argument("--data-path", default=str(ROOT / "data" / "csi_data_pro.pkl"))
    parser.add_argument("--label-col", default="LABEL1")
    parser.add_argument("--num-features", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=["equal", "ic", "icir"], choices=["equal", "ic", "icir"])
    parser.add_argument("--rolling-window", type=int, default=252)
    parser.add_argument("--min-history", type=int, default=20)
    parser.add_argument("--start", default=default_config.data.test_start)
    parser.add_argument("--end", default=default_config.data.test_end)
    parser.add_argument("--output-root", default=str(ROOT / "output"))
    args = parser.parse_args()

    df = pd.read_pickle(args.data_path).sort_index()
    feature_cols = resolve_columns(df, args.label_col, args.num_features)
    z_features = cross_sectional_zscore(df, feature_cols)
    label_df = df[[args.label_col]]
    work_df = z_features.join(label_df)

    needs_ic = any(m in {"ic", "icir"} for m in args.methods)
    daily_ic = compute_daily_ic(work_df, feature_cols, args.label_col) if needs_ic else None

    date_index = work_df.index.get_level_values("datetime")
    test_mask = (date_index >= pd.Timestamp(args.start)) & (date_index <= pd.Timestamp(args.end))
    test_features = work_df.loc[test_mask, feature_cols]
    output_root = Path(args.output_root)

    for method in args.methods:
        score_parts = []
        weight_rows = []
        for dt, x_day in test_features.groupby(level="datetime", sort=True):
            weights = get_factor_weights(
                method=method,
                date=dt,
                feature_cols=feature_cols,
                daily_ic=daily_ic,
                rolling_window=args.rolling_window,
                min_history=args.min_history,
            )
            day_scores = x_day.mul(weights, axis=1).sum(axis=1)
            score_parts.append(day_scores)
            weight_rows.extend(
                {"datetime": dt, "factor": factor, "weight": float(weight)}
                for factor, weight in weights.items()
            )

        scores = pd.concat(score_parts).sort_index() if score_parts else pd.Series(dtype=float)
        save_method_outputs(method, scores, weight_rows, output_root)


if __name__ == "__main__":
    main()
