#!/usr/bin/env python3
"""Combine backtest NAV files into one report-style HTML chart."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = ["equal_fusion", "ic_weighted", "icir_weighted", "GRU", "FactorVAE_Plus"]
DISPLAY_NAMES = {
    "equal_fusion": "Equal Fusion",
    "ic_weighted": "IC Weighted",
    "icir_weighted": "ICIR Weighted",
    "GRU": "GRU",
    "FactorVAE_Plus": "FactorVAE Plus",
}
COLORS = {
    "Equal Fusion": "#E74C3C",
    "IC Weighted": "#3498DB",
    "ICIR Weighted": "#2ECC71",
    "GRU": "#F39C12",
    "FactorVAE Plus": "#9B59B6",
    "沪深300": "#4D5656",
}


def find_nav_file(model_name: str) -> tuple[Path, pd.DataFrame]:
    backtest_dir = ROOT / "output" / model_name / "backtest"
    if not backtest_dir.exists():
        raise FileNotFoundError(f"Backtest directory not found: {backtest_dir}")

    for csv_path in sorted(backtest_dir.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path, index_col=0)
        except Exception:
            continue
        if "nav" in df.columns:
            return csv_path, df
    raise FileNotFoundError(f"No NAV csv with a 'nav' column found in {backtest_dir}")


def load_nav(model_name: str) -> tuple[pd.Series, pd.Series | None]:
    nav_path, df = find_nav_file(model_name)
    nav = df["nav"].dropna().astype(float)
    nav.name = DISPLAY_NAMES.get(model_name, model_name)

    bench = None
    if "bench_nav" in df.columns:
        bench = df["bench_nav"].dropna().astype(float)
        bench.name = "沪深300"

    print(f"loaded {model_name}: {nav_path.name}, rows={len(nav)}")
    return nav, bench


def calc_drawdown(nav: pd.Series) -> pd.Series:
    nav = pd.to_numeric(nav, errors="coerce").dropna()
    return nav / nav.cummax() - 1.0


def fmt_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{value:.2%}"


def fmt_num(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{value:.4f}"


def calc_metrics(combined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    benchmark = combined["沪深300"].dropna() if "沪深300" in combined.columns else None
    for column in combined.columns:
        nav = pd.to_numeric(combined[column], errors="coerce").dropna()
        if nav.empty:
            continue

        returns = nav.pct_change().dropna()
        periods = max(len(nav) - 1, 1)
        final_nav = float(nav.iloc[-1])
        total_return = final_nav / float(nav.iloc[0]) - 1.0
        annual_return = (1.0 + total_return) ** (252.0 / periods) - 1.0
        annual_vol = float(returns.std() * (252.0**0.5)) if not returns.empty else 0.0
        sharpe = float(returns.mean() / returns.std() * (252.0**0.5)) if returns.std() != 0 else None
        max_dd = float(calc_drawdown(nav).min())
        win_rate = float((returns > 0).mean()) if not returns.empty else None

        excess_return = None
        if benchmark is not None and column != "沪深300":
            aligned = pd.concat([nav, benchmark], axis=1).dropna()
            if not aligned.empty:
                excess_return = float(aligned.iloc[-1, 0] / aligned.iloc[-1, 1] - 1.0)

        rows.append(
            {
                "曲线": column,
                "末值": fmt_num(final_nav),
                "累计收益": fmt_pct(total_return),
                "年化收益": fmt_pct(annual_return),
                "年化波动": fmt_pct(annual_vol),
                "最大回撤": fmt_pct(max_dd),
                "夏普": fmt_num(sharpe),
                "胜率": fmt_pct(win_rate),
                "相对沪深300": fmt_pct(excess_return),
            }
        )
    return pd.DataFrame(rows)


def build_html(combined: pd.DataFrame, html_path: Path) -> None:
    # Layout and interactions follow the report style used in backtest/plot_results.py.
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "table", "rowspan": 2}], [{"type": "xy"}, None]],
        shared_xaxes=True,
        vertical_spacing=0.06,
        horizontal_spacing=0.04,
        row_heights=[0.68, 0.32],
        column_widths=[0.76, 0.24],
    )

    for column in combined.columns:
        is_benchmark = column == "沪深300"
        color = COLORS.get(column)
        fig.add_trace(
            go.Scatter(
                x=combined.index,
                y=combined[column],
                mode="lines",
                name=column,
                line={
                    "width": 2.7 if is_benchmark else 2.2,
                    "dash": "dash" if is_benchmark else "solid",
                    "color": color,
                },
                hovertemplate="%{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )

        dd = calc_drawdown(combined[column])
        fig.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd,
                mode="lines",
                name=f"{column} 回撤",
                showlegend=False,
                line={"width": 1.25, "dash": "dash" if is_benchmark else "solid", "color": color},
                opacity=0.72,
                hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>",
            ),
            row=2,
            col=1,
        )

    metrics = calc_metrics(combined)
    fig.add_trace(
        go.Table(
            header={
                "values": list(metrics.columns),
                "fill_color": "#EEF2F5",
                "font": {"color": "#2C3E50", "size": 12},
                "align": "left",
                "height": 30,
            },
            cells={
                "values": [metrics[col].tolist() for col in metrics.columns],
                "fill_color": "white",
                "font": {"color": "#2C3E50", "size": 11},
                "align": "left",
                "height": 26,
            },
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title={
            "text": "五种权重方法资金曲线对比",
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 22, "color": "#2C3E50"},
        },
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=1680,
        height=820,
        hovermode="x unified",
        hoverlabel={"bgcolor": "rgba(255,255,255,0.92)", "font_size": 12},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0.8)",
        },
        margin={"l": 72, "r": 36, "t": 96, "b": 58},
        updatemenus=[
            {
                "buttons": [
                    {"label": "线性 y轴", "method": "relayout", "args": [{"yaxis.type": "linear"}]},
                    {"label": "Log y轴", "method": "relayout", "args": [{"yaxis.type": "log"}]},
                ],
                "direction": "right",
                "x": 0.0,
                "xanchor": "left",
                "y": 1.11,
                "yanchor": "top",
            }
        ],
    )
    fig.update_xaxes(
        showspikes=True,
        spikemode="across+marker",
        spikesnap="cursor",
        spikedash="solid",
        spikethickness=1,
        showgrid=True,
        gridcolor="#EEF2F5",
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Date",
        showspikes=True,
        spikemode="across+marker",
        spikesnap="cursor",
        spikedash="solid",
        spikethickness=1,
        showgrid=True,
        gridcolor="#EEF2F5",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="NAV",
        showspikes=True,
        spikemode="across",
        tickformat=".2f",
        showgrid=True,
        gridcolor="#EEF2F5",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Drawdown",
        tickformat=".0%",
        showspikes=True,
        spikemode="across",
        showgrid=True,
        gridcolor="#EEF2F5",
        row=2,
        col=1,
    )
    fig.write_html(html_path, include_plotlyjs=True, full_html=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot multiple backtest NAV curves.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "comparison"))
    parser.add_argument("--csv-name", default="nav_comparison_5models.csv")
    parser.add_argument("--html-name", default="nav_comparison_5models.html")
    args = parser.parse_args()

    curves: list[pd.Series] = []
    benchmark: pd.Series | None = None
    for model_name in args.models:
        nav, bench = load_nav(model_name)
        curves.append(nav)
        if benchmark is None and bench is not None:
            benchmark = bench

    if benchmark is not None:
        curves.append(benchmark)

    combined = pd.concat(curves, axis=1).sort_index()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / args.csv_name
    html_path = out_dir / args.html_name
    combined.to_csv(csv_path, encoding="utf-8-sig")
    build_html(combined, html_path)

    print(f"saved {csv_path}")
    print(f"saved {html_path}")


if __name__ == "__main__":
    main()
