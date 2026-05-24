#!/usr/bin/env python3
"""
小工具：读取回测输出并用 `草稿/figure.py` 的绘图函数绘制并保存为 HTML
用法（项目根目录下运行）:
    python -m backtest.plot_results
输出:
    回测结果/资金曲线.html
"""
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import os
import plotly.graph_objects as go  # local import to avoid hard dependency at module import time
from plotly.subplots import make_subplots
from typing import Dict, Optional
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from config import default_config
# 为保持与草稿/figure.py 一致的绘图样式（右轴、最大回撤注释等），
# 直接在此文件中实现 generate_equity_html，避免跨模块导入，便于维护与发布。

def compute_max_drawdown(nav: pd.Series):
    """计算最大回撤并返回 (peak_idx, trough_idx, max_dd)"""
    nav = pd.to_numeric(nav).dropna()
    if nav.empty:
        return None, None, 0.0
    roll_max = nav.cummax()
    dd = (nav - roll_max) / roll_max
    min_dd = float(dd.min())
    trough = dd.idxmin()
    try:
        peak = nav.loc[:trough].idxmax()
    except Exception:
        peak = nav.index[0]
    return peak, trough, min_dd


def generate_equity_html(
    df: pd.DataFrame,
    data_dict: Dict[str, str],
    right_axis: Optional[Dict[str, str]] = None,
    title: str = "回测资金曲线（归一化）",
    out_html: Optional[Path] = None,
    pic_size: tuple = (1500, 572),
    chg: bool = False,
    rtn_add: pd.DataFrame = pd.DataFrame(),
    desc: Optional[str] = None,
    to_zero: bool = True,
    metrics_table: Optional[pd.DataFrame] = None,
):
    """
    在本模块内提供与草稿一致的绘图函数：
      - 支持多条左轴曲线（data_dict）
      - 支持一个右轴填充序列（right_axis）
      - 在主曲线上标注最大回撤（峰->谷与百分比）
      - 可直接保存为交互式 HTML（out_html）
    """
    if df is None or df.empty:
        logger.warning("generate_equity_html: empty df")
        return None

    draw_df = df.copy()
    # 设置时间序列
    time_data = draw_df["date"] if "date" in draw_df.columns else draw_df.index

    # 绘制左轴数据（如果 chg 为 True，先累乘）
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for key in data_dict:
        if chg:
            draw_df[data_dict[key]] = (draw_df[data_dict[key]] + 1).fillna(1).cumprod()
        
        # 为不同类型的曲线设置不同的线型
        if key == "沪深300":
            # 基准指数用灰色虚线
            fig.add_trace(go.Scatter(
                x=time_data, 
                y=draw_df[data_dict[key]], 
                name=key,
                mode='lines',
                line=dict(color='gray', width=2, dash='dash')
            ))
        elif key == "超额净值":
            # 超额净值用橙色实线
            fig.add_trace(go.Scatter(
                x=time_data, 
                y=draw_df[data_dict[key]], 
                name=key,
                mode='lines',
                line=dict(color='orange', width=2)
            ))
        else:
            fig.add_trace(go.Scatter(x=time_data, y=draw_df[data_dict[key]], name=key))

    # 绘制右轴数据（关键修改：最大回撤颜色改为浅粉色 lightpink）
    if right_axis:
        key = list(right_axis.keys())[0]
        if to_zero:
            fig.add_trace(
                go.Scatter(
                    x=time_data,
                    y=draw_df[right_axis[key]],
                    name=key + "(右轴)",
                    opacity=0.1,
                    marker_color="lightpink",
                    line=dict(width=0),
                    fill="tozeroy",
                    yaxis="y2",
                )
            )
        else:
            fig.add_trace(go.Scatter(x=time_data, y=draw_df[right_axis[key]], name=key + "(右轴)", yaxis="y2"))

    # 布局：尽量复刻草稿的样式与交互
    fig.update_layout(
        template="none",
        width=pic_size[0],
        height=pic_size[1],
        title={"text": title, "x": 170 / pic_size[0], "xanchor": "left"},
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(255,255,255,0.5)"),
        margin=dict(t=50),
        annotations=[dict(text=desc, xref="paper", yref="paper", x=0.005, y=1.05, showarrow=False,
                          font=dict(size=12, color="black"), align="left", bgcolor="rgba(255,255,255,0.8)")] if desc else [],
    )

    # 根据是否有右侧表格调整图表宽度
    x_limit = 0.73  # 默认给表格留出 27% 宽度
    if rtn_add.empty and metrics_table is None:
        x_limit = 0.98  # 没有表格时图表占满
    elif rtn_add.empty:
        x_limit = 0.73  # 只有指标表格
    elif metrics_table is None:
        x_limit = 0.73  # 只有 rtn_add 表格

    fig.update_layout(
        updatemenus=[
            dict(
                buttons=[
                    dict(label="线性 y轴", method="relayout", args=[{"yaxis.type": "linear"}]),
                    dict(label="Log y轴", method="relayout", args=[{"yaxis.type": "log"}]),
                ]
            )
        ],
        xaxis=dict(domain=[0.0, x_limit]),
    )

    fig.update_yaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="solid", spikethickness=1)
    fig.update_xaxes(
        showspikes=True, spikemode="across+marker", spikesnap="cursor", spikedash="solid", spikethickness=1
    )
    if not rtn_add.empty:
        # 把rtn放进图里（照抄草稿逻辑）
        try:
            rt = rtn_add.T
            if "最大回撤开始时间" in rt.columns:
                rt["最大回撤开始时间"] = rt["最大回撤开始时间"].astype(str).str.replace("00:00:00", "")
            if "最大回撤结束时间" in rt.columns:
                rt["最大回撤结束时间"] = rt["最大回撤结束时间"].astype(str).str.replace("00:00:00", "")
            rt = rt.T
            header_list = ["项目", "策略表现"] if rt.shape[1] == 1 else ["项目"] + list(rt.columns)
            rt.reset_index(drop=False, inplace=True)
            table_trace = go.Table(
                header=dict(values=header_list),
                cells=dict(values=rt.T.values.tolist()),
                domain=dict(x=[0.77, 1.0], y=[0.0, 0.79]),
            )
            fig.add_trace(table_trace)
            # 图例调一下位置
            fig.update_layout(legend=dict(x=0.8, y=1))
        except Exception:
            logger.exception("添加 rtn 表格失败")

    # 添加指标竖表（metrics_table）
    if metrics_table is not None and not metrics_table.empty:
        try:
            # 准备表格数据
            mt = metrics_table.copy()
            # 需要用百分比显示的指标
            pct_indicators = {"年化收益", "年化波动", "最大回撤", "胜率", "日均收益", "最大涨幅", "最大跌幅"}

            def format_value(val, indicator_name):
                if val is None:
                    return ""
                if not isinstance(val, float):
                    return str(val)
                if indicator_name in pct_indicators:
                    return f"{val:.2%}"
                elif abs(val) > 1.0:
                    return f"{val:.4f}"
                else:
                    return f"{val:.4f}"

            # 格式化数值
            for col in mt.columns:
                mt[col] = [format_value(x, idx) for idx, x in zip(mt.index, mt[col])]

            # 表头：第一列为空（指标名作为行标签），后续为列名
            header_values = [""] + list(mt.columns)
            # 单元格值：第一列为指标名，后续为各列值
            cell_values = [mt.index.tolist()] + [mt[col].tolist() for col in mt.columns]

            metrics_table_trace = go.Table(
                header=dict(values=header_values, fill_color="lightgrey", align="left"),
                cells=dict(values=cell_values, fill_color="white", align="left"),
                domain=dict(x=[0.77, 1.0], y=[0.0, 0.95]),  # 放在图表右边
            )
            fig.add_trace(metrics_table_trace)
        except Exception:
            logger.exception("添加指标表格失败")

    # 如果指定了输出路径，保存 HTML
    if out_html:
        try:
            out_html.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(out_html), include_plotlyjs="cdn")
            logger.info(f"已保存资金曲线 HTML: {out_html}")
        except Exception:
            logger.exception(f"保存 HTML 失败: {out_html}")

    # 返回 Figure（如需 HTML，可由调用方保存）
    return fig

# 输出目录按模型组织：output/<model_name>/backtest
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.joinpath("output")
MODEL_NAME = os.environ.get("MODEL_NAME") or getattr(default_config.training, "run_name", "default_model")
MODEL_OUT_DIR = OUTPUT_ROOT.joinpath(MODEL_NAME)
OUT_DIR = MODEL_OUT_DIR.joinpath("backtest")

def generate_equity_fig(df: pd.DataFrame,
                        drawdown_df: pd.DataFrame = None,
                        metrics: Dict = None,
                        title: str = "回测资金曲线（归一化）",
                        result_folder: Path = None,
                        out_filename: str = "资金曲线.html"):
    """
    生成 Plotly Figure，返回 fig 对象。df 应包含 date 列和至少一个以 'nav' 开头的净值列（如 nav, nav_smoothed）。
    drawdown_df 包含回撤序列（如 drawdown, drawdown_smoothed）。
    metrics 包含统计指标字典。
    如果提供 `result_folder`，函数会同时把生成的 HTML 保存到 result_folder/out_filename。
    """
    # 为保证与草稿中的绘图行为一致（包括右轴、最大回撤注释等），
    # 这里复用 backtest.plot_analysis.generate_equity_html 的实现。
    # generate_equity_html 接受 df、data_dict（图例名->列名）以及 right_axis 的映射。
    # 兼容性：若传入的是包含 'nav' 开头列的 df，则把这些列映射为图例名并传入画图函数。
    draw_df = df.copy()
    # 寻找以 nav 开头的列作为主图
    nav_cols = [c for c in draw_df.columns if str(c).startswith("nav")]
    if not nav_cols:
        # 退回到查找列名 'nav' 或直接使用第一列
        nav_cols = [draw_df.columns[0]]
    # 构造 data_dict：中文图例名 -> 列名
    data_dict = {}
    for c in nav_cols:
        if str(c) == "nav":
            data_dict["策略净值"] = c
        elif str(c) == "nav_smoothed" or "smoothed" in str(c):
            data_dict["策略净值（平滑）"] = c
        else:
            data_dict[str(c)] = c

    # 添加沪深300基准指数曲线
    if 'bench_nav' in draw_df.columns:
        data_dict["沪深300"] = 'bench_nav'
    
    # 添加超额净值曲线（如果有）
    if 'excess_nav' in draw_df.columns:
        data_dict["超额净值"] = 'excess_nav'

    # 构建 right_axis：回撤序列
    right_axis = None
    if drawdown_df is not None and not drawdown_df.empty:
        dd_cols = [c for c in drawdown_df.columns if str(c).startswith("drawdown")]
        if dd_cols:
            # 使用第一个回撤列
            dd_col = dd_cols[0]
            right_axis = {"回撤": dd_col}
            # 将回撤数据合并到 draw_df
            if "date" in draw_df.columns:
                draw_df = draw_df.merge(drawdown_df.reset_index().rename(columns={"index": "date"}), on="date", how="left")
            else:
                draw_df = draw_df.merge(drawdown_df, left_index=True, right_index=True, how="left")

    # 构建指标表格（竖表格式）
    metrics_table_df = None
    if metrics:
        # 使用字典收集数据，避免空 DataFrame 赋值问题
        all_metrics = {}
        key_translation = {
            "开始": "开始日期",
            "结束": "结束日期",
            "累计净值": "累计净值",
            "年化收益率": "年化收益",
            "年化波动率": "年化波动",
            "夏普比": "夏普比率",
            "最大回撤": "最大回撤",
            "收益回撤比": "收益/回撤",
            "胜率": "胜率",
            "日均收益": "日均收益",
            "盈亏比": "盈亏比",
            "单日最大涨幅": "最大涨幅",
            "单日最大跌幅": "最大跌幅",
        }

        for k, v in metrics.items():
            if v is None:
                continue
            # 简化键名（去掉"原始_"或"平滑_"前缀）
            short_k = k.split("_", 1)[-1] if "_" in k else k
            display_k = key_translation.get(short_k, short_k)
            # 确定列名（原始/平滑）
            prefix = "平滑" if k.startswith("平滑_") else "原始"

            if display_k not in all_metrics:
                all_metrics[display_k] = {}
            all_metrics[display_k][prefix] = v

        # 转换为 DataFrame
        metrics_table_df = pd.DataFrame.from_dict(all_metrics, orient="index")
        # 确保列顺序：原始在前，平滑在后
        col_order = []
        if any(not k.startswith("平滑_") for k in metrics.keys()):
            col_order.append("原始")
        if any(k.startswith("平滑_") for k in metrics.keys()):
            col_order.append("平滑")
        # 只保留存在的列
        col_order = [c for c in col_order if c in metrics_table_df.columns]
        if col_order:
            metrics_table_df = metrics_table_df.reindex(columns=col_order)

    # 构建描述文本（保留用于其他地方，可能为空）
    desc = None

    # 构建输出路径
    out_html = None
    if result_folder:
        out_html = Path(result_folder).joinpath(out_filename)

    # 调用绘图函数
    fig = generate_equity_html(draw_df, data_dict=data_dict, right_axis=right_axis, title=title,
                               out_html=out_html, chg=False, desc=desc, metrics_table=metrics_table_df)
    return fig

# 请通过调用 generate_equity_fig(df) 与 save_figure(fig, out_html) 来使用本模块


def save_figure(fig, out_html: Path):
    """保存 plotly 图为 HTML（包含 plotly js）"""
    try:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_html), include_plotlyjs="cdn")
        logger.info(f"已保存回测资金曲线 HTML: {out_html}")
    except Exception:
        logger.exception(f"保存 HTML 失败: {out_html}")


# ============================================================
# 以下是因子分析相关的绘图函数（参考草稿脚本风格添加）
# ============================================================

def fmt(val):
    """格式化数值"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if isinstance(val, float):
        if abs(val) <= 1.0:
            return f"{val:.2%}"
        else:
            return f"{val:.4f}"
    return str(val)


def draw_ic_plotly(x, y1, y2, title='', info='', pic_size=(1800, 600)):
    """IC/RankIC 绘图函数（参考草稿脚本风格）"""
    fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])
    
    # 柱状图（IC/RankIC）- 使用深色
    fig.add_trace(
        go.Bar(
            x=x,
            y=y1,
            name=y1.name if hasattr(y1, 'name') else 'IC',
            marker_color='#E74C3C',  # 深红色
            opacity=0.85,
        ),
        row=1, col=1, secondary_y=False
    )
    
    # 折线图（累计）- 使用深蓝色
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y2,
            name=y2.name if hasattr(y2, 'name') else '累计IC',
            mode='lines',
            line=dict(color='#2C3E50', width=2)
        ),
        row=1, col=1, secondary_y=True
    )
    
    fig.update_layout(
        plot_bgcolor='rgb(255, 255, 255)',
        width=pic_size[0],
        height=pic_size[1],
        title={'text': title, 'x': 0.5, 'y': 0.95, 'xanchor': 'center', 'font': {'color': '#2C3E50', 'size': 20}},
        xaxis=dict(domain=[0.0, 0.85]),
        legend=dict(x=0.85, y=1.0, bgcolor='white', bordercolor='gray', borderwidth=1),
        hovermode="x unified",
        margin=dict(l=60, r=60, t=60, b=40),
    )
    
    if info:
        # 安全获取中间位置的x值（兼容 DatetimeIndex 和普通 Series）
        mid_idx = len(x) // 2
        if hasattr(x, 'iloc'):
            x_mid = x.iloc[mid_idx]
        elif hasattr(x, '__getitem__'):
            x_mid = x[mid_idx]
        else:
            x_mid = x
        fig.add_annotation(
            x=x_mid,
            y=0.6,
            text=info,
            showarrow=False,
            font=dict(size=14)
        )
    
    return fig


def draw_line_plotly(x, y_dict, y2=None, update_xticks=False, if_log=False, title='', pic_size=(1800, 600)):
    """多根折线图绘图函数"""
    fig = make_subplots(specs=[[{"secondary_y": True}]] if y2 is not None else [[{}]])
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C', '#E67E22', '#34495E']
    
    for i, (name, y_data) in enumerate(y_dict.items()):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(x=x, y=y_data, mode='lines', name=name, line=dict(width=1.5, color=color)),
            secondary_y=False
        )
    
    if y2 is not None:
        fig.add_trace(
            go.Scatter(x=x, y=y2, mode='lines', name='多空净值', line=dict(width=2.5, dash='dot', color='#E74C3C')),
            secondary_y=True
        )
    
    fig.update_layout(
        plot_bgcolor='rgb(255, 255, 255)',
        width=pic_size[0],
        height=pic_size[1],
        title={'text': title, 'x': 0.5, 'y': 0.95, 'xanchor': 'center', 'font': {'color': '#2C3E50', 'size': 20}},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor='rgba(255,255,255,0.8)'),
        hovermode="x unified",
        margin=dict(l=60, r=60, t=60, b=40),
    )
    
    if update_xticks:
        fig.update_xaxes(showspikes=True, spikemode="across+marker")
    fig.update_yaxes(type="log" if if_log else "linear", showspikes=True, spikemode="across")
    
    return fig


def draw_bar_plotly(x, y, title='', pic_size=(1800, 600), y_range=False, color='#3498DB'):
    """柱状图绘图函数"""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=y, marker_color=color, opacity=0.85))
    
    fig.update_layout(
        plot_bgcolor='rgb(255, 255, 255)',
        width=pic_size[0],
        height=pic_size[1],
        title={'text': title, 'x': 0.5, 'y': 0.95, 'xanchor': 'center', 'font': {'color': '#2C3E50', 'size': 20}},
        xaxis=dict(domain=[0.0, 0.85]),
        legend=dict(x=0.85, y=1.0, bgcolor='white', bordercolor='gray', borderwidth=1),
        hovermode="x unified",
        margin=dict(l=60, r=60, t=60, b=40),
    )
    
    if y_range:
        fig.update_yaxes(range=y_range)
    
    return fig


def generate_ic_analysis_fig(ic_series: pd.Series,
                              rankic_series: pd.Series,
                              metrics: Dict,
                              title: str = "IC/RankIC 时间序列分析",
                              pic_size: tuple = (1800, 600),
                              result_folder: Path = None,
                              out_filename: str = "ic_analysis.html"):
    """生成 IC/RankIC 时间序列分析图"""
    if ic_series.empty and rankic_series.empty:
        logger.warning("IC 和 RankIC 序列都为空")
        return None
    
    # 计算累计曲线
    ic_cumsum = ic_series.cumsum() if not ic_series.empty else pd.Series(dtype=float)
    rankic_cumsum = rankic_series.cumsum() if not rankic_series.empty else pd.Series(dtype=float)
    
    # 构建 info 字符串
    ic_mean = metrics.get("IC", float("nan"))
    ic_ir = metrics.get("IC_IR", float("nan"))
    ic_win_rate = metrics.get("IC_胜率", float("nan"))
    
    ic_info = f"IC均值: {fmt(ic_mean)} | IC_IR: {fmt(ic_ir)} | IC胜率: {fmt(ic_win_rate)}"
    
    result_fig = None
    
    # 绘制 IC 图
    if not ic_series.empty:
        ic_fig = draw_ic_plotly(
            x=ic_series.index,
            y1=ic_series,
            y2=ic_cumsum,
            title=f"IC时间序列（{title}）",
            info=ic_info,
            pic_size=pic_size
        )
        if result_folder:
            out_path = Path(result_folder) / "ic_analysis.html"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ic_fig.write_html(str(out_path), include_plotlyjs="cdn")
            logger.info(f"已保存: {out_path}")
        result_fig = ic_fig
    
    # 绘制 RankIC 图
    if not rankic_series.empty and not rankic_series.equals(ic_series):
        rankic_mean = metrics.get("rankIC", float("nan"))
        rankic_ir = metrics.get("rankIC_IR", float("nan"))
        rankic_win_rate = metrics.get("rankIC_胜率", float("nan"))
        rankic_info = f"RankIC均值: {fmt(rankic_mean)} | RankIC_IR: {fmt(rankic_ir)} | RankIC胜率: {fmt(rankic_win_rate)}"
        
        rankic_fig = draw_ic_plotly(
            x=rankic_series.index,
            y1=rankic_series,
            y2=rankic_cumsum,
            title=f"RankIC时间序列（{title}）",
            info=rankic_info,
            pic_size=pic_size
        )
        if result_folder:
            out_path = Path(result_folder) / "rankic_analysis.html"
            rankic_fig.write_html(str(out_path), include_plotlyjs="cdn")
            logger.info(f"已保存: {out_path}")
        
        if result_fig is None:
            result_fig = rankic_fig
    
    return result_fig


def generate_factor_analysis_fig(bin_nv: Dict[int, pd.Series],
                                 long_nv: pd.Series,
                                 longshort_nv: pd.Series,
                                 final_nv: Dict[int, float],
                                 metrics: Dict,
                                 title: str = "因子分组分析",
                                  pic_size: tuple = (1800, 800),
                                 result_folder: Path = None,
                                 out_filename: str = "factor_analysis.html"):
    """生成因子分组分析图"""
    if not bin_nv:
        logger.warning("bin_nv 为空")
        return None
    
    sorted_bins = sorted(bin_nv.keys())
    group_nv_dict = {f"第{i+1}组": bin_nv[b].astype(float) for i, b in enumerate(sorted_bins)}
    
    # 分组净值走势图
    fig_line = draw_line_plotly(
        x=bin_nv[sorted_bins[0]].index,
        y_dict=group_nv_dict,
        y2=longshort_nv.astype(float) if longshort_nv is not None else None,
        update_xticks=True,
        if_log=False,
        title=f"{title} - 分组净值走势",
        pic_size=pic_size
    )

    # 分组净值柱状图
    bins_labels = [f"第{i+1}组" for i in range(len(sorted_bins))]
    final_values = [final_nv[b] for b in sorted_bins]
    colors_bar = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C', '#E67E22', '#34495E']
    bar_colors = [colors_bar[i % len(colors_bar)] for i in range(len(final_values))]
    
    fig_bar = draw_bar_plotly(
        x=bins_labels,
        y=final_values,
        title=f"{title} - 分组最终净值",
        pic_size=[1800, 500],
        color=bar_colors
    )

    # 保存
    if result_folder:
        result_folder = Path(result_folder)
        result_folder.mkdir(parents=True, exist_ok=True)
        fig_line.write_html(str(result_folder / "group_nv_curve.html"), include_plotlyjs="cdn")
        fig_bar.write_html(str(result_folder / "group_final_nv.html"), include_plotlyjs="cdn")
        logger.info(f"已保存分组分析图到: {result_folder}")
    
    return fig_line


def generate_group_backtest_figs(backtest_results: Dict[int, Dict],
                                   title: str = "分组回测分析",
                                   pic_size: tuple = (1600, 600),
                                   result_folder: Path = None):
    """生成多组分回测结果对比图"""
    if not backtest_results:
        logger.warning("backtest_results 为空")
        return None
    
    # 汇总净值曲线
    nav_dict = {}
    for bin_id, result in backtest_results.items():
        if 'nav_series' in result:
            nav_dict[f"第{bin_id}组"] = result['nav_series']
    
    if nav_dict:
        fig = draw_line_plotly(
            x=list(nav_dict.values())[0].index if list(nav_dict.values()) else [],
            y_dict=nav_dict,
            update_xticks=True,
            if_log=False,
            title=f"{title} - 各组资金曲线对比",
            pic_size=pic_size
        )
        
        if result_folder:
            result_folder = Path(result_folder)
            result_folder.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(result_folder / "group_backtest_comparison.html"), include_plotlyjs="cdn")
            logger.info(f"已保存: {result_folder / 'group_backtest_comparison.html'}")
        
    return fig
    
    return None






