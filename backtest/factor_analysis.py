#!/usr/bin/env python3
"""
因子分析模块
- 计算 IC / RankIC（斯皮尔曼和皮尔逊相关系数）
- 按 bin 分组计算净值走势
- 参考草稿脚本风格绘图
"""
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from config import default_config
from backtest import plot_results as pf
from utils.log_kit import logger


# ===== 路径配置 =====
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT.joinpath("output")
MODEL_NAME = os.environ.get("MODEL_NAME") or getattr(default_config.training, "run_name", "default_model")
MODEL_OUT_DIR = OUTPUT_ROOT.joinpath(MODEL_NAME)

# 得分文件路径
SCORES_PKL = MODEL_OUT_DIR.joinpath("scores", "scores_from_model.pkl")
# 标签/未来收益率数据路径
LABEL_DATA_PKL = ROOT.joinpath("data", "csi_data_pro.pkl")
FUTURE_RETURN_PKL = ROOT.joinpath("data", "未来收益率.pkl")
# 输出路径
OUT_DIR = MODEL_OUT_DIR.joinpath("factor_analysis")


def load_scores(path: str = None) -> pd.DataFrame:
    """加载得分矩阵"""
    candidates = []
    if path:
        candidates.append(Path(path))
    candidates.append(SCORES_PKL)
    candidates.append(Path("scores/scores_from_model.pkl"))
    
    for p in candidates:
        try:
            if p.exists():
                df = pd.read_pickle(p)
                logger.info(f"加载得分矩阵: {p}")
                # 转换索引为 date 对象
                df.index = pd.to_datetime(df.index).date
                return df
        except Exception:
            logger.exception(f"加载得分文件 {p} 失败")
    raise FileNotFoundError(f"未找到得分文件")


def get_label_columns():
    """根据 config.training.labels_to_run 配置获取标签列名列表"""
    from config import default_config
    requested = getattr(default_config.training, 'labels_to_run', None)
    if not requested:
        return ['LABEL1']  # 默认使用 LABEL1
    
    resolved = []
    for item in requested:
        if isinstance(item, int):
            name = f"LABEL{item}"
            resolved.append(name)
        elif isinstance(item, str) and item.isdigit():
            name = f"LABEL{int(item)}"
            resolved.append(name)
        elif isinstance(item, str):
            resolved.append(item)
    
    return resolved if resolved else ['LABEL1']


def load_label_data() -> pd.DataFrame:
    """加载标签 + 未来收益率数据
    
    - 标签数据来自: data/csi_data_pro.pkl (LABEL*)
    - 未来收益率来自: data/未来收益率.pkl (RAW_RETURN*)

    返回: DataFrame, index=(datetime, instrument), columns=['LABEL1', 'RAW_RETURN1', ...]
    """
    if not LABEL_DATA_PKL.exists():
        raise FileNotFoundError(f"标签数据文件不存在: {LABEL_DATA_PKL}")

    # 1) 加载 LABEL（标准化后的标签）
    label_df = pd.read_pickle(LABEL_DATA_PKL)
    logger.info(f"加载标签数据: {LABEL_DATA_PKL}, Shape: {label_df.shape}")
    logger.info(f"标签数据列示例: {list(label_df.columns)[:20]}")

    label_cols = [col for col in label_df.columns if col.startswith('LABEL')]
    if not label_cols:
        raise ValueError(f"标签数据中未找到 LABEL 列，可用列: {label_df.columns.tolist()[:10]}...")

    label_df = label_df[label_cols]

    # 确保索引为 MultiIndex(datetime, instrument)
    if not isinstance(label_df.index, pd.MultiIndex):
        logger.warning("标签数据索引不是 MultiIndex，后续对齐可能失败")

    # 2) 加载未来收益率（RAW_RETURN* 列），完全来自 data/未来收益率.pkl
    if not FUTURE_RETURN_PKL.exists():
        raise FileNotFoundError(f"未来收益率数据文件不存在: {FUTURE_RETURN_PKL}")

    future_df = pd.read_pickle(FUTURE_RETURN_PKL)
    logger.info(f"加载未来收益率数据: {FUTURE_RETURN_PKL}, Shape: {future_df.shape}")
    logger.info(f"未来收益率数据列示例: {list(future_df.columns)[:20]}")

    raw_return_cols = [col for col in future_df.columns if col.startswith('RAW_RETURN')]
    if not raw_return_cols:
        raise ValueError(f"未来收益率数据中未找到 RAW_RETURN 列，可用列: {future_df.columns.tolist()[:10]}...")

    future_df = future_df[raw_return_cols]

    if not isinstance(future_df.index, pd.MultiIndex):
        logger.warning("未来收益率数据索引不是 MultiIndex，后续对齐可能失败")

    # 3) 按索引对齐合并（只保留共同部分）
    combined = label_df.join(future_df, how='inner')
    logger.info(
        f"合并标签与未来收益率数据完成: Shape={combined.shape}, "
        f"标签列数={len(label_cols)}, RAW_RETURN 列数={len(raw_return_cols)}"
    )

    return combined


def normalize_ticker(ticker: str) -> str:
    """标准化股票代码为6位数字（去掉 SH/SZ 前缀）"""
    ticker = str(ticker).upper()
    if len(ticker) == 8 and (ticker.startswith('SH') or ticker.startswith('SZ')):
        return ticker[2:]
    return ticker


def add_ticker_prefix(ticker: str, prefix: str = 'SH') -> str:
    """添加股票代码前缀"""
    ticker = str(ticker).upper()
    if len(ticker) == 6 and ticker.isdigit():
        return f"{prefix}{ticker}"
    return ticker


def is_stock(ticker: str) -> bool:
    """判断是否为股票（排除指数代码）
    
    A股指数代码规则：
    - 上证指数：SH000xxx (如 SH000300 沪深300)
    - 深证指数：SZ000xxx (如 SZ399001 深证成指)
    - 创业板指：SZ399xxx
    - 科创50：SH000688
    """
    t = str(ticker).upper()
    # 排除以 SH000, SZ000, SH999, SZ399 开头的指数代码
    if len(t) == 6:
        if t.startswith(('SH000', 'SZ000', 'SH999', 'SZ399')):
            return False
    return True


def get_ic_analysis(scores: pd.DataFrame, label_df: pd.DataFrame, bins: int = 5) -> Dict:
    """
    计算 IC / RankIC 分析
    - scores: 得分矩阵 (index=date, columns=stock 带前缀如 SH600000)
    - label_df: 标签数据 (MultiIndex=(datetime, instrument), columns=['LABEL1', ...])
    返回: ic_series, rankic_series, metrics
    """
    logger.info("开始计算 IC/RankIC...")
    
    # 获取第一个标签列（根据配置动态选择）
    label_col = label_df.columns[0] if len(label_df.columns) > 0 else 'LABEL1'
    logger.info(f"使用标签列: {label_col}")
    
    # 获取得分日期
    score_dates = sorted(scores.index)
    
    # 从 label_df 获取所有唯一日期
    if isinstance(label_df.index, pd.MultiIndex):
        all_label_dates = sorted(set(d.date() if hasattr(d, 'date') else d for d, _ in label_df.index))
    else:
        all_label_dates = []
    
    logger.info(f"得分日期范围: {score_dates[0]} ~ {score_dates[-1]}, 共 {len(score_dates)} 天")
    logger.info(f"标签日期数量: {len(all_label_dates)}")
    
    ic_list = []
    rankic_list = []
    ic_dates = []
    
    matched_count = 0
    
    for score_date in score_dates:
        # 标签数据就是下周期的收益，得分日期和标签日期应该严格相等
        # 直接使用 score_date 作为标签日期进行匹配
        if score_date not in all_label_dates:
            continue
        
        # 获取当日得分
        try:
            score_row = scores.loc[score_date].dropna()
        except:
            continue
        
        if len(score_row) < 10:
            continue
        
        # 获取对应标签（日期严格匹配）
        if isinstance(label_df.index, pd.MultiIndex):
            try:
                label_row = label_df.loc[(pd.Timestamp(score_date), slice(None)), label_col]
                label_row = label_row.droplevel('datetime') if hasattr(label_row, 'droplevel') else label_row
            except:
                continue
        else:
            continue
        
        # 对齐股票代码（过滤掉指数代码）
        score_stocks = {normalize_ticker(s): s for s in score_row.index if is_stock(s)}
        label_stocks = {normalize_ticker(s): s for s in label_row.index if is_stock(s)}
        
        # 取交集
        common_normalized = set(score_stocks.keys()) & set(label_stocks.keys())
        
        if len(common_normalized) < 10:
            continue
        
        # 提取对齐后的数据（使用原始索引值）
        scores_list = []
        labels_list = []
        for norm_s in common_normalized:
            s_orig = score_stocks[norm_s]  # score_row 的原始索引
            l_orig = label_stocks[norm_s]  # label_row 的原始索引
            
            # 安全取值
            try:
                s_val = score_row.loc[s_orig]
                l_val = label_row.loc[l_orig]
                if not (np.isnan(s_val) if isinstance(s_val, float) else False):
                    scores_list.append(s_val)
                    labels_list.append(l_val)
            except:
                continue
        
        if len(scores_list) < 10:
            continue
        
        matched_count += 1
        scores_valid = np.array(scores_list)
        labels_valid = np.array(labels_list)
        
        # 计算皮尔逊相关系数 (IC)
        try:
            ic, _ = pearsonr(scores_valid, labels_valid)
        except:
            ic = np.nan
        
        # 计算斯皮尔曼相关系数 (RankIC)
        try:
            rankic, _ = spearmanr(scores_valid, labels_valid)
        except:
            rankic = np.nan
        
        if not np.isnan(ic):
            ic_list.append(ic)
            ic_dates.append(score_date)
        if not np.isnan(rankic):
            rankic_list.append(rankic)
    
    logger.info(f"匹配成功的日期数: {matched_count}")
    
    # 构建 Series
    ic_series = pd.Series(ic_list, index=pd.to_datetime(ic_dates)) if ic_list else pd.Series(dtype=float)
    rankic_series = pd.Series(rankic_list, index=pd.to_datetime(ic_dates)) if rankic_list else pd.Series(dtype=float)
    
    # 计算指标
    def calc_metrics(series: pd.Series) -> Dict:
        if series.empty:
            return {"均值": float("nan"), "IR": float("nan"), "胜率": float("nan")}
        mean = series.mean()
        std = series.std()
        ir = mean / std if std != 0 else float("nan")
        win_rate = (series > 0).mean()
        return {"均值": mean, "IR": ir, "胜率": win_rate}
    
    ic_metrics = calc_metrics(ic_series)
    rankic_metrics = calc_metrics(rankic_series)
    
    metrics = {
        "IC": ic_metrics["均值"],
        "IC_IR": ic_metrics["IR"],
        "IC_胜率": ic_metrics["胜率"],
        "rankIC": rankic_metrics["均值"],
        "rankIC_IR": rankic_metrics["IR"],
        "rankIC_胜率": rankic_metrics["胜率"],
    }
    
    logger.info(f"IC/RankIC 计算完成: IC={metrics['IC']:.4f}, RankIC={metrics['rankIC']:.4f}")
    
    return ic_series, rankic_series, metrics


def get_group_net_value(scores: pd.DataFrame, label_df: pd.DataFrame, bins: int = 5,
                        rebalance_freq: int = 5) -> Dict:
    """
    计算分组净值（支持不同换仓频率）
    
    正确逻辑：
    1. 选股日：根据得分分箱
    2. 换仓日（选股日+1）：应用分箱结果，开始持仓
    3. 持仓期间（换仓日 ~ 下一个选股日-1）：保持分箱不变
    4. 每日收益：使用当天的 LABEL1（t+1涨跌幅）
    
    返回: bin_nv, long_nv, longshort_nv, final_nv
    """
    logger.info(f"开始计算分组净值 (bins={bins}, rebalance_freq={rebalance_freq})...")
    
    # 强制使用RAW_RETURN1计算每日收益（未标准化的原始收益率）
    label_col_daily = 'RAW_RETURN1'
    logger.info(f"分组净值使用标签列: {label_col_daily}")
    
    # 所有交易日
    if isinstance(label_df.index, pd.MultiIndex):
        all_trading_dates = sorted(set(d.date() if hasattr(d, 'date') else d for d, _ in label_df.index))
    else:
        all_trading_dates = []
    
    # 所有得分日期
    all_score_dates = sorted(scores.index)
    
    logger.info(f"得分日期总数: {len(all_score_dates)}, 交易日总数: {len(all_trading_dates)}")
    
    # 1. 筛选选股日（每隔rebalance_freq天）
    selected_score_dates = all_score_dates[::rebalance_freq]
    
    logger.info(f"筛选后选股日数量: {len(selected_score_dates)}")
    
    # 2. 找每个选股日对应的换仓日（下一个交易日）
    def get_next_trading_date(date, trading_dates):
        """获取date之后的第一个交易日"""
        date_ts = pd.Timestamp(date)
        for td in trading_dates:
            td_ts = pd.Timestamp(td)
            if td_ts > date_ts:
                return td
        return None
    
    # 选股日 -> 换仓日 的映射
    score_to_rebalance = {}
    for sd in selected_score_dates:
        rd = get_next_trading_date(sd, all_trading_dates)
        if rd:
            score_to_rebalance[sd] = rd
    
    valid_score_dates = list(score_to_rebalance.keys())
    rebalance_dates = list(score_to_rebalance.values())
    
    logger.info(f"有效选股日: {len(valid_score_dates)}, 换仓日: {len(rebalance_dates)}")
    
    # 3. 在每个选股日分箱，并记录结果
    # 格式：{score_date: {stock: bin}}
    score_to_bins = {}
    
    for score_date in valid_score_dates:
        try:
            score_row = scores.loc[score_date].dropna()
        except:
            continue
        
        if len(score_row) < bins * 2:  # 至少每组2只股票
            continue
        
        # 对齐股票代码（过滤掉指数代码）
        score_stocks = {normalize_ticker(s): s for s in score_row.index if is_stock(s)}
        
        if len(score_stocks) < bins * 2:
            continue
        
        # 提取得分并分箱
        stock_list = list(score_stocks.keys())
        score_values = np.array([float(score_row.loc[score_stocks[s]]) for s in stock_list])
        
        # 根据得分分箱（1~5，得分高的在高分位）
        try:
            bins_result = pd.qcut(score_values, q=bins, labels=False, duplicates='drop') + 1
        except:
            bins_result = pd.cut(score_values, bins=bins, labels=False, duplicates='drop') + 1
        
        # 记录分箱结果
        score_to_bins[score_date] = {s: b for s, b in zip(stock_list, bins_result)}
    
    logger.info(f"完成分箱的选股日数量: {len(score_to_bins)}")
    
    if len(score_to_bins) == 0:
        logger.warning("没有有效的分箱结果")
        return {}, pd.Series(), pd.Series(), {}
    
    # 4. 构建每日分组收益数据
    # 逻辑：从第一个换仓日到最后一个交易日
    # 每天的分箱结果 = 最近的选股日的分箱（前向填充）
    # 每天的收益 = 当天的 LABEL1
    
    # 获取分箱数据的日期范围
    sorted_score_dates = sorted(score_to_bins.keys())
    first_rebalance = score_to_rebalance.get(sorted_score_dates[0])
    last_trading_date = all_trading_dates[-1]
    
    if first_rebalance is None:
        logger.warning("无法确定第一个换仓日")
        return {}, pd.Series(), pd.Series(), {}
    
    # 筛选有效交易日范围
    effective_dates = [d for d in all_trading_dates if d >= first_rebalance]
    logger.info(f"有效交易日范围: {effective_dates[0]} ~ {effective_dates[-1]}, 共 {len(effective_dates)} 天")
    
    # 5. 构建每日分组收益 DataFrame
    daily_data = []
    
    # 创建选股日到分箱的映射（用于前向填充）
    all_bins_dict = {}
    for sd in sorted_score_dates:
        all_bins_dict.update(score_to_bins[sd])
    
    # 对每个交易日：
    # 1. 确定当天属于哪个持仓期（哪个选股日的分箱结果）
    # 2. 获取当天的收益 LABEL1
    # 3. 按分组计算平均收益
    
    # 预加载所有标签数据到内存（提高效率）
    label_data_dict = {}  # {date: {stock: return}}
    for date in effective_dates:
        try:
            label_row = label_df.loc[(pd.Timestamp(date), slice(None)), label_col_daily]
            if hasattr(label_row, 'droplevel'):
                label_row = label_row.droplevel('datetime')
            # 过滤股票，并过滤极端值（保留 -0.3 ~ 0.3 之间的正常涨跌幅）
            # 注意：原始数据可能已经是涨跌幅乘以100后的值（如 10 表示 10%）
            label_row = {normalize_ticker(s): float(v) for s, v in label_row.items() 
                        if is_stock(s) and -100 <= float(v) <= 100}
            label_data_dict[date] = label_row
        except:
            label_data_dict[date] = {}
    
    # 调试：检查几个样本的 LABEL1 值
    if effective_dates:
        sample_date = effective_dates[0]
        sample_label = label_data_dict.get(sample_date, {})
        if sample_label:
            sample_values = list(sample_label.values())[:10]
            logger.info(f"调试 - 日期 {sample_date} 的 LABEL1 样本值: {sample_values[:5]}")
            logger.info(f"调试 - LABEL1 值范围: min={min(sample_values):.4f}, max={max(sample_values):.4f}, mean={np.mean(sample_values):.4f}")
    
    # 遍历每个交易日
    for date in effective_dates:
        # 找到最近的一个选股日（该选股日 <= date）
        latest_score_date = None
        for sd in reversed(sorted_score_dates):
            if sd <= date:
                latest_score_date = sd
                break
        
        if latest_score_date is None:
            continue  # 还没有到第一个选股日
        
        # 获取当天的分箱结果（从最近的选股日前向填充）
        current_bins = score_to_bins.get(latest_score_date, {})
        
        # 获取当天的收益
        label_dict = label_data_dict.get(date, {})
        
        # 收集有效的股票收益
        valid_returns = []
        for stock, bin_val in current_bins.items():
            if stock in label_dict:
                ret = label_dict[stock]
                if not np.isnan(ret):
                    valid_returns.append({
                        'date': date,
                        'stock': stock,
                        'bin': bin_val,
                        'return': ret
                    })
        
        daily_data.extend(valid_returns)
    
    if len(daily_data) < 100:
        logger.warning(f"有效数据量太少: {len(daily_data)}")
        return {}, pd.Series(), pd.Series(), {}
    
    df = pd.DataFrame(daily_data)
    logger.info(f"构建数据行数: {len(df)}, 日期数: {df['date'].nunique()}")
    
    # 调试：检查分箱数据
    logger.info(f"调试 - 分箱分布: {df['bin'].value_counts().sort_index().to_dict()}")
    logger.info(f"调试 - 收益统计: min={df['return'].min():.4f}, max={df['return'].max():.4f}, mean={df['return'].mean():.4f}")
    
    # 6. 计算每个分组的每日平均收益
    daily_returns = df.groupby(['date', 'bin'])['return'].mean().unstack(fill_value=0)
    
    # 调试：检查每日收益数据
    logger.info(f"调试 - daily_returns 前5行:\n{daily_returns.head()}")
    
    # 确保所有分组都存在
    for b in range(1, bins + 1):
        if b not in daily_returns.columns:
            daily_returns[b] = 0.0
    
    # 调试：检查各组平均日收益
    for b in range(1, bins + 1):
        if b in daily_returns.columns:
            logger.info(f"调试 - Bin{b} 平均日收益: {daily_returns[b].mean():.6f}")
    
    # 按日期排序
    daily_returns = daily_returns.sort_index()
    
    # 7. 计算净值（从第一个日期开始累积）
    bin_nv = {}
    for b in range(1, bins + 1):
        if b in daily_returns.columns:
            returns = daily_returns[b]
            nav = (1 + returns).cumprod()
            nav = nav.ffill().fillna(1.0)
            bin_nv[b] = nav
        else:
            bin_nv[b] = pd.Series(1.0, index=daily_returns.index)
    
    # 多头和空头净值
    top_bin = bins
    bottom_bin = 1
    
    if top_bin in daily_returns.columns and bottom_bin in daily_returns.columns:
        top_returns = daily_returns[top_bin]
        bottom_returns = daily_returns[bottom_bin]
        
        long_nv = (1 + top_returns).cumprod().ffill().fillna(1.0)
        short_nv = (1 + bottom_returns).cumprod().ffill().fillna(1.0)
        longshort_nv = (1 + (top_returns - bottom_returns)).cumprod().ffill().fillna(1.0)
    else:
        long_nv = pd.Series(1.0, index=daily_returns.index)
        short_nv = pd.Series(1.0, index=daily_returns.index)
        longshort_nv = pd.Series(1.0, index=daily_returns.index)
    
    # 最终净值
    final_nv = {b: float(bin_nv[b].iloc[-1]) if len(bin_nv[b]) > 0 else 1.0 for b in range(1, bins + 1)}
    
    logger.info(f"分组净值计算完成: 多头净值={long_nv.iloc[-1] if len(long_nv) > 0 else 1.0:.4f}, 多空净值={longshort_nv.iloc[-1] if len(longshort_nv) > 0 else 1.0:.4f}")
    
    # 打印各组净值供参考
    for b in range(1, bins + 1):
        if b in bin_nv:
            logger.info(f"  Bin{b}: {bin_nv[b].iloc[-1]:.4f}")
    
    return bin_nv, long_nv, longshort_nv, final_nv


def run_factor_analysis():
    """运行完整的因子分析"""
    logger.info("=" * 60)
    logger.info("开始因子分析...")
    logger.info("=" * 60)
    
    # 配置
    eval_cfg = default_config.evaluation
    backtest_cfg = default_config.backtest
    bins = getattr(eval_cfg, 'bins', 5)
    rebalance_freq = getattr(backtest_cfg, 'rebalance_freq_days', 5)
    
    # 创建输出目录
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. 加载数据
    logger.info("加载数据...")
    scores = load_scores()
    label_df = load_label_data()
    
    logger.info(f"得分矩阵: Shape={scores.shape}, Date范围={scores.index.min()} ~ {scores.index.max()}")
    logger.info(f"标签数据: Shape={label_df.shape}")
    
    # 2. 计算 IC / RankIC
    ic_series, rankic_series, ic_metrics = get_ic_analysis(scores, label_df, bins)
    
    # 绘制 IC 分析图
    pf.generate_ic_analysis_fig(
        ic_series=ic_series,
        rankic_series=rankic_series,
        metrics=ic_metrics,
        title=f"因子 IC/RankIC 分析",
        result_folder=OUT_DIR
    )
    
    # 3. 计算分组净值
    bin_nv, long_nv, longshort_nv, final_nv = get_group_net_value(
        scores, label_df, bins=bins, rebalance_freq=rebalance_freq
    )
    
    # 绘制分组净值分析图
    pf.generate_factor_analysis_fig(
        bin_nv=bin_nv,
        long_nv=long_nv,
        longshort_nv=longshort_nv,
        final_nv=final_nv,
        metrics=ic_metrics,
        title=f"因子分组分析 (bins={bins})",
        result_folder=OUT_DIR
    )
    
    # 4. 保存结果数据
    # IC 时序数据
    if not ic_series.empty:
        ic_df = pd.DataFrame({
            'date': ic_series.index,
            'IC': ic_series.values,
            'RankIC': rankic_series.values if not rankic_series.empty else np.nan,
            'IC_cumsum': ic_series.cumsum().values,
            'RankIC_cumsum': rankic_series.cumsum().values if not rankic_series.empty else np.nan
        })
        ic_df.to_csv(OUT_DIR / 'ic_timeseries.csv', index=False, encoding='utf-8-sig')
    
    # 分组净值数据
    if bin_nv:
        nv_df = pd.DataFrame({'date': list(bin_nv[1].index)})
        for b in sorted(bin_nv.keys()):
            nv_df[f'Bin{b}'] = bin_nv[b].values
        nv_df['Long'] = long_nv.values if hasattr(long_nv, 'values') else list(long_nv)
        nv_df['LongShort'] = longshort_nv.values if hasattr(longshort_nv, 'values') else list(longshort_nv)
        nv_df.to_csv(OUT_DIR / 'group_net_value.csv', index=False, encoding='utf-8-sig')
    
    # 指标数据
    metrics_df = pd.DataFrame(list(ic_metrics.items()), columns=['指标', '数值'])
    metrics_df.to_csv(OUT_DIR / 'metrics.csv', index=False, encoding='utf-8-sig')
    
    # 最终净值
    if final_nv:
        final_nv_df = pd.DataFrame({'Bin': [f'Bin{b}' for b in sorted(final_nv.keys())],
                                     'final_nv': [final_nv[b] for b in sorted(final_nv.keys())]})
        final_nv_df.to_csv(OUT_DIR / 'final_nv.csv', index=False, encoding='utf-8-sig')
    
    logger.info("=" * 60)
    logger.info(f"因子分析完成！结果保存在: {OUT_DIR}")
    logger.info("=" * 60) 
    
    return {
        'ic_series': ic_series,
        'rankic_series': rankic_series,
        'bin_nv': bin_nv,
        'long_nv': long_nv,
        'longshort_nv': longshort_nv,
        'final_nv': final_nv,
        'metrics': ic_metrics
    }


if __name__ == "__main__":
    try:
        result = run_factor_analysis()
        logger.info("因子分析执行成功")
    except Exception as e:
        logger.exception(f"因子分析出错: {e}")
