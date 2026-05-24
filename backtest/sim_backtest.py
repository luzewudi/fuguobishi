#!/usr/bin/env python3
"""
简化版回测模拟（使用 backtest.simulator.Simulator）
流程：
 - 读取 scores/scores_from_model.pkl（矩阵，index=date）
 - 使用 data/npydata 里的宽表数据（每行一个股票，每列一个日期）
 - 按 config.backtest 选股并在 score 的次日交易（trade_date = next trading date）
 - 使用 Simulator 执行买卖（整股、手续费、印花税、滑点在 Simulator 中处理）
 - 产生 NAV（按每日 close 估值）、交易明细与基本指标
"""
from typing import List, Dict
import numpy as np
import pandas as pd
from config import default_config
import os
from backtest.simulator import Simulator
from pathlib import Path
import logging
from backtest import plot_results as plot_mod


# 基本日志配置：默认 INFO 级别，方便命令行查看进度；需要更详细调试信息时可设置为 DEBUG
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# SCORES_PKL kept for backward compatibility but primary source is model-specific output dir
SCORES_PKL = "scores/scores_from_model.pkl"
# 使用脚本父目录定位 data/npydata
NP_DATA_DIR = str(Path(__file__).resolve().parents[1].joinpath("data", "npydata"))
# 输出统一到 project_root/output/<model_name>/backtest 中（按模型区分）
OUTPUT_ROOT = Path(__file__).resolve().parents[1].joinpath("output")

# model name 可由环境变量 MODEL_NAME 指定；若无则使用 config.training.run_name 作为模型名
def _resolve_model_name():
    name = os.environ.get("MODEL_NAME")
    if name:
        return name
    try:
        return default_config.training.run_name
    except Exception:
        return "default_model"

MODEL_NAME = _resolve_model_name()
MODEL_OUT_DIR = OUTPUT_ROOT.joinpath(MODEL_NAME)
BACKTEST_DIR = MODEL_OUT_DIR.joinpath("backtest")
OUT_DIR = str(BACKTEST_DIR)
OUT_NAV = os.path.join(OUT_DIR, "资金曲线.csv")
OUT_TRADES = os.path.join(OUT_DIR, "sim_trades.csv")
OUT_METRICS = os.path.join(OUT_DIR, "回测指标.csv")


class LimitStatusData:
    """使用 numpy 数组格式的涨跌停状态数据"""
    def __init__(self, data_dir: str = NP_DATA_DIR):
        self.data_dir = data_dir
        self._load_data()

    def _load_data(self):
        """加载涨跌停状态数据"""
        logger.info("正在加载涨跌停状态数据...")

        limit_status_file = os.path.join(self.data_dir, "UpDownLimitStatus.npy")
        if not os.path.exists(limit_status_file):
            logger.warning(f"涨跌停状态文件不存在: {limit_status_file}")
            self.limit_status_dict = {}
            return

        limit_status = np.load(limit_status_file, allow_pickle=True)

        # 加载日期和股票代码
        dates = np.load(os.path.join(self.data_dir, "dates.npy"), allow_pickle=True)
        tickers = np.load(os.path.join(self.data_dir, "ticker_names.npy"), allow_pickle=True)

        # 转换日期为 date 对象
        self.dates = []
        for d in dates:
            if isinstance(d, bytes):
                d = d.decode('utf-8')
            if isinstance(d, str) and len(d) == 8 and d.isdigit():
                d = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            self.dates.append(pd.Timestamp(d).date())

        # 转换股票代码为字符串
        self.tickers = []
        for t in tickers:
            if isinstance(t, bytes):
                t = t.decode('utf-8')
            t = str(t).upper()
            if len(t) == 8 and (t.startswith('SH') or t.startswith('SZ')):
                t = t[2:]
            self.tickers.append(t)

        logger.info(f"加载了 {len(self.dates)} 个交易日, {len(self.tickers)} 只股票的涨跌停状态")

        # 将数据组织为 {股票代码: {日期: 状态}} 的字典
        # 状态：1=涨停，-1=跌停，0=正常
        self.limit_status_dict = {}

        for i, ticker in enumerate(self.tickers):
            self.limit_status_dict[ticker] = {}
            for j, date in enumerate(self.dates):
                status = limit_status[i, j] if i < limit_status.shape[0] and j < limit_status.shape[1] else 0
                self.limit_status_dict[ticker][date] = int(status) if not np.isnan(status) else 0

        logger.info(f"涨跌停状态数据加载完成，字典键数量: {len(self.limit_status_dict)}")

    @staticmethod
    def normalize_ticker(stock_code: str) -> str:
        """将股票代码标准化为6位数字格式"""
        stock_code = str(stock_code).upper()
        if len(stock_code) == 8 and (stock_code.startswith('SH') or stock_code.startswith('SZ')):
            return stock_code[2:]
        return stock_code

    def get_limit_status(self, stock: str, date) -> int:
        """获取某只股票在某个日期的涨跌停状态"""
        stock = self.normalize_ticker(stock)
        if stock not in self.limit_status_dict:
            return 0
        if date not in self.limit_status_dict[stock]:
            return 0
        return self.limit_status_dict[stock][date]

    def get_limit_status_for_date(self, date) -> Dict[str, int]:
        """获取某天所有股票的涨跌停状态"""
        status_dict = {}
        for stock in self.limit_status_dict:
            s = self.limit_status_dict[stock].get(date, 0)
            if s != 0:  # 只返回非正常状态
                status_dict[stock] = s
        return status_dict

    def get_all_limit_status_for_date(self, date) -> Dict[str, int]:
        """获取某天所有股票的涨跌停状态（包括正常状态）"""
        status_dict = {}
        for stock in self.limit_status_dict:
            status_dict[stock] = self.limit_status_dict[stock].get(date, 0)
        return status_dict


class PriceData:
    """使用 numpy 数组格式的价格数据"""
    def __init__(self, data_dir: str = NP_DATA_DIR):
        self.data_dir = data_dir
        self._load_data()
    
    def _load_data(self):
        """加载所有 numpy 数据文件"""
        logger.info("正在加载价格数据...")
        
        # 加载日期和股票代码
        dates = np.load(os.path.join(self.data_dir, "dates.npy"), allow_pickle=True)
        tickers = np.load(os.path.join(self.data_dir, "ticker_names.npy"), allow_pickle=True)
        
        # 转换日期为 date 对象（处理 bytes 类型）
        self.dates = []
        for d in dates:
            if isinstance(d, bytes):
                d = d.decode('utf-8')
            # 格式如 '20000104' 或 '2000-01-04'
            if isinstance(d, str) and len(d) == 8 and d.isdigit():
                # '20000104' 格式转换为日期
                d = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            self.dates.append(pd.Timestamp(d).date())
        
        # 转换股票代码为字符串（不带前缀的6位数字格式）
        self.tickers = []
        for t in tickers:
            if isinstance(t, bytes):
                t = t.decode('utf-8')
            t = str(t).upper()
            # 去掉交易所前缀，只保留6位数字代码
            if len(t) == 8 and (t.startswith('SH') or t.startswith('SZ')):
                t = t[2:]
            self.tickers.append(t)
        
        logger.info(f"加载了 {len(self.dates)} 个交易日, {len(self.tickers)} 只股票")
        
        # 加载价格数据
        close_prices = np.load(os.path.join(self.data_dir, "ClosePrice.npy"), allow_pickle=True)
        adj_factors = np.load(os.path.join(self.data_dir, "AdjFactor.npy"), allow_pickle=True)
        
        # 计算原始收盘价（复权）
        # adj_factor 可能是 0 或 NaN，需要处理
        with np.errstate(divide='ignore', invalid='ignore'):
            self.raw_close = close_prices / adj_factors
            # 将除以 0 或 inf 的结果设为 NaN
            self.raw_close = np.where(np.isfinite(self.raw_close), self.raw_close, np.nan)
        
        # 将数据组织为 (股票, 日期) 的字典，便于快速查询
        # 使用字典：{股票代码: {日期: 价格}}
        self.price_dict = {}
        
        for i, ticker in enumerate(self.tickers):
            self.price_dict[ticker] = {}
            for j, date in enumerate(self.dates):
                price = self.raw_close[i, j] if i < self.raw_close.shape[0] and j < self.raw_close.shape[1] else np.nan
                self.price_dict[ticker][date] = price
        
        logger.info(f"价格数据加载完成，字典键数量: {len(self.price_dict)}")
        
        # 交易日列表
        self.trading_dates = sorted(self.dates)
    
    @staticmethod
    def normalize_ticker(stock_code: str) -> str:
        """将股票代码标准化为6位数字格式（如 'SH600006' -> '600006'）"""
        stock_code = str(stock_code).upper()
        if len(stock_code) == 8 and (stock_code.startswith('SH') or stock_code.startswith('SZ')):
            return stock_code[2:]
        return stock_code
    
    def get_price(self, stock: str, date) -> float:
        """获取某只股票在某个日期的原始收盘价"""
        stock = self.normalize_ticker(stock)
        if stock not in self.price_dict:
            return np.nan
        if date not in self.price_dict[stock]:
            return np.nan
        return self.price_dict[stock][date]
    
    def get_prices_for_date(self, date) -> Dict[str, float]:
        """获取某天所有股票的价格"""
        prices = {}
        for stock in self.price_dict:
            price = self.price_dict[stock].get(date, np.nan)
            if not np.isnan(price):
                prices[stock] = price
        return prices
    
    def get_stocks_with_price(self, date) -> List[str]:
        """获取某天有价格数据的股票列表"""
        return [s for s in self.price_dict if date in self.price_dict[s] and not np.isnan(self.price_dict[s][date])]


def load_scores(path: str = SCORES_PKL) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"scores file not found: {path}")
    df = pd.read_pickle(path)
    # 规范化索引为 date 对象
    df.index = pd.to_datetime(df.index).date
    
    # 规范化列名（股票代码）为6位数字格式，与 price_dict 保持一致
    df.columns = [PriceData.normalize_ticker(str(col)) for col in df.columns]
    
    return df


def get_next_trading_date(trading_dates: List, cur_date):
    for d in trading_dates:
        if d > cur_date:
            return d
    return None


def resolve_selection_count(select_n, n_total: int, min_stocks_per_day: int = 1) -> int:
    """将 select_n 解析成实际选股数量。"""
    if n_total <= 0:
        return 0
    try:
        select_n = float(select_n)
    except (TypeError, ValueError):
        return n_total

    if np.isclose(select_n, 1.0):
        return n_total
    if select_n > 1:
        return int(min(select_n, n_total))
    if select_n > 0:
        min_stocks = max(1, int(min_stocks_per_day))
        return int(min(n_total, max(min_stocks, np.floor(select_n * n_total))))
    return 0


def score_to_weights(
    scores: pd.Series,
    method: str = "softmax",
    temperature: float = 1.0,
    factor_direction: bool = False
) -> Dict[str, float]:
    """将选中股票的预测分数转换为 long-only 目标权重。"""
    if scores is None or len(scores) == 0:
        return {}

    clean = pd.Series(scores, dtype="float64").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {}

    values = clean.to_numpy(dtype=float)
    if factor_direction:
        values = -values

    method = (method or "softmax").lower()
    if method == "softmax":
        try:
            temperature = float(temperature)
        except (TypeError, ValueError):
            temperature = 1.0
        temperature = max(temperature, 1e-8)
        x = values / temperature
        x = x - np.nanmax(x)
        raw = np.exp(np.clip(x, -50, 50))
    elif method in ("rank", "rank_linear"):
        raw = pd.Series(values, index=clean.index).rank(method="first").to_numpy(dtype=float)
    elif method in ("zscore", "clip_zscore"):
        std = np.nanstd(values)
        raw = values - np.nanmean(values)
        raw = raw / std if std > 0 else raw
        raw = np.maximum(raw, 0.0)
    elif method in ("equal", "equal_weight"):
        raw = np.ones_like(values, dtype=float)
    else:
        logger.warning(f"未知权重方法 {method}，回退为 softmax")
        x = values - np.nanmax(values)
        raw = np.exp(np.clip(x, -50, 50))

    total = float(np.nansum(raw))
    if not np.isfinite(total) or total <= 0:
        raw = np.ones_like(values, dtype=float)
        total = float(raw.sum())

    weights = raw / total
    return {str(stock): float(weight) for stock, weight in zip(clean.index, weights)}


def compute_metrics(nav_series: pd.Series, simulator=None, initial_capital=None) -> Dict:
    """计算回测统计指标
    
    Args:
        nav_series: 净值序列
        simulator: Simulator 对象（可选），用于计算换手率和累计手续费
        initial_capital: 初始资金（可选），用于计算换手率
    """
    nav_series = nav_series.astype(float)
    returns = nav_series.pct_change().dropna()
    
    if len(nav_series) <= 1:
        return {}
    
    total_days = len(nav_series)
    final_nav = nav_series.iloc[-1]
    cum_ret = final_nav / nav_series.iloc[0] - 1
    ann_ret = (1 + cum_ret) ** (252 / total_days) - 1
    ann_vol = returns.std() * np.sqrt(252) if len(returns) > 0 else 0
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else np.nan
    
    # 计算最大回撤
    roll_max = nav_series.cummax()
    drawdown = (nav_series - roll_max) / roll_max
    max_dd = drawdown.min()
    calmar = ann_ret / (-max_dd) if max_dd < 0 and max_dd != 0 else np.nan
    
    # 胜率
    win_rate = len(returns[returns > 0]) / len(returns) if len(returns) > 0 else 0
    
    # 日均收益和盈亏比
    avg_return = returns.mean()
    avg_win = returns[returns > 0].mean() if len(returns[returns > 0]) > 0 else 0
    avg_loss = returns[returns < 0].mean() if len(returns[returns < 0]) > 0 else 0
    profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else np.nan
    
    # 单日最大涨跌幅
    max_gain = returns.max()
    max_loss = returns.min()
    
    # 计算换手率和累计手续费（如果提供了 simulator）
    turnover_rate = None
    total_fee = None
    
    if simulator is not None:
        # 计算累计手续费（佣金 + 印花税）
        total_fee = simulator.total_commission + simulator.total_stamp_tax
        
        # 计算换手率
        # 要求：用单个换仓日的换手率，再取平均
        # 单换仓日日换手率 = (当日买入金额 + 当日卖出金额) / 当日期初总资产
        if initial_capital and initial_capital > 0:
            if simulator.trade_records:
                trades_df = pd.DataFrame(simulator.trade_records)
                if not trades_df.empty and 'date' in trades_df.columns and 'value' in trades_df.columns:
                    # 按调仓日汇总当日成交金额（买入 + 卖出，取绝对值）
                    daily_trade_value = trades_df.groupby('date')['value'].apply(lambda x: x.abs().sum())

                    # 使用归一化净值序列推导当日期初总资产：
                    # nav_series 存储的是归一化净值（第一天约为 1.0），真实资产 = nav * initial_capital
                    nav_sorted = nav_series.sort_index()
                    daily_turnovers = []

                    for trade_date, trade_val in daily_trade_value.items():
                        trade_date_str = str(trade_date)
                        if trade_date_str not in nav_sorted.index:
                            continue

                        loc = nav_sorted.index.get_loc(trade_date_str)
                        # 当日期初总资产 ≈ 前一交易日收盘总资产；首日则使用 initial_capital
                        if isinstance(loc, int):
                            if loc == 0:
                                start_equity = float(initial_capital)
                            else:
                                prev_nav = float(nav_sorted.iloc[loc - 1])
                                start_equity = prev_nav * float(initial_capital)
                        else:
                            # 罕见情况（重复索引等），保守处理
                            start_equity = float(initial_capital)

                        if start_equity > 0:
                            daily_turnovers.append(float(trade_val) / start_equity)

                    turnover_rate = float(np.mean(daily_turnovers)) if daily_turnovers else 0.0
                else:
                    turnover_rate = 0.0
            else:
                turnover_rate = 0.0
        else:
            # 如果没有初始资金，尝试从净值序列推导
            if simulator.trade_records:
                trades_df = pd.DataFrame(simulator.trade_records)
                total_trade_value = trades_df['value'].abs().sum()
                # 使用净值序列的平均值作为基准
                avg_nav = nav_series.mean()
                if avg_nav > 0 and len(nav_series) > 0:
                    # 假设初始资金为第一天的净值对应的资金
                    estimated_initial = nav_series.iloc[0] if nav_series.iloc[0] > 0 else 1.0
                    avg_position_value = avg_nav * estimated_initial
                    turnover_rate = total_trade_value / avg_position_value if avg_position_value > 0 else 0.0
                else:
                    turnover_rate = 0.0
            else:
                turnover_rate = 0.0
    
    # 返回键使用中文
    result = {
        "开始": str(nav_series.index[0]),
        "结束": str(nav_series.index[-1]),
        "累计净值": float(final_nav),
        "年化收益率": float(ann_ret) if not np.isnan(ann_ret) else None,
        "年化波动率": float(ann_vol) if not np.isnan(ann_vol) else None,
        "夏普比": float(sharpe) if not np.isnan(sharpe) else None,
        "最大回撤": float(max_dd) if not np.isnan(max_dd) else None,
        "收益回撤比": float(calmar) if not np.isnan(calmar) else None,
        "胜率": float(win_rate) if not np.isnan(win_rate) else None,
        "日均收益": float(avg_return) if not np.isnan(avg_return) else None,
        "盈亏比": float(profit_loss_ratio) if not np.isnan(profit_loss_ratio) else None,
        "单日最大涨幅": float(max_gain) if not np.isnan(max_gain) else None,
        "单日最大跌幅": float(max_loss) if not np.isnan(max_loss) else None,
    }
    
    # 添加换手率和累计手续费（如果计算了）
    if turnover_rate is not None:
        result["换手率"] = float(turnover_rate)
    if total_fee is not None:
        result["累计手续费"] = float(total_fee)
    
    return result


def compute_drawdown_series(nav_series: pd.Series) -> pd.Series:
    """计算回撤序列"""
    nav_series = nav_series.astype(float)
    roll_max = nav_series.cummax()
    drawdown = (nav_series - roll_max) / roll_max
    return drawdown


def simulate():
    back_cfg = default_config.backtest
    logger.info("开始回测模拟...")
    logger.info(
        f"回测配置: select_n={back_cfg.select_n}, bins={getattr(back_cfg,'bins',None)}, "
        f"rebalance_freq_days={back_cfg.rebalance_freq_days}, "
        f"use_score_weight={getattr(back_cfg, 'use_score_weight', False)}, "
        f"weight_method={getattr(back_cfg, 'weight_method', 'equal')}"
    )

    # 第一次运行时可能不存在输出目录，提前创建，避免后续 to_csv / savefig 报错
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    
    # 加载价格数据（使用 numpy 宽表格式）
    price_data = PriceData(NP_DATA_DIR)
    trading_dates = price_data.trading_dates
    logger.info(f"已加载价格数据: 交易日数量: {len(trading_dates)}")

    # 加载涨跌停状态数据
    limit_status_data = LimitStatusData(NP_DATA_DIR)

    # 加载沪深300指数数据用于基准对比
    benchmark_path = Path(__file__).resolve().parents[1].joinpath("data", "stock-main-index-data", "sh000300.csv")
    benchmark_df = pd.read_csv(str(benchmark_path))
    benchmark_df['date'] = pd.to_datetime(benchmark_df['candle_end_time']).dt.date
    benchmark_df = benchmark_df.set_index('date').sort_index()
    logger.info(f"已加载沪深300指数数据: 日期范围 {benchmark_df.index.min()} ~ {benchmark_df.index.max()}")

    # 查找模型对应的 scores 文件（原始与平滑）
    scores_dir = MODEL_OUT_DIR.joinpath("scores")
    orig_scores_path = scores_dir.joinpath("scores_from_model.pkl")
    smooth_scores_path = scores_dir.joinpath("scores_from_model_smoothed.pkl")
    score_inputs = []
    if orig_scores_path.exists():
        score_inputs.append( (str(orig_scores_path), "") )
    else:
        # fallback to generic path
        if os.path.exists(SCORES_PKL):
            score_inputs.append( (SCORES_PKL, "") )
    if smooth_scores_path.exists():
        score_inputs.append( (str(smooth_scores_path), "_smoothed") )

    if not score_inputs:
        logger.error(f"未找到得分文件：{orig_scores_path} 或 {SCORES_PKL}")
        return {"净值序列": pd.Series(dtype=float), "交易明细": pd.DataFrame(), "回测指标": {}}

    results_nav = {}  # suffix -> Series
    results_trades = {}  # suffix -> DataFrame
    results_metrics = {}  # suffix -> metrics dict
    results_drawdown = {}  # suffix -> drawdown Series

    logger.info(f"发现得分文件: {[p for p,_ in score_inputs]}")

    # 定义内部函数：对单个 scores DataFrame 运行回测并返回 nav_series, trades_df, metrics
    def _run_one_backtest(scores: pd.DataFrame):
        # 获取当前交易日的涨跌停状态
        initial_limit_status = limit_status_data.get_all_limit_status_for_date(trading_dates[0]) if trading_dates else {}
        sim = Simulator(
            initial_cash=back_cfg.initial_capital,
            commission_rate=back_cfg.fee,
            stamp_tax_rate=back_cfg.stamp_duty,
            limit_status=initial_limit_status
        )
        score_dates = sorted(list(scores.index))
        rebalance_freq = int(back_cfg.rebalance_freq_days) if back_cfg.rebalance_freq_days else 1
        select_rows = []

        for sd in score_dates:
            if sd not in scores.index:
                continue
            trade_date = get_next_trading_date(trading_dates, sd)
            if trade_date is None:
                continue

            # 第一步：获取换仓日有价格数据的股票列表（先过滤无效价格）
            stocks_with_price = price_data.get_stocks_with_price(trade_date)
            if not stocks_with_price:
                logger.warning(f"[选股] {trade_date}: 没有有效价格数据")
                continue

            # 第二步：从得分中筛选出有价格数据的股票
            s_today = scores.loc[sd].dropna()
            s_valid = s_today[s_today.index.isin(stocks_with_price)]
            
            if s_valid.empty:
                logger.warning(f"[选股] {trade_date}: 得分日期 {sd} 没有有效股票")
                continue
            
            # 第三步：排序并选股
            factor_direction = getattr(back_cfg, 'factor_direction', False)
            ascending = factor_direction  # True=升序(因子值小在前)，False=降序(因子值大在前)
            s_sorted = s_valid.sort_values(ascending=ascending)
            
            n_total = len(s_sorted)
            n_select = resolve_selection_count(
                getattr(back_cfg, "select_n", 1.0),
                n_total,
                getattr(back_cfg, "min_stocks_per_day", 1),
            )
            if n_select <= 0:
                continue

            # logger.info(f"[选股] 得分日 {sd} -> 换仓日 {trade_date}: 共 {n_total} 只有效候选, 选出 {n_select} 只")

            # 获取换仓日的价格数据（用于计算目标股数）
            trade_day_prices = price_data.get_prices_for_date(trade_date)
            if not trade_day_prices:
                logger.warning(f"[选股] {trade_date}: 无法获取价格")
                continue

            # 第四步：计算每只股票的目标资金和目标股数
            selected = list(s_sorted.index[:n_select])
            selected_scores = s_sorted.loc[selected]
            if getattr(back_cfg, "use_score_weight", False):
                selected_weights = score_to_weights(
                    selected_scores,
                    method=getattr(back_cfg, "weight_method", "softmax"),
                    temperature=getattr(back_cfg, "weight_temperature", 1.0),
                    factor_direction=factor_direction,
                )
            else:
                selected_weights = {str(s): 1.0 / len(selected) for s in selected} if selected else {}
            for s in selected:
                if s not in trade_day_prices:
                    continue
                price = trade_day_prices[s]
                if np.isnan(price):
                    continue
                
                # 标准化股票代码
                normalized_code = PriceData.normalize_ticker(s)
                
                select_rows.append({
                    "选股日期": trade_date,
                    "股票代码": normalized_code,
                    "来源评分日": sd,
                    "预测得分": s_sorted[s],
                    "目标权重": selected_weights.get(str(s), np.nan),
                    "价格": price
                })

        if not select_rows:
            logger.warning("未生成任何选股结果，回测结束（单次 scores）")
            return pd.Series(dtype=float), pd.DataFrame(), {}

        select_results = pd.DataFrame(select_rows)
        
        # 保存选股结果到 CSV
        selection_csv_path = MODEL_OUT_DIR.joinpath("backtest", f"选股结果{suffix}.csv")
        # 兜底：确保输出目录存在（选股结果保存发生在函数中段，早于汇总输出的 mkdir）
        BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
        select_results.to_csv(str(selection_csv_path), index=False)
        logger.info(f"选股结果已保存: {selection_csv_path}")

        # 限制交易日范围
        if not select_results.empty:
            first_select_date = select_results["选股日期"].min()
            local_trading_dates = [d for d in trading_dates if d >= first_select_date]
        else:
            local_trading_dates = trading_dates

        # 获取得分数据的最后日期，用于限制资金曲线的结束日期
        last_score_date = max(scores.index) if not scores.empty else None
        if last_score_date:
            # 找到得分最后日期对应的交易日
            last_trading_date = None
            for d in trading_dates:
                if d >= last_score_date:
                    last_trading_date = d
                    break
            # 资金曲线只记录到得分最后日期的下一个交易日
            if last_trading_date:
                # 找到该交易日在列表中的位置
                last_idx = local_trading_dates.index(last_trading_date) if last_trading_date in local_trading_dates else len(local_trading_dates) - 1
                # 多延伸一天记录最终净值
                local_trading_dates = local_trading_dates[:last_idx + 1] if last_idx + 1 < len(local_trading_dates) else local_trading_dates[:last_idx + 2]
        
        account_nav = []
        
        # 模拟主循环
        for i, cur_date in enumerate(local_trading_dates):
            cur_date_str = str(cur_date)
            daily_selection = select_results[select_results["选股日期"] == cur_date]
            
            # 标准化股票代码格式，确保所有操作使用一致的6位数字格式
            involved = set()
            for s in sim.positions.keys():
                normalized_s = PriceData.normalize_ticker(s)
                involved.add(normalized_s)
            for s in daily_selection["股票代码"].tolist():
                normalized_s = PriceData.normalize_ticker(s)
                involved.add(normalized_s)

            # 更新当天的涨跌停状态（需要使用标准化格式）
            daily_limit_status_raw = limit_status_data.get_all_limit_status_for_date(cur_date)
            daily_limit_status = {}
            for stock, status in daily_limit_status_raw.items():
                normalized_stock = LimitStatusData.normalize_ticker(stock)
                daily_limit_status[normalized_stock] = status
            sim.update_limit_status(daily_limit_status)

            price_field = back_cfg.trade_price
            cur_prices = {}
            for s in involved:
                price = price_data.get_price(s, cur_date)
                if np.isnan(price):
                    # 如果当天没有价格，尝试使用最近一天的价格（不超过5天）
                    for offset in range(1, 6):
                        prev_date_idx = trading_dates.index(cur_date) - offset
                        if prev_date_idx >= 0:
                            prev_date = trading_dates[prev_date_idx]
                            price = price_data.get_price(s, prev_date)
                            if not np.isnan(price):
                                break
                cur_prices[s] = price

            # 判断是否是得分日（第一天无交易，净值为1）
            # 得分日 = i == 0 或者有选股结果但不在调仓日
            is_score_day = (i == 0) or (daily_selection.empty and not select_results[select_results["选股日期"] == cur_date].empty)
            
            # 判断是否需要调仓
            do_rebalance = (rebalance_freq <= 1) or ((i % rebalance_freq) == 0)
            is_rebalance_day = do_rebalance and not daily_selection.empty
            
            if is_rebalance_day:
                logger.info(f"[调仓] {cur_date_str}: 待买入选股 {len(daily_selection)} 只, 当前持仓 {len(sim.positions)} 只, 当前现金 {sim.cash:.2f}")

                # 构建得分字典（用于买入排序）
                scores_dict = {}
                for _, row in daily_selection.iterrows():
                    normalized_code = PriceData.normalize_ticker(row["股票代码"])
                    scores_dict[normalized_code] = row["预测得分"]

                stock_list = [PriceData.normalize_ticker(row["股票代码"]) for _, row in daily_selection.iterrows()]
                if getattr(back_cfg, "use_score_weight", False):
                    target_weights = {}
                    for _, row in daily_selection.iterrows():
                        normalized_code = PriceData.normalize_ticker(row["股票代码"])
                        target_weights[normalized_code] = row.get("目标权重", np.nan)
                    target_positions = sim.calculate_weighted_positions(target_weights, cur_prices)
                    if not target_positions:
                        logger.warning(f"[调仓] {cur_date_str}: 权重持仓为空，回退为等权持仓")
                        target_positions = sim.calculate_equal_positions(stock_list, cur_prices)
                else:
                    target_positions = sim.calculate_equal_positions(stock_list, cur_prices)
                
                # 计算目标买入价值
                total_shares_value = sum(shares * cur_prices.get(s, 0) for s, shares in target_positions.items())
                
                logger.info(f"[调仓] {cur_date_str}: 总资产 {sim.get_total_equity(cur_prices):.2f}, 目标持仓 {len(target_positions)} 只, 目标买入价值 {total_shares_value:.2f}")

                # 执行调仓
                prev_trade_count = len(sim.trade_records)
                prev_cash = sim.cash
                factor_direction = getattr(back_cfg, 'factor_direction', False)
                sim.adjust_positions(target_positions, cur_prices, cur_date_str, scores=scores_dict, factor_direction=factor_direction)
                new_trade_count = len(sim.trade_records)
                logger.info(f"[调仓] {cur_date_str}: 调仓完成，新增交易 {new_trade_count - prev_trade_count} 笔, 现金 {prev_cash:.2f} -> {sim.cash:.2f}, 持仓 {len(sim.positions)} 只")
            
            # 估值并记录净值
            pv = sim.get_total_equity(cur_prices)
            account_nav.append((cur_date_str, pv))

        # 构建 nav series
        if account_nav:
            nav_df = pd.DataFrame(account_nav, columns=["date", "nav"])
            # 统一转换为字符串索引
            nav_df["date"] = nav_df["date"].astype(str)
        else:
            nav_df = pd.DataFrame(columns=["date", "nav"])
        
        # 从得分文件直接获取第一天日期
        first_score_date_from_scores = str(scores.index[0])

        # 获取初始资金（如果有的话）
        try:
            initial_capital = float(back_cfg.initial_capital) if hasattr(back_cfg, 'initial_capital') else None
        except Exception:
            initial_capital = None
        
        # nav_df["nav"] 存储的是实际资产价值，不要直接修改为1.0
        # 构建 nav_pd
        nav_pd = pd.Series(nav_df["nav"].values, index=nav_df["date"])
        
        # 归一化：确保第一天净值=1.0
        # 使用实际资产价值计算，然后除以初始资金
        if first_score_date_from_scores in nav_pd.index:
            first_val = nav_pd[first_score_date_from_scores]
            
            if initial_capital and initial_capital > 0:
                # 使用 initial_capital 归一化
                nav_norm = nav_pd / initial_capital
            else:
                # 使用第一天自身归一化
                nav_norm = nav_pd / first_val
        else:
            # 第一天不在索引中，在最前面插入一行 nav=initial_capital
            if initial_capital and initial_capital > 0:
                new_row = pd.Series([initial_capital], index=[first_score_date_from_scores])
                nav_pd = pd.concat([new_row, nav_pd])
                nav_norm = nav_pd / initial_capital
            else:
                nav_norm = nav_pd.copy()
        
        # 确保 nav_norm 是 Series
        if nav_norm is None:
            nav_norm = pd.Series(dtype=float)
        
        # 计算指标（传入 simulator 和 initial_capital 以计算换手率和累计手续费）
        metrics = compute_metrics(nav_norm, simulator=sim, initial_capital=initial_capital)
        trades_df = pd.DataFrame(sim.trade_records)
        # 计算回撤序列
        drawdown_series = compute_drawdown_series(nav_norm)
        return nav_norm, trades_df, metrics, drawdown_series

    # 对每个 scores 文件依次回测
    for score_path, suffix in score_inputs:
        try:
            logger.info(f"加载得分矩阵: {score_path}")
            scores = load_scores(score_path)
            nav, trades_df, metrics, drawdown_series = _run_one_backtest(scores)
            results_nav[suffix] = nav
            results_trades[suffix] = trades_df
            results_metrics[suffix] = metrics
            results_drawdown[suffix] = drawdown_series
            results_metrics[suffix] = metrics
        except Exception as e:
            logger.exception(f"对 {score_path} 回测失败: {e}")
            results_nav[suffix] = pd.Series(dtype=float)
            results_trades[suffix] = pd.DataFrame()
            results_metrics[suffix] = {}

    # 合并并保存输出到 MODEL_OUT_DIR/backtest
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    # 保存资金曲线：若存在平滑版本则合并为多列
    combined_nav_df = pd.DataFrame()
    for suffix, nav_ser in results_nav.items():
        col_name = "nav" if suffix == "" else f"nav{suffix}"
        tmp = nav_ser.rename(col_name).to_frame()
        combined_nav_df = combined_nav_df.join(tmp, how="outer") if not combined_nav_df.empty else tmp
    
    if not combined_nav_df.empty:
        # 添加沪深300基准和超额收益
        nav_dates = [d.date() if hasattr(d, 'date') else d for d in combined_nav_df.index]
        
        # 获取回测期间的指数数据
        bench_start = min(nav_dates)
        bench_end = max(nav_dates)
        
        # 确保日期类型一致
        bench_start_date = pd.to_datetime(bench_start).date() if isinstance(bench_start, str) else bench_start
        bench_end_date = pd.to_datetime(bench_end).date() if isinstance(bench_end, str) else bench_end
        
        bench_subset = benchmark_df.loc[benchmark_df.index >= bench_start_date]
        bench_subset = bench_subset.loc[bench_subset.index <= bench_end_date]
        
        if not bench_subset.empty:
            # 计算指数净值（以回测起始日收盘价为1）
            bench_first_close = bench_subset['close'].iloc[0]
            bench_nav = bench_subset['close'] / bench_first_close
            
            # 将指数净值索引转换为字符串以便匹配
            bench_nav_str_idx = bench_nav.copy()
            bench_nav_str_idx.index = bench_nav_str_idx.index.astype(str)
            
            # 添加指数净值到DataFrame
            combined_nav_df['bench_nav'] = combined_nav_df.index.map(
                lambda x: bench_nav_str_idx.get(x, np.nan)
            )
            
            # 计算每日涨跌幅
            combined_nav_df['nav_return'] = combined_nav_df['nav'].pct_change()
            combined_nav_df['bench_return'] = combined_nav_df['bench_nav'].pct_change()
            
            # 计算超额每日涨跌幅 = 策略涨跌幅 - 基准涨跌幅
            combined_nav_df['excess_daily_return'] = combined_nav_df['nav_return'] - combined_nav_df['bench_return']
            
            # 计算超额净值（从1开始累乘超额涨跌幅）
            combined_nav_df['excess_nav'] = (1 + combined_nav_df['excess_daily_return']).cumprod()
            
            # 强制将超额净值第一天设为1
            if not combined_nav_df.empty:
                first_idx = combined_nav_df.index[0]
                combined_nav_df.loc[first_idx, 'excess_nav'] = 1.0
            
            # 计算超额涨跌幅（百分比）
            combined_nav_df['excess_return'] = (combined_nav_df['excess_nav'] - 1) * 100
        
        combined_nav_df.to_csv(OUT_NAV, index=True)
    else:
        pd.DataFrame().to_csv(OUT_NAV)

    # 保存交易明细：分别保存原始与平滑的文件
    for suffix, trades in results_trades.items():
        trades_path = MODEL_OUT_DIR.joinpath("backtest", f"sim_trades{suffix}.csv")
        trades.to_csv(str(trades_path), index=False)

    # 保存指标：竖表格式（行是指标，列是原始/平滑）
    # 先收集所有指标名和对应的值
    all_metrics = {}
    for suffix, met in results_metrics.items():
        col_name = "原始" if suffix == "" else "平滑"
        if met:
            for k, v in met.items():
                if k not in all_metrics:
                    all_metrics[k] = {}
                all_metrics[k][col_name] = v

    # 转换为 DataFrame
    metrics_df = pd.DataFrame.from_dict(all_metrics, orient="index")
    # 确保列顺序：原始在前，平滑在后
    col_order = []
    if any(suffix == "" for suffix in results_metrics.keys()):
        col_order.append("原始")
    if any("_smoothed" in suffix for suffix in results_metrics.keys()):
        col_order.append("平滑")
    # 只保留存在的列
    col_order = [c for c in col_order if c in metrics_df.columns]
    metrics_df = metrics_df.reindex(columns=col_order) if col_order else metrics_df
    metrics_df.index.name = "指标"
    metrics_df.to_csv(OUT_METRICS)

    logger.info(f"完成：输出文件 -> 资金曲线: {OUT_NAV}, 交易明细（含平滑）: {MODEL_OUT_DIR.joinpath('backtest')}, 指标: {OUT_METRICS}")

    # 尝试同时生成 HTML 图（如果 plot_results 可用）
    try:
        # combined_nav_df 已保存为 CSV，直接用 DataFrame 生成并保存 HTML 到 model out dir
        if not combined_nav_df.empty:
            # 合并回撤序列
            combined_drawdown_df = pd.DataFrame()
            for suffix, dd_series in results_drawdown.items():
                col_name = "drawdown" if suffix == "" else f"drawdown{suffix}"
                tmp = dd_series.rename(col_name).to_frame()
                combined_drawdown_df = combined_drawdown_df.join(tmp, how="outer") if not combined_drawdown_df.empty else tmp
            
            # 合并指标
            all_metrics = {}
            for suffix, met in results_metrics.items():
                prefix = "原始" if suffix == "" else f"平滑"
                for k, v in met.items():
                    key = f"{prefix}_{k}"
                    all_metrics[key] = v
            
            # 过滤掉涨跌幅列（nav_return, bench_return, excess_daily_return 不画在HTML上）
            plot_cols = [c for c in combined_nav_df.columns if not c.endswith('_return')]
            
            fig = plot_mod.generate_equity_fig(
                combined_nav_df[plot_cols].reset_index().rename(columns={"index": "date"}),
                drawdown_df=combined_drawdown_df if not combined_drawdown_df.empty else None,
                metrics=all_metrics,
                title="回测资金曲线（归一化）",
                result_folder=MODEL_OUT_DIR.joinpath("backtest"),
                out_filename="资金曲线.html"
            )
            logger.info("已生成资金曲线 HTML")
    except Exception as e:
        logger.warning(f"plot_results 无法生成 HTML: {e}")

    return {"净值序列": results_nav, "交易明细": results_trades, "回测指标": results_metrics, "回撤序列": results_drawdown}

if __name__ == "__main__":
    simulate()
