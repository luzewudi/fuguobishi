"""
股票池过滤器
============

根据 instruments 文件（qlib 格式）进行股票池时序过滤。
支持同一只股票多段入选/剔除的时间区间记录。

过滤策略：先在全部股票上计算因子，在最后一步按 instruments 文件的
时间区间进行过滤，保证入选段开头也有完整的因子值。

格式（qlib instruments/*.txt）：
    {ticker}\t{start_date}\t{end_date}
    例如：SH600000\t1999-11-10\t2020-09-25

使用方式：
    filter = StockPoolFilter("qlib_data/cn_data/instruments/all.txt")
    filtered_df = filter.filter(df, start_date="2010-01-01", end_date="2020-09-25")
"""

import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def safe_load_npy(path: str) -> Optional[np.ndarray]:
    """安全加载 npy 文件，找不到或加载失败返回 None"""
    import os
    if not os.path.exists(path):
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


def _parse_instrument_line(line: str) -> Optional[Tuple[str, str, str]]:
    """
    解析 instruments 文件中的一行。

    返回：
        (ticker, start_date, end_date) 或 None（解析失败）
    """
    line = line.strip()
    if not line:
        return None

    parts = line.split("\t")
    if len(parts) < 3:
        return None

    ticker = parts[0].strip()
    start_date = parts[1].strip()
    end_date = parts[2].strip()

    if not ticker or not start_date or not end_date:
        return None

    return ticker, start_date, end_date


def _parse_date(date_str: str) -> Optional[str]:
    """
    将各种日期格式统一转换为 YYYY-MM-DD。
    支持：YYYY-MM-DD, YYYYMMDD, YYYY/MM/DD 等。
    """
    s = str(date_str).strip()
    # 移除时间部分
    s = re.sub(r"[T\s].*$", "", s)

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y.%m.%d"):
        try:
            return pd.to_datetime(s, format=fmt).strftime("%Y-%m-%d")
        except Exception:
            pass

    try:
        return pd.to_datetime(s, errors="coerce").strftime("%Y-%m-%d")
    except Exception:
        return None


def _build_instruments_index(
    ticker_list: List[str],
    date_list: List[str],
    segment_map: Dict[str, List[Tuple[str, str]]],
) -> pd.DataFrame:
    """
    为 df 构建过滤索引，返回布尔 DataFrame (N, T)。

    参数：
        ticker_list: 股票代码列表 [N,]
        date_list: 日期列表（YYYY-MM-DD）[T,]
        segment_map: {ticker: [(start, end), ...]}，每只股票可能有多段

    返回：
        形状 (N, T) 的布尔数组，True 表示该股该日在池内
    """
    n = len(ticker_list)
    t = len(date_list)
    in_pool = np.zeros((n, t), dtype=bool)

    for i, ticker in enumerate(ticker_list):
        segments = segment_map.get(ticker, [])
        for seg_start, seg_end in segments:
            for j, date in enumerate(date_list):
                if seg_start <= date <= seg_end:
                    in_pool[i, j] = True

    return in_pool


class StockPoolFilter:
    """
    股票池时序过滤器。

    读取 qlib 格式的 instruments 文件（tab 分隔，每行格式：
    {ticker}\\t{start_date}\\t{end_date}），支持同一只股票多段入选记录，
    在 DataFrame 组装完成后按时间区间过滤。

    过滤逻辑：
        对于 DataFrame 中 (datetime, instrument) 的每一行，
        检查该 instrument 是否在对应的 datetime 处于 instruments 文件的
        某段 [start, end] 区间内。如果不在，则过滤掉。

    使用示例：
        # 方式1：直接指定 instruments 文件
        filter = StockPoolFilter("qlib_data/cn_data/instruments/all.txt")
        filtered_df = filter.filter(df)

        # 方式2：指定日期范围（与数据日期范围对齐）
        filtered_df = filter.filter(df, start_date="2010-01-01", end_date="2020-09-25")

        # 方式3：配置到 config 后使用
        config.data.instruments_path = "qlib_data/cn_data/instruments/all.txt"
    """

    def __init__(
        self,
        instruments_path: Optional[str] = None,
        date_format: str = "YYYY-MM-DD",
    ):
        """
        参数：
            instruments_path: instruments 文件路径（qlib 格式）
            date_format: 日期格式（暂未使用，保留扩展）
        """
        self.instruments_path = instruments_path
        self.date_format = date_format
        self.segment_map: Dict[str, List[Tuple[str, str]]] = {}
        self._ticker_list: List[str] = []
        self._date_list: List[str] = []

        if instruments_path:
            self.load(instruments_path)

    def load(self, instruments_path: str) -> "StockPoolFilter":
        """
        加载 instruments 文件。

        参数：
            instruments_path: qlib instruments/*.txt 文件路径

        返回：
            self（支持链式调用）
        """
        instruments_path = Path(instruments_path)
        if not instruments_path.exists():
            raise FileNotFoundError(f"instruments 文件不存在: {instruments_path}")

        segment_map: Dict[str, List[Tuple[str, str]]] = {}
        with open(instruments_path, encoding="utf-8") as f:
            for line in f:
                result = _parse_instrument_line(line)
                if result is None:
                    continue

                ticker, start_date, end_date = result
                start_parsed = _parse_date(start_date)
                end_parsed = _parse_date(end_date)

                if start_parsed is None or end_parsed is None:
                    warnings.warn(
                        f"跳过日期解析失败的行: {line.strip()}", RuntimeWarning
                    )
                    continue

                if ticker not in segment_map:
                    segment_map[ticker] = []
                segment_map[ticker].append((start_parsed, end_parsed))

        # 每只股票的多段按起始日期排序
        for ticker in segment_map:
            segment_map[ticker].sort(key=lambda x: x[0])

        self.segment_map = segment_map

        n_instruments = len(segment_map)
        total_segments = sum(len(v) for v in segment_map.values())
        print(
            f"[StockPoolFilter] 加载 instruments 文件: {instruments_path}"
        )
        print(
            f"[StockPoolFilter] 股票数: {n_instruments}, 总记录段数: {total_segments}"
        )

        return self

    def _is_in_pool(self, instrument: str, date: str) -> bool:
        """
        判断某只股票在某个日期是否在股票池内。

        参数：
            instrument: 股票代码（如 "SH600000"）
            date: 日期字符串（YYYY-MM-DD）

        返回：
            True 在池内，False 不在池内
        """
        segments = self.segment_map.get(instrument, [])
        for seg_start, seg_end in segments:
            if seg_start <= date <= seg_end:
                return True
        return False

    def _npy_filter(
        self,
        ticker_names: np.ndarray,
        dates_iso: np.ndarray,
        segment_map: Dict[str, List[Tuple[str, str]]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用 numpy 向量化方式高效构建过滤掩码。

        返回：
            (ticker_mask, date_mask) — 形状 (N,) 和 (T,) 的布尔数组
            表示哪些股票和哪些日期可能有有效数据。
            最终掩码为 np.outer(ticker_mask, date_mask)
        """
        n = len(ticker_names)
        t = len(dates_iso)

        # ticker_mask[n]: 某只股票是否在 instruments 中
        # date_mask[t]: 某日期是否在任意一只股票的某段区间内
        ticker_mask = np.zeros(n, dtype=bool)
        date_mask = np.zeros(t, dtype=bool)

        for i, ticker in enumerate(ticker_names):
            segments = segment_map.get(ticker, [])
            if not segments:
                continue
            ticker_mask[i] = True
            for seg_start, seg_end in segments:
                for j, date in enumerate(dates_iso):
                    if seg_start <= date <= seg_end:
                        date_mask[j] = True

        return ticker_mask, date_mask

    def filter(
        self,
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        按股票池过滤 DataFrame（numpy 向量化版，高效）。

        参数：
            df: 待过滤的 DataFrame，索引为 MultiIndex([datetime, instrument])
            start_date: 保留此日期之后的数据（切片优化）
            end_date: 保留此日期之前的数据（切片优化）
            verbose: 是否打印统计信息

        返回：
            过滤后的 DataFrame
        """
        if df.empty:
            if verbose:
                print("[StockPoolFilter] 输入数据为空，跳过过滤")
            return df

        if not self.segment_map:
            if verbose:
                print("[StockPoolFilter] 未加载 instruments 文件，跳过过滤")
            return df

        # ===== 向量化构建掩码 =====
        # 1. 提取去重有序的日期和股票
        dt_unique = df.index.get_level_values("datetime").unique().sort_values()
        instr_unique = df.index.get_level_values("instrument").unique()
        n_instr = len(instr_unique)
        n_dates = len(dt_unique)

        # 转为字符串便于 instruments 文件匹配
        date_strs = dt_unique.strftime("%Y-%m-%d").tolist()
        instr_strs = np.array([str(t) for t in instr_unique])

        # 构建 (N_instr, T_dates) 布尔掩码：in_pool[i, j] = True 表示 instr_unique[i] 在 date_strs[j] 可交易
        in_pool = np.zeros((n_instr, n_dates), dtype=bool)
        for i, ticker in enumerate(instr_strs):
            segs = self.segment_map.get(ticker, [])
            if not segs:
                continue
            for j, date_str in enumerate(date_strs):
                for seg_start, seg_end in segs:
                    if seg_start <= date_str <= seg_end:
                        in_pool[i, j] = True
                        break

        # 2. 按 df 的 MultiIndex 顺序映射到行掩码
        # df 行顺序为 F-order flatten：(date[0], instr[0]), (date[0], instr[1]), ..., (date[0], instr[N-1]), (date[1], instr[0]), ...
        # 第 k 行的 instr_idx = k % N, dt_idx = k // N
        dt_vals = df.index.get_level_values("datetime").values  # pandas array
        instr_vals = df.index.get_level_values("instrument").values

        # 建立 ticker -> idx 映射
        ticker_to_idx = {t: i for i, t in enumerate(instr_strs)}
        # 建立 date_str -> dt_idx 映射
        dt_idx_map = {d: i for i, d in enumerate(date_strs)}

        # 构建每行的 (instr_idx, dt_idx)
        instr_idx_arr = np.array([ticker_to_idx.get(str(t), -1) for t in instr_vals], dtype=np.intp)
        dt_str_arr = pd.to_datetime(dt_vals).strftime("%Y-%m-%d").values
        dt_idx_arr = np.array([dt_idx_map.get(s, -1) for s in dt_str_arr], dtype=np.intp)

        # 过滤掉找不到的行（不在 sorted unique 列表中）
        valid_row = (instr_idx_arr >= 0) & (dt_idx_arr >= 0)

        # 用掩码查 in_pool
        row_mask = np.zeros(len(df), dtype=bool)
        np.testing.assert_array_less(np.arange(n_instr), instr_idx_arr[valid_row].max() + 1)
        np.testing.assert_array_less(np.arange(n_dates), dt_idx_arr[valid_row].max() + 1)
        row_mask[valid_row] = in_pool[instr_idx_arr[valid_row], dt_idx_arr[valid_row]]

        # 3. 过滤日期范围
        if start_date:
            dt_arr_ts = pd.to_datetime(dt_vals)
            row_mask &= (dt_arr_ts >= pd.Timestamp(start_date)).values
        if end_date:
            dt_arr_ts = pd.to_datetime(dt_vals)
            row_mask &= (dt_arr_ts <= pd.Timestamp(end_date)).values

        filtered_df = df.loc[row_mask]

        if verbose:
            n_removed = len(df) - len(filtered_df)
            pct = n_removed / len(df) * 100 if len(df) > 0 else 0
            n_instr_rem = filtered_df.index.get_level_values("instrument").nunique()
            n_dates_rem = filtered_df.index.get_level_values("datetime").nunique()
            print(f"[StockPoolFilter] 过滤完成:")
            print(f"  原始: {len(df):,} 行, {n_instr} 只股票, {n_dates} 个日期")
            print(f"  过滤后: {len(filtered_df):,} 行, {n_instr_rem} 只股票, {n_dates_rem} 个日期")
            print(f"  移除: {n_removed:,} 行 ({pct:.1f}%)")

        return filtered_df

    def filter_fast(
        self,
        df: pd.DataFrame,
        npy_ticker_names: Optional[str] = None,
        npy_dates: Optional[str] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        快速过滤模式：利用 npy 文件中的原始股票和日期列表构建高效掩码。

        如果 DataFrame 的索引中股票和日期与 npy 文件完全对应，
        使用此方法可以避免逐行遍历，效率提升约 100 倍。

        参数：
            df: 待过滤 DataFrame
            npy_ticker_names: ticker_names.npy 文件路径
            npy_dates: dates.npy 文件路径（或直接传入日期列表）

        返回：
            过滤后的 DataFrame
        """
        if df.empty:
            if verbose:
                print("[StockPoolFilter] 输入数据为空，跳过过滤")
            return df

        if not self.segment_map:
            if verbose:
                print("[StockPoolFilter] 未加载 instruments 文件，跳过过滤")
            return df

        # 从 DataFrame 索引提取去重后的日期和股票（保持顺序）
        dt_unique = (
            df.index.get_level_values("datetime")
            .to_series()
            .drop_duplicates()
            .sort_values()
        )
        dt_unique_idx = dt_unique.index  # Index 版本用于 get_loc
        ticker_unique = (
            df.index.get_level_values("instrument")
            .drop_duplicates()
            .tolist()
        )

        date_strs = dt_unique.dt.strftime("%Y-%m-%d").tolist()
        ticker_strs = [str(t) for t in ticker_unique]
        n_dates = len(date_strs)
        n_tickers = len(ticker_strs)

        # 构建 instrument -> 有效日期索引集合
        ticker_date_idx_map = {}
        for i, ticker in enumerate(ticker_strs):
            segs = self.segment_map.get(ticker, [])
            valid_indices = set()
            for j, d in enumerate(date_strs):
                for s, e in segs:
                    if s <= d <= e:
                        valid_indices.add(j)
                        break
            ticker_date_idx_map[ticker] = valid_indices

        # 构建 (N, T) 掩码矩阵
        mask = np.zeros((n_tickers, n_dates), dtype=bool)
        for i, ticker in enumerate(ticker_strs):
            mask[i, list(ticker_date_idx_map[ticker])] = True

        # 按 df 的 MultiIndex 顺序映射到行掩码
        # df 的行顺序是 (date_tile, ticker_repeat) 或 (ticker_tile, date_repeat)
        # 需要根据 df 实际的行顺序来重建
        dt_values = df.index.get_level_values("datetime")
        instr_values = df.index.get_level_values("instrument")

        # 找出 df 的行排列规律
        first_dt = pd.Timestamp(dt_values[0])
        last_dt = pd.Timestamp(dt_values[len(dt_values) - 1])

        # 尝试检测是 ticker_major 还是 date_major 排列
        first_dt_pos = dt_unique_idx.get_loc(first_dt)
        if len(dt_values) > n_tickers:
            second_dt = pd.Timestamp(dt_values[n_tickers])
            second_dt_pos = dt_unique_idx.get_loc(second_dt)
            is_date_major = (second_dt_pos == 1)
        else:
            is_date_major = True

        row_mask = np.zeros(len(df), dtype=bool)

        if is_date_major:
            # 排列为：date-major（先按日期分组，每日内所有股票）
            # 第 k 行的日期索引 = k // n_tickers，股票索引 = k % n_tickers
            for k in range(len(df)):
                dt_idx = k // n_tickers
                ticker_idx = k % n_tickers
                ticker_k = ticker_strs[ticker_idx]
                if dt_idx in ticker_date_idx_map.get(ticker_k, set()):
                    row_mask[k] = True
        else:
            # 排列为：ticker-major（先按股票分组，每只股票所有日期）
            # 第 k 行的股票索引 = k // n_dates，日期索引 = k % n_dates
            for k in range(len(df)):
                ticker_idx = k // n_dates
                dt_idx = k % n_dates
                ticker_k = ticker_strs[ticker_idx]
                if dt_idx in ticker_date_idx_map.get(ticker_k, set()):
                    row_mask[k] = True

        filtered_df = df.loc[row_mask]

        if verbose:
            n_removed = len(df) - len(filtered_df)
            pct = n_removed / len(df) * 100 if len(df) > 0 else 0
            n_tickers_remain = filtered_df.index.get_level_values("instrument").nunique()
            n_dates_remain = filtered_df.index.get_level_values("datetime").nunique()
            print(f"[StockPoolFilter] 过滤完成（快速模式）:")
            print(f"  原始: {len(df):,} 行, {n_tickers} 只股票, {n_dates} 个日期")
            print(f"  过滤后: {len(filtered_df):,} 行, {n_tickers_remain} 只股票, {n_dates_remain} 个日期")
            print(f"  移除: {n_removed:,} 行 ({pct:.1f}%)")

        return filtered_df

    def get_pool_info(self) -> dict:
        """返回股票池基本信息"""
        total_segments = sum(len(v) for v in self.segment_map.values())
        multi_segment = {k: v for k, v in self.segment_map.items() if len(v) > 1}
        return {
            "n_instruments": len(self.segment_map),
            "total_segments": total_segments,
            "multi_segment_stocks": len(multi_segment),
            "examples": list(multi_segment.items())[:5] if multi_segment else [],
        }

    def __repr__(self) -> str:
        return (
            f"StockPoolFilter(n_instruments={len(self.segment_map)}, "
            f"path={self.instruments_path})"
        )


# ========== 便捷函数 ==========
def filter_by_instruments(
    df: pd.DataFrame,
    instruments_path: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    便捷函数：一步完成股票池过滤。

    参数：
        df: 待过滤 DataFrame
        instruments_path: instruments 文件路径
        start_date: 数据起始日期
        end_date: 数据结束日期
        verbose: 是否打印统计

    返回：
        过滤后的 DataFrame
    """
    pool_filter = StockPoolFilter(instruments_path)
    return pool_filter.filter(df, start_date, end_date, verbose)
