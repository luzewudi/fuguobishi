"""
统计因子计算器
==============

提供 Alpha158 因子所需的所有统计类因子计算函数。
所有函数均接受二维数组 (n_instruments, n_dates)，返回相同形状的因子值。

使用 Numba JIT 加速，核心计算循环编译成机器码，性能接近 C。
"""

import numpy as np
import pandas as pd
import time
from typing import Union
from numba import njit

ArrayLike = Union[np.ndarray, pd.Series]


def _ensure_2d(arr: ArrayLike) -> np.ndarray:
    if hasattr(arr, "values"):
        arr = arr.values
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


# =============================================================================
# Numba JIT 核心函数
# =============================================================================

@njit(cache=True)
def _rolling_mean_nb(data, window):
    """Numba JIT: 滚动均值，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window, n_dates):
        for i in range(n_ins):
            total = 0.0
            count = 0
            for k in range(window):
                v = data[i, t - window + k]
                if v == v:
                    total += v
                    count += 1
            if count > 0:
                result[i, t] = total / count
    return result


@njit(cache=True)
def _rolling_std_nb(data, window):
    """Numba JIT: 滚动标准差 (ddof=0)，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window, n_dates):
        for i in range(n_ins):
            total = 0.0
            count = 0
            for k in range(window):
                v = data[i, t - window + k]
                if v == v:
                    total += v
                    count += 1
            if count > 1:
                mean = total / count
                ss = 0.0
                for k in range(window):
                    v = data[i, t - window + k]
                    if v == v:
                        diff = v - mean
                        ss += diff * diff
                result[i, t] = np.sqrt(ss / count)
    return result


@njit(cache=True)
def _rolling_slope_nb(data, window):
    """Numba JIT: OLS 滚动斜率 (BETA)，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            count = 0
            y_sum = 0.0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    count += 1
                    y_sum += v
            if count < 2:
                continue
            y_mean = y_sum / count
            # qlib 使用 x = [1, 2, ..., window]
            x_sum = window * (window + 1) // 2
            x2_sum = window * (window + 1) * (2 * window + 1) // 6
            xy_sum = 0.0
            for k in range(window):
                idx = k + 1
                v = data[i, t - window + 1 + k]
                if v == v:
                    xy_sum += idx * v
            numerator = count * xy_sum - x_sum * y_sum
            denominator = count * x2_sum - x_sum * x_sum
            if denominator > 1e-12:
                result[i, t] = numerator / denominator
    return result


@njit(cache=True)
def _rolling_rsquare_nb(data, window):
    """Numba JIT: OLS 滚动 R² (RSQR)，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            count = 0
            y_sum = 0.0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    count += 1
                    y_sum += v
            if count < 2:
                continue
            y_mean = y_sum / count
            # qlib 使用 x = [1, 2, ..., window]
            x_sum = window * (window + 1) // 2
            x2_sum = window * (window + 1) * (2 * window + 1) // 6
            xy_sum = 0.0
            y2_sum = 0.0
            for k in range(window):
                idx = k + 1
                v = data[i, t - window + 1 + k]
                if v == v:
                    xy_sum += idx * v
                    y2_sum += v * v
            numerator = count * xy_sum - x_sum * y_sum
            denom = (count * x2_sum - x_sum * x_sum) * (count * y2_sum - y_sum * y_sum)
            if denom > 1e-24:
                result[i, t] = (numerator / np.sqrt(denom)) ** 2
    return result


@njit(cache=True)
def _rolling_resi_nb(data, window):
    """Numba JIT: OLS 滚动残差 (RESI)，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            count = 0
            y_sum = 0.0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    count += 1
                    y_sum += v
            if count < 2:
                continue
            y_mean = y_sum / count
            # qlib 使用 x = [1, 2, ..., window]
            x_sum = window * (window + 1) // 2
            x2_sum = window * (window + 1) * (2 * window + 1) // 6
            xy_sum = 0.0
            for k in range(window):
                idx = k + 1
                v = data[i, t - window + 1 + k]
                if v == v:
                    xy_sum += idx * v
            numerator = count * xy_sum - x_sum * y_sum
            denominator = count * x2_sum - x_sum * x_sum
            if denominator > 1e-12:
                slope = numerator / denominator
                x_mean = x_sum / count
                intercept = y_mean - slope * x_mean
                # qlib 中残差是 val - (slope * window + intercept)
                last_v = data[i, t]
                if last_v == last_v:
                    result[i, t] = last_v - (slope * window + intercept)
    return result


# =============================================================================
# 公开 API（与 Qlib Alpha158 对齐）
# =============================================================================

def Slope(close: ArrayLike, window: int, normalize_close: ArrayLike = None) -> np.ndarray:
    """
    Slope($close, d) / $close  → BETA
    Qlib: OLS 斜率 = cov(x,y) / var(x), x=[0,...,d-1]
    """
    close = _ensure_2d(close)
    result = _rolling_slope_nb(close, window)
    if normalize_close is not None:
        close_n = _ensure_2d(normalize_close)
        result = result / (close_n + 1e-12)
    return result


def Rsquare(close: ArrayLike, window: int) -> np.ndarray:
    """
    Rsquare($close, d)  → RSQR
    Qlib: Pearson r²（全 NaN 窗口返回 NaN）
    """
    close = _ensure_2d(close)
    return _rolling_rsquare_nb(close, window)


def Resi(close: ArrayLike, window: int, normalize_close: ArrayLike = None) -> np.ndarray:
    """
    Resi($close, d) / $close  → RESI
    Qlib: 窗口末端残差（无绝对值）= y_last - (slope*(d-1) + intercept)
    """
    close = _ensure_2d(close)
    result = _rolling_resi_nb(close, window)
    if normalize_close is not None:
        close_n = _ensure_2d(normalize_close)
        result = result / (close_n + 1e-12)
    return result


# =============================================================================
# 辅助统计函数
# =============================================================================

def returns_mean(returns: ArrayLike, window: int) -> np.ndarray:
    """过去 N 日收益率均值"""
    returns = _ensure_2d(returns)
    return _rolling_mean_nb(returns, window)


def returns_std(returns: ArrayLike, window: int) -> np.ndarray:
    """过去 N 日收益率标准差 (ddof=0)"""
    returns = _ensure_2d(returns)
    return _rolling_std_nb(returns, window)
