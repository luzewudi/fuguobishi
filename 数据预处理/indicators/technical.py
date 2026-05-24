"""
技术指标计算器
==============

提供 Alpha158 因子所需的所有运算符。
所有函数均接受二维数组 (n_instruments, n_dates)，返回相同形状的因子值。
每个运算符在每个截面上独立计算（沿时间轴）。

使用 Numba JIT 加速，核心计算循环编译成机器码，性能接近 C。

使用方式：
    from indicators.technical import ROC, MA, STD, BETA, RSQR, RANK, Corr, ...
    roc5 = ROC(close, window=5)
"""

import numpy as np
import pandas as pd
import time as _time
from typing import Union, Optional
from numpy.typing import ArrayLike
from numba import njit, prange


def _ensure_2d(arr: ArrayLike) -> np.ndarray:
    """统一转换为 (n_instruments, n_dates) 的二维 float64 数组"""
    if hasattr(arr, "values"):
        arr = arr.values
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


# =============================================================================
# Numba JIT 核心滚动函数
# =============================================================================

@njit(cache=False)
def _rolling_mean_nb(data, window):
    """Numba JIT: 滚动均值，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            total = 0.0
            count = 0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:  # not NaN
                    total += v
                    count += 1
            if count > 0:
                result[i, t] = total / count
    return result


@njit(cache=False)
def _rolling_std_nb(data, window):
    """Numba JIT: 滚动标准差 (ddof=0)，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            total = 0.0
            count = 0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    total += v
                    count += 1
            if count > 1:
                mean = total / count
                ss = 0.0
                for k in range(window):
                    v = data[i, t - window + 1 + k]
                    if v == v:
                        diff = v - mean
                        ss += diff * diff
                result[i, t] = np.sqrt(ss / count)
    return result


@njit(cache=False)
def _rolling_sum_nb(data, window):
    """Numba JIT: 滚动求和，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            total = 0.0
            count = 0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    total += v
                    count += 1
            if count > 0:
                result[i, t] = total
    return result


@njit(cache=False)
def _rolling_max_nb(data, window):
    """Numba JIT: 滚动最大值，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            max_val = np.nan
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    if max_val != max_val or v > max_val:
                        max_val = v
            if max_val == max_val:
                result[i, t] = max_val
    return result


@njit(cache=False)
def _rolling_min_nb(data, window):
    """Numba JIT: 滚动最小值，跳过 NaN"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            min_val = np.nan
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    if min_val != min_val or v < min_val:
                        min_val = v
            if min_val == min_val:
                result[i, t] = min_val
    return result


@njit(cache=False)
def _rolling_idx_max_nb(data, window):
    """Numba JIT: IdxMax - qlib的Aroon-Up风格位置索引
    qlib: IdxMax($high, d) / d
    qlib返回 argmax + 1（1-indexed，从窗口起点计数，窗口起点=1，最老=1，今天=d）
    - 最高价在窗口最老那天(k=0): IdxMax=1, IMAX=1/d
    - 最高价在今天(k=d-1): IdxMax=d, IMAX=1.0
    """
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            max_val = np.nan
            max_pos = -1  # 窗口内位置：0=窗口起点(最老), d-1=今天
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    if max_val != max_val or v > max_val:
                        max_val = v
                        max_pos = k
            if max_pos >= 0:
                # qlib: IdxMax = argmax(从窗口起点) + 1
                result[i, t] = float(max_pos + 1)
    return result


@njit(cache=False)
def _rolling_idx_min_nb(data, window):
    """Numba JIT: IdxMin - qlib的Aroon-Down风格位置索引
    qlib: IdxMin($low, d) / d
    qlib返回 argmin + 1（1-indexed，从窗口起点计数）
    """
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            min_val = np.nan
            min_pos = -1  # 窗口内位置：0=窗口起点(最老), d-1=今天
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    if min_val != min_val or v < min_val:
                        min_val = v
                        min_pos = k
            if min_pos >= 0:
                # qlib: IdxMin = argmin(从窗口起点) + 1
                result[i, t] = float(min_pos + 1)
    return result


@njit(cache=False)
def _rolling_rsv_nb(close, high, low, window):
    """Numba JIT: RSV = (close - LLV) / (HHV - LLV)"""
    n_ins, n_dates = close.shape
    result = np.full((n_ins, n_dates), np.nan)
    eps = 1e-12
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            hhv = np.nan
            llv = np.nan
            for k in range(window):
                hv = high[i, t - window + 1 + k]
                lv = low[i, t - window + 1 + k]
                if hv == hv:
                    if hhv != hhv or hv > hhv:
                        hhv = hv
                if lv == lv:
                    if llv != llv or lv < llv:
                        llv = lv
            cv = close[i, t]
            if hhv == hhv and llv == llv and cv == cv:
                denom = hhv - llv
                if denom > eps:
                    result[i, t] = (cv - llv) / denom
    return result


@njit(cache=False)
def _rolling_corr_nb(x, y, window):
    """Numba JIT: Pearson 相关系数，跳过 NaN，min_periods=1 expanding"""
    n_ins, n_dates = x.shape
    result = np.full((n_ins, n_dates), np.nan)
    eps_std = 2e-5
    eps_corr = 1e-12
    for t in range(n_dates):
        for i in range(n_ins):
            win_start = max(0, t - window + 1)
            actual = t - win_start + 1  # 实际窗口大小

            x_count = 0
            y_count = 0
            for k in range(win_start, t + 1):
                xv = x[i, k]
                if xv == xv:
                    x_count += 1
                yv = y[i, k]
                if yv == yv:
                    y_count += 1

            if x_count < 2 or y_count < 2:
                continue

            x_mean = 0.0
            y_mean = 0.0
            for k in range(win_start, t + 1):
                xv = x[i, k]
                if xv == xv:
                    x_mean += xv
                yv = y[i, k]
                if yv == yv:
                    y_mean += yv
            x_mean /= x_count
            y_mean /= y_count

            x_ss = 0.0
            y_ss = 0.0
            for k in range(win_start, t + 1):
                xv = x[i, k]
                if xv == xv:
                    dx = xv - x_mean
                    x_ss += dx * dx
                yv = y[i, k]
                if yv == yv:
                    dy = yv - y_mean
                    y_ss += dy * dy

            x_std = np.sqrt(x_ss)
            y_std = np.sqrt(y_ss)

            if x_std < eps_std or y_std < eps_std:
                result[i, t] = np.nan
                continue

            xy_cov = 0.0
            valid_pairs = 0
            for k in range(win_start, t + 1):
                xv = x[i, k]
                yv = y[i, k]
                if xv == xv and yv == yv:
                    xy_cov += (xv - x_mean) * (yv - y_mean)
                    valid_pairs += 1

            if valid_pairs < 2:
                result[i, t] = np.nan
                continue

            denom = x_std * y_std
            if denom > eps_corr:
                result[i, t] = xy_cov / denom
    return result


@njit(cache=True)
def _rolling_rank_nb(data, window):
    """Numba JIT: 当前值在 N 日窗口内的百分位排名，跳过 NaN

    qlib: Rank(x, d) = rolling(d).rank(pct=True) with min_periods=1
    当窗口不足 d 天时，用 expanding 窗口（从数据起点到当前）
    """
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(n_dates):
        for i in range(n_ins):
            cur = data[i, t]
            if cur != cur:
                continue
            # qlib: 窗口不足时用 expanding（从数据起点到当前），min_periods=1
            win_start = max(0, t - window + 1)
            actual = t - win_start + 1
            if actual < 1:
                continue
            # qLib: pandas rolling.rank(pct=True, method='average')
            # 公式推导:
            #   有 ties: rank = (n_lt + n_le - 1) / 2 / n
            #   无 ties 的最大值: n_lt=n-1, n_le=n → (n-1+n-1)/2/n = 1.0
            #   无 ties 的最小值: n_lt=0, n_le=1 → (0+1-1)/2/n = 0.0  ← 但 pandas 返回 1/n！
            # 关键: pandas 对无 ties 的最小值返回 1/n，而非 0
            count_lt = 0.0
            count_le = 0.0
            count_total = 0.0
            for k in range(win_start, t + 1):
                v = data[i, k]
                if v == v:
                    count_total += 1.0
                    if v < cur:
                        count_lt += 1.0
                    if v <= cur:
                        count_le += 1.0
            if count_total < 1:
                continue
            if count_le - count_lt == 1.0:
                # 无 ties: rank = 1-indexed position / n
                result[i, t] = (count_lt + 1.0) / count_total
            else:
                # 有 ties: avg rank = (首位置 + 末位置) / 2 / n
                # 首位置 = count_lt + 1, 末位置 = count_le
                result[i, t] = (count_lt + 1.0 + count_le) * 0.5 / count_total
    return result


@njit(cache=False)
def _rolling_quantile_nb(data, window, q):
    """Numba JIT: 滚动分位数，使用部分排序（O(d) per call）"""
    n_ins, n_dates = data.shape
    result = np.full((n_ins, n_dates), np.nan)
    for t in range(window - 1, n_dates):
        for i in range(n_ins):
            count = 0
            for k in range(window):
                if data[i, t - window + 1 + k] == data[i, t - window + 1 + k]:
                    count += 1
            if count == 0:
                continue

            arr = np.empty(count, np.float64)
            pos = 0
            for k in range(window):
                v = data[i, t - window + 1 + k]
                if v == v:
                    arr[pos] = v
                    pos += 1

            target = int(q * (count - 1))
            # 部分排序: pivot 放到正确位置，左侧 <= pivot，右侧 >= pivot
            left = 0
            right = count - 1
            while left < right:
                pivot_val = arr[right]
                j = left - 1
                for k in range(left, right):
                    if arr[k] <= pivot_val:
                        j += 1
                        arr[j], arr[k] = arr[k], arr[j]
                arr[j + 1], arr[right] = arr[right], arr[j + 1]
                if j + 1 == target:
                    result[i, t] = arr[target]
                    break
                elif j + 1 > target:
                    right = j
                else:
                    left = j + 1
            if result[i, t] != result[i, t]:  # 边界情况
                result[i, t] = arr[target]
    return result


@njit(cache=False)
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
            # qlib 使用 x = [1, 2, ..., window]，不是 [0, 1, ..., window-1]
            x_sum = window * (window + 1) // 2  # 1+2+...+window
            x2_sum = window * (window + 1) * (2 * window + 1) // 6  # 1²+2²+...+window²
            xy_sum = 0.0
            # x 从 1 到 window
            for k in range(window):
                idx = k + 1  # x 值：1, 2, ..., window
                v = data[i, t - window + 1 + k]
                if v == v:
                    xy_sum += idx * v
            numerator = count * xy_sum - x_sum * y_sum
            denominator = count * x2_sum - x_sum * x_sum
            if denominator > 1e-12:
                result[i, t] = numerator / denominator
    return result


@njit(cache=False)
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


@njit(cache=False)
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
                # qlib 中残差是 val - (slope * window + intercept)，因为 x 范围是 [1, window]
                last_v = data[i, t]
                if last_v == last_v:
                    result[i, t] = last_v - (slope * window + intercept)
    return result


# =============================================================================
# 对外 API（wrapper，保持原接口不变）
# =============================================================================

def rolling_nanmean_2d(data: np.ndarray, window: int) -> np.ndarray:
    return _rolling_mean_nb(data, window)


def rolling_nanstd_2d(data: np.ndarray, window: int) -> np.ndarray:
    return _rolling_std_nb(data, window)


def rolling_nansum_2d(data: np.ndarray, window: int) -> np.ndarray:
    return _rolling_sum_nb(data, window)


def rolling_nanmax_2d(data: np.ndarray, window: int) -> np.ndarray:
    return _rolling_max_nb(data, window)


def rolling_nanmin_2d(data: np.ndarray, window: int) -> np.ndarray:
    return _rolling_min_nb(data, window)


# ==================== 基础运算符 ====================

def ROC(close: ArrayLike, window: int) -> np.ndarray:
    """
    Rate of Change: Ref($close, d) / $close
    窗口前第 d 天收盘价相对今日收盘价的变化率。
    """
    close = _ensure_2d(close)
    result = np.full_like(close, np.nan, dtype=np.float64)
    result[:, window:] = close[:, :-window] / (close[:, window:] + 1e-12)
    return result


def MA(close: ArrayLike, window: int) -> np.ndarray:
    """
    简单移动平均 / close: Mean($close, d) / $close
    """
    close = _ensure_2d(close)
    return rolling_nanmean_2d(close, window)


def STD(close: ArrayLike, window: int) -> np.ndarray:
    """
    收盘价标准差 / close: Std($close, d) / $close
    """
    close = _ensure_2d(close)
    return rolling_nanstd_2d(close, window)


def MAX(high: ArrayLike, window: int, normalize_close: ArrayLike = None) -> np.ndarray:
    """
    N日内最高价 / close: Max($high, d) / $close
    Qlib 行为: rolling.max 使用 skipna=True。
    """
    high = _ensure_2d(high)
    result = rolling_nanmax_2d(high, window)
    if normalize_close is not None:
        close = _ensure_2d(normalize_close)
        result = result / (close + 1e-12)
    return result


def MIN(low: ArrayLike, window: int, normalize_close: ArrayLike = None) -> np.ndarray:
    """
    N日内最低价 / close: Min($low, d) / $close
    Qlib 行为: rolling.min 使用 skipna=True。
    """
    low = _ensure_2d(low)
    result = rolling_nanmin_2d(low, window)
    if normalize_close is not None:
        close = _ensure_2d(normalize_close)
        result = result / (close + 1e-12)
    return result


def Quantile(close: ArrayLike, window: int, q: float, normalize_close: ArrayLike = None) -> np.ndarray:
    """
    收盘价分位数 / close: Quantile($close, d, q) / $close
    q=0.8 → QTLU, q=0.2 → QTLD
    """
    close = _ensure_2d(close)
    result = _rolling_quantile_nb(close, window, q)
    if normalize_close is not None:
        close_n = _ensure_2d(normalize_close)
        result = result / (close_n + 1e-12)
    return result


def Rank(data: ArrayLike, window: int) -> np.ndarray:
    """
    当前收盘价在 N 日窗口内的百分位排名: Rank($close, d)
    返回 0~1 之间的比例。
    """
    data = _ensure_2d(data)
    return _rolling_rank_nb(data, window)


def RSV(close: ArrayLike, window: int, high: ArrayLike = None, low: ArrayLike = None) -> np.ndarray:
    """
    RSV: ($close - Min($low, d)) / (Max($high, d) - Min($low, d))
    Qlib 行为: 使用 np.nanmin/np.nanmax（忽略窗口内的 NaN）。
    """
    if high is not None and low is not None:
        high = _ensure_2d(high)
        low = _ensure_2d(low)
    else:
        high = _ensure_2d(close)
        low = _ensure_2d(close)
    close = _ensure_2d(close)
    return _rolling_rsv_nb(close, high, low, window)


def IdxMax(high: ArrayLike, window: int) -> np.ndarray:
    """
    距今日到前 N 日内最高价出现的天数 / N: IdxMax($high, d) / d
    Qlib 行为: 使用 np.nanmax（忽略窗口内 NaN）；全为 NaN 时返回 NaN。
    """
    high = _ensure_2d(high)
    return _rolling_idx_max_nb(high, window)


def IdxMin(low: ArrayLike, window: int) -> np.ndarray:
    """
    距今日到前 N 日内最低价出现的天数 / N: IdxMin($low, d) / d
    Qlib 行为: 使用 np.nanmin（忽略窗口内 NaN）；全为 NaN 时返回 NaN。
    """
    low = _ensure_2d(low)
    return _rolling_idx_min_nb(low, window)


def Corr(x: ArrayLike, y: ArrayLike, window: int) -> np.ndarray:
    """
    两序列的滚动相关系数: Corr(x, y, d)
    Qlib 行为:
        - 使用 rolling.corr（skipna=True）
        - 若 x 或 y 的滚动标准差接近 0（ atol=2e-05），则结果置为 NaN
    """
    x = _ensure_2d(x)
    y = _ensure_2d(y)
    return _rolling_corr_nb(x, y, window)


def BETA(close: ArrayLike, window: int) -> np.ndarray:
    """
    OLS 滚动斜率: Slope($close, d) / $close
    """
    close = _ensure_2d(close)
    return _rolling_slope_nb(close, window)


def RSQR(close: ArrayLike, window: int) -> np.ndarray:
    """
    OLS 滚动 R²: Rsquare($close, d)
    """
    close = _ensure_2d(close)
    return _rolling_rsquare_nb(close, window)


def RESI(close: ArrayLike, window: int) -> np.ndarray:
    """
    OLS 滚动残差: Resi($close, d) / $close
    """
    close = _ensure_2d(close)
    return _rolling_resi_nb(close, window)


def Std(vol: ArrayLike, window: int, normalize_vol: ArrayLike = None) -> np.ndarray:
    """
    Std($volume, d) / ($volume+1e-12)  → VSTD
    Qlib 行为: rolling.std 使用 skipna=True。
    """
    vol = _ensure_2d(vol)
    result = rolling_nanstd_2d(vol, window)
    if normalize_vol is not None:
        vol_n = _ensure_2d(normalize_vol)
        result = result / (vol_n + 1e-12)
    return result


def Mean(vol: ArrayLike, window: int, normalize_vol: ArrayLike = None) -> np.ndarray:
    """
    Mean($volume, d) / ($volume+1e-12)  → VMA
    Qlib 行为: rolling.mean 使用 skipna=True。
    """
    vol = _ensure_2d(vol)
    result = rolling_nanmean_2d(vol, window)
    if normalize_vol is not None:
        vol_n = _ensure_2d(normalize_vol)
        result = result / (vol_n + 1e-12)
    return result


# ==================== 辅助函数 ====================

def HHV(data: ArrayLike, window: int) -> np.ndarray:
    """N日内最高值（辅助用）"""
    return rolling_nanmax_2d(_ensure_2d(data), window)


def LLV(data: ArrayLike, window: int) -> np.ndarray:
    """N日内最低值（辅助用）"""
    return rolling_nanmin_2d(_ensure_2d(data), window)


def SMA(data: ArrayLike, window: int) -> np.ndarray:
    """简单移动平均（辅助用）"""
    return rolling_nanmean_2d(_ensure_2d(data), window)


def SUM(data: ArrayLike, window: int) -> np.ndarray:
    """N日内求和（辅助用）"""
    return rolling_nansum_2d(_ensure_2d(data), window)
