"""
Alpha158 因子计算器
===================

从原始 OHLCV 数据计算 Alpha158 的 158 个因子。
完全复现 Qlib Alpha158 (qlib/contrib/data/loader.py:Alpha158DL.get_feature_config) 的逻辑。

Alpha158 因子分类（共158维）：
    注: 滚动算子共 29 类（IMAX/IMIN 是 IdxMax/IdxMin 的独立输出，IMXD 是其派生值不另占类型），
        每类 5 窗口 = 145 维，加上 9 维 KBAR 和 4 维 Price[0] = 158 维。

基础K线因子 (9维):
    KMID   = ($close - $open)  / $open
    KLEN   = ($high  - $low)   / $open
    KMID2  = ($close - $open)  / ($high - $low + 1e-12)
    KUP    = ($high  - max($open, $close)) / $open
    KUP2   = ($high  - max($open, $close)) / ($high - $low + 1e-12)
    KLOW   = (min($open, $close) - $low)   / $open
    KLOW2  = (min($open, $close) - $low)   / ($high - $low + 1e-12)
    KSFT   = (2*$close - $high - $low)     / $open
    KSFT2  = (2*$close - $high - $low)     / ($high - $low + 1e-12)

原始价格因子 (4维，窗口=0):
    OPEN0  = $open  / $close
    HIGH0  = $high  / $close
    LOW0   = $low   / $close
    VWAP0  = $vwap  / $close

滚动因子 (29类 × 5窗口 = 145维):
    窗口: [5, 10, 20, 30, 60]
    ROC   (Rate of Change)     Ref($close,d) / $close
    MA    (Moving Average)      Mean($close,d) / $close
    STD   (Std Dev)            Std($close,d)  / $close
    BETA  (Slope)              Slope($close,d)/ $close
    RSQR  (Rsquare)            Rsquare($close,d)
    RESI  (Residual)           Resi($close,d) / $close
    MAX   (Max Price)          Max($high,d)   / $close
    MIN   (Min Price)          Min($low,d)    / $close
    QTLU  (80% Quantile)       Quantile($close,d,0.8) / $close
    QTLD  (20% Quantile)       Quantile($close,d,0.2) / $close
    RANK  (Price Rank)         Rank($close,d)
    RSV   (RSV)                ($close-Min($low,d)) / (Max($high,d)-Min($low,d))
    IMAX  (IdxMax)             IdxMax($high,d) / d
    IMIN  (IdxMin)             IdxMin($low,d)  / d
    IMXD  (IdxMax-IdxMin)      (IdxMax-IdxMin) / d
    CORR  (Corr w/ logvol)     Corr($close, Log($volume+1), d)
    CORD  (Corr diff)          Corr($close/Ref($close,1), Log($volume/Ref($volume,1)+1), d)
    CNTP  (Up days %)          Mean($close > Ref($close,1), d)
    CNTN  (Down days %)        Mean($close < Ref($close,1), d)
    CNTD  (Up-Down diff)       CNTP - CNTN
    SUMP  (Sum gain ratio)     Sum(max(close-Ref(close,1),0),d) / (Sum(|close-Ref(close,1)|,d)+1e-12)
    SUMN  (Sum loss ratio)     Sum(max(Ref(close,1)-close,0),d) / (Sum(|close-Ref(close,1)|,d)+1e-12)
    SUMD  (Sum diff ratio)     (SUMP - SUMN)
    VMA   (Vol MA)             Mean($volume,d) / ($volume+1e-12)
    VSTD  (Vol STD)            Std($volume,d)  / ($volume+1e-12)
    WVMA  (WVMA)              Std(|$ret|$volume,d) / Mean(|$ret|$volume,d)
    VSUMP (Vol up ratio)       Sum(max(vol-Ref(vol,1),0),d) / (Sum(|vol-Ref(vol,1)|,d)+1e-12)
    VSUMN (Vol down ratio)     Sum(max(Ref(vol,1)-vol,0),d) / (Sum(|vol-Ref(vol,1)|,d)+1e-12)
    VSUMD (Vol diff ratio)     (VSUMP - VSUMN)
"""

import numpy as np
import pandas as pd
import time
from typing import Dict, List

from indicators.technical import (
    ROC, MA, STD, MAX, MIN, Quantile, Rank, RSV,
    IdxMax, IdxMin, Corr, Mean, Std,
    HHV, LLV, SUM,
    rolling_nanmean_2d, rolling_nansum_2d, rolling_nanstd_2d,
)
from statistics.factor_stats import (
    Slope, Rsquare, Resi,
)


# 标准滚动窗口
WINDOWS = [5, 10, 20, 30, 60]

# Alpha158 qlib 标准因子顺序（158 维）
# 与 qlib/contrib/data/loader.py:Alpha158DL.get_feature_config 保持一致
# 顺序：9维K线 → 4维Price[0] → 29类滚动因子(每类5窗口，按因子类型分组)
QLIB_158_NAMES = (
    # 基础K线因子 (9维)
    ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
    # 原始价格因子 (4维)
    + ["OPEN0", "HIGH0", "LOW0", "VWAP0"]
    # 滚动因子 (29类×5窗口，按因子类型分组)
    + [f"ROC{w}" for w in WINDOWS]
    + [f"MA{w}" for w in WINDOWS]
    + [f"STD{w}" for w in WINDOWS]
    + [f"BETA{w}" for w in WINDOWS]
    + [f"RSQR{w}" for w in WINDOWS]
    + [f"RESI{w}" for w in WINDOWS]
    + [f"MAX{w}" for w in WINDOWS]
    + [f"MIN{w}" for w in WINDOWS]
    + [f"QTLU{w}" for w in WINDOWS]
    + [f"QTLD{w}" for w in WINDOWS]
    + [f"RANK{w}" for w in WINDOWS]
    + [f"RSV{w}" for w in WINDOWS]
    + [f"IMAX{w}" for w in WINDOWS]
    + [f"IMIN{w}" for w in WINDOWS]
    + [f"IMXD{w}" for w in WINDOWS]
    + [f"CORR{w}" for w in WINDOWS]
    + [f"CORD{w}" for w in WINDOWS]
    + [f"CNTP{w}" for w in WINDOWS]
    + [f"CNTN{w}" for w in WINDOWS]
    + [f"CNTD{w}" for w in WINDOWS]
    + [f"SUMP{w}" for w in WINDOWS]
    + [f"SUMN{w}" for w in WINDOWS]
    + [f"SUMD{w}" for w in WINDOWS]
    + [f"VMA{w}" for w in WINDOWS]
    + [f"VSTD{w}" for w in WINDOWS]
    + [f"WVMA{w}" for w in WINDOWS]
    + [f"VSUMP{w}" for w in WINDOWS]
    + [f"VSUMN{w}" for w in WINDOWS]
    + [f"VSUMD{w}" for w in WINDOWS]
)


class Alpha158Calculator:
    """
    Alpha158 因子计算器

    输入: 包含 OHLCV 字段的二级索引 DataFrame
        索引: MultiIndex([datetime, instrument])
        列: close, open, high, low, volume, vwap 等

    返回: 包含 158 个因子的 DataFrame，索引与输入相同
    """

    def __init__(self):
        self.factor_names: List[str] = []

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        import tempfile
        import os
        import shutil

        print("[Alpha158] 开始计算因子...")

        # ---- 建立与 df.index 顺序一致的 (n_instruments, n_dates) 矩阵布局 ----
        df_sorted = df.sort_index()
        instruments = (
            df_sorted.index.get_level_values("instrument").unique().sort_values().tolist()
        )
        dates = (
            df_sorted.index.get_level_values("datetime").unique().sort_values().tolist()
        )
        n_ins = len(instruments)
        n_dates = len(dates)

        # ---- 矩阵化原始数据 ----
        data_dict = self._to_matrix(df)
        close  = data_dict["close"]
        open_  = data_dict["open"]
        high   = data_dict["high"]
        low    = data_dict["low"]
        volume = data_dict["volume"]
        vwap   = data_dict["vwap"]

        # ---- 预计算派生数组 ----
        returns = np.full_like(close, np.nan, dtype=np.float64)
        returns[:, 1:] = close[:, 1:] / (close[:, :-1] + 1e-12) - 1
        # returns[:, 0] 无前一天数据→NaN，但WVMA的ret_vol和CORD的close_ratio都需要有效值，置0
        returns = np.where(np.isnan(returns), 0.0, returns)

        # WVMA 用的是 收益率*成交量 的绝对值
        ret_vol = np.abs(returns) * volume

        # ---- 创建临时目录存储因子 ----
        tmp_dir = tempfile.mkdtemp(prefix="alpha158_")
        factor_names: List[str] = []

        # ---- 工具函数：写临时 npy，返回因子名 ----
        def _save_factor(name: str, arr_2d: np.ndarray):
            path = os.path.join(tmp_dir, f"{name}.npy")
            np.save(path, arr_2d.astype(np.float32, copy=False))  # 用 float32 节省一半空间
            factor_names.append(name)

        # ---- 1. 基础K线因子 (9维) ----
        print("[Alpha158] 计算基础K线因子 (9维)...")
        with np.errstate(divide="ignore", invalid="ignore"):
            denom_open = open_ + 1e-12
            denom_hl   = (high - low) + 1e-12
            max_oc     = np.maximum(open_, close)
            min_oc     = np.minimum(open_, close)

            _save_factor("KMID",  (close - open_) / denom_open)
            _save_factor("KLEN",  (high - low)    / denom_open)
            _save_factor("KMID2", (close - open_) / denom_hl)
            _save_factor("KUP",   (high - max_oc) / denom_open)
            _save_factor("KUP2",  (high - max_oc) / denom_hl)
            _save_factor("KLOW",  (min_oc - low)  / denom_open)
            _save_factor("KLOW2", (min_oc - low)  / denom_hl)
            _save_factor("KSFT",  (2*close - high - low) / denom_open)
            _save_factor("KSFT2", (2*close - high - low) / denom_hl)

        # ---- 2. 原始价格因子 (4维) ----
        print("[Alpha158] 计算原始价格因子 (4维)...")
        with np.errstate(divide="ignore", invalid="ignore"):
            c = close + 1e-12
            _save_factor("OPEN0", open_  / c)
            _save_factor("HIGH0", high   / c)
            _save_factor("LOW0",  low    / c)
            _save_factor("VWAP0", vwap   / c)

        # ---- 3. 滚动因子 (29类×5窗口=145维) 按窗口分批处理 ----
        print("[Alpha158] 计算滚动因子 (145维，窗口 5/10/20/30/60)...")
        total_ops = len(WINDOWS)
        for idx, w in enumerate(WINDOWS):
            window_start = time.time()
            wl = str(w)
            print(f"[Alpha158]   窗口 {w}/{WINDOWS[-1]} ({idx+1}/{total_ops}) 开始...", flush=True)

            window_factors: Dict[str, np.ndarray] = {}

            # --- ROC ---
            window_factors[f"ROC{wl}"] = ROC(close, window=w)

            # --- MA ---
            ma_val = MA(close, window=w)
            window_factors[f"MA{wl}"] = ma_val / (close + 1e-12)

            # --- STD ---
            window_factors[f"STD{wl}"] = STD(close, window=w) / (close + 1e-12)

            # --- BETA ---
            window_factors[f"BETA{wl}"] = Slope(close, window=w) / (close + 1e-12)

            # --- RSQR ---
            window_factors[f"RSQR{wl}"] = Rsquare(close, window=w)

            # --- RESI ---
            window_factors[f"RESI{wl}"] = Resi(close, window=w) / (close + 1e-12)

            # --- MAX ---
            window_factors[f"MAX{wl}"] = MAX(high, window=w, normalize_close=close)

            # --- MIN ---
            window_factors[f"MIN{wl}"] = MIN(low, window=w, normalize_close=close)

            # --- QTLU ---
            window_factors[f"QTLU{wl}"] = Quantile(close, window=w, q=0.8, normalize_close=close)

            # --- QTLD ---
            window_factors[f"QTLD{wl}"] = Quantile(close, window=w, q=0.2, normalize_close=close)

            # --- RANK ---
            window_factors[f"RANK{wl}"] = Rank(close, window=w)

            # --- RSV ---
            window_factors[f"RSV{wl}"] = RSV(close, window=w, high=high, low=low)

            # --- IMAX / IMIN / IMXD ---
            # qlib: IdxMax($high, d) / d, IdxMin($low, d) / d, (IdxMax-IdxMin) / d
            # IdxMax/Min 返回窗口内位置索引(0=窗口第一天, d-1=今天)，直接除以d
            imax = IdxMax(high, window=w)
            imin = IdxMin(low, window=w)
            window_factors[f"IMAX{wl}"] = imax / w
            window_factors[f"IMIN{wl}"] = imin / w
            window_factors[f"IMXD{wl}"] = (imax - imin) / w

            # --- CORR ---
            log_vol = np.log(volume + 1)
            window_factors[f"CORR{wl}"] = Corr(close, log_vol, window=w)

            # --- CORD ---
            # qlib: Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), d)
            # vol_ratio = vol[t] / vol[t-1]: 前日 vol=0 → ratio=∞ → clip(0, 1e4) 防止 inf
            # log(vol_ratio + 1): vol_ratio=0 → log(1)=0（停牌日合理）；ratio=NaN → log(NaN)=NaN
            close_ratio = np.full_like(close, np.nan, dtype=np.float64)
            close_ratio[:, 1:] = close[:, 1:] / (close[:, :-1] + 1e-12)
            vol_ratio = np.full_like(close, np.nan, dtype=np.float64)
            vol_ratio[:, 1:] = np.clip(volume[:, 1:] / (volume[:, :-1] + 1e-12), 0.0, 1e4)
            log_vol_ret = np.log(vol_ratio + 1.0)  # NaN → NaN（不替换）
            window_factors[f"CORD{wl}"] = Corr(close_ratio, log_vol_ret, window=w)
            del close_ratio, vol_ratio, log_vol_ret

            # --- CNTP / CNTN / CNTD ---
            up_mask = np.full_like(close, np.nan, dtype=np.float64)
            up_mask[:, 1:] = (close[:, 1:] > close[:, :-1]).astype(float)
            window_factors[f"CNTP{wl}"] = rolling_nanmean_2d(up_mask, window=w)

            down_mask = np.full_like(close, np.nan, dtype=np.float64)
            down_mask[:, 1:] = (close[:, 1:] < close[:, :-1]).astype(float)
            window_factors[f"CNTN{wl}"] = rolling_nanmean_2d(down_mask, window=w)
            window_factors[f"CNTD{wl}"] = window_factors[f"CNTP{wl}"] - window_factors[f"CNTN{wl}"]
            del up_mask, down_mask

            # --- SUMP / SUMN / SUMD ---
            # qlib: Sum(Greater($close-Ref($close, 1), 0), d) / (Sum(Abs($close-Ref($close, 1)), d) + 1e-12)
            # qlib的Greater(x, 0) = np.maximum(x, 0): NaN参与时返回0（不传播NaN）
            # qlib的Abs(x) = np.abs(x): NaN参与时返回NaN，但Greater(Abs(x), 0)会正确返回有效值
            # qlib的Less(x, 0) = np.maximum(-x, 0): 等价于max(-x, 0)
            price_diff = np.full_like(close, 0.0, dtype=np.float64)
            price_diff[:, 1:] = close[:, 1:] - close[:, :-1]

            price_gain = np.maximum(price_diff, 0.0)
            price_loss = np.maximum(-price_diff, 0.0)
            price_abs_diff = np.abs(price_diff)

            sump = rolling_nansum_2d(price_gain, window=w) / (rolling_nansum_2d(price_abs_diff, window=w) + 1e-12)
            window_factors[f"SUMP{wl}"] = sump

            window_factors[f"SUMN{wl}"] = (
                rolling_nansum_2d(price_loss, window=w)
                / (rolling_nansum_2d(price_abs_diff, window=w) + 1e-12)
            )
            window_factors[f"SUMD{wl}"] = window_factors[f"SUMP{wl}"] - window_factors[f"SUMN{wl}"]
            del price_diff, price_gain, price_loss, price_abs_diff

            # --- VMA / VSTD ---
            window_factors[f"VMA{wl}"] = Mean(volume, window=w, normalize_vol=volume)
            window_factors[f"VSTD{wl}"] = Std(volume, window=w, normalize_vol=volume)

            # --- WVMA ---
            # qlib: Std(Abs($close/Ref($close, 1)-1)*$volume, d) / Mean(Abs($close/Ref($close, 1)-1)*$volume, d)
            window_factors[f"WVMA{wl}"] = (
                rolling_nanstd_2d(ret_vol, window=w)
                / (rolling_nanmean_2d(ret_vol, window=w) + 1e-12)
            )

            # --- VSUMP / VSUMN / VSUMD ---
            # qlib: Sum(Greater($volume-Ref($volume, 1), 0), d) / (Sum(Abs($volume-Ref($volume, 1)), d) + 1e-12)
            # qlib的Greater(x, 0) = np.maximum(x, 0), Abs(x) = np.abs(x)
            vol_diff = np.full_like(volume, 0.0, dtype=np.float64)
            vol_diff[:, 1:] = volume[:, 1:] - volume[:, :-1]

            vol_gain = np.maximum(vol_diff, 0.0)
            vol_loss = np.maximum(-vol_diff, 0.0)
            vol_abs_diff = np.abs(vol_diff)

            window_factors[f"VSUMP{wl}"] = (
                rolling_nansum_2d(vol_gain, window=w)
                / (rolling_nansum_2d(vol_abs_diff, window=w) + 1e-12)
            )
            window_factors[f"VSUMN{wl}"] = (
                rolling_nansum_2d(vol_loss, window=w)
                / (rolling_nansum_2d(vol_abs_diff, window=w) + 1e-12)
            )
            window_factors[f"VSUMD{wl}"] = (
                window_factors[f"VSUMP{wl}"] - window_factors[f"VSUMN{wl}"]
            )
            del vol_diff, vol_gain, vol_loss, vol_abs_diff

            # 该窗口因子立即落盘，释放 2D 数组
            for name, arr_2d in window_factors.items():
                _save_factor(name, arr_2d)
            del window_factors

            elapsed = time.time() - window_start
            print(f"[Alpha158]   窗口 {w} 完成, 耗时 {elapsed:.1f}s", flush=True)

        # ---- 从临时文件重建 DataFrame（按 qlib 标准顺序）----
        print(f"[Alpha158] 共 {len(factor_names)} 个因子，正在从磁盘加载重建...", flush=True)
        # 按 qlib 标准顺序返回，不重新排序（计算时已是该顺序）
        self.factor_names = QLIB_158_NAMES

        # arr 形状为 (n_ins, n_dates)，按行优先展开对应 (instrument, datetime) 笛卡尔积
        # df_sorted.index 可能只是完整网格的子集，两者长度可能不相等
        # 为避免构建 17M×158 的巨型 DataFrame（约 10 GB），采用滑动窗口策略：
        # 每次只加载一部分因子到内存，重建 Series 后直接 reindex 到原始索引
        full_index = pd.MultiIndex.from_product(
            [instruments, dates], names=["instrument", "datetime"]
        )
        original_index_swapped = df_sorted.index.swaplevel(0, 1)
        n_factors = len(self.factor_names)
        batch_size = 20
        result_frames = []

        try:
            for start in range(0, n_factors, batch_size):
                batch_names = self.factor_names[start : start + batch_size]
                batch_series = []
                for name in batch_names:
                    fpath = os.path.join(tmp_dir, f"{name}.npy")
                    arr = np.load(fpath, mmap_mode="r").astype(np.float32)
                    s = pd.Series(arr.ravel(), index=full_index, name=name)
                    batch_series.append(s)
                    del arr
                    # 读完立即删除，避免临时文件积压
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass
                batch_df = pd.concat(batch_series, axis=1)
                batch_df = batch_df.reindex(original_index_swapped)
                result_frames.append(batch_df)
        finally:
            # 无论成功或异常，都清理整个临时目录
            shutil.rmtree(tmp_dir, ignore_errors=True)

        factors_df = pd.concat(result_frames, axis=1)
        factors_df.index = df_sorted.index

        print(f"[Alpha158] 因子 DataFrame 形状: {factors_df.shape}")
        return factors_df

    def _to_matrix(self, df: pd.DataFrame) -> Dict:
        """将二级索引 DataFrame 转换为 (n_instruments, n_dates) 格式"""
        df = df.sort_index()

        dates = df.index.get_level_values("datetime").unique().sort_values()
        instruments = df.index.get_level_values("instrument").unique().sort_values()

        n_dates = len(dates)
        n_ins = len(instruments)

        date_to_idx = {d: i for i, d in enumerate(dates)}
        instr_to_idx = {i: j for j, i in enumerate(instruments)}

        result = {
            "n_instruments": n_ins,
            "n_dates": n_dates,
            "dates": dates.values,
            "instruments": instruments.values,
        }

        # 批量向量化填充，避免逐列逐行遍历
        for col in df.columns:
            arr = np.full((n_ins, n_dates), np.nan, dtype=np.float64)
            try:
                # unstack 产生 (dates × instruments) = (T, N)，需要转置为 (N, T)
                pivot = df[col].unstack(level="instrument")
                pivot = pivot.reindex(index=dates, columns=instruments)
                arr = pivot.values.T.astype(np.float64)  # 转置：(T,N) -> (N,T)
            except Exception:
                # fallback: 逐行填充
                temp_df = df[[col]].copy()
                temp_df["date_idx"] = temp_df.index.get_level_values("datetime").map(date_to_idx)
                temp_df["instr_idx"] = temp_df.index.get_level_values("instrument").map(instr_to_idx)
                valid = temp_df["date_idx"].notna() & temp_df["instr_idx"].notna()
                if valid.any():
                    temp_df = temp_df[valid]
                    i_idx = temp_df["instr_idx"].astype(int).values
                    j_idx = temp_df["date_idx"].astype(int).values
                    arr[i_idx, j_idx] = temp_df[col].values
            result[col] = arr

        return result
# ==================== 便捷函数 ====================

def calculate_alpha158(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    便捷函数：一步计算 Alpha158 因子

    参数:
        raw_df: 包含 OHLCV 的 DataFrame，索引为 MultiIndex([datetime, instrument])

    返回:
        包含 158 个因子的 DataFrame
    """
    calc = Alpha158Calculator()
    return calc.calculate(raw_df)
