"""
外部因子合并器
==============

将外部 npy 因子按真实 dates/ticker_names 对齐到基础因子索引，并在合并前
对外部因子做每日截面截尾和标准化。

推荐外部因子目录结构：
    external_factors/
        dates.npy
        ticker_names.npy
        my_factor_1.npy
        my_factor_2.npy

    如果外部因子目录没有 dates.npy / ticker_names.npy，会使用 reference_data_dir
    中的同名文件作为元数据兜底。
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


EPS = 1e-12


def safe_load(path: str) -> Optional[np.ndarray]:
    """安全加载 npy 文件。"""
    if not os.path.exists(path):
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


def _normalize_dates(dates_arr) -> pd.DatetimeIndex:
    """将 dates.npy 规范化为 DatetimeIndex。"""
    arr = np.asarray(dates_arr).reshape(-1)

    if np.issubdtype(arr.dtype, np.datetime64):
        return pd.DatetimeIndex(pd.to_datetime(arr))

    if arr.dtype.kind == "S":
        arr = np.array([x.decode("utf-8") for x in arr])
    elif arr.dtype == object:
        arr = np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr]
        )

    str_arr = arr.astype(str)
    if sum(1 for s in str_arr if re.fullmatch(r"\d{8}", s)) >= max(1, len(str_arr) // 2):
        parsed = pd.to_datetime(str_arr, format="%Y%m%d", errors="coerce")
        if parsed.notna().sum() >= len(str_arr) * 0.5:
            return pd.DatetimeIndex(parsed)

    for unit in ("s", "ms"):
        try:
            parsed = pd.to_datetime(arr.astype("float64"), unit=unit, errors="coerce")
            if parsed.notna().sum() >= len(arr) * 0.5:
                return pd.DatetimeIndex(parsed)
        except Exception:
            pass

    parsed = pd.to_datetime(arr, errors="coerce")
    if parsed.notna().sum() >= len(arr) * 0.5:
        return pd.DatetimeIndex(parsed)

    raise ValueError("无法解析 dates.npy 的日期格式")


def _normalize_ticker(raw: str) -> str:
    """将 6 位股票代码映射为 qlib 常用的 SH/SZ/BJ 前缀格式。"""
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return s

    digits = re.sub(r"\D", "", s)
    if len(digits) != 6:
        return s

    p3 = digits[:3]
    p3i = int(p3)
    if p3 == "900" or p3 in {"600", "601", "603", "605", "688", "689"}:
        return f"SH{digits}"
    if p3 == "200" or p3 in {"000", "001", "002", "003", "300", "301", "302"}:
        return f"SZ{digits}"
    if p3 == "920" or (430 <= p3i <= 439) or (830 <= p3i <= 839) or (870 <= p3i <= 879):
        return f"BJ{digits}"
    return digits


def _normalize_tickers(tickers_arr) -> np.ndarray:
    """将 ticker_names.npy 规范化为字符串股票代码。"""
    arr = np.asarray(tickers_arr).reshape(-1)
    result = []
    for x in arr:
        if isinstance(x, (bytes, bytearray)):
            s = x.decode("utf-8")
        else:
            s = str(x)
        result.append(_normalize_ticker(s))
    return np.asarray(result, dtype=object)


class ExternalFactorMerger:
    """
    外部因子合并器。

    核心逻辑：
        1. 从外部因子目录或 reference_data_dir 读取 dates.npy / ticker_names.npy。
        2. 按真实日期和股票代码将 npy 数组对齐到 base_factors.index。
        3. 对外部因子按日期做截面 winsorize + zscore。
        4. 再拼接到基础因子列后，后续仍可统一走 qlib 风格 RobustZScoreNorm。
    """

    def __init__(self):
        self.loaded_factors: Dict[str, np.ndarray] = {}
        self.factor_names: List[str] = []

    def merge(
        self,
        base_factors: pd.DataFrame,
        external_factor_dir: str,
        exclude_fields: Optional[List[str]] = None,
        reference_data_dir: Optional[str] = None,
        winsor_method: str = "mad",
        winsor_limit: float = 3.0,
        standardize: bool = True,
    ) -> pd.DataFrame:
        """
        合并外部因子到基础因子。

        参数:
            base_factors: 基础因子 DataFrame，索引为 MultiIndex(datetime, instrument)
            external_factor_dir: 外部因子 npy 文件目录
            exclude_fields: 额外排除的文件名或不含扩展名的因子名
            reference_data_dir: 元数据兜底目录，通常传入原始 npydata 目录
            winsor_method: 截尾方式，支持 "mad" / "std" / "quantile" / "none"
            winsor_limit: mad/std 下为倍数；quantile 下为双侧分位数比例
            standardize: 是否对外部因子做每日截面 zscore

        返回:
            合并后的因子 DataFrame
        """
        if exclude_fields is None:
            exclude_fields = []

        external_dir = Path(external_factor_dir)
        if not external_dir.exists():
            print(f"[FactorMerger] 外部因子目录不存在: {external_factor_dir}")
            print(f"[FactorMerger] 将仅使用基础因子 ({base_factors.shape[1]} 维)")
            return base_factors

        npy_files = self._scan_npy_files(str(external_dir), exclude_fields)
        if not npy_files:
            print("[FactorMerger] 未找到可合并的外部因子文件")
            return base_factors

        meta = self._load_metadata(external_dir, reference_data_dir)
        if meta is None:
            print("[FactorMerger] 缺少 dates.npy / ticker_names.npy，无法可靠对齐二维外部因子")
            print("[FactorMerger] 请放入外部因子的真实元数据，或传入 reference_data_dir")
            return base_factors

        external_dates, external_tickers = meta
        print(
            f"[FactorMerger] 找到 {len(npy_files)} 个外部因子文件；"
            f"元数据: {len(external_tickers)} 只股票 × {len(external_dates)} 个日期"
        )

        row_pos = self._build_row_positions(base_factors.index, external_dates, external_tickers)
        valid_rows = row_pos[0] >= 0
        print(
            f"[FactorMerger] 可对齐行数: {int(valid_rows.sum()):,} / {len(base_factors):,}"
        )

        external_factors_list: List[Tuple[str, np.ndarray]] = []
        used_factor_names = set(base_factors.columns)

        for fname in npy_files:
            fpath = external_dir / fname
            arr = safe_load(str(fpath))
            if arr is None:
                print(f"[FactorMerger] 加载失败: {fname}")
                continue

            factor_name = self._make_unique_factor_name(
                self._filename_to_factor_name(fname), used_factor_names
            )
            used_factor_names.add(factor_name)
            try:
                aligned = self._align_factor_to_base(
                    arr=arr,
                    base_index=base_factors.index,
                    row_pos=row_pos,
                    n_tickers=len(external_tickers),
                    n_dates=len(external_dates),
                )
                if aligned is None:
                    print(f"[FactorMerger] 跳过 {fname}: shape={arr.shape} 与元数据不匹配")
                    continue

                raw_nan = int(np.isnan(aligned).sum())
                aligned = self._cross_section_process(
                    pd.Series(aligned, index=base_factors.index, name=factor_name),
                    winsor_method=winsor_method,
                    winsor_limit=winsor_limit,
                    standardize=standardize,
                ).to_numpy(dtype=np.float64)
                processed_nan = int(np.isnan(aligned).sum())

                external_factors_list.append((factor_name, aligned))
                print(
                    f"[FactorMerger] 加载并对齐 {fname} -> {factor_name}, "
                    f"shape: {aligned.shape}, 原始NaN: {raw_nan:,}, 处理后NaN: {processed_nan:,}"
                )
            except Exception as e:
                print(f"[FactorMerger] 处理 {fname} 时出错: {e}")

        if not external_factors_list:
            print("[FactorMerger] 没有成功加载外部因子")
            return base_factors

        external_df = pd.DataFrame(dict(external_factors_list), index=base_factors.index)
        merged = pd.concat([base_factors, external_df], axis=1)

        self.factor_names = list(base_factors.columns) + [name for name, _ in external_factors_list]
        n_external_cols = external_df.shape[1]
        print(
            f"[FactorMerger] 合并完成: {base_factors.shape[1]} + "
            f"{n_external_cols} = {merged.shape[1]} 维因子"
        )
        return merged

    def _load_metadata(
        self,
        external_dir: Path,
        reference_data_dir: Optional[str],
    ) -> Optional[Tuple[pd.DatetimeIndex, np.ndarray]]:
        """优先读取外部目录元数据，缺失时使用原始 npydata 目录兜底。"""
        candidate_dirs = [external_dir]
        if reference_data_dir:
            candidate_dirs.append(Path(reference_data_dir))

        for directory in candidate_dirs:
            dates_raw = safe_load(str(directory / "dates.npy"))
            tickers_raw = safe_load(str(directory / "ticker_names.npy"))
            if dates_raw is None or tickers_raw is None:
                continue
            dates = _normalize_dates(dates_raw)
            tickers = _normalize_tickers(tickers_raw)
            return dates, tickers
        return None

    def _build_row_positions(
        self,
        base_index: pd.MultiIndex,
        external_dates: pd.DatetimeIndex,
        external_tickers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """返回每个 base 行在外部矩阵中的 (ticker_idx, date_idx)，找不到则为 -1。"""
        date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(external_dates)}
        ticker_to_idx = {str(t): i for i, t in enumerate(external_tickers)}

        base_dates = base_index.get_level_values("datetime")
        base_tickers = base_index.get_level_values("instrument")

        date_idx = np.fromiter(
            (date_to_idx.get(pd.Timestamp(d), -1) for d in base_dates),
            dtype=np.int64,
            count=len(base_index),
        )
        ticker_idx = np.fromiter(
            (ticker_to_idx.get(str(t), -1) for t in base_tickers),
            dtype=np.int64,
            count=len(base_index),
        )
        return ticker_idx, date_idx

    def _align_factor_to_base(
        self,
        arr: np.ndarray,
        base_index: pd.MultiIndex,
        row_pos: Tuple[np.ndarray, np.ndarray],
        n_tickers: int,
        n_dates: int,
    ) -> Optional[np.ndarray]:
        """按真实日期/股票位置将外部数组对齐到 base_factors.index。"""
        arr = np.asarray(arr, dtype=np.float64)
        ticker_idx, date_idx = row_pos
        valid = (ticker_idx >= 0) & (date_idx >= 0)
        out = np.full(len(base_index), np.nan, dtype=np.float64)

        if arr.ndim == 2:
            if arr.shape == (n_tickers, n_dates):
                out[valid] = arr[ticker_idx[valid], date_idx[valid]]
                return out
            if arr.shape == (n_dates, n_tickers):
                out[valid] = arr[date_idx[valid], ticker_idx[valid]]
                return out
            return None

        if arr.ndim == 1:
            total = n_tickers * n_dates
            if arr.shape[0] == total:
                matrix = arr.reshape(n_tickers, n_dates)
                out[valid] = matrix[ticker_idx[valid], date_idx[valid]]
                return out
            if arr.shape[0] == n_tickers:
                out[valid] = arr[ticker_idx[valid]]
                return out
            if arr.shape[0] == n_dates:
                out[valid] = arr[date_idx[valid]]
                return out
            if arr.shape[0] == len(base_index):
                print("[FactorMerger] 警告: 一维因子长度等于 base 行数，按现有行顺序使用")
                return arr.copy()
            return None

        return None

    def _cross_section_process(
        self,
        series: pd.Series,
        winsor_method: str,
        winsor_limit: float,
        standardize: bool,
    ) -> pd.Series:
        """按日期做截面截尾和 zscore 标准化。"""
        method = str(winsor_method).lower()
        limit = float(winsor_limit)
        if method not in {"mad", "std", "quantile", "none"}:
            raise ValueError("winsor_method 必须是 'mad' / 'std' / 'quantile' / 'none'")
        if method in {"mad", "std"} and limit <= 0:
            raise ValueError("mad/std 截尾的 winsor_limit 必须大于 0")
        if method == "quantile" and not (0 <= limit < 0.5):
            raise ValueError("quantile 截尾的 winsor_limit 必须在 [0, 0.5) 范围内")

        def _process_one_day(x: pd.Series) -> pd.Series:
            y = x.astype(float)
            if method == "mad":
                median = y.median(skipna=True)
                mad = (y - median).abs().median(skipna=True)
                scale = 1.4826 * mad
                if pd.notna(scale) and scale > EPS:
                    y = y.clip(lower=median - limit * scale, upper=median + limit * scale)
            elif method == "std":
                mean = y.mean(skipna=True)
                std = y.std(skipna=True, ddof=0)
                if pd.notna(std) and std > EPS:
                    y = y.clip(lower=mean - limit * std, upper=mean + limit * std)
            elif method == "quantile" and limit > 0:
                y = y.clip(lower=y.quantile(limit), upper=y.quantile(1.0 - limit))

            if standardize:
                mean = y.mean(skipna=True)
                std = y.std(skipna=True, ddof=0)
                if pd.isna(std) or std < EPS:
                    return y * np.nan
                y = (y - mean) / std
            return y

        return series.groupby(level="datetime", group_keys=False).apply(_process_one_day)

    def _scan_npy_files(self, directory: str, exclude_fields: List[str]) -> List[str]:
        """扫描目录下可合并的 npy 文件。"""
        exclude_set = set(exclude_fields)
        exclude_set.update(Path(x).stem for x in exclude_fields)
        exclude_set.update({"dates", "ticker_names", "可交易股票"})

        npy_files = []
        for fname in os.listdir(directory):
            if not fname.endswith(".npy"):
                continue
            stem = Path(fname).stem
            if fname in exclude_set or stem in exclude_set:
                continue
            npy_files.append(fname)
        return sorted(npy_files)

    def _filename_to_factor_name(self, filename: str) -> str:
        """将文件名转换为合法因子名。"""
        name = Path(filename).stem
        name = re.sub(r"\W+", "_", name, flags=re.UNICODE)
        name = re.sub(r"_+", "_", name).strip("_")
        if not name:
            name = "external_factor"
        if name[0].isdigit() or name[0] == "_":
            name = "f_" + name
        return name

    def _make_unique_factor_name(self, name: str, used_names: set) -> str:
        """避免不同中文文件名清洗后发生列名冲突。"""
        if name not in used_names:
            return name
        i = 2
        while f"{name}_{i}" in used_names:
            i += 1
        return f"{name}_{i}"


def merge_external_factors(
    base_factors: pd.DataFrame,
    external_factor_dir: str,
    reference_data_dir: Optional[str] = None,
    winsor_method: str = "mad",
    winsor_limit: float = 3.0,
    standardize: bool = True,
) -> pd.DataFrame:
    """便捷函数：合并外部因子。"""
    merger = ExternalFactorMerger()
    return merger.merge(
        base_factors,
        external_factor_dir,
        reference_data_dir=reference_data_dir,
        winsor_method=winsor_method,
        winsor_limit=winsor_limit,
        standardize=standardize,
    )
