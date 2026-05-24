"""
数据加载器
==========

从 npy 文件加载原始 OHLCV 数据，转换为二级索引 DataFrame。
日期和股票代码格式与原项目保持一致。

输入格式：
    data/npydata/
        dates.npy           - 日期数组 (T,)
        ticker_names.npy    - 股票代码 (N,)
        ClosePrice.npy      - 收盘价 (N, T)
        OpenPrice.npy       - 开盘价 (N, T)
        HighestPrice.npy    - 最高价 (N, T)
        LowestPrice.npy     - 最低价 (N, T)
        Volume.npy          - 成交量 (N, T)
        Turnover.npy        - 成交额 (N, T)
        VWAP.npy            - 均价 (N, T)
        AdjFactor.npy       - 复权因子 (N, T)
        PreClosePrice.npy   - 前收盘价 (N, T)
        可交易股票.npy       - 可交易状态 (N, T)，1=可交易，0=不可交易，NaN=不在数据范围

输出格式：
    pd.DataFrame
        索引: MultiIndex(['datetime', 'instrument'])
        列: ['close', 'open', 'high', 'low', 'volume', 'money', 'vwap', 'factor']
"""

import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# 过滤警告
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def normalize_dates(dates_arr) -> Tuple[np.ndarray, np.ndarray]:
    """
    将 dates_arr 规范化为两种形式：
        - dates_int: YYYYMMDD int 数组（用于索引）
        - dates_iso: YYYY-MM-DD 字符串数组（用于 DataFrame 索引）

    支持输入格式：datetime64, unix时间戳(秒/毫秒), YYYYMMDD数字/字符串
    """
    if dates_arr is None:
        raise ValueError("dates array is None")

    arr = np.array(dates_arr).reshape(-1)

    # 尝试 datetime64 格式
    try:
        if np.issubdtype(arr.dtype, np.datetime64):
            ser = pd.to_datetime(arr)
            return (
                ser.strftime("%Y%m%d").astype(int).values,
                ser.strftime("%Y-%m-%d").values,
            )
    except Exception:
        pass

    # 处理 bytes/object 类型
    try:
        if arr.dtype.kind == "S":
            arr = np.array([x.decode("utf-8") for x in arr])
        elif arr.dtype == object:
            arr = np.array(
                [
                    x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
                    for x in arr
                ]
            )
    except Exception:
        pass

    # 尝试 YYYYMMDD 数字字符串格式
    try:
        str_arr = arr.astype(str)
        num_8digit = sum(1 for s in str_arr if re.fullmatch(r"\d{8}", s))
        if num_8digit >= max(1, int(len(str_arr) * 0.5)):
            ser = pd.to_datetime(str_arr, format="%Y%m%d", errors="coerce")
            if ser.notna().sum() >= len(str_arr) * 0.5:
                return (
                    ser.strftime("%Y%m%d").astype(int).values,
                    ser.strftime("%Y-%m-%d").values,
                )
    except Exception:
        pass

    # 尝试 unix 秒时间戳
    try:
        arr_float = arr.astype("float64")
        ser = pd.to_datetime(arr_float, unit="s", errors="coerce")
        if ser.notna().sum() >= len(arr) * 0.5:
            return (
                ser.strftime("%Y%m%d").astype(int).values,
                ser.strftime("%Y-%m-%d").values,
            )
    except Exception:
        pass

    # 尝试 unix 毫秒时间戳
    try:
        arr_float = arr.astype("float64")
        ser = pd.to_datetime(arr_float, unit="ms", errors="coerce")
        if ser.notna().sum() >= len(arr) * 0.5:
            return (
                ser.strftime("%Y%m%d").astype(int).values,
                ser.strftime("%Y-%m-%d").values,
            )
    except Exception:
        pass

    # 最后尝试 pandas 推断解析
    try:
        ser = pd.to_datetime(arr, errors="coerce", infer_datetime_format=True)
        if ser.notna().sum() >= len(arr) * 0.5:
            return (
                ser.strftime("%Y%m%d").astype(int).values,
                ser.strftime("%Y-%m-%d").values,
            )
    except Exception:
        pass

    raise ValueError("无法解析 dates.npy 的日期格式，请检查文件内容")


def normalize_tickers(tickers_arr) -> np.ndarray:
    """
    将股票代码数组解码并规范化为字符串格式。
    在已知规则范围内的股票映射为交易所前缀（SH/SZ/BJ），
    不在已知范围内的保留原始值。
    """
    if tickers_arr is None:
        raise ValueError("tickers array is None")

    arr = np.array(tickers_arr).reshape(-1)
    result = []

    for x in arr:
        try:
            if isinstance(x, (bytes, bytearray)):
                s = x.decode("utf-8")
            else:
                s = str(x)
        except Exception:
            s = str(x)

        norm = _normalize_ticker(s)
        result.append(norm if norm is not None else s)

    return np.array(result)


def _normalize_ticker(raw: str) -> Optional[str]:
    """
    将6位纯数字股票代码按规则映射为交易所前缀格式。

    规则（参考 data/样例数据_简化.py）：
        600/601/603/605/688/689 开头 -> SH
        000/001/002/003/300/301/302 开头 -> SZ
        900 开头 -> SH（B股）
        200 开头 -> SZ（B股）
        920 或 430xxx/830xxx/870xxx 开头 -> BJ

    不在上述范围 -> 返回纯数字（保留原始值）。
    """
    s = str(raw).strip()

    if not s or s.lower() == "nan":
        return None

    digits = re.sub(r"\D", "", s)
    if len(digits) != 6:
        return None

    p3 = digits[:3]
    p3i = int(p3)

    # 沪市 B 股（900 开头）
    if p3 == "900":
        return f"SH{digits}"
    # 深市 B 股（200 开头）
    if p3 == "200":
        return f"SZ{digits}"
    # 沪市 A 股
    if p3 in {"600", "601", "603", "605", "688", "689"}:
        return f"SH{digits}"
    # 深市 A 股
    if p3 in {"000", "001", "002", "003", "300", "301", "302"}:
        return f"SZ{digits}"
    # 北交所
    if p3 == "920" or (430 <= p3i <= 439) or (830 <= p3i <= 839) or (870 <= p3i <= 879):
        return f"BJ{digits}"

    # 不在上述范围，保留原始值（不映射）
    return digits


def safe_load(path: str) -> Optional[np.ndarray]:
    """安全加载 npy 文件，找不到或加载失败返回 None"""
    if not os.path.exists(path):
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


class NPYDataLoader:
    """
    从 npy 文件加载原始 OHLCV 数据

    使用示例：
        loader = NPYDataLoader()
        df = loader.load(
            data_dir="data/npydata",
            start_date="2009-01-01",
            end_date="2020-09-25",
        )
    """

    # npy 文件名到列名的映射
    FIELD_MAPPING = {
        "ClosePrice.npy": "close",
        "OpenPrice.npy": "open",
        "HighestPrice.npy": "high",
        "LowestPrice.npy": "low",
        "Volume.npy": "volume",
        "Turnover.npy": "money",
        "VWAP.npy": "vwap",
        "AdjFactor.npy": "factor",
        "PreClosePrice.npy": "preclose",
        "PrePRC.npy": "preclose",
    }

    def __init__(self):
        self.n = 0  # 股票数
        self.dates_int = None  # 日期整数数组
        self.dates_iso = None  # 日期字符串数组
        self.tickers = None  # 股票代码数组
        self.raw_data = {}  # 原始数据字典

    def load(
        self,
        data_dir: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        lookback_window: int = 120,
    ) -> pd.DataFrame:
        """
        加载 npy 数据并转换为二级索引 DataFrame

        参数：
            data_dir: npy 数据目录
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            lookback_window: 前置历史窗口天数，用于因子计算（如60日ROC需要60天历史数据）

        返回：
            pd.DataFrame，索引为 MultiIndex([datetime, instrument])
        """
        data_dir = Path(data_dir)
        print(f"[DataLoader] 加载数据目录: {data_dir}")

        # 1. 加载日期和股票代码
        dates_raw = safe_load(str(data_dir / "dates.npy"))
        tickers_raw = safe_load(str(data_dir / "ticker_names.npy"))

        if dates_raw is None or tickers_raw is None:
            raise FileNotFoundError(
                f"缺少必要文件: dates.npy 或 ticker_names.npy in {data_dir}"
            )

        self.dates_int, self.dates_iso = normalize_dates(dates_raw)
        self.tickers = normalize_tickers(tickers_raw)
        self.n = len(self.tickers)
        n_dates = len(self.dates_int)

        print(f"[DataLoader] 股票数: {self.n}, 日期数: {n_dates}")
        print(f"[DataLoader] 日期范围: {self.dates_iso[0]} ~ {self.dates_iso[-1]}")

        # 2. 确定日期切片索引（包含前置历史窗口用于因子计算）
        s_idx, e_idx = self._get_date_slice(start_date, end_date)
        
        # 向前扩展 lookback_window 天，用于因子计算
        lookback_s_idx = max(0, s_idx - lookback_window)
        lookback_dates_iso = self.dates_iso[lookback_s_idx : e_idx + 1]
        
        print(f"[DataLoader] 数据范围: {lookback_dates_iso[0]} ~ {lookback_dates_iso[-1]}")
        print(f"[DataLoader] 有效起始日期: {self.dates_iso[s_idx]}")
        print(f"[DataLoader] lookback 窗口: {lookback_s_idx} ~ {s_idx-1} ({s_idx - lookback_s_idx}天)")

        # 3. 加载所有 OHLCV 字段（包含前置历史）
        fields = {}
        for fname, colname in self.FIELD_MAPPING.items():
            arr = safe_load(str(data_dir / fname))
            if arr is not None:
                fields[colname] = self._extract_column(arr, lookback_s_idx, e_idx)
                print(f"[DataLoader] 加载 {fname} -> {colname}, shape: {fields[colname].shape}")

        # 3.1 Volume 对齐 qLib：NPY_vol × 1940.81 = qLib_vol（经验系数，事后可删除）
        if "volume" in fields:
            fields["volume"] = fields["volume"] * 1940.81

        # 4. 计算 change 列
        if "close" in fields and "preclose" in fields:
            preclose = fields["preclose"]
            close = fields["close"]
            with np.errstate(divide="ignore", invalid="ignore"):
                change = (close - preclose) / preclose
            fields["change"] = change
        elif "close" in fields:
            # 用前一日收盘价计算
            close = fields["close"]
            prev = np.concatenate(([[np.nan]], close[:, :-1]), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                change = (close - prev) / prev
            fields["change"] = change

        # 5. 加载可交易状态，过滤停牌日（基于有效日期范围，不包含 lookback 历史）
        tradeable_mask = self._load_tradeable_mask(data_dir, lookback_s_idx, e_idx)

        # 6. 转换为二级索引 DataFrame（返回包含 lookback 历史的完整数据）
        df = self._to_dataframe(fields, lookback_dates_iso, tradeable_mask)

        print(f"[DataLoader] 最终数据形状: {df.shape}")
        return df

    def _get_date_slice(
        self, start_date: Optional[str], end_date: Optional[str]
    ) -> Tuple[int, int]:
        """根据开始/结束日期确定切片索引"""
        if start_date is None:
            s_idx = 0
        else:
            start_int = int(start_date.replace("-", ""))
            s_idx = int(np.searchsorted(self.dates_int, start_int, side="left"))

        if end_date is None:
            e_idx = len(self.dates_int) - 1
        else:
            end_int = int(end_date.replace("-", ""))
            e_idx = int(np.searchsorted(self.dates_int, end_int, side="right") - 1)

        if s_idx > e_idx:
            raise ValueError(
                f"日期范围无效: start={start_date}, end={end_date}, "
                f"数据范围: {self.dates_iso[0]} ~ {self.dates_iso[-1]}"
            )

        return s_idx, e_idx

    def _extract_column(
        self, arr: np.ndarray, s_idx: int, e_idx: int
    ) -> np.ndarray:
        """
        从 npy 数组中提取日期切片

        支持的形状：
            (N, T) - 股票×日期，直接切片
            (T, N) - 日期×股票，转置后切片
            (T,)   - 纯日期数组，广播到所有股票
            (N,)   - 纯股票数组，广播到所有日期
        """
        arr = np.asarray(arr)

        # 二维数组：股票×日期
        if arr.ndim == 2 and arr.shape[0] == self.n and arr.shape[1] == len(self.dates_int):
            return arr[:, s_idx : e_idx + 1].copy()

        # 二维数组：日期×股票
        if arr.ndim == 2 and arr.shape[0] == len(self.dates_int) and arr.shape[1] == self.n:
            return arr[s_idx : e_idx + 1, :].T.copy()

        # 一维数组：日期
        if arr.ndim == 1 and arr.shape[0] == len(self.dates_int):
            return np.tile(arr[s_idx : e_idx + 1], (self.n, 1))

        # 一维数组：股票
        if arr.ndim == 1 and arr.shape[0] == self.n:
            return np.tile(arr.reshape(-1, 1), (1, e_idx - s_idx + 1))

        # 无法识别形状
        raise ValueError(f"无法识别的数组形状: {arr.shape}, 期望 (N={self.n}, T={len(self.dates_int)})")

    def _load_tradeable_mask(
        self, data_dir: Path, lookback_s_idx: int, e_idx: int
    ) -> Optional[np.ndarray]:
        """
        加载可交易股票.npy，返回 (lookback_n_dates * n) 的布尔掩码

        可交易股票.npy shape: (N, T_full)，N=股票数，T_full=总日期数
        值: 1=可交易，0=不可交易，NaN=不在数据范围

        返回:
            None - 文件不存在时（不筛选）
            np.ndarray (lookback_n_dates * n, dtype=bool) - 可交易的为 True
        """
        npy_path = data_dir / "可交易股票.npy"
        if not npy_path.exists():
            print(f"[DataLoader] 警告: {npy_path} 不存在，跳过交易状态筛选")
            return None

        arr_full = np.load(npy_path)  # (N, T_full)
        n_ins, n_dates_full = arr_full.shape

        if n_ins != self.n:
            print(
                f"[DataLoader] 警告: 可交易股票.npy 股票数 {n_ins} != dates.npy 股票数 {self.n}，"
                "跳过交易状态筛选"
            )
            return None

        # 切片: 取 lookback_s_idx 到 e_idx（含），shape: (N, lookback_n_dates)
        lookback_n_dates = e_idx - lookback_s_idx + 1
        arr_slice = arr_full[:, lookback_s_idx : e_idx + 1]  # (N, lookback_n_dates)

        # 不可交易 (==0) 或 NaN → False，可交易 (==1) → True
        mask = (arr_slice == 1) & ~np.isnan(arr_slice)  # (N, lookback_n_dates)

        # F-order flatten: 与 MultiIndex 顺序一致
        return mask.flatten(order="F")  # (N * lookback_n_dates,)

    def _to_dataframe(
        self,
        fields: Dict[str, np.ndarray],
        dates_iso: np.ndarray,
        tradeable_mask: Optional[np.ndarray],
    ) -> pd.DataFrame:
        """
        将字段字典转换为二级索引 DataFrame

        输出格式与 dataset.py 一致：
            索引: MultiIndex([datetime, instrument])
        """
        n_dates = len(dates_iso)

        # 构建索引
        datetime_index = np.repeat(pd.to_datetime(dates_iso), self.n)
        instrument_index = np.tile(self.tickers, n_dates)

        feature_names = list(fields.keys())
        # 构建 data_matrix: (n_dates * n_ins, n_features)
        # MultiIndex 顺序：每个日期对应 N 个 ticker（ticker 循环快）
        # 使用 F-order 后，flatten()[i] = arr[i % N, i // N]，与 MultiIndex 对齐
        data_matrix = np.column_stack(
            [fields[f].flatten(order="F") for f in feature_names]
        )

        # 把停牌日 volume=0 替换为 NaN（因子计算需要，vol_ret 计算防止 ∞）
        if "volume" in feature_names:
            vol_col_idx = feature_names.index("volume")
            vol_col = data_matrix[:, vol_col_idx]
            vol_col[vol_col == 0] = np.nan

        # 根据可交易状态过滤行（停牌日数据行剔除）
        if tradeable_mask is not None:
            datetime_index = datetime_index[tradeable_mask]
            instrument_index = instrument_index[tradeable_mask]
            data_matrix = data_matrix[tradeable_mask]

        # 创建 DataFrame
        df = pd.DataFrame(data_matrix, columns=feature_names, index=None)

        # 设置二级索引
        multi_index = pd.MultiIndex.from_arrays(
            [datetime_index, instrument_index], names=["datetime", "instrument"]
        )
        df.index = multi_index

        return df.sort_index()


# ========== 便捷函数 ==========
def load_npy_data(
    data_dir: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """便捷函数：一步加载 npy 数据"""
    loader = NPYDataLoader()
    return loader.load(data_dir, start_date, end_date)
