"""
数据预处理器
============

与 Qlib qlib/data/dataset/processor.py:RobustZScoreNorm 逻辑完全一致。

流水线：
    1. RobustZScoreNorm: 稳健标准化（median / MAD×1.4826），按 fit 期间计算
    2. Fillna: 填充 NaN 为 0

核心公式（qlib 源码）：
    mean = nanmedian(X, axis=0)              — 沿时间轴的中位数
    std  = (nanmedian(|X - mean|) + EPS) * 1.4826
    norm = (X - mean) / std
    if clip_outlier: norm = clip(norm, -3, 3)

注意：
    qlib 在 __call__ 中使用 df[cols].values -= mean 原地修改，
    但 pandas 2.x copy-on-write 下 .values 返回 copy 导致修改丢失。
    本实现改用显式 copy + numpy 广播操作，保证修改生效。
"""

import numpy as np
import pandas as pd
from typing import List, Optional

EPS = 1e-12


def _fetch_df_by_index(df: pd.DataFrame, slice_start, slice_end, level: str = "datetime") -> pd.DataFrame:
    """
    从 df 中按 level 提取 slice 区间数据。
    与 qlib data/dataset/utils.py:fetch_df_by_index 逻辑一致。
    """
    if isinstance(df.index, pd.MultiIndex):
        idx = df.index
    else:
        raise ValueError("DataFrame must have MultiIndex")

    if idx.names[0] == level:
        # level 0 在前，直接 slice
        return df.loc[slice_start:slice_end]
    else:
        # level 1 在前，先交换再 slice
        df_swapped = df.swaplevel()
        return df_swapped.loc[slice_start:slice_end].swaplevel()


class RobustZScoreNorm:
    """
    Robust ZScore Normalization（与 qlib qlib/data/dataset/processor.py:RobustZScoreNorm 完全一致）。

    使用稳健统计量进行 Z-Score 标准化：
        mean(x) = median(x)
        std(x) = MAD(x) * 1.4826

    使用方法：
        processor = RobustZScoreNorm(
            fit_start_time="2009-01-01",
            fit_end_time="2017-12-25",
            fields_group=None,    # None 表示所有列
            clip_outlier=True,
        )
        processor.fit(df)      # 计算 fit 期间的统计量
        df = processor(df)     # 原地标准化
    """

    def __init__(
        self,
        fit_start_time: str,
        fit_end_time: str,
        fields_group=None,
        clip_outlier: bool = True,
    ):
        self.fit_start_time = fit_start_time
        self.fit_end_time = fit_end_time
        self.fields_group = fields_group
        self.clip_outlier = clip_outlier

    def fit(self, df: pd.DataFrame):
        """
        计算 fit 期间的统计量（与 qlib RobustZScoreNorm.fit 完全一致）。

        注意：qlib 用 fetch_df_by_index 按 datetime level 切片数据。
        """
        # ===== 与 qlib fit 完全一致：按 datetime level 切片 =====
        fit_data = _fetch_df_by_index(
            df,
            self.fit_start_time,
            self.fit_end_time,
            level="datetime",
        )

        # ===== 与 qlib 完全一致：列选取逻辑 =====
        if self.fields_group is None:
            self.cols = df.columns.tolist()
        else:
            # fields_group 支持 MultiIndex columns 的场景（兼容 qlib）
            self.cols = [c for c in df.columns if str(c).startswith(self.fields_group)]
            if not self.cols:
                self.cols = df.columns.tolist()

        # ===== 与 qlib RobustZScoreNorm.fit() 源码完全一致 =====
        X_fit = fit_data[self.cols].values  # shape: (n_fit_rows, n_cols)
        self.mean_train = np.nanmedian(X_fit, axis=0)
        self.std_train = np.nanmedian(np.abs(X_fit - self.mean_train), axis=0)
        self.std_train += EPS
        self.std_train *= 1.4826

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        原地标准化（与 qlib RobustZScoreNorm.__call__ 完全一致）。

        公式：
            X = (X - mean_train) / std_train
            if clip_outlier: X = clip(X, -3, 3)
        """
        X = df[self.cols].values.copy()  # pandas 2.x CoW 下必须显式 copy
        X -= self.mean_train
        X /= self.std_train
        if self.clip_outlier:
            np.clip(X, -3, 3, out=X)
        df[self.cols] = X
        return df


class Fillna:
    """
    Fillna（与 qlib Fillna 完全一致）。
    """

    def __init__(self, fields_group=None, fill_value: float = 0.0):
        self.fields_group = fields_group
        self.fill_value = fill_value

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.fields_group is None:
            cols = df.columns.tolist()
        else:
            cols = [c for c in df.columns if str(c).startswith(self.fields_group)]
            if not cols:
                cols = df.columns.tolist()

        for col in cols:
            df[col] = df[col].fillna(self.fill_value)
        return df


# ==================== DataPreprocessor ====================

class DataPreprocessor:
    """
    数据预处理器（对标 qlib 的 infer_processors）。

    流水线（与 make_dataset_pro.py qlib 源码完全一致）：
        1. RobustZScoreNorm(clip_outlier=True)
        2. Fillna(fill_value=0)
    """

    def __init__(self):
        self.robust_norm: Optional[RobustZScoreNorm] = None

    def preprocess(
        self,
        df: pd.DataFrame,
        fit_start: str,
        fit_end: str,
        feature_cols: Optional[List[str]] = None,
        use_robust_zscore_norm: bool = True,
        clip_outlier: bool = True,
    ) -> pd.DataFrame:
        """
        执行数据预处理。

        参数:
            df: 包含特征的 DataFrame，索引为 MultiIndex([datetime, instrument])
            fit_start: fit 开始日期（对应 qlib fit_start_time）
            fit_end: fit 结束日期（对应 qlib fit_end_time）
            feature_cols: 要标准化的列（None 表示所有列）
            use_robust_zscore_norm: 是否启用标准化
            clip_outlier: 是否 clip 到 ±3

        返回:
            标准化后的 DataFrame（原地修改）
        """
        print("[Preprocessor] 开始数据预处理...")

        if use_robust_zscore_norm:
            print("[Preprocessor] Step 1: RobustZScoreNorm ...")

            # ===== 与 qlib 完全一致的标准化流程 =====
            self.robust_norm = RobustZScoreNorm(
                fit_start_time=fit_start,
                fit_end_time=fit_end,
                fields_group=None,  # 所有列
                clip_outlier=clip_outlier,
            )
            # fit
            self.robust_norm.fit(df)
            print(
                f"[Preprocessor]   fit 范围: [{fit_start}, {fit_end}]"
                f", 列数: {len(self.robust_norm.cols)}"
            )

            # 临时只标准化指定列
            if feature_cols is not None:
                save_cols = self.robust_norm.cols
                self.robust_norm.cols = feature_cols

            # __call__（原地标准化）
            df = self.robust_norm(df)

            if feature_cols is not None:
                self.robust_norm.cols = save_cols
        else:
            print("[Preprocessor] Step 1: 跳过 RobustZScoreNorm")

        # ===== Step 2: Fillna（与 qlib 一致）=====
        print("[Preprocessor] Step 2: Fillna(fill_value=0) ...")
        fillna = Fillna(fields_group=None, fill_value=0.0)
        df = fillna(df)

        total_nan = df[fillna.cols if hasattr(fillna, 'cols') else df.columns].isna().sum().sum()
        print(f"[Preprocessor] Fillna 完成, 剩余 NaN: {total_nan}")
        print(f"[Preprocessor] 预处理完成, 形状: {df.shape}")
        return df

    def get_stats(self) -> dict:
        """获取标准化统计量（用于调试）"""
        if self.robust_norm is None:
            return {}
        return {
            "mean_train": self.robust_norm.mean_train,
            "std_train": self.robust_norm.std_train,
            "cols": self.robust_norm.cols,
            "fit_start": self.robust_norm.fit_start_time,
            "fit_end": self.robust_norm.fit_end_time,
        }


# ==================== 便捷函数 ====================

def preprocess_data(
    df: pd.DataFrame,
    fit_start: str,
    fit_end: str,
    feature_cols: Optional[List[str]] = None,
    clip_outlier: bool = True,
) -> pd.DataFrame:
    """
    便捷函数：一步完成数据预处理。
    """
    preprocessor = DataPreprocessor()
    return preprocessor.preprocess(
        df,
        fit_start=fit_start,
        fit_end=fit_end,
        feature_cols=feature_cols,
        clip_outlier=clip_outlier,
    )
