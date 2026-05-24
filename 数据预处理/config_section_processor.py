"""
Alpha158 高级预处理器
====================

复现 Qlib ConfigSectionProcessor 的逻辑（qlib/contrib/data/processor.py）。
该处理器对不同类型的因子应用不同的变换和标准化策略。

Qlib 源码核心逻辑:

    # Label — zscore 后 clip
    def _label_norm(x):
        x = x - x.mean()
        x /= x.std()
        if self.clip_label_outlier: x.clip(-3, 3, inplace=True)
        if self.fillna_label: x.fillna(0, inplace=True)
        return x

    # Feature — RobustZScore + 按因子类型特殊处理
    def _feature_norm(x):
        x = x - x.median()
        x /= x.abs().median() * 1.4826
        if self.clip_feature_outlier: x.clip(-3, 3, inplace=True)
        if self.shrink_feature_outlier:
            x.where(x <= 3, 3 + (x - 3).div(x.max() - 3) * 0.5, inplace=True)
            x.where(x >= -3, -3 - (x + 3).div(x.min() + 3) * 0.5, inplace=True)
        if self.fillna_feature: x.fillna(0, inplace=True)
        return x

    # 按因子列名分组应用不同变换:
    # KLEN/KLOW/KUP  -> x**0.25
    # KLOW2/KUP2     -> x**0.5
    # KMID/KSFT/OPEN/HIGH/LOW/CLOSE/VWAP/ROC/MA/BETA/RESI/QTLU/QTLD/RSV/SUMP/SUMN/SUMD/VSUMP/VSUMN/VSUMD -> 无变换
    # STD/VOLUME/VMA/VSTD -> np.log
    # RSQR           -> fillna(0)
    # MAX/HIGH0      -> (x-1)**0.5
    # MIN/LOW0       -> (1-x)**0.5
    # CORR/CORD      -> np.exp
    # WVMA           -> np.log1p
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class ConfigSectionProcessor:
    """
    Alpha158 高级预处理器

    对不同因子类型应用 Qlib 规定的特殊变换和标准化。

    使用示例:
        proc = ConfigSectionProcessor()
        df = proc.transform(df)
    """

    def __init__(
        self,
        fillna_feature: bool = True,
        fillna_label: bool = True,
        clip_feature_outlier: bool = False,
        shrink_feature_outlier: bool = True,
        clip_label_outlier: bool = False,
    ):
        self.fillna_feature = fillna_feature
        self.fillna_label = fillna_label
        self.clip_feature_outlier = clip_feature_outlier
        self.shrink_feature_outlier = shrink_feature_outlier
        self.clip_label_outlier = clip_label_outlier

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对 DataFrame 应用完整的 Alpha158 预处理流水线
        """
        df = df.copy()

        # === Label 标准化 ===
        label_cols = df.columns[df.columns.str.contains("^LABEL")]
        if len(label_cols) > 0:
            df[label_cols] = self._cs_zscore(df[label_cols])
            df[label_cols] = df[label_cols].groupby(
                "datetime", group_keys=False
            ).apply(self._label_norm)

        # === Feature 按列名分组处理 ===
        # KLEN/KLOW/KUP -> x**0.25
        for pat in ["^KLEN", "^KLOW", "^KUP"]:
            cols = df.columns[df.columns.str.contains(pat) & ~df.columns.str.startswith("KLOW2") & ~df.columns.str.startswith("KUP2")]
            if len(cols) > 0:
                df[cols] = df[cols].apply(lambda x: x ** 0.25)
                df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # KLOW2/KUP2 -> x**0.5
        for pat in ["^KLOW2", "^KUP2"]:
            cols = df.columns[df.columns.str.contains(pat)]
            if len(cols) > 0:
                df[cols] = df[cols].apply(lambda x: x ** 0.5)
                df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # 主因子（KMID/KSFT 及 OPEN/HIGH/LOW/CLOSE/VWAP/ROC/MA/BETA/RESI/QTLU/QTLD/RSV/SUMP/SUMN/SUMD/VSUMP/VSUMN/VSUMD）
        main_pat = (
            "^KMID|^KSFT|^OPEN|^HIGH(?!0)|^LOW(?!0)|^CLOSE|^VWAP|^ROC|^MA|^BETA|"
            "^RESI|^QTLU|^QTLD|^RSV|^SUMP|^SUMN|^SUMD|^VSUMP|^VSUMN|^VSUMD"
        )
        cols = df.columns[df.columns.str.contains(main_pat)]
        if len(cols) > 0:
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # STD/VOLUME/VMA/VSTD -> np.log
        std_pat = "^STD|^VOLUME|^VMA|^VSTD"
        cols = df.columns[df.columns.str.contains(std_pat)]
        if len(cols) > 0:
            df[cols] = df[cols].apply(np.log)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # RSQR -> fillna(0)
        cols = df.columns[df.columns.str.contains("^RSQR")]
        if len(cols) > 0:
            df[cols] = df[cols].fillna(0)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # MAX/HIGH0 -> (x-1)**0.5
        max_pat = "^MAX|^HIGH0"
        cols = df.columns[df.columns.str.contains(max_pat)]
        if len(cols) > 0:
            df[cols] = df[cols].apply(lambda x: (x - 1) ** 0.5)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # MIN/LOW0 -> (1-x)**0.5
        min_pat = "^MIN|^LOW0"
        cols = df.columns[df.columns.str.contains(min_pat)]
        if len(cols) > 0:
            df[cols] = df[cols].apply(lambda x: (1 - x) ** 0.5)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # CORR/CORD -> np.exp
        corr_pat = "^CORR|^CORD"
        cols = df.columns[df.columns.str.contains(corr_pat)]
        if len(cols) > 0:
            df[cols] = df[cols].apply(np.exp)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        # WVMA -> np.log1p
        cols = df.columns[df.columns.str.contains("^WVMA")]
        if len(cols) > 0:
            df[cols] = df[cols].apply(np.log1p)
            df[cols] = df[cols].groupby("datetime", group_keys=False).apply(self._feature_norm)

        return df

    def _label_norm(self, x: pd.Series) -> pd.Series:
        """Label 标准化（与 Qlib _label_norm 一致）"""
        x = x - x.mean()
        std = x.std()
        if std > 1e-10:
            x = x / std
        if self.clip_label_outlier:
            x = x.clip(-3, 3)
        if self.fillna_label:
            x = x.fillna(0)
        return x

    def _feature_norm(self, x: pd.Series) -> pd.Series:
        """Feature 标准化（与 Qlib _feature_norm 一致）"""
        x = x - x.median()
        mad = x.abs().median()
        if mad > 1e-10:
            x = x / (mad * 1.4826)
        if self.clip_feature_outlier:
            x = x.clip(-3, 3)
        if self.shrink_feature_outlier:
            x_max = x.max()
            x_min = x.min()
            if x_max > 3:
                x = x.where(x <= 3, 3 + (x - 3) / (x_max - 3 + 1e-12) * 0.5)
            if x_min < -3:
                x = x.where(x >= -3, -3 - (x + 3) / (x_min + 3 + 1e-12) * 0.5)
        if self.fillna_feature:
            x = x.fillna(0)
        return x

    def _cs_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label 横截面 ZScore（与 Qlib _label_norm 前半部分一致）"""
        return df.groupby("datetime", group_keys=False).apply(
            lambda x: (x - x.mean()) / (x.std() + 1e-12)
        )
