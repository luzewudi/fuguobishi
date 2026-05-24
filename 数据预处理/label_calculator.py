"""
标签计算器
==========

复现 Qlib 的标签计算 + learn_processors 逻辑。

Qlib 定义（qlib/contrib/data/handler.py）：
    Alpha158.get_label_config():
        return ["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"]

    即：shift(2) / shift(1) - 1
    含义：今日收盘价相对昨日收盘价的收益率（用于预测下一日收益）。

处理流程（与 Qlib learn_processors 完全一致）：
    1. DropnaLabel:  移除所有标签为 NaN 的行
    2. CSRankNorm:   按日期分组，对同一天所有股票的标签进行横截面排名归一化

CSRankNorm 公式（qlib/data/dataset/processor.py:CSRankNorm）：
    x_rank = rank(x) / count(x)        # 排名的累积百分比 [0, 1]
    x_rank_norm = (x_rank - 0.5) * 3.46  # 归一化到标准正态近似
"""

import numpy as np
import pandas as pd
from typing import List, Optional


class LabelCalculator:
    """
    标签计算器

    复现 Qlib 的标签计算逻辑（shift(2)/shift(1)-1）
    和 learn_processors 逻辑（DropnaLabel + CSRankNorm）。
    """

    def __init__(self):
        self.label_names: List[str] = []

    def calculate_labels(
        self,
        data: pd.DataFrame,
        label_periods: List[int],
        price_col: str = "close",
    ) -> pd.DataFrame:
        """
        计算标签并进行 CSRankNorm 标准化

        参数:
            data: 包含 price_col 列的 DataFrame，索引为 MultiIndex([datetime, instrument])
            label_periods: 标签周期列表
            price_col: 计算收益率所用的价格列名（默认 close）

        返回:
            包含 LABEL 列的 DataFrame
        """
        print(f"[LabelCalculator] 计算标签, 周期: {label_periods}, 价格列: {price_col}")

        df = data

        if price_col not in df.columns:
            raise ValueError(f"数据中缺少 '{price_col}' 列")

        price = df[price_col]

        # ===== 1. 计算未来收益率标签 =====
        # Qlib 公式: Ref($close, -(period+1)) / Ref($close, -1) - 1
        # 即 shift(1-period) / shift(1) - 1
        labels = {}
        for period in label_periods:
            label_name = f"LABEL{period}"
            labels[label_name] = self._calc_forward_return(price, period)
            print(f"[LabelCalculator] 计算 {label_name} ({price_col}, period={period})")

        for name, values in labels.items():
            df[name] = values

        # ===== 2. DropnaLabel: 移除所有标签为 NaN 的行 =====
        label_cols = [f"LABEL{p}" for p in label_periods]
        initial_len = len(df)
        df = df[df[label_cols].notna().all(axis=1)]
        dropped = initial_len - len(df)
        print(f"[LabelCalculator] DropnaLabel: 移除 {dropped} 行 (保留 {len(df)} 行)")

        # ===== 3. CSRankNorm: 横截面排名归一化 =====
        df = self._csrank_norm(df, label_cols)

        self.label_names = label_cols
        return df

    def _calc_forward_return(
        self, price: pd.Series, period: int
    ) -> pd.Series:
        """
        计算未来收益率

        正确公式: shift(-period - 1) / shift(-1) - 1
        - shift(-1) = 组内下移 1 行 → 下一个交易日的价格（即 today+1）
        - shift(-period - 1) = 组内下移 period+1 行 → today+period+1 的价格
        - 两者相除 - 1 = [today+period+1, today+1] 区间的收益（对应 Qlib Ref($close, -period-1)/Ref($close, -1)-1）
        - 结果为 NaN 表示该行无法计算未来收益（数据不足 period 天）

        参数:
            price: 价格序列
            period: 收益周期（天数），period=1 表示下日收益，period=5 表示5日后收益
        """
        result = price.groupby("instrument").transform(
            lambda x: x.shift(-period - 1) / x.shift(-1) - 1
        )
        return result

    def _csrank_norm(
        self, df: pd.DataFrame, label_cols: List[str]
    ) -> pd.DataFrame:
        """
        CSRankNorm: 横截面排名归一化（与 Qlib 完全一致）

        对每个日期，将所有股票的标签值转换为归一化的排名分数。
        公式:
            x_rank = rank(x) / count(x)       # 累积百分比
            norm   = (x_rank - 0.5) * 3.46   # 归一化
        """
        print(f"[LabelCalculator] CSRankNorm ...")

        result_df = df.copy()

        for col in label_cols:
            if col not in result_df.columns:
                continue

            def _csrank(x: pd.Series) -> pd.Series:
                x_rank = x.rank(pct=True)  # [0, 1] 之间的累积百分比
                x_rank_norm = (x_rank - 0.5) * 3.46
                return x_rank_norm

            result_df[col] = (
                result_df[col]
                .groupby("datetime", group_keys=False)
                .apply(_csrank)
            )

        return result_df

    def calculate_raw_returns(
        self,
        data: pd.DataFrame,
        label_periods: List[int],
        price_col: str = "close",
    ) -> pd.DataFrame:
        """
        计算未标准化的原始收益率（用于回测）

        不经过 CSRankNorm，保留原始数值。
        """
        print(f"[LabelCalculator] 计算原始收益率, 周期: {label_periods}, 价格列: {price_col}")

        price = data[price_col]
        result = data.copy()
        for period in label_periods:
            label_name = f"RAW_RETURN{period}"
            result[label_name] = self._calc_forward_return(price, period)

        return result


# ==================== 便捷函数 ====================

def calculate_labels(
    data: pd.DataFrame,
    label_periods: List[int],
) -> pd.DataFrame:
    """
    便捷函数：计算标签

    参数:
        data: 包含 close 字段的 DataFrame
        label_periods: 收益率预测周期

    返回:
        包含 LABEL 列的 DataFrame
    """
    calc = LabelCalculator()
    return calc.calculate_labels(data, label_periods)
