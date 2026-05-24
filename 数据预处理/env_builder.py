"""
环境变量构建器
==============

向量化添加环境变量（月份和年份的 one-hot 编码）。
与原 make_dataset_pro.py 的 add_environmental_variables 方法逻辑一致。

环境变量构成：
    - month_1 ~ month_12: 12个月份的 one-hot 编码
    - year_20XX: 年份的 one-hot 编码（env_size - 12 个最新年份）
"""

import numpy as np
import pandas as pd
from typing import List, Optional


class EnvBuilder:
    """
    环境变量构建器

    使用示例:
        builder = EnvBuilder()
        df_with_env = builder.add_environmental_variables(
            data,
            env_size=21,
            train_start="2009-01-01",
            train_end="2020-09-25"
        )
    """

    def __init__(self):
        self.env_columns: List[str] = []

    def add_environmental_variables(
        self,
        data: pd.DataFrame,
        env_size: int = 21,
        train_start: Optional[str] = None,
        train_end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        添加环境变量

        参数:
            data: 包含二级索引的 DataFrame
            env_size: 环境变量总维度 = 12个月 + N年
            train_start: 数据范围开始日期（用于确定年份范围）
            train_end: 数据范围结束日期（用于确定年份范围）

        返回:
            添加了环境变量的 DataFrame
        """
        print(f"[EnvBuilder] 添加环境变量, env_size={env_size}")

        # 从索引中提取日期
        dates = data.index.get_level_values("datetime")

        # 向量化提取月份和年份
        months = dates.month
        years = dates.year

        # ===== 1. 创建月份 one-hot 编码 =====
        month_dummies = pd.get_dummies(months, prefix="month")
        # 确保所有12个月份都存在
        for i in range(1, 13):
            col_name = f"month_{i}"
            if col_name not in month_dummies.columns:
                month_dummies[col_name] = 0

        # ===== 2. 创建年份 one-hot 编码 =====
        year_dummies = pd.get_dummies(years, prefix="year")

        # ===== 3. 选择要保留的年份列 =====
        # env_size = 12个月 + N年
        num_year_needed = env_size - 12

        if num_year_needed <= 0:
            selected_year_cols = []
        else:
            if train_start and train_end:
                train_mask = (dates >= pd.to_datetime(train_start)) & (
                    dates <= pd.to_datetime(train_end)
                )
                train_years = sorted(pd.unique(years[train_mask]))
            else:
                train_years = sorted(pd.unique(years))

            if len(train_years) < num_year_needed:
                print(
                    f"[EnvBuilder] 警告: env_size={env_size} 需要 {num_year_needed} 个年份变量，"
                    f"但训练期间只有 {len(train_years)} 个年份"
                )
                selected_year_cols = [f"year_{y}" for y in train_years]
            else:
                # 选取最新的 N 年
                selected_years = train_years[-num_year_needed:]
                selected_year_cols = [f"year_{y}" for y in selected_years]

        # 只保留选中的年份列
        if selected_year_cols:
            existing_year_cols = [
                c for c in year_dummies.columns if c in selected_year_cols
            ]
            year_dummies = year_dummies[existing_year_cols]
        else:
            year_dummies = pd.DataFrame(index=year_dummies.index)

        # ===== 4. 合并月份和年份 =====
        # 转换为数值型 (0/1)
        month_dummies = month_dummies.astype(int)
        year_dummies = year_dummies.astype(int)

        env_vars = pd.concat([month_dummies, year_dummies], axis=1)

        # 重新排列列顺序
        month_cols = [f"month_{i}" for i in range(1, 13)]
        year_cols = sorted([c for c in env_vars.columns if c.startswith("year_")])
        env_cols = month_cols + year_cols
        env_vars = env_vars[env_cols]

        # 设置正确的索引
        env_vars.index = data.index

        # ===== 5. 直接赋值到原 DataFrame（避免 join 触发大规模内存重组）=====
        for col in env_vars.columns:
            data[col] = env_vars[col].values

        self.env_columns = env_cols
        print(
            f"[EnvBuilder] 环境变量添加完成: {len(month_cols)} 月 + {len(year_cols)} 年 = {len(env_cols)} 维"
        )

        return data

    def get_env_columns(self) -> List[str]:
        """获取环境变量列名"""
        return self.env_columns


# ==================== 便捷函数 ====================
def add_environmental_variables(
    data: pd.DataFrame,
    env_size: int = 21,
    train_start: Optional[str] = None,
    train_end: Optional[str] = None,
) -> pd.DataFrame:
    """
    便捷函数：添加环境变量

    参数:
        data: DataFrame
        env_size: 环境变量维度
        train_start: 数据范围开始日期
        train_end: 数据范围结束日期

    返回:
        添加了环境变量的 DataFrame
    """
    builder = EnvBuilder()
    return builder.add_environmental_variables(
        data, env_size, train_start, train_end
    )
