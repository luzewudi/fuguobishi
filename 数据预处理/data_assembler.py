"""
数据组装器
==========

整合所有组件，生成最终的 pkl 文件。
与原 make_dataset_pro.py 的输出格式完全一致。

输出格式：
    pd.DataFrame
        索引: MultiIndex(['datetime', 'instrument'])
        列:
            - 预处理后的因子列 (M维)
            - close, open, volume (3维，用于回测)
            - 环境变量 (env_size维)
            - LABEL{period} (多周期)
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class DataAssembler:
    """
    数据组装器

    将因子、标签、环境变量组装为最终的数据格式。

    使用示例:
        assembler = DataAssembler()
        final_df = assembler.assemble(
            factors=processed_factors,
            raw_data=raw_df,
            labels=labels_df,
            env_vars=env_df,
            label_periods=[1, 5, 10, 20]
        )
        assembler.save(final_df, output_path)
    """

    def __init__(self):
        self.final_columns: List[str] = []
        self.metadata: Dict = {}

    def assemble(
        self,
        factors: pd.DataFrame,
        raw_data: pd.DataFrame,
        labels: pd.DataFrame,
        env_vars: pd.DataFrame,
        label_periods: List[int],
        keep_price_cols: bool = True,
    ) -> pd.DataFrame:
        """
        组装最终数据

        参数:
            factors: 预处理后的因子 DataFrame
            raw_data: 原始 OHLCV 数据
            labels: 包含 LABEL 列的 DataFrame
            env_vars: 包含环境变量的 DataFrame
            label_periods: 标签周期列表
            keep_price_cols: 是否保留 close, open, volume 等价格列

        返回:
            组装后的 DataFrame
        """
        print("[Assembler] 开始组装数据...")

        # 确保索引一致
        factors = factors.sort_index()
        raw_data = raw_data.sort_index()
        labels = labels.sort_index()
        env_vars = env_vars.sort_index()

        # ===== 1. 合并因子和原始数据 =====
        # 使用 left join，保留所有因子行
        merged = factors.join(raw_data, how="left")

        # ===== 2. 添加标签 =====
        label_cols = [f"LABEL{p}" for p in label_periods]
        # 只保留标签列
        labels_subset = labels[label_cols]
        merged = merged.join(labels_subset, how="left")

        # ===== 3. 添加环境变量 =====
        merged = merged.join(env_vars, how="left")

        # ===== 4. 确定最终列顺序 =====
        # 因子列 + 价格列 + 环境变量 + 标签列
        factor_cols = [c for c in factors.columns]

        if keep_price_cols:
            price_cols = ["close", "open", "volume"]
            price_cols = [c for c in price_cols if c in merged.columns]
        else:
            price_cols = []

        env_cols = [c for c in env_vars.columns if c.startswith("month_") or c.startswith("year_")]

        # 最终列顺序
        final_cols = factor_cols + price_cols + env_cols + label_cols
        # 确保所有列都存在
        final_cols = [c for c in final_cols if c in merged.columns]

        merged = merged[final_cols]

        # ===== 5. 记录元数据 =====
        self.final_columns = final_cols
        self.metadata = {
            "n_factors": len(factor_cols),
            "n_price": len(price_cols),
            "n_env": len(env_cols),
            "n_labels": len(label_cols),
            "n_total": len(final_cols),
            "shape": merged.shape,
            "label_periods": label_periods,
        }

        print(f"[Assembler] 组装完成:")
        print(f"  - 因子: {self.metadata['n_factors']} 维")
        print(f"  - 价格: {self.metadata['n_price']} 维")
        print(f"  - 环境: {self.metadata['n_env']} 维")
        print(f"  - 标签: {self.metadata['n_labels']} 维")
        print(f"  - 总计: {self.metadata['n_total']} 维")
        print(f"  - 数据形状: {merged.shape}")

        return merged

    def save(
        self,
        data: pd.DataFrame,
        output_path: str,
        save_raw_returns: bool = False,
        raw_returns_data: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        保存数据到 pkl 文件

        参数:
            data: 要保存的 DataFrame
            output_path: 输出路径
            save_raw_returns: 是否保存原始收益率
            raw_returns_data: 原始收益率数据

        返回:
            保存的文件路径
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 保存主数据
        data.to_pickle(str(output_path))
        print(f"[Assembler] 数据已保存: {output_path}")

        # 保存原始收益率（用于回测）
        if save_raw_returns and raw_returns_data is not None:
            raw_returns_path = output_path.parent / "未来收益率.pkl"
            raw_returns_data.to_pickle(str(raw_returns_path))
            print(f"[Assembler] 原始收益率已保存: {raw_returns_path}")

        # 保存元数据
        metadata_path = output_path.with_suffix(".meta.txt")
        with open(str(metadata_path), "w", encoding="utf-8") as f:
            f.write(f"列名 (共 {len(self.final_columns)} 维):\n")
            f.write("=" * 60 + "\n")
            for i, col in enumerate(self.final_columns):
                f.write(f"  {i+1:3d}. {col}\n")
            f.write("\n元数据:\n")
            f.write("=" * 60 + "\n")
            for k, v in self.metadata.items():
                f.write(f"  {k}: {v}\n")

        print(f"[Assembler] 元数据已保存: {metadata_path}")

        return str(output_path)

    def get_metadata(self) -> Dict:
        """获取元数据"""
        return self.metadata


# ==================== 便捷函数 ====================
def assemble_and_save(
    factors: pd.DataFrame,
    raw_data: pd.DataFrame,
    labels: pd.DataFrame,
    env_vars: pd.DataFrame,
    label_periods: List[int],
    output_path: str,
    keep_price_cols: bool = True,
    save_raw_returns: bool = False,
    raw_returns_data: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    便捷函数：一步组装并保存数据

    返回:
        (组装后的 DataFrame, 保存路径)
    """
    assembler = DataAssembler()
    data = assembler.assemble(
        factors, raw_data, labels, env_vars, label_periods, keep_price_cols
    )
    saved_path = assembler.save(
        data, output_path, save_raw_returns, raw_returns_data
    )
    return data, saved_path
