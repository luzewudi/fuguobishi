"""
数据预处理主入口
================

一键执行完整的数据预处理流程：
    1. 加载 npy 原始数据
    2. 计算 Alpha158 因子
    3. 合并外部因子
    4. 计算标签
    5. 数据预处理
    6. 添加环境变量
    7. 计算原始收益率
    8. 组装最终数据
    9. 股票池时序过滤（后过滤，保证边界因子值完整）
   10. 保存数据

使用方式：
    python 数据预处理/main.py

或使用 Python API：
    from main import run_pipeline
    run_pipeline(config)
"""

import os
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# 过滤警告
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# 导入各模块（与 main.py 同目录，直接文件名导入，避免触发 __init__.py 循环导入）
from 数据预处理.config import PreprocessConfig, default_config
from data_loader import NPYDataLoader
from factor_calculator import Alpha158Calculator
from factor_merger import ExternalFactorMerger
from label_calculator import LabelCalculator
from preprocessor import DataPreprocessor
from env_builder import EnvBuilder
from data_assembler import DataAssembler
from stock_pool_filter import StockPoolFilter


def print_banner():
    """打印横幅"""
    print("=" * 70)
    print("                    NPY 数据预处理流水线")
    print("=" * 70)


def run_pipeline(config: Optional[PreprocessConfig] = None) -> dict:
    """
    执行完整的数据预处理流水线

    参数:
        config: 配置对象，如果为 None 则使用默认配置

    返回:
        包含处理结果的字典
    """
    if config is None:
        config = default_config

    start_time = time.time()
    print_banner()
    print(f"\n配置:\n{config}\n")

    # ========== Step 1: 加载原始数据 ==========
    print("\n" + "=" * 70)
    print("Step 1: 加载原始 NPY 数据")
    print("=" * 70)

    loader = NPYDataLoader()
    raw_df = loader.load(
        data_dir=config.data.raw_data_dir,
        start_date=config.data.data_start,
        end_date=config.data.data_end,
    )

    # 保存原始数据引用
    raw_data_for_returns = raw_df[["close"]].copy() if "close" in raw_df.columns else None

    # ========== Step 2: 计算 Alpha158 因子 ==========
    print("\n" + "=" * 70)
    print("Step 2: 计算 Alpha158 因子")
    print("=" * 70)

    factor_df = None
    if config.process.use_alpha158:
        calc = Alpha158Calculator()
        factor_df = calc.calculate(raw_df)
        print(f"[Step 2] Alpha158 因子计算完成: {factor_df.shape}")

        # ---- 重要：裁切到原始请求的日期范围（去除 lookback 前置窗口）----
        # raw_df 包含 lookback 窗口数据（如 2008-07-09 ~ 2025-12-31）
        # 实际请求的日期范围是 data_start ~ data_end（如 2009-01-05 ~ 2025-12-31）
        # 需要裁切掉 lookback 部分，使因子数据的起始日期与 config.data.data_start 一致
        factor_dates = factor_df.index.get_level_values("datetime").unique()
        factor_dates_sorted = factor_dates.sort_values()
        data_start_dt = pd.Timestamp(config.data.data_start)
        data_end_dt = pd.Timestamp(config.data.data_end)

        # 筛选在 [data_start, data_end] 范围内的日期
        mask = (factor_dates_sorted >= data_start_dt) & (factor_dates_sorted <= data_end_dt)
        valid_dates = factor_dates_sorted[mask]

        if len(valid_dates) > 0:
            factor_df = factor_df.loc[factor_df.index.get_level_values("datetime").isin(valid_dates)]
            print(f"[Step 2] 因子日期裁切完成: {factor_df.index.get_level_values('datetime').min()} ~ {factor_df.index.get_level_values('datetime').max()}")
        else:
            print(f"[Step 2] 警告: 无有效日期，保留全部数据")

        # ========== Step 2b: CSI300 股票池过滤（标准化前）==========
        # 原因：标准化（RobustZScoreNorm）的 fit 统计量依赖截面股票数
        # 必须与 qlib 一致（282只/天），不能在全量股票上算
        print("\n" + "=" * 70)
        print("Step 2b: CSI300 股票池过滤（标准化前）")
        print("=" * 70)

        if config.data.enable_stock_pool_filter and config.data.instruments_path:
            pool_filter = StockPoolFilter(config.data.instruments_path)
            factor_df = pool_filter.filter(factor_df)
            print(f"[Step 2b] 股票池过滤完成: {factor_df.shape}")
        else:
            print("[Step 2b] 未配置股票池过滤，跳过")

    else:
        print("[Step 2] 跳过 Alpha158 计算 (use_alpha158=False)")

    # ========== Step 3: 合并外部因子 ==========
    print("\n" + "=" * 70)
    print("Step 3: 合并外部因子")
    print("=" * 70)

    external_factor_dir = config.data.external_factor_dir
    if external_factor_dir is not None:
        external_factor_dir = str(external_factor_dir).strip()
        if external_factor_dir.lower() in {"", "none", "null"}:
            external_factor_dir = None
    if external_factor_dir and factor_df is not None:
        merger = ExternalFactorMerger()
        factor_df = merger.merge(
            base_factors=factor_df,
            external_factor_dir=external_factor_dir,
            reference_data_dir=config.data.raw_data_dir,
            winsor_method=config.process.external_winsor_method,
            winsor_limit=config.process.external_winsor_limit,
            standardize=config.process.external_standardize,
        )
        print(f"[Step 3] 外部因子合并完成: {factor_df.shape}")
    else:
        print("[Step 3] 未配置外部因子目录或无因子，跳过合并")

    # ========== Step 4: 计算标签 ==========
    print("\n" + "=" * 70)
    print("Step 4: 计算标签")
    print("=" * 70)

    # 直接传入 raw_df，不 copy（label_calculator 内部会自行处理）
    label_calculator = LabelCalculator()
    label_df = label_calculator.calculate_labels(
        raw_df,
        label_periods=config.data.label_periods,
        price_col=config.data.label_price_col,
    )
    print(f"[Step 4] 标签计算完成: {len(label_calculator.label_names)} 个标签")

    # ========== Step 5: 数据预处理 ==========
    print("\n" + "=" * 70)
    print("Step 5: 数据预处理")
    norm_mode = (
        f"RobustZScoreNorm(clip_outlier={config.process.clip_outlier}) → Fillna(fill_value=0)"
        if config.process.use_robust_zscore_norm
        else "Fillna(fill_value=0)（标准化已跳过）"
    )
    print(f"         流水线: {norm_mode}")
    print("=" * 70)

    # 确定要处理的特征列（因子列，不包含价格和标签列）
    if factor_df is not None:
        feature_cols = list(factor_df.columns)
    else:
        feature_cols = None

    preprocessor = DataPreprocessor()
    if factor_df is not None:
        factor_df = preprocessor.preprocess(
            factor_df,
            fit_start=config.data.train_start,    # 训练集开始 = fit 范围开始
            fit_end=config.data.train_end,        # 训练集结束 = fit 范围结束（不含 val/test！）
            feature_cols=feature_cols,
            use_robust_zscore_norm=config.process.use_robust_zscore_norm,
            clip_outlier=config.process.clip_outlier,
        )
        print(f"[Step 5] 数据预处理完成: {factor_df.shape}")
        if config.process.use_robust_zscore_norm:
            print(
                f"[Step 5] 标准化说明："
                f"fit 范围 = [{config.data.train_start}, {config.data.train_end}]"
                f"（训练集），不含验证/测试集，与 make_dataset_pro.py 逻辑一致"
            )

    # ========== Step 6: 添加环境变量 ==========
    print("\n" + "=" * 70)
    print("Step 6: 添加环境变量")
    print("=" * 70)

    # 跳过 join close 列（EnvBuilder 只需索引，无需额外列）
    merged_for_env = factor_df if factor_df is not None else raw_df

    env_builder = EnvBuilder()
    merged_for_env = env_builder.add_environmental_variables(
        merged_for_env,
        env_size=config.data.env_size,
        train_start=config.data.train_start,
        train_end=config.data.train_end,
    )
    print(f"[Step 6] 环境变量添加完成")

    # ========== 关键：对齐数据索引 ==========
    # factor_df 已裁切到 [data_start, data_end]，raw_df 包含 lookback 窗口
    # 需要对齐，否则 values 长度不匹配
    raw_df_aligned = raw_df.loc[raw_df.index.isin(factor_df.index)]
    print(f"[对齐] raw_df_aligned 形状: {raw_df_aligned.shape}, factor_df 形状: {factor_df.shape}")

    # ========== Step 7: 计算原始收益率（用于回测）==========
    print("\n" + "=" * 70)
    print("Step 7: 计算原始收益率")
    print("=" * 70)

    # 直接传入 raw_df_aligned，calculate_raw_returns 内部会 copy
    raw_returns_df = label_calculator.calculate_raw_returns(
        raw_df_aligned,
        config.data.label_periods,
        price_col=config.data.label_price_col,
    )
    raw_return_cols = [f"RAW_RETURN{p}" for p in config.data.label_periods]

    # 保存原始收益率
    raw_returns_output = raw_returns_df[raw_return_cols]
    print(f"[Step 7] 原始收益率计算完成")

    # ========== Step 8: 组装最终数据 ==========
    print("\n" + "=" * 70)
    print("Step 8: 组装最终数据")
    print("=" * 70)

    # 方案：直接逐列复制到 factor_df，避免 pd.concat 的大规模内存复制
    # 使用底层 values 赋值，绕过 MultiIndex 对齐开销
    final_df = factor_df if factor_df is not None else pd.DataFrame(index=raw_df_aligned.index)

    # ---- 1. 价格列 ----
    for col in ["close", "open", "volume"]:
        if col in raw_df_aligned.columns and col not in final_df.columns:
            final_df[col] = raw_df_aligned[col].values

    # ---- 2. 标签列（label_df 经过 Dropna 只有 935 万行，需要扩展到全量）----
    # 先补全索引：将 label_df 的索引扩展到与 final_df 一致（缺失位置填 NaN）
    label_df_reindexed = label_df.reindex(final_df.index)
    for col in label_calculator.label_names:
        if col in label_df_reindexed.columns and col not in final_df.columns:
            final_df[col] = label_df_reindexed[col].values

    # ---- 3. 环境变量列（已通过 add_environmental_variables 直接写入 merged_for_env）----
    for col in env_builder.get_env_columns():
        if col in merged_for_env.columns and col not in final_df.columns:
            final_df[col] = merged_for_env[col].values

    # 删除原始收益率列（单独保存）
    if any(c in final_df.columns for c in raw_return_cols):
        final_df = final_df.drop(columns=[c for c in raw_return_cols if c in final_df.columns])

    # ========== Step 9: 股票池时序过滤 ==========
    # 已移至 Step 2b（因子计算后、标准化前），避免重复过滤
    print("\n" + "=" * 70)
    # ========== Step 9: 股票池时序过滤（已移至 Step 2b）==========
    # Step 2b 在因子计算后、标准化前完成 CSI300 过滤
    # Step 9 此处不再需要，保留仅为避免 Step 编号变动

    # ========== Step 10: 保存数据 ==========
    print("\n" + "=" * 70)
    print("Step 10: 保存数据")
    print("=" * 70)

    # 去除 close/open/volume 列（辅助列，不输出）
    drop_cols = [c for c in ["close", "open", "volume"] if c in final_df.columns]
    if drop_cols:
        final_df = final_df.drop(columns=drop_cols)
        print(f"[Step 10] 去除辅助列: {drop_cols}")

    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "csi_data_pro.pkl"

    # 保存最终数据
    final_df.to_pickle(str(output_path))
    print(f"[Step 10] 最终数据已保存: {output_path}")
    print(f"[Step 10] 数据形状: {final_df.shape}")

    # 保存原始收益率
    raw_returns_path = output_dir / "未来收益率.pkl"
    raw_returns_output.to_pickle(str(raw_returns_path))
    print(f"[Step 10] 原始收益率已保存: {raw_returns_path}")

    # 保存元数据
    metadata_path = output_dir / "csi_data_pro.meta.txt"
    with open(str(metadata_path), "w", encoding="utf-8") as f:
        f.write(f"列名 (共 {len(final_df.columns)} 维):\n")
        f.write("=" * 60 + "\n")
        for i, col in enumerate(final_df.columns):
            f.write(f"  {i+1:3d}. {col}\n")
        f.write(f"\n数据形状: {final_df.shape}\n")
        f.write(f"行数: {len(final_df)}\n")
        f.write(f"索引: {final_df.index.names}\n")

    print(f"[Step 10] 元数据已保存: {metadata_path}")

    # ========== 完成 ==========
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"数据预处理完成！总耗时: {elapsed:.1f} 秒")
    print("=" * 70)

    return {
        "config": config,
        "output_path": str(output_path),
        "final_data": final_df,
        "elapsed_time": elapsed,
    }


def main():
    """主入口函数"""
    # 解析命令行参数或使用默认配置
    config = default_config

    # 如果有自定义配置，可以在这里修改
    # 例如：
    # config.data.raw_data_dir = "your/data/path"
    # config.data.external_factor_dir = "your/factor/path"
    # config.data.data_start = "2010-01-01"

    result = run_pipeline(config)

    print(f"\n输出文件: {result['output_path']}")
    print(f"数据形状: {result['final_data'].shape}")
    print(f"总耗时: {result['elapsed_time']:.1f} 秒")


if __name__ == "__main__":
    main()
