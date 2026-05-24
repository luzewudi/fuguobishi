"""
数据预处理配置模块
==================

时间范围、标签周期、环境参数等关键配置完全复用主项目 config.py，
路径等预处理专用的字段在此处单独定义。

使用方式：
    python main.py

或 Python API：
    from 数据预处理.main import run_pipeline
    run_pipeline()
"""

import sys
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# 通过文件路径直接加载项目根的 config.py，避免模块名冲突
_project_root = Path(__file__).resolve().parent.parent
_config_path = _project_root / "config.py"
_spec = importlib.util.spec_from_file_location("_project_config", str(_config_path))
_project_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_project_config)
_ProjectDataConfig = _project_config.DataConfig


@dataclass
class DataConfig(_ProjectDataConfig):
    """
    数据路径与时间范围配置。

    train_start/end、val_*/test_*、label_periods、env_size 等字段
    全部继承自主项目 config.py 的 DataConfig，在一处修改即可同步。

    仅在此处补充预处理专用路径字段。
    """

    # ========== 数据路径 ==========
    # 原始 npy 数据目录（包含 dates.npy, ticker_names.npy, OHLCV 等文件）
    raw_data_dir: str = r"D:\pytorch项目\DFQ-FactorVAE_Pro-plus\data\npydata"

    # 外部因子 npy 文件目录（该目录下所有 .npy 文件会被合并到因子中）
    external_factor_dir: Optional[str] = r"E:\level2筛选结果\level2筛选后data\当天"
    # external_factor_dir: Optional[str] = r""
    # 输出目录（生成的 pkl 文件保存位置）
    output_dir: str = r"data"

    # ========== 股票池过滤 ==========
    # qlib 格式的 instruments 文件路径（支持多段时间区间）
    # 例如：qlib_data/cn_data/instruments/csi300.txt
    # 为 None 时不进行股票池过滤（在全量股票上计算因子）
    instruments_path: Optional[str] = r"D:\pytorch项目\DFQ-FactorVAE_Pro-plus\qlib_data\cn_data\instruments\csi300.txt"

    # 是否启用股票池过滤
    enable_stock_pool_filter: bool = True

    # ========== 标签计算 ==========
    # 计算标签所用的价格列（与 config.py:BacktestConfig.trade_price 对应）
    label_price_col: str = "close"


@dataclass
class ProcessConfig:
    """数据处理流程配置"""

    # ========== Alpha158 因子开关 ==========
    use_alpha158: bool = True

    # ========== 数据预处理参数 ==========
    # 是否启用 RobustZScoreNorm 标准化（False 时跳过标准化，仅做 fillna）
    use_robust_zscore_norm: bool = True

    # clip_outlier 仅在 use_robust_zscore_norm=True 时生效
    clip_outlier: bool = True

    # ========== 外部因子截面预处理参数 ==========
    # 合并前按日期截面对外部因子截尾；常用做法是 MAD 法，也可设为 "std" / "quantile" / "none"
    external_winsor_method: str = "mad"

    # mad/std: median/mean ± limit * scale；quantile: 双侧分位数比例，如 0.01 表示 1%/99%
    external_winsor_limit: float = 3.0

    # 截尾后是否按日期做截面 zscore
    external_standardize: bool = True


class PreprocessConfig:
    """完整预处理配置（DataConfig + ProcessConfig）"""

    def __init__(self):
        self.data = DataConfig()
        self.process = ProcessConfig()

    def to_dict(self) -> dict:
        result = {}
        for section_name in ["data", "process"]:
            section = getattr(self, section_name)
            section_dict = {}
            for k, v in vars(section).items():
                section_dict[k] = v
            result[section_name] = section_dict
        return result

    def __repr__(self) -> str:
        lines = ["PreprocessConfig("]
        for section_name in ["data", "process"]:
            section = getattr(self, section_name)
            lines.append(f"  {section_name}:")
            for k, v in vars(section).items():
                lines.append(f"    {k} = {repr(v)}")
        lines.append(")")
        return "\n".join(lines)


# 默认配置实例
default_config = PreprocessConfig()
