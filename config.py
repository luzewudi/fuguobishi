# DFQ-FactorVAE-pro 配置文件
# 基于东方证券研报参数设置

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataConfig:
    """数据相关配置"""
    # 数据路径
    processed_data_path: str = r'data/csi_data_pro.pkl'  # 预处理后的数据路径

    # 数据生成相关配置
    qlib_data_path: str = 'D:/pytorch项目/DFQ-FactorVAE_Pro-plus/qlib_data/cn_data'  # Qlib数据路径 (Windows路径)
    market: str = 'cn'  # 市场选择: 'cn' 或 'us'

    # 时间范围 (研报指定)
    train_start: str = '2014-01-01'
    train_end: str = '2019-11-30'
    val_start: str = '2020-01-01'
    val_end: str = '2021-11-30'
    test_start: str = '2021-01-01'
    test_end: str = '2025-12-31'

    # 数据时间范围（数据预处理流水线直接使用）
    data_start: str = '2014-01-01'
    data_end: str = '2025-12-31'

    # 数据参数
    seq_len: int = 20  # 时间序列长度
    env_size: int = 18  # 环境变量维度 (12个月 + 5年)
    label_size: int = 1  # 标签数量 (多个期间的收益率)

    # 收益率期限列表（数据生成和因子分析共用）
    # 一定要有1，给因子分析使用
    label_periods: list = field(default_factory=lambda: [1])


@dataclass
class ModelConfig:
    """模型相关配置"""
    # 模型维度参数 (研报指定)
    num_latent: int = 193  # 输入特征维度
    num_portfolio: int = 128  # 投资组合数量
    num_factor: int = 96  # 因子数量
    hidden_size: int = 64  # 隐藏层维度
    num_layers: int = 1  # GRU层数

    # 特征选择模块参数
    mask_hidden_size: int = 64  # 特征选择器隐藏层
    recon_hidden_size: int = 128  # 特征重构器隐藏层

    # 损失函数权重
    lambda_recon: float = 1.0  # 重构损失权重
    lambda_vae: float = 1.0  # VAE损失权重
    lambda_env_vae: float = 1.0  # EnvVAE损失权重
    lambda_kl: float = 1.0  # 跨模块KL散度权重


@dataclass
class TrainingConfig:
    """训练相关配置"""
    # 训练参数 (研报指定)
    # 调试模式
    debug: bool = False  # 调试模式，使用小参数快速测试
    # wandb 项目名称（用于将不同实验项目化）
    wandb_project: str = "DFQ_FactorVAE_自己数据研报模型"
    # 日志配置
    use_wandb: bool = True
    log_every: int = 10  # 每10步记录一次

    num_epochs: int = 30  # 训练轮数
    early_stop: int = 20  # 早停轮数
    max_steps_per_epoch: int = 2500  # 每轮最大步数
    batch_size: int = -1  # 全批次训练 (一个交易日一个批次)

    # 优化器参数
    lr: float = 0.0001  # 学习率
    weight_decay: float = 1e-5  # 权重衰减

    # 随机种子
    seed: int = 1000

    # 保存配置
    save_dir: str = './checkpoints'
    run_name: str = 'DFQ_FactorVAE_研报时间自己数据自己标准化研报模型论文参数增加level2当天特征'
    save_best_only: bool = True

    # 平滑参数：双端队列 params_list 最大长度（用于存储最近模型参数/缓存）
    smooth_steps: int = 5
    # 要训练的标签列表，填写 LABEL 列名（如 "LABEL5"）或直接填写数字周期（如 5, 20）。
    # 例如: [5, 20] 或 ["LABEL5", "LABEL20"]。空列表表示训练所有标签。
    labels_to_run: list = field(default_factory=lambda: [1])


@dataclass
class EvaluationConfig:
    """因子分析/评估相关配置"""
    # 分箱配置（因子分析用）
    bins: int = 5  # 分层回测分箱数

    benchmark: str = 'csi300'  # 基准指数

    # 稳定性测试
    n_seeds: int = 5  # 随机种子测试次数


@dataclass
class BacktestConfig:
    """回测/模拟相关配置"""
    select_n: float = 1.0  # 1.0 表示全选；>1 表示固定 TopN；0<val<1 表示百分比
    min_stocks_per_day: int = 1
    factor_direction: bool = False  # True=因子值小的排前面选（做空因子），False=因子值大的排前面选（做多因子）
    start_date: str = None
    end_date: str = None
    fee: float = 0.0000
    stamp_duty: float = 0.000
    initial_capital: float = 1_000_0000
    rebalance_freq_days: int = 1
    trade_price: str = "close"  # 'open'|'close'|'vwap'，注意：使用得分第二天价格
    trade_on_score_next_day: bool = True
    use_score_weight: bool = True
    weight_method: str = "softmax"
    weight_temperature: float = 1.0
    benchmark: str = None
    slippage: float = 0.0000


@dataclass
class Config:
    """总配置类"""
    # DFQ-FactorVAE-pro 优化配置项SS
    # 关闭所有优化时，模型行为应与原始FactorVAE一致

    # # 1. 数据预处理优化：先标准化再填充0（vs 原始的先填充0再标准化）
    preprocess_normalize_first: bool = True  # True: 先标准化再填充0；False: 先填充0再标准化

    # 2. 预测方式优化：直接使用均值预测（vs 原始的采样预测）
    use_mean_prediction: bool = True  # True: 预测时使用均值；False: 预测时使用采样

    # 3. 特征选择模块：特征选择器 + 特征重构器
    use_feature_selection: bool = True  # True: 启用特征选择模块；False: 禁用特征选择模块

    # 4. 环境变量协同训练：VAE + EnvVAE 双模块训练
    use_environmental_training: bool = True  # True: 启用环境变量协同训练；False: 仅使用原始VAE

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    def __post_init__(self):
        """配置后处理"""


# 默认配置实例
default_config = Config()
