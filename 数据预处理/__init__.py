"""
数据预处理模块
==============

本模块提供从 NPY 数据生成训练数据的完整流水线。

主要模块：
    - config: 配置管理
    - data_loader: NPY数据加载器
    - factor_calculator: Alpha158因子计算器
    - factor_merger: 外部因子合并器
    - label_calculator: 标签计算器
    - preprocessor: 数据预处理器
    - config_section_processor: Alpha158 高级预处理器（对标 Qlib ConfigSectionProcessor）
    - env_builder: 环境变量构建器
    - data_assembler: 数据组装器
    - stock_pool_filter: 股票池时序过滤器
    - main: 主入口

使用示例：
    from 数据预处理.main import run_pipeline
    result = run_pipeline()
"""
