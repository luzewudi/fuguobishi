# 数据预处理模块使用说明

## 一、目录结构

```
数据预处理/
├── __init__.py              # 包初始化
├── config.py                # 配置文件（修改此文件调整参数）
├── data_loader.py           # NPY数据加载器
├── factor_calculator.py     # Alpha158因子计算器
├── config_section_processor.py  # Alpha158 高级预处理器（对标 Qlib ConfigSectionProcessor）
├── factor_merger.py         # 外部因子合并器
├── label_calculator.py       # 标签计算器
├── preprocessor.py          # 数据预处理器
├── env_builder.py           # 环境变量构建器
├── data_assembler.py        # 数据组装器
├── main.py                  # 主入口
├── indicators/              # 技术指标子模块
│   ├── __init__.py
│   └── technical.py         # Alpha158 所需运算符: ROC,MA,STD,MAX,MIN,Quantile,Rank,RSV,IdxMax,IdxMin,Corr 等
└── statistics/              # 统计因子子模块
    ├── __init__.py
    └── factor_stats.py      # Alpha158 统计因子: Slope(BETA), Rsquare(RSQR), Resi(RESI)
```

## 二、快速开始

### 1. 修改配置

编辑 `config.py` 中的 `DataConfig` 类：

```python
@dataclass
class DataConfig:
    # 原始npy数据目录
    raw_data_dir: str = r"data/npydata"

    # 外部因子目录（可选，设为None则不使用）
    external_factor_dir: str = r"data/external_factors"

    # 输出目录
    output_dir: str = r"data"

    # 时间范围
    train_start: str = "2009-01-01"
    train_end: str = "2017-12-25"
    val_start: str = "2018-01-01"
    val_end: str = "2018-12-25"
    test_start: str = "2019-01-01"
    test_end: str = "2020-09-25"

    # 标签周期
    label_periods: list = field(default_factory=lambda: [1, 5, 10, 20])

    # 环境变量维度
    env_size: int = 21
```

### 2. 准备外部因子（可选）

将外部因子 npy 文件放入 `external_factor_dir` 目录：

```
data/external_factors/
    ├── my_factor_1.npy    # 形状: (N股票数, T日期数)
    ├── my_factor_2.npy
    └── ...
```

**npy 文件要求**：
- 形状：`(N, T)` 其中 N=股票数, T=日期数
- 列名：自动使用文件名（不含扩展名）
- 日期和股票顺序需与 `npydata` 目录一致

### 3. 运行

```bash
cd D:\pytorch项目\DFQ-FactorVAE_Pro-plus
python -m 数据预处理.main
```

或

```bash
cd D:\pytorch项目\DFQ-FactorVAE_Pro-plus\数据预处理
python main.py
```

## 三、输入数据格式

### npydata 目录结构

```
data/npydata/
├── dates.npy              # 日期数组 (T,)
├── ticker_names.npy        # 股票代码 (N,)
├── ClosePrice.npy         # 收盘价 (N, T)
├── OpenPrice.npy          # 开盘价 (N, T)
├── HighestPrice.npy       # 最高价 (N, T)
├── LowestPrice.npy        # 最低价 (N, T)
├── Volume.npy             # 成交量 (N, T)
├── Turnover.npy           # 成交额 (N, T)
├── VWAP.npy               # 均价 (N, T)
├── AdjFactor.npy / factor.npy  # 复权因子 (N, T)
├── PreClosePrice.npy / PrePRC.npy  # 前收盘价 (N, T)
└── 可交易股票.npy         # 可交易状态 (N, T)，1=可交易，0=不可交易，NaN=不在数据范围
```

### 支持的形状格式

对于 `dates.npy`：
- `datetime64` 数组
- Unix 时间戳（秒或毫秒）
- YYYYMMDD 整数数组
- YYYYMMDD 字符串数组

对于因子数据 `(N, T)`：
- `(N, T)` - 股票×日期
- `(T, N)` - 日期×股票
- `(N,)` - 每只股票一个值（广播到所有日期）
- `(T,)` - 每个日期一个值（广播到所有股票）

## 四、输出数据格式

### 生成的文件

```
data/
├── csi_data_pro.pkl       # 主数据文件
├── 未来收益率.pkl          # 原始收益率（用于回测）
└── csi_data_pro.meta.txt   # 元数据（列名列表）
```

### pkl 文件格式

```python
import pandas as pd
df = pd.read_pickle('data/csi_data_pro.pkl')

# 索引
print(df.index.names)  # ['datetime', 'instrument']

# 查看前几行
print(df.head())

# 查看列名
print(df.columns.tolist())
```

### 列组成

| 类别 | 数量 | 示例 |
|------|------|------|
| Alpha158因子 | 158 | KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2, OPEN0, HIGH0, LOW0, VWAP0, ROC5~60, MA5~60, STD5~60, BETA5~60, RSQR5~60, RESI5~60, MAX5~60, MIN5~60, QTLU5~60, QTLD5~60, RANK5~60, RSV5~60, IMAX5~60, IMIN5~60, IMXD5~60, CORR5~60, CORD5~60, CNTP5~60, CNTN5~60, CNTD5~60, SUMP5~60, SUMN5~60, SUMD5~60, VMA5~60, VSTD5~60, WVMA5~60, VSUMP5~60, VSUMN5~60, VSUMD5~60 |
| 外部因子 | N | my_factor_1, my_factor_2, ... |
| 价格列 | 3 | close, open, volume |
| 环境变量 | env_size | month_1~12, year_20XX |
| 标签列 | len(label_periods) | LABEL1, LABEL5, LABEL10, LABEL20 |

## 五、处理流程

```
原始NPY数据
    │
    ▼
[Step 1] data_loader.py
    │ 加载 dates.npy, ticker_names.npy, OHLCV.npy
    ▼
[Step 2] factor_calculator.py
    │ 计算 Alpha158 的 158 个因子
    │ 对齐 Qlib qlib/contrib/data/loader.py:Alpha158DL.get_feature_config
    ▼
[Step 3] factor_merger.py
    │ 合并外部因子（如果有）
    ▼
[Step 4] label_calculator.py
    │ 计算未来收益率 + DropnaLabel + CSRankNorm
    │ 对齐 Qlib qlib/data/dataset/processor.py (DropnaLabel / CSRankNorm)
    │ 标签公式: Ref($close,-2)/Ref($close,-1)-1 (shift(2)/shift(1)-1)
    ▼
[Step 5] preprocessor.py
    │ ProcessInf → RobustZScoreNorm → Fillna
    │ 对齐 Qlib qlib/data/dataset/processor.py
    │ RobustZScoreNorm: mean=median, std=MAD×1.4826, clip±3σ
    │ 可选: ConfigSectionProcessor (Alpha158 高级按因子分组预处理)
    │ 对齐 Qlib qlib/contrib/data/processor.py:ConfigSectionProcessor
    ▼
[Step 6] env_builder.py
    │ 添加 month + year one-hot 编码
    ▼
[Step 7-9] data_assembler.py + main.py
    │ 组装并保存为 pkl
    ▼
最终数据 (csi_data_pro.pkl)
```

## 六、常见问题

### Q1: 内存不足怎么办？

答：可以分批处理数据，或减少 `label_periods` 的数量。

### Q2: 外部因子日期与 npydata 不一致？

答：`factor_merger.py` 会通过日期和股票代码自动对齐。

### Q3: 想要跳过 Alpha158 计算只用外部因子？

答：设置 `use_alpha158 = False`。

### Q4: 如何调试查看中间结果？

答：在 `main.py` 中添加断点或打印语句，查看各步骤的 DataFrame 形状。

## 七、API 使用示例

### 基本使用

```python
from 数据预处理.main import run_pipeline
from 数据预处理.config import PreprocessConfig

# 使用默认配置
result = run_pipeline()

# 使用自定义配置
config = PreprocessConfig()
config.data.raw_data_dir = "your/data/path"
config.data.external_factor_dir = "your/factor/path"
result = run_pipeline(config)
```

### 分步使用

```python
from 数据预处理.data_loader import NPYDataLoader
from 数据预处理.factor_calculator import Alpha158Calculator
from 数据预处理.factor_merger import ExternalFactorMerger
from 数据预处理.label_calculator import LabelCalculator
from 数据预处理.preprocessor import DataPreprocessor
from 数据预处理.env_builder import EnvBuilder
from 数据预处理.data_assembler import DataAssembler

# Step 1: 加载数据
loader = NPYDataLoader()
raw_df = loader.load("data/npydata", "2009-01-01", "2020-09-25")

# Step 2: 计算因子
calc = Alpha158Calculator()
factor_df = calc.calculate(raw_df)

# Step 3: 合并外部因子
merger = ExternalFactorMerger()
factor_df = merger.merge(factor_df, "data/external_factors")

# Step 4: 计算标签
label_calc = LabelCalculator()
label_df = label_calc.calculate_labels(raw_df, [1, 5, 10, 20])

# Step 5: 预处理
preprocessor = DataPreprocessor()
factor_df = preprocessor.preprocess(factor_df, "2009-01-01", "2017-12-25")

# Step 6: 环境变量
env_builder = EnvBuilder()
factor_df = env_builder.add_environmental_variables(factor_df, env_size=21)

# Step 7: 保存
factor_df.to_pickle("data/csi_data_pro.pkl")
```

## 八、与原 Qlib 流程对比

| 步骤 | 原 Qlib 流程 | 本模块流程 |
|------|-------------|-----------|
| 数据源 | qlib bin格式 | npydata/*.npy |
| 数据加载 | qlib dump工具 | data_loader.py |
| 因子计算 | Alpha158内置 | factor_calculator.py |
| 外部因子 | 不支持 | factor_merger.py |
| 标签计算 | qlib label_exprs | label_calculator.py |
| 预处理 | qlib processors | preprocessor.py |
| 环境变量 | add_env_vars | env_builder.py |
| 输出 | pkl | pkl |
