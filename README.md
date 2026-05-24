# 题目一：更均衡的因子融合方法

本项目用于完成“构建一个更均衡的因子融合方法”笔试题。核心思路是：在沪深300相关股票的真实历史数据上，比较传统因子融合方法和深度学习方法，并在统一的“全选有效候选股票 + 根据预测分数分配权重 + T日信号T+1换仓”框架下进行回测。

主报告见：

- `report.md`

主要结果图见：

- `output/comparison/nav_comparison_5models.html`
- `output/comparison/nav_comparison_5models.csv`
- `output/comparison/weight_balance_metrics.csv`

## 1. 方法概览

项目比较了五类方法：

| 方法 | 说明 |
|:--|:--|
| Equal Fusion | 对因子做横截面标准化后等权融合 |
| IC Weighted | 根据历史滚动 IC 均值给因子加权 |
| ICIR Weighted | 根据历史滚动 ICIR 给因子加权 |
| GRU | 使用轻量 GRU 模型直接输出预测分数 |
| FactorVAE Plus | 使用特征选择、VAE/EnvVAE协同训练和潜在因子建模输出预测分数 |

FactorVAE Plus 是本文重点方案。它通过特征选择减少噪声和冗余，通过特征重构约束保留信息，通过 VAE/EnvVAE 双分支学习更稳定的潜在收益因子。预测阶段使用先验因子均值输出分数，避免采样噪声。

## 2. 数据说明

实验使用已处理好的数据：

- `data/csi_data_pro.pkl`

数据基本信息：

| 项目 | 数值 |
|:--|:--|
| 样本形状 | 851088 行 x 177 列 |
| 日期范围 | 2014-01-02 至 2025-12-31 |
| 股票数量 | 690 |
| 因子特征数 | 158 |
| 环境变量数 | 18 |
| 标签 | LABEL1 |

注意：`data/` 和 `output/` 在 `.gitignore` 中被忽略。如果通过压缩包提交，请确认这些目录按需要一起打包。

## 3. 环境依赖

建议使用 Python 3.10 或 3.11。主要依赖包括：

```bash
pip install numpy pandas torch matplotlib plotly tqdm scikit-learn
```

如果只查看已有结果，不需要重新训练模型，只需要能打开 HTML 或读取 CSV 即可。

## 4. 运行方式

以下命令均在项目根目录运行：

```bash
cd Factor_VAE_Plus
```

### 4.1 生成传统融合分数

```bash
python scripts/generate_fusion_scores.py --methods equal ic icir
```

输出：

- `output/equal_fusion/scores/scores_from_model.pkl`
- `output/ic_weighted/scores/scores_from_model.pkl`
- `output/icir_weighted/scores/scores_from_model.pkl`

### 4.2 训练并生成 GRU 分数

为了快速复现当前结果，可使用轻量训练参数：

```bash
python scripts/train_gru_scores.py --output-name GRU --epochs 1 --max-steps-per-epoch 80 --hidden-size 16 --seq-len 10 --num-features 80 --dropout 0.1
```

输出：

- `output/GRU/scores/scores_from_model.pkl`
- `output/GRU/training_metrics.csv`

### 4.3 FactorVAE Plus 分数

FactorVAE Plus 使用已经训练好的 checkpoint 和已生成的分数：

- `output/FactorVAE_Plus/checkpoints/`
- `output/FactorVAE_Plus/scores/scores_from_model.pkl`
- `output/FactorVAE_Plus/scores/scores_from_model_smoothed.pkl`

如果已有 `scores_from_model.pkl`，可以直接进入回测步骤。

### 4.4 运行回测

回测脚本通过环境变量 `MODEL_NAME` 指定方法名。PowerShell 示例：

```powershell
$env:MODEL_NAME='equal_fusion'; python -u -m backtest.sim_backtest
$env:MODEL_NAME='ic_weighted'; python -u -m backtest.sim_backtest
$env:MODEL_NAME='icir_weighted'; python -u -m backtest.sim_backtest
$env:MODEL_NAME='GRU'; python -u -m backtest.sim_backtest
$env:MODEL_NAME='FactorVAE_Plus'; python -u -m backtest.sim_backtest
```

关键配置在 `config.py` 的 `BacktestConfig` 中：

```python
select_n = 1.0
use_score_weight = True
weight_method = "softmax"
weight_temperature = 1.0
fee = 0.0000
stamp_duty = 0.000
rebalance_freq_days = 1
```

其中 `select_n=1.0` 表示全选当日所有有效候选股票，不是只选 1 只。回测使用 T 日预测分数，在 T+1 日换仓。

### 4.5 生成合并资金曲线

```bash
python scripts/plot_backtest_comparison.py --models equal_fusion ic_weighted icir_weighted GRU FactorVAE_Plus
```

输出：

- `output/comparison/nav_comparison_5models.html`
- `output/comparison/nav_comparison_5models.csv`

### 4.6 生成权重均衡性指标

```bash
python scripts/analyze_weight_balance.py --models equal_fusion ic_weighted icir_weighted GRU FactorVAE_Plus
```

输出：

- `output/comparison/weight_balance_metrics.csv`

## 5. 当前主要结果

测试区间为 2021-01-04 至 2025-12-31。当前全选分数加权口径下的结果如下：

| 方法 | 累计收益 | 年化收益 | 最大回撤 | 夏普 | 相对沪深300 |
|:--|:--|:--|:--|:--|:--|
| Equal Fusion | -6.09% | -1.30% | -37.59% | 0.0054 | 6.84% |
| IC Weighted | -9.07% | -1.96% | -35.67% | -0.0430 | 3.46% |
| ICIR Weighted | -8.82% | -1.90% | -36.09% | -0.0391 | 3.75% |
| GRU | -4.62% | -0.98% | -36.56% | 0.0231 | 8.52% |
| FactorVAE Plus | -2.89% | -0.61% | -35.77% | 0.0452 | 10.49% |
| 沪深300 | -12.11% | -2.65% | -45.60% | -0.0583 | - |

权重均衡性方面，FactorVAE Plus 的平均有效持股数为 296.35，平均选股数量为 298.24，归一化熵为 0.9994，说明组合权重较分散，没有集中在少数股票上。

## 6. 结果文件说明

每个模型的回测结果保存在：

```text
output/<model>/backtest/
```

包括：

| 文件 | 说明 |
|:--|:--|
| `资金曲线.csv` | 策略净值、基准净值、超额净值 |
| `资金曲线.html` | 单策略回测图 |
| `回测指标.csv` | 收益、波动、回撤、夏普等指标 |
| `选股结果.csv` | 每日候选股票、预测分数、目标权重、价格 |
| `sim_trades.csv` | 模拟交易明细 |

合并结果保存在：

```text
output/comparison/
```

## 7. 提交建议

建议提交压缩包中至少包含：

- `report.md` 转换得到的 PDF 报告
- 本项目代码文件夹
- `README.md`
- `output/comparison/nav_comparison_5models.html`
- `output/comparison/nav_comparison_5models.csv`
- `output/comparison/weight_balance_metrics.csv`
- 如需复现完整结果，保留 `data/csi_data_pro.pkl` 和 `output/<model>/scores/`

如果压缩包大小受限，可只保留核心代码、报告、README和关键结果图表；完整大数据文件可在说明中注明本地路径和生成方式。

## 8. AI使用说明

本项目研究与代码整理过程中使用了 AI 辅助工具。AI 主要提供了以下帮助：

- 阅读和梳理现有项目结构。
- 根据题目要求设计回测口径和权重分配方式。
- 修改回测脚本，使其支持全选有效候选股票和分数加权持仓。
- 增加等权、IC、ICIR、GRU等对比方法的结果生成脚本。
- 生成合并资金曲线 HTML 和权重均衡性指标。
- 协助撰写 `report.md` 和 `README.md`。

所有代码运行、结果检查和报告结论均基于本地项目中的真实数据和实际输出文件。
