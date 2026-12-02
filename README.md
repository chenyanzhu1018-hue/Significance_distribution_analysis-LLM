# Qwen3-1.7B 权重显著性分布与层间误差分析

本项目用于验证 SliM-LLM 提出的权重显著性聚集现象是否同样存在于 Qwen3-1.7B，并研究显著性与 RTN 权重量化误差之间的关系。项目与 GPTQ、Qronos 和 MACaQ 的实现相互独立；第一阶段只建立统计证据，不修改误差补偿算法。

## 1. 研究问题

| 编号 | 科学问题 |
|---|---|
| Q1 | 权重显著性是否集中在少数输入通道？ |
| Q2 | 不同 Transformer 深度和不同线性投影模块之间是否存在显著性差异？ |
| Q3 | 显著性分布及关键通道排名是否受校准样本数量和随机种子影响？ |
| Q4 | 权重显著性与 RTN 量化误差是否存在统计相关性？ |

Q4 用于判断后续是否值得采用显著性驱动的补偿资源分配。显著性与量化误差相关并不代表显著性与补偿收益相关，后者需要后续实验单独验证。

## 2. 实验方法

### 2.1 激活与 Hessian

使用 WikiText2 作为校准数据，通过 `forward_pre_hook` 获取线性层输入激活 `X`，并估计：

```text
H = X^T X / N
```

模型以 FP16 加载，激活在累计 Hessian 前转换为 FP32。为控制内存，代码每次只处理一个 Transformer block，完成统计后释放该 block 的 Hessian。

### 2.2 显著性

代码同时保留论文正文和附录定义：

```text
S_main[i,j] = W[i,j]^2 / (H_inv[j,j]^2 + eps)
U = chol(H_inv, upper=True)
S_appendix[i,j] = W[i,j]^2 / (U[j,j]^2 + eps)
```

求逆前加入阻尼：

```text
H <- H + damp * mean(diag(H)) * I
```

默认 `damp=0.01`。分析包含元素、输入通道及每 128 个输入通道一组的三个粒度。

### 2.3 聚集指标

| 指标 | 含义 |
|---|---|
| Top-1% 权重显著性占比 | 少数高显著性权重占总显著性的比例 |
| Top-5% 通道显著性占比 | 少数输入通道占总通道显著性的比例 |
| Gini 系数 | 元素显著性分布的不均衡程度 |
| 分组 CV | 不同通道组显著性的变异系数 |

### 2.4 RTN 量化误差

项目实现对称、逐输出通道、沿输入维度分组的 Round-to-Nearest 权重量化，支持 W4A16、W3A16、W2A16，默认 group size 为 128。当前误差包括权重 MSE 和 Hessian 估计的期望输出误差：

```text
trace(Delta_W H Delta_W^T) / out_features
```

当前实现尚未完成“FP16 模型与逐层累计量化模型的真实激活逐层对齐”。因此 `expected_output_mse` 是 Q4 的局部误差代理指标，不能直接称为完整的层间误差传播曲线。

## 3. 实验配置

| 参数 | 初步实验 | 正式实验建议 |
|---|---:|---:|
| 模型 | Qwen/Qwen3-1.7B | Qwen/Qwen3-1.7B |
| 模型精度 | FP16 | FP16 |
| 校准数据 | WikiText2 | WikiText2 |
| 校准样本数 | 32 | 32、64、128 |
| 序列长度 | 512 | 2048 |
| Group Size | 128 | 128 |
| 量化位宽 | W4A16 | W4A16、W3A16、W2A16 |
| 随机种子 | 42 | 42、43、44 |
| Hessian 阻尼 | 0.01 | 0.01 |

单次运行可用 `--seed` 固定随机种子；`suite` 命令可以自动遍历多个校准规模和随机种子，并在全部运行结束后生成 Q3/Q4 聚合统计。

## 4. 项目结构

```text
Significance_distribution_analysis-LLM/
├── config.py                # 实验参数
├── calibration.py           # WikiText2 加载和随机采样
├── collect_hessian.py       # 激活 Hook 与分 block Hessian
├── compute_salience.py      # 显著性和聚集指标
├── quantize_rtn.py          # 分组对称 RTN
├── analyze_layer_error.py   # 权重 MSE 与期望输出误差
├── visualize.py             # 汇总图
├── main.py                  # 命令行入口
├── requirements.txt
├── statistics_analysis.py   # Q3/Q4 跨运行统计
├── activation_error.py      # 真实逐层激活误差
├── tests/                   # 核心数学单元测试
└── results/
    ├── runs/<run_name>/     # 单次实验的显著性、误差、图像与配置
    └── aggregate/           # 跨样本规模、跨种子的汇总结果
```

## 5. 安装与运行

建议使用带 NVIDIA GPU 的 Linux、Kaggle 或 WSL2 环境。

```bash
pip install -r requirements.txt
python main.py env
```

先用小规模配置验证计算路径：

```bash
python main.py salience --num-samples 4 --seq-len 128
```

再运行默认初步实验。程序每完成一层就保存一次结果；相同命令再次执行时会自动跳过已完成层：

```bash
python main.py salience --num-samples 32 --seq-len 512
```

正式的多规模、多种子实验：

```bash
python main.py suite \
  --sample-sizes 32 64 128 \
  --seeds 42 43 44 \
  --seq-len 2048
```

如需将 Cholesky 和求逆固定在 CPU 或 GPU，可添加 `--hessian-device cpu` 或 `--hessian-device cuda`；默认 `auto` 会根据可用显存选择。

真实逐层激活误差需要分别运行每个位宽。该命令先缓存 FP16 block 输出，再对模型执行 RTN 并逐层比较：

```bash
python main.py activation-error --bits 4 --num-samples 32 --seq-len 512
python main.py activation-error --bits 3 --num-samples 32 --seq-len 512
python main.py activation-error --bits 2 --num-samples 32 --seq-len 512
```

生成单次实验的五类图像并汇总跨实验统计：

```bash
python main.py plot --run n32_l512_s42
python main.py aggregate
```

## 6. 输出

```text
results/runs/n32_l512_s42/statistics/salience_summary.csv
results/runs/n32_l512_s42/statistics/config.json
results/runs/n32_l512_s42/layer_error/rtn_error.csv
results/runs/n32_l512_s42/layer_error/activation_error.csv
results/runs/n32_l512_s42/salience/layer_XX_<module>.pt
results/runs/n32_l512_s42/figures/figure1_salience_heatmap.png
results/runs/n32_l512_s42/figures/figure2_channel_salience.png
results/runs/n32_l512_s42/figures/figure3_depth_salience.png
results/runs/n32_l512_s42/figures/figure4_module_salience.png
results/runs/n32_l512_s42/figures/figure5_layer_error.png
results/aggregate/q3_channel_rank_stability.csv
results/aggregate/q4_module_correlations.csv
```

`salience_summary.csv` 包含层号、模块、Top-1% 权重占比、Top-5% 通道占比、Gini 和分组 CV；`rtn_error.csv` 包含各位宽的权重 MSE 与 Hessian 期望输出误差。

## 7. 硬件建议

Qwen3-1.7B FP16 可在 RTX 5070 或 Tesla T4 上加载。主要开销来自大维度 Hessian 的累计、Cholesky 分解、求逆，以及当前按 Transformer block 重复执行的模型前向。

- GPU batch size 保持为 1；
- 建议至少 32 GB 系统内存，正式实验推荐 64 GB；
- 不要将全部层 Hessian 同时保存在 GPU；
- 正式实验应按样本规模和随机种子拆分运行；
- CPU 性能主要影响运行时间，但不要为提速把 Hessian 改成 FP16，否则可能影响数值稳定性。

## 8. 完成情况

已经实现：WikiText2 采样、完整随机种子固定、Qwen3 线性层 Hook、分 block FP32 Hessian、CPU/GPU 自适应求解、两种显著性定义、元素/通道/分组指标、W4/W3/W2 RTN、断点续跑、多规模/多种子批量实验、Q3/Q4 Spearman 统计、真实逐层激活误差，以及论文所需的五类图像。

正式回答 Q1-Q4 前仍需补充：

- 在真实硬件上完成全部配置的数值验证与运行时间记录；
- 增加 bootstrap 置信区间和多重比较校正；
- 对显著性定义、阻尼系数和 Hessian 精度进行消融实验；
- 进一步减少按 Transformer block 重复执行完整模型前向的时间开销。

完成这些内容前，本项目适合验证计算流程和观察初步趋势，不应将当前输出直接作为完整的正式实验结论。
