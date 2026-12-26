# Memoir 实验结果

## GSA-R2R · GR-DUET B16 + Route Transformer

[三顺序结果和 Memoir 对照](20261225-gsa-training/README.md) · [正式评测明细](20261225-gsa-training/metrics.csv) · [开发集消融](20261225-gsa-training/train-dev.csv) · [训练代码](../experiments/gsa-route-transformer/training/README.md) · [历史 627 报告](20261224-gsa-route-transformer/README.md) · [Mac 本机训练冒烟与恢复对照](20261226-gsa-mac-smoke/README.md) · [M5 上的 CPU 与 MPS 性能分析](20261226-gsa-mac-profile/README.md) · [MPS 分档训练与验证](20261226-gsa-mps-fix/README.md) · [Mac 2,000 步训练报告](20261226-gsa-mac-2000/README.md)

按 batch 4、627/628/629 三种指令顺序和八个 Test 子集等权统计。已完整评测的 adapt 取得 **52.57% SR / 50.78% SPL**，combined 为 52.49% / 50.37%。anneal 只完成 627、628，两个顺序均值为 53.33% / 51.32%。629 的已完成分项单列。

## H14-Route Transformer · 全动作打分与区域停点

[Table II 三种子结果](20261221-routeformer-sap5-table2/README.md) · [训练消融](20261221-routeformer-sap5/ablation.md) · [batch 8 开发验证](20261221-routeformer-sap5/README.md) · [模型与训练代码](../experiments/route-transformer/README.md)

评测种子 0、1、2 使用同一检查点。每个种子在 val_seen 上成功 **829/1,011** 条，SR/SPL 为 **82.00% / 75.66%**，在 val_unseen 上成功 **1,950/2,349** 条，SR/SPL 为 **83.01% / 79.02%**。两个划分的批量均为 4。三个 H14 原动作头全程零调用。

## RouteFormer · 三层双路线解码器

[训练与开发集消融](20261219-routeformer/training.md) · [单种子验证与配对比较](20261219-routeformer/README.md) · [模型与复核代码](../experiments/routeformer/README.md) · [分色架构图](../experiments/routeformer/figure/routeformer.pdf)

2026-12-19，IR2R val_unseen 全量验证（batch 8，seed 0）成功 **1,939 / 2,349** 条，**SR 82.55%，SPL 78.25%**。与同条件的 H14-RCMA 相比少成功 10 条。与使用相同停点策略的 H14 V2 相比，train_dev 闭环净多成功 3 条，val_unseen 净少成功 2 条。

## H14-RCMA · 路线条件化记忆注意力

[Table II 三种子结果](20261214-nokey2-table2/README.md) · [单种子验证与配对比较](20261214-h14-cfmem/README.md) · [训练与开发集消融](20261213-h14-cfmem/README.md) · [模型、训练及评测代码](../experiments/h14-cfmem/README.md)

Table II 使用同一组冻结权重，在 val_seen 和 val_unseen 上分别运行评测种子 0、1、2。每个种子在 val_seen 上均成功 832/1,011 条，**SR 82.29%，SPL 75.54%**，在 val_unseen 上均成功 1,949/2,349 条，**SR 82.97%，SPL 78.79%**。与同批量的 H14 跨指令记忆版相比，val_seen 的 SR 提高 1.09 个百分点，SPL 降低 0.34 个百分点。val_unseen 的 SR 和 SPL 分别提高 2.00 和 1.56 个百分点。

此前在 IR2R val_unseen 上，H14-RCMA 成功 **1,949 / 2,349** 条，**SR 82.97%，SPL 78.79%**（batch 8，seed 0）。相比原 H14 岔路模型，救回 4 条、损失 10 条。相比 H14 加跨指令记忆基线，净增 47 条成功。开发集和本次验证的排序不同。

## H14 岔路预演实验

[2026-12-13 实验报告](20261213-h14-counter/README.md) · [结构与消融](20261213-h14-counter/method.md) · [训练和推理代码](../experiments/h14-counter/README.md)

在 IR2R val_unseen 的 2,349 条指令上，单 H14 成对预演并对齐两路共同视点，取得 **83.23% SR、79.07% SPL**，较 V2 净增 14 条成功。移除显式对齐与互证后为 83.01% SR、78.84% SPL。两次均为 batch 8、seed 0 的单次完整验证。

## 世界模型导航结果对比（Table II）

![IR2R Table II。H14-RCMA 的 SR 在已见划分为 82.29%，在未见划分为 82.97%。](20261130-table-ii-multiseed/table-ii.png)

单 H14 加跨指令记忆在 val_seen 上每个 seed 均成功 821/1,011 条，平均 **SR 81.21%，SPL 75.88%**。在 val_unseen 上每个 seed 均成功 1,902/2,349 条，平均 **SR 80.97%，SPL 77.23%**。[逐 seed 指标](20261130-table-ii-multiseed/per-seed.tsv)

Table II 的两条 H14 结果均按机器人实际经过的全部视点计算 t-nDTW，包括每个动作段途经的视点。跨指令记忆版在 val_seen 和 val_unseen 上分别为 **68.11** 和 **69.46**，H14-RCMA 分别为 66.69 和 69.29。其他模型沿用原取点规则，因此 t-nDTW 只在两条 H14 结果间标出最优值。[复算方法、代码与逐 seed 结果](20261207-h14-memory-table2/README.md)

U08 的 val_seen 平均 SR 为 73.69%，SPL 为 68.46%。val_unseen 平均 SR 为 78.29%，SPL 为 73.92%。[U08 评测报告](20261205-u08-evaluation/README.md) · [U08 代码和冻结配置](../experiments/u08/README.md)

本项目各行给出 seed 0、1、2 的均值与样本标准差。作者 Memoir 行沿用论文报告的三次运行汇总。

两行 2×512 Mamba-2 共用第 1,000 步预训练检查点。纯预训练行搭配作者发布的 IR2R 策略，检索上限为 10。后训练行采用第 15,001 步的 IR2R 策略，检索上限为 20。[2×512 纯预训练评测报告](20261129-author-policy-pretrain-2x512/README.md)

两行 4×768 Mamba-2 共用第 5,000 步纯预训练权重，评测均使用 H=5、P=10。纯预训练行搭配作者的 IR2R 导航策略和编码器，后训练行使用第 10,103 步的导航模型。[4×768 纯预训练评测报告](20261129-author-policy-pretrain-4x768/README.md)

[原尺寸 PNG](20261130-table-ii-multiseed/table-ii.png) · [矢量 PDF](20261130-table-ii-multiseed/table-ii.pdf) · [Markdown 表格](20261130-table-ii-multiseed/table-ii.md) · [逐 seed 全部指标](20261130-table-ii-multiseed/per-seed.tsv) · [历史七组模型的终端监控日志](20261130-table-ii-multiseed/monitor.log) · [历史 seed 0 表](20261124-world-model-comparison/table-ii.md)

## STOP 决策与最终停点

在 Loop 第 6,004 步底座上，只训练 12,385 个 STOP 残差参数。下表使用同一组 2,349 条 IR2R val_unseen 指令，seed 0、H=5、P=10、batch 2。第 8 轮相对底座救回 44 条、损失 34 条。续训至第 16 轮后，成功总数持平，SPL 再提高 0.49 个百分点。底座曾按这一验证集的 SR 选出。

| 模型 | 曾进入 3 米 | 最终停在 3 米内 | SR（%） | SPL（%） |
|---|---:|---:|---:|---:|
| Loop 第 6,004 步 | 2,011 | 1,821 | 77.52 | 72.20 |
| 加 STOP 模块，第 8 轮 | 1,999 | 1,831 | 77.95 | 73.37 |
| 加 STOP 模块，第 16 轮 | 1,997 | 1,831 | 77.95 | 73.86 |

- **STOP 模块与失败案例**。含两轮训练记录、逐指令配对，以及 20 条失去入圈机会的案例复核。[第 8 轮](20261203-loop-stop-fulltrain/) · [第 16 轮](20261203-loop-stop-epoch16/) · [失败案例回放](20261203-loop-stop-diagnosis/)
- **到达目标与停止的区别**。20 个检查点记录了曾经进入 3 米及最终成功的数量；策略与世界模型互换实验在 2,889 条训练侧指令上运行。[检查点曲线与 PDF](20261130-loop-goal-radius/) · [四组权重互换](20261130-loop-policy-wm-2x2/)
- **动作与终点选择**。单世界模型分别改变 STOP 与 MOVE、或固定 STOP 只改变 MOVE。双模型另列，报告额外探查的行走成本与 SPL。[联合决策](20261203-loop-sr2/) · [固定 STOP 的 MOVE 对照](20261203-loop-sr2-moveonly/) · [训练侧终点诊断](20261203-stop-endpoint-diagnostics/) · [单、双模型全量对照](20261204-stop-navigation-extensions/)
- **原 Memoir 的早期 STOP 实验**。包含校准失败的候选、实际运行的完整验证和原模型 522 条失败任务的停止行为。[M1–M5](20261104-stop-decisions-m1-m5/) · [STOP-only 监督对照](20261106-08-stop-only-calibration/) · [原模型失败诊断](20261111-stop-failure-diagnostics/)

## Colab T4 上的评测速度与 val_unseen 成绩

作者第 9,501 步检查点在 76 条固定训练指令上将 batch 从 2 调到 8，完整导航耗时从 64.43 秒降至 46.25 秒。用 batch 8 跑完全部 2,349 条 val_unseen 指令耗时 16 分 19 秒，SR 为 77.48%，SPL 为 73.02%。[分档测速、导航结果与复核](20261204-colab-batch-throughput/README.md) · [复现代码](../experiments/colab-batch-throughput-20261204/code/README.md)

## Loop 预训练第 3,000 步导航评估

在作者 IR2R 导航策略下，val_seen 的 SR / SPL 为 72.90% / 66.69%，val_unseen 为 77.74% / 73.20%。固定 seed 0 后，复测的 2,349 条 val_unseen 轨迹与首次评估逐条一致。[评估报告与指标复算](20261129-loop-best3000-validation/README.md)

## 混合世界模型预训练第 5,000 步

3 层 Mamba-2 和 1 层因果自注意力，隐藏宽度为 768。在 Colab T4 上固定权重和随机种子，沿专家轨迹比较 1、3、5 步的视点 Top-1、MRR 和剩余距离误差。对照模型为作者发布的 IR2R Transformer 和 IR2R 后训练第 1,245 步的纯 Mamba-2。

| 评测划分 | 场景数 | 指令数 | 共同预测起点 | 混合模型一步 Top-1 | 三步 Top-1 | 五步 Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| [val_seen](20261122-hybrid-pretrain-5000/val_seen/README.md) | 53 | 1,011 | 1,089 | 69.97% | 35.90% | 60.42% |
| [val_unseen](20261122-hybrid-pretrain-5000/val_unseen/README.md) | 11 | 2,349 | 2,292 | 61.69% | 26.18% | 42.71% |

表中三个步长使用同一批仍有五步可走的起点。在这些起点上，混合模型的三步命中率在已见场景比作者高 4.96 个百分点，在未见场景低 1.48 个百分点。两份报告也给出各预测步长全部有效起点的结果、按场景配对的区间以及三种模型的原始指标摘要。
