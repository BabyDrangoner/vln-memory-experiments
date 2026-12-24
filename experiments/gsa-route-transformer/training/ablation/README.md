# GSA-R2R 的训练消融

从[上一轮微调](../README.md)由完整 train_dev 选出的 40,000 步断点继续。父实验代码为 `9f85a1e24de775d9bf35cea56a256959ed9560e0`，断点 SHA-256 为 `83a99771bb23c6a63bfc8beae4c4aa356c2ed3cf07f075c82201a8d60057fa7b`。各组恢复同一 AdamW 状态、随机数和两路数据排列。训练仍只用 train_fit 的 49 个场景，R2R 和增强数据交替取样，每步 4 条专家轨迹加 4 条策略采样轨迹。采样轨迹随策略分化，实际访问的决策数可以不同。

部署沿用 [GR-DUET B/16 和 Route Transformer](../../README.md)。决策模块有 1,864,129 个参数。全景编码和词嵌入始终冻结。推理使用原有的全景查询、移动规则与 COVER 停点，保留 15 步上限。评测从已校验的预训练资产和候选权重恢复策略，不读取教学动作头或训练记忆。

## 等步数对照

| 组别 | 新增 256 步时的训练规则 |
| --- | --- |
| control | 继续训练决策模块、全局与局部图文编码器、语言末三层 |
| kd | 在对照组上加入预训练动作分布蒸馏 |
| memory | 在对照组上对采样动作使用记忆感知的纠正标签 |
| staged | 按下表重新开放微调层 |
| combined | 三种干预同时使用，蒸馏门控以当步纠正后的标签为准 |

- [蒸馏](teacher.py)使用冻结的预训练 GR-DUET 编码器和全局 SAP、局部 SAP、动态融合头。师生观察相同的状态和合法候选。教师关闭 dropout，首选动作与目标一致时才加入 `0.35 × T² KL(teacher || student)`，温度为 2。原交叉熵始终保留，专家与采样轨迹的损失权重分别为 0.2 与 1。
- [跨指令记忆](tour_train.py)按训练场景存实际采集的 B/16 全景特征索引、位置与观察到的出边。同批写入在整批结束后才共享。只为采样轨迹重排原最短路径代价加 1 米范围内的候选，代价为剩余距离加虚拟移动和新增物理采集距离的平均值。历史全景命中时物理采集距离为零。保留专家路径、STOP 和直达目标的标签。网络不增加输入通道。
- [分阶段解冻](continue_train.py)同时切换冻结层的训练模式和梯度，因而包括 dropout 变化。新增步数按下表累计，保留冻结期间的优化器历史。

| 新增步数 | 开放模块 |
| --- | --- |
| 1–32 | Route Transformer 决策模块 |
| 33–96 | 再开放全局、局部编码器各自最上面的两层 |
| 97–160 | 开放两个完整图文编码器 |
| 161 起 | 再开放语言末三层，共 98,842,563 个可训练参数 |

五组共用学习率计划。前 16 步由上轮末值线性上升，决策、图文、语言的峰值分别为 4e-5、4e-6、1.6e-6，之后余弦衰减到第 8,192 步时的峰值 20%。梯度范数上限为 40，视觉特征 dropout 为 0.4。

## 预先固定的选择规则

1. 用其余 12 个场景的全部 2,890 条 train_dev 指令评测每组，batch 4，顺序 627。报告相对同预算对照和原 40k 的差异。归因只使用五组的同预算结果。单次短程消融不足以确定长期效果或全部交互作用。
2. 按开发集 SR + SPL 在四个干预组中选最高者，继续到累计新增 1,536、4,096、8,192 步，各评测一次。即使干预组均低于对照，仍延长其中最高者。
3. 在五个短程和三个延长候选间按同一规则锁定唯一 SHA-256。总分相同时依次取更高 SR、更早步数和表中靠前的组。原 40k 只作参考。正式成绩不参与选择。
4. 按顺序 627、628、629 各评测 3 组 Validation 和 8 组 Test，batch 4。三次使用同一权重。分别对每组跨顺序取均值，再对八个 Test 子集等权平均。按 [Memoir 表 III 和附录五种用户风格](../../../../results/20261224-gsa-route-transformer/paper.json)计算，SR 和 SPL 均严格超过 63.525% 和 58.5125% 才记为均值胜出。同时保留四大类及八个子集的比较。训练内开发集的指标不能和正式 Test 混用。

## 复现和核验

使用原 WSL 运行环境和 Python 3.11。将 REPO 设为仓库根目录，RUNTIME 设为已通过原资产核验的 B/16 运行目录，PARENT 设为含有上述 40k 断点、原计划和完整开发结果的父目录，RUN 设为全新实验路径。全部使用绝对路径。

```bash
set -eu
T="$REPO/experiments/gsa-route-transformer/training"
mkdir "$RUN"
mkdir "$RUN/code" "$RUN/logs"
cp "$T"/{pipeline,eval_fixed,refit}.py "$T"/ablation/*.py "$RUN/code/"
cp "$REPO/results/20261224-gsa-route-transformer/paper.json" "$RUN/"
cd "$RUNTIME"
source activate.sh
(cd "$RUN/code" && python -B -m unittest test_ablation test_teacher test_tour_train)
python -u "$RUN/code/train_arms.py" "$RUN" "$PARENT"
python -u "$RUN/code/study.py" "$RUN" "$PARENT"
```

本轮在 `plan.json` 生成后用另一会话运行最后一条命令，使已完成组的开发评测和下一组训练重叠。开发集成绩出现后可独立核验已完成的组。

```bash
python -B "$RUN/code/audit_ablation.py" "$RUN" "$PARENT"
```

核验包含模型张量名称与形状、分层 AdamW 计数、采样排列、记忆与蒸馏统计、分片哈希、逐条评分及按场景配对的成功转移。评测访问记录在 `access.jsonl`。计划、源码、配置、资产和权重摘要分别保存在 `plan.json`、`eval-source.json`、`runs/*/config.json` 和分步断点清单中。

初始 256 步若中断且没有完整断点，编排器拒绝覆盖该组。延长训练只能从上一完整断点继续，需通过 SHA、配置、模型、优化器、调度、随机数、采样和记忆检查。训练及评测可能写入数 GB 产物，均留在 WSL 实验目录。
