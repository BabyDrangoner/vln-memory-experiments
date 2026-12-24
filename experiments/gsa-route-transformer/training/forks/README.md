# GSA-R2R 岔路训练实验

本轮承接[训练消融](../ablation/README.md)的组合组，父代码 `d1b5bb06e306b64408846ef650d6d85f17712eb9`，断点 SHA-256 为 `e5ce894018fc6792a0e29575368fe0286e534eaf27e3c011acd1d62886d24395`。新增步数从 40,000 + 1,536 步开始计算。父模型在 2,890 条 train_dev 上 SR 77.61%，SPL 74.39%。本轮只修改训练，沿用 [GR-DUET B/16](../../src/gr.py)、[原策略](../../../route-transformer/src/model.py)、[全景查询和执行](../../src/fast_val.py)、[COVER](../../../route-transformer/lab/terminal.py) 及[原评测代码](../eval_fixed.py)。

每组恢复已选断点中的模型、AdamW、学习率位置、数据游标与排列、所有随机数、训练全景池。决策模块 1,864,129 个参数，训练范围共 98,842,563 个参数。按先前余弦计划从第 1,537 步继续。保持特征 dropout 0.4，温度 2，仅在预训练教师首选与监督一致时蒸馏。交替使用 49 个训练场景的人工和增强数据，每个更新包含 4 条专家轨迹和 4 条策略采样轨迹。

## 第一轮

每组从相同父断点追加 320 步。对照、排序、纠正使用相同自然样本序列。重采样和三项组合使用同一分层序列。策略动作不同会导致后续访问状态和实际决策数发生变化。

| 组 | 干预 |
| --- | --- |
| control | 保持上一轮的采样、监督和学习率 |
| dense | 每步取 4 条自然样本、3 条复杂岔路和 1 条长句复杂岔路，再随机分配到专家与采样槽位 |
| ranking | 在原损失上加 0.25 倍的困难负样本排序损失 |
| rescue | 对过早采样的 STOP 进行一次动作纠正，保留后续监督 |
| joint | 同时使用上述三项干预 |

[密度](fork_sampler.py)在训练参考路径上逐步累积已观察节点的一跳邻居，去掉全部已访问节点。每条路径的平均未访候选数达到 10 为复杂岔路，至少 48 个 token 为长指令。每个分层池内部无放回，池间允许重叠。额外采样池的随机数、游标和洗牌排列随完整断点保存。

[排序与纠正](fork_signals.py)不增加模型输入或参数。以当前视点到动作目的地、目的地到目标的最短距离之和作为代价。仅当监督为移动，且负例比监督动作代价至少高 1 米、离目标至少 3 米，才将最高分负例与监督动作比较。损失为 softplus(负例分数 − 监督分数 + 0.5)。原始交叉熵仍覆盖所有状态。采样轨迹首次在 3 米范围外选择 STOP 且存在移动标签时，纠正到该动作继续训练，每条最多一次。评测时不做此处理。

## 第二轮与选模

1. 在五个初始组中按完整 train_dev 的 SR + SPL 选择训练方法。次序固定为 627，batch 4。同分取高 SR，然后优先较早步数和预登记组序。
2. 从同一父断点重做三组 320 步的对照，继承首轮优胜方法。`tour` 在第一个更新前和此后每 96 个更新前清空训练记忆，模拟冷启动。`anneal` 在前 240 步线性衰减蒸馏系数到零。`refresh` 同时使用这两项。96 步指全局的小批更新次数，不能据此认定已复现真实连续行程。
3. 在八个同预算结果中按同一规则选择一组，从它自己的完整断点延长至新增 1,024 和 2,048 步。每个候选都在相同的 2,890 条开发指令上评测。[独立审计](fork_audit.py)只读配对轨迹，分别统计整体、复杂岔路、长句复杂岔路和其他指令。小组统计不用于换模型。
4. 从十个候选中只考虑开发集 SR 不低于父模型且 SR + SPL 严格更高的模型。若无合适候选，保留父权重，记录 `retained.json`，不消耗新的正式测试。否则以同一规则锁定唯一 `selection.json`，待上一轮正式评测释放资源后按 627、628、629 三种顺序各跑 3 个 Validation 和 8 个 Test。三次为同一权重换序。沿用[论文分项](../../../../results/20261224-gsa-route-transformer/paper.json)八项等权 SR 与 SPL 同时超过 63.525% 和 58.5125% 的判据。正式评测只用于报告，绝不参与选模。

## 复现

使用[父实验](../ablation/README.md)已验证的 WSL 环境。REPO 为仓库绝对路径，RUNTIME 为原 B/16 运行目录，ORIGINAL 为含 40k 断点的实验目录，PARENT 为含组合组及评测调度状态的上一轮目录，RUN 为新的绝对路径。创建 RUN 后，预留 10 份完整断点和评测文件的空间。每次启动训练与保存前均检查 WSL 及其宿主分区，不清理历史文件。

```bash
set -eu
T="$REPO/experiments/gsa-route-transformer/training"
mkdir "$RUN"
mkdir "$RUN/code" "$RUN/logs" "$RUN/runs"
cp "$T"/{refit,eval_fixed,pipeline}.py "$RUN/code/"
cp "$T"/ablation/{continue_train,train_arms,tour_train,teacher,audit_ablation}.py "$RUN/code/"
cp "$T"/forks/*.py "$RUN/code/"
cp "$PARENT/paper.json" "$RUN/"
cd "$RUNTIME"
source activate.sh
(cd "$RUN/code" && python -B -m unittest test_fork_plan test_fork_sampler test_fork_signals)
python -u "$RUN/code/fork_batch.py" "$RUN" "$ORIGINAL" "$PARENT"
python -u "$RUN/code/fork_study.py" "$RUN" "$ORIGINAL" "$PARENT"
python -B "$RUN/code/fork_audit.py" "$RUN" "$PARENT" "$RUNTIME/datasets/R2R"
```

实际运行时，第一轮启动、生成 `plan.json`、`queue-source.json` 和 `status.json` 后，另开已激活的 WSL 会话执行第二条编排命令。剩余显存不足时延后评分。审计命令加 `--watch` 可持续检查完成的开发轨迹。初始臂中断后禁止覆盖，延长训练严格使用前一份完整断点及其哈希，评分使用原有分片继续。源码、训练资产与评测身份由 `plan.json`、`runs/*/config.json`、`queue-source.json` 和 `eval-source.json` 校验，访问账本为 `access.jsonl`。
