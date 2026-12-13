# H14 成对岔路预演

[完整结果](../../results/20261213-h14-counter/README.md) · [架构、训练与消融](../../results/20261213-h14-counter/method.md) · [离线回放](../../results/20261213-h14-counter/cases.html) · [定版文件哈希](release.json)

这次实验沿用[单 H14 记忆执行器](../h14-memory/README.md)，在提交 MOVE 前复制两份导航图，在同一组已拍全景上分别继续推理。比较头只接收当时已有的证据，每条指令最多允许改选一次。V2 目标分布头负责最后的站位。两份配置均为 IR2R val_unseen、batch 8、seed 0。

| 配置 | 视点对应信息 | 成功数 | SR | SPL |
|---|---|---:|---:|---:|
| [factored](configs/factored.json) | 显式交换和互证 | 1,955 / 2,349 | 83.23% | 79.07% |
| [unlinked](configs/unlinked.json) | 去掉显式交换和部分互证特征 | 1,950 / 2,349 | 83.01% | 78.84% |

## 在 CPU 上核对发布内容

在 Memoir 仓库根目录运行。第一条命令仅需 Python 3.11 标准库，第二条需要 NumPy 和 PyTorch。核对过程不会启动模拟器或读取验证数据。

```bash
E=experiments/h14-counter
python "$E/run.py" verify
python "$E/test_forks.py"
```

核对范围包含训练入口生成的文件、两个推理方案、共享 H14 运行时代码、定版配置、各房屋成功数及 SPL 差值。测试覆盖候选互换对称性、序列补齐、未知照片边界及岔路触发。原始权重与完整轨迹需由实验端另行提供，摘要校验不能代替重新评测。

## 核心实现

- [候选与触发条件](core/forks.py)、[复制分支并采集结局](core/policy.py)、[训练输入截断](net/data.py)
- [共享序列特征](net/paired.py)、[成败分解与两路互证](net/factor.py)、[训练循环](net/train.py)、[第二轮训练程序生成器](assemble.py)
- [在线政策](deploy/policy.py)、[只读预演与提交条件](deploy/decision.py)、[V2 停点头](core/goal.py)
- [固定历史消融](routes.py)、[真实动作及预演核验](proof.py)、[报告汇总](report.py)

`assemble.py` 将第一轮的共同输入定义和第二轮模块组合为训练时的 `paired.py`。推理包使用相同字节的 `memoir_forknet.py`，避免同名模块冲突。完整训练、推理及权重身份可分别在 [training.json](../../results/20261213-h14-counter/training.json) 和 [release.json](release.json) 中核对。

## 运行冻结模型

首先按[基础环境说明](../h14-memory/README.md)准备 H14 权重、特征、上游模型源码、Memoir、MatterSim 和数据。还需要两个外部文件。V2 目标头 `head.pt` 在两版间共享，各自的 `branch.pt` 来自对应的岔路头。两者均检查 SHA-256。代码仓库不分发这些权重。

以下命令使用 Bash。变量 `V2_HEAD`、`FORK_HEAD` 指向两个小头。先检查定版身份，只需要两个小头及安装好 NumPy 和 PyTorch 的 Python 环境。

```bash
E=experiments/h14-counter
heads=(--kind factored --goal-head "$V2_HEAD" --branch-head "$FORK_HEAD")
python "$E/run.py" evaluate "${heads[@]}" --identity-only
```

开发组只取每栋房屋的第一个完整训练 tour。房屋编号及划分见 [scans.json](configs/scans.json)。下列命令会将输出写入新目录下的 discovery 和 confirm 子目录。

```bash
assets=(--datasets "$MEMOIR_DATASETS" --models "$SCALEVLN_MODELS"
        --weights "$H14_WEIGHTS" --features "$H14_FEATURES")
for group in discovery confirm; do
  python "$E/run.py" dev "${assets[@]}" "${heads[@]}" --group "$group" --output runs/check2
done
```

独立运行简化版时，同时将 `--kind` 改为 `unlinked`，更换岔路头文件并使用新的输出目录。完整验证必须先按项目实验协议取得新登记回执。输出目录的末级名称要与回执 ID 相同。

```bash
python "$E/run.py" evaluate "${assets[@]}" "${heads[@]}" \
  --receipt "$NEW_RECEIPT" --output "runs/$NEW_ACCESS_ID"
```

[原始评测入口](evaluate.py)与[基础调度器](runtime/ir2r.py)按定版布局在临时目录中组合，保留源码哈希和回执校验。原控制机的 SSH、账户、个人路径及完整访问账本由实验端保管。

## 重新采集和训练

在有 CUDA 的机器上运行。训练仅使用 train_fit，阈值来自 train_dev 的 discovery 组。每对分支从同一前缀出发，先完整执行，再计算监督目标。普通和通道丢弃增强的采集配置见 [run.py](run.py) 中的 GROUPS。训练和评估都使用新目录。

```bash
mkdir -p runs
for group in clean hard mid natural more discovery confirm; do
  python "$E/run.py" collect "${assets[@]}" --goal-head "$V2_HEAD" \
    --group "$group" --output runs/collect1
done
python "$E/assemble.py" runs/train2
bash runs/train2/go.sh train.py ../collect1 clean hard mid natural more
python "$E/ablate.py" runs/train2 discovery
python "$E/ablate.py" runs/train2 confirm
```

训练输出在 `runs/train2/out/<kind>/`，包含推理权重、完整训练状态和日志。重新训练可能得到不同权重，不能拿新权重套用旧验证身份。发布版的 collect.py 和 drive.py 通过 H14_LAB 定位实验目录。原始与发布脚本的 SHA-256 均列在 release.json 中。发布入口提供临时路径映射和开发集所需的[评分辅助函数](runtime/physical_cpu.py)。原始机器上的额外复算脚本依赖本地归档的轨迹和历史实验，`proof.py`、`report.py`、`cases.py` 等保留这些归档的相对目录约定。
