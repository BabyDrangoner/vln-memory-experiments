# H14-RCMA · 路线条件化记忆注意力

[Table II 三种子验证](../../results/20261214-nokey2-table2/README.md) · [单种子验证](../../results/20261214-h14-cfmem/README.md) · [训练与消融](../../results/20261213-h14-cfmem/README.md) · [模型配置](deploy/config.json) · [评测身份](release/identity.json)

H14-RCMA 在 [H14COUNTER](../h14-counter/README.md) 的岔路预演中加入路线条件化记忆注意力（Route-Conditioned Memory Attention）。每条路线用当前预演步的 GRU 隐状态查询本路线独有的历史全景，再与另一条路线对齐并比较。

原实验目录和逐种子数据中的 `nokey2` 对应 H14-RCMA。训练时使用地标头的先验分数。部署时将该分数移除，保留 TSSM 粗检索、共享键值、同视点偏置和空槽。训练权重沿用 `exclusive`、seed 417，推理配置为 [mode=nokey](deploy/policy.json)。

| 数据划分 | 成功数 | SR | SPL | 相对 H14COUNTER 的成功数变化 |
|---|---:|---:|---:|---:|
| train_dev，两个开发组闭环 | 934 / 963 | 96.99% | 94.82% | +1 |
| val_unseen，batch 8，seed 0 | 1,949 / 2,349 | 82.97% | 78.79% | −6 |

开发阶段检视回放后选定 H14-RCMA。上表的 val_unseen 结果来自首次单种子验证。后续 Table II 评测沿用同一组冻结权重，以 batch 4 在 val_seen 和 val_unseen 上分别运行评测种子 0、1、2。

## 快速核验

在本仓库根目录运行。第一条命令只依赖 Python 3.11 以上的标准库，核对训练源码、部署身份、配置与小型结果。第二条需要 PyTorch 和 NumPy，检查独有视点掩码、空槽恒等性、关闭先验、交换对称性等性质。两条命令均不需要数据集、GPU 或权重。

```bash
E=experiments/h14-cfmem
python "$E/release/run.py" verify
python "$E/test_cfmem.py"
```

## 代码入口

- [物理执行与记忆写入](deploy/policy.py)、[预演与改道判定](cmdeploy.py)、[世界模型](deploy/world.py)、[历史全景检索](memory.py)
- [独有槽与视点对应](evidence.py)、[共享键值注意力和联合结果预测](value.py)、[成对路线表示](paired.py)
- [训练](train.py)、[保持权重并移除旧先验](diagnostic.py)、[部署选择记录](deploy/selection.json)、[原始评测入口](release/evaluate.py)
- [便携入口](release/run.py) 在临时目录中组装冻结文件。未修改的分支筛选和停靠头复用 [H14COUNTER 的实现](../h14-counter/core)。[H14 运行时](../h14-memory/README.md) 的模型文件、训练环境和外部资产仍须单独准备。

## 运行冻结模型

外部目录 `NOKEY_HEADS` 需要包含 V2 停靠头 `head.pt`、地标头 `teacher.pt` 和路线比较器 `deploy.pt`。每个文件的 SHA-256 见 [validation.json](../../results/20261214-h14-cfmem/validation.json) 的 `model`。以下命令只在新的本地目录组装 16 个文件并核对哈希。请把临时模型目录放在仓库外。

```bash
python "$E/release/run.py" assemble --heads "$NOKEY_HEADS" --output "$HOME/runs/nokey2-audit/model"
```

以下命令在配置好 CUDA、MatterSim、Memoir 与 ScaleVLN 依赖的 Bash 环境运行。需要带 Git 历史的完整仓库。入口从原始提交 `ea7fb90` 取出用于资产校验的 `vilmodel.py`，模拟器加载当前仓库的运行时模块。两者的 SHA 在评测身份中分别列为 `source/` 与 `runtime/`。数据集根目录下应包含 `R2R`，并提供 ViT-B/16 全景特征。模型源码目录指向 ScaleVLN 的 `map_nav_src/models`。

```bash
inputs=(--heads "$NOKEY_HEADS" --datasets "$MEMOIR_DATASETS"
        --models "$SCALEVLN_MODELS" --weights "$H14_WEIGHTS"
        --features "$H14_FEATURES" --memoir-weights "$MEMOIR_WEIGHTS")
for group in discovery confirm; do
  python "$E/release/run.py" dev "${inputs[@]}" --group "$group" --output "runs/nokey2-dev/$group"
done
```

正式验证须先在实验端按协议取得新回执，输出目录末级名称与访问 ID 一致。评测入口校验代码、权重、配置和登记信息。已完成的访问 ID 不能复用。

```bash
python "$E/release/run.py" evaluate "${inputs[@]}" --receipt "$NEW_RECEIPT" --output "runs/$NEW_ACCESS_ID"
```

## 从完整归档复算

`ARCHIVE_ROOT` 是本地 `outputs` 目录，包含 H14COUNTER、H14FUTURE 和本次实验的原始正式验证归档。下面的命令重建原脚本的相对目录，调用 [compare.py](release/compare.py) 和 [audit.py](audit.py) 逐条核对物理路径、记忆来源、改道决定与配对结果，再与已发布的 [comparison.json](../../results/20261214-h14-cfmem/comparison.json) 比较。此操作只读归档。

```bash
python "$E/release/run.py" compare --archives "$ARCHIVE_ROOT"
```

## 数据和模型

- `data.py` 读取既有成对续跑，核对 A、B 在岔路前的证据相同。路线预演最多七步，只有当时已经采集的视点才能继续。途中未知全景、STOP 或决策预算耗尽会截断。训练标签和前向张量分开保存。
- `prepare.py` 把原 H14COUNTER 候选和上一版 Memoir 经验图对齐，核对指令、步号、候选、时钟、拍摄来源与 SHA。配对张量含两路 GRU 输入和两个候选的历史全景，训练脚本只载入五个 train_fit 面板。discovery 与 confirm 均为 train_dev，各 6 栋房屋，长期重复用于开发。
- `memory.py` 在实拍后写入，TSSM 对未来五个位置给出预测。每侧候选作为首张照片，另选最多五张四跳内的旧全景，排除本指令新拍和本指令已经查询的视点。Memoir 编码得到 768 维表示。`cross.py` 是上一版监督下一视点检索的冻结权重结构。
- `evidence.py` 把旧头的四个注意力头对空槽的对数优势和 32 维值保存下来，去掉动作先验。两侧共有、或对侧预演访问过的照片不参与独有视点读取。上游经验图编码和特征中心化仍具有共有场景上下文。对齐矩阵表示某一步的视点 ID 是否与某张照片相等。
- `value.py` 让每步 12 维 GRU 状态生成四组 8 维查询。注意力由步状态与照片值的缩放点积、旧检索对数优势以及视点相等的偏置 2 组成。独有槽为空时读出严格为零。读出经零初始化线性层写入预演状态。之后沿用 `paired.py` 的同视点消息交换，预测两路都失败、仅 A 成功、仅 B 成功和两路都成功，以及 SPL 差。原模型的有效参数为 6,450，新增 768。off 和 unlinked 保留未参与计算的新增参数以保持初始化一致。
- `direction.py` 固定旧成败分布的三种质量，即双失败、双成功和只有一条成功的概率。只在第三项内修正 B 对 A 的条件对数胜算，幅度上限为 1.5。默认仅 409 对成败不同的样本学习方向。soft 另使用接近三米成功边界的连续标签，比较 sigmoid(3−NE) 的差。新增可训练参数为 832。
- 策略分数为 P(仅 B 成功) − P(仅 A 成功) + 0.15 × 预测 ΔSPL。延续原门槛 0.01。两路第一步夹角不超过 90° 且 B 预演以 STOP 或 15 步上限结束，才允许改道。每条指令最多比较两次，首次切换后停止比较。门槛只用于决策，模型输出不视为经校准的概率。

## 原始训练与开发流程

先按[上游特征与地标头说明](upstream/README.md)准备冻结输入。下表记录历史 WSL 目录布局与启动顺序。原机的激活脚本和磁盘挂载位置写在 `go.sh` 中，其他环境应按实际情况配置。

4060 WSL 运行根目录为 `~/runs/h14-cfmem-20261213`。复现请使用新的空根目录，保留 `~/runs` 中的只读上游实验。每个子目录各自放入 `go.sh`、`revision.json` 和该次所需源码，代码清单见 [training.json](../../results/20261213-h14-cfmem/training.json)。每个训练目录使用独立配置和严格状态读回。本轮所有训练都从新模块初始化或指定冻结权重开始，没有中断续训。不得把失败目录作为新运行入口。

| 目录 | 命令 | 作用 |
|---|---|---|
| prep1 | `bash go.sh prepare.py` | 基于已有快照生成模型输入和独立标签 |
| fit1 | `bash go.sh train.py` | 独有、全部、关闭新读取、原简化模型各三种子 |
| live1 | `bash roll.sh exclusive` | 冻结 seed 417，在线重建记忆与路线 |
| shuffle1 | `bash roll.sh shuffle` | 相同初始权重，寻址后按视点哈希循环替换值 |
| fit3 | `bash go.sh refine.py` | 冻结各自 off 基座的方向修正，四组三种子 |
| `nokey2` | `bash nokey.sh` | 探索性闭环，复用 fit1 的部署权重，去掉旧检索优势 |
| fit4 | `bash go.sh retrain.py` | 三种子从训练阶段就去掉旧检索优势 |

原始闭环脚本依赖 H14COUNTER 实验目录中的原始控制器和驱动 SHA。运行已发布的模型可直接使用上方的便携入口。`diagnostic.py` 只接受原始 fit1 的冻结哈希。新训练请记录新的 SHA 和实验身份。

闭环还需 `live.py`、`cmdeploy.py`、`paired.py`、`value.py`、`memory.py`、`cross.py`、`evidence.py`，`nokey2` 目录另需 `diagnostic.py`。读回上一版的驱动和策略骨架前核对 SHA，运行前冻结组装后的文件。早期 fit2 输入遍历错误和 nokey1 组装时的路径类型错误均发生在实际训练或导航开始前，修正后另起目录，未用其结果。WSL 磁盘空间检查沿用 1.2 GB 下限。

本机分析在全新输出目录中依次执行 `replay.py discovery`、`replay.py confirm <discovery 输出的 SHA>`、`recheck.py`、`controls.py` 和 `diagnose.py`。第一次回放另记录 discovery 的阈值扫描，闭环始终采用预设固定门槛。每次使用一个指令的原历史，第一处改道后直接结算对应真实续跑。回放不能重建后续指令收到的不同记忆池。完整闭环由 `audit.py` 逐条检查拍摄时钟、历史来源、分支合法性、动作、物理路径、计费里程与成功结果。`cases.py` 汇总闭环成败发生变化的指令。分析脚本锁定本次归档 SHA，复现实验需使用自己新冻结的身份。
