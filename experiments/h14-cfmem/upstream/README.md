# H14-RCMA 的上游特征与地标头

这些脚本从 [H14 成对续跑](../../h14-counter/README.md) 生成 [路线比较器](../prepare.py) 所需的冻结输入。训练用 `clean hard natural mid more` 五组 `train_fit` 轨迹。`discovery` 和 `confirm` 属于 `train_dev`，只用于开发。此流程不访问正式验证集。

## 运行布局

在独立的 WSL 环境中准备 CUDA、PyTorch、MatterSim、所需模型、全景特征和 R2R 训练标注。原运行使用 PyTorch 2.5.1+cu121。使用全新的运行根目录，保留旧归档。脚本按当前用户主目录定位下列输入。

- `~/runs/h14-counter-20261213/` 下需要七组 `collect1` 记录及 `train2/out/manifest.json`。采集与训练入口见上面的 H14 文档。
- 将 `H14_LAB` 指向 `~/runs/memoir-4060-target806-20261205`。按 [H14 运行时](../../h14-counter/run.py) 布置 `scalevln`、`scalevln/remembered-planning` 和 `gate-training/kit/Memoir`，包括 [physical_cpu.py](../../h14-counter/runtime/physical_cpu.py)。将 `MEMOIR_DATASETS` 指向 `~/projects/Memoir/datasets`。
- [world.py](../deploy/world.py) 定义 Memoir 的外部资产位置。`~/projects/Memoir` 对应原始源码 `be9a118`。提取 H14 状态时，模拟器从实验环境导入 Memoir，使用本仓库的 `vlnbert/vilmodel.py`。两份源码的 SHA 分别记录在 [训练摘要](../../../results/20261213-h14-cfmem/training.json) 的 `memoir.model` 与 `donor_file` 字段。

## 调用顺序

下表的运行目录相对 `~/runs/`，源码相对本目录。将每行列出的文件复制到对应的空目录，保留文件名，并放入同一份 [revision.json](../revision.json)。该文件记录原实验的四个基准提交，重跑时应记录自己的版本。各阶段在本行目录中执行，启用 Python 断言。

| 运行目录 | 源码 | 命令 | 产物 |
|---|---|---|---|
| `h14-future-20261213/query1` | `future/extract.py`、`../deploy/world.py` | `python extract.py trace clean hard natural mid more discovery confirm` | `trace/`，按已采集的历史预测观测 |
| `h14-graft-20261213/cache1` | `graft/extract.py`、`graft/graft.py` | `python extract.py all` | `cache/`，H14 候选隐状态 |
| `h14-crossmem-20261213/prep1` | `crossmem/prepare.py`、`../memory.py` | `python prepare.py` | `bank/`，与候选对齐的全景槽位 |
| `h14-landmark-20261213/labels1` | `landmark/targets.py` | `python targets.py` | `labels/`，单独保存参考路径监督 |
| `h14-landmark-20261213/fit2` | `landmark/study.py`、`landmark/targets.py`、`../cross.py`、`../memory.py` | `python study.py train` | `fit/`，冻结地标头及选择记录 |

检查 `fit/lock.json` 的选择与哈希，在同一 `fit2` 目录执行下列命令，生成确认记录与 `fit/complete.json`。

```bash
python study.py confirm "$(sha256sum fit/lock.json | cut -d' ' -f1)"
```

原实验选中 `next`、seed 417。后续 [prepare.py](../prepare.py) 会核对该选择、代码和权重身份，再供 [train.py](../train.py) 训练路线比较器。新训练的输出应单独冻结，不能沿用历史验证回执。仓库不含权重、运行缓存或原始轨迹。
