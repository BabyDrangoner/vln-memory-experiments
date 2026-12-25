# GSA-R2R 训练对照

[正式结果与开发集消融](../../../results/20261225-gsa-training/README.md) · [训练配置](../../../results/20261225-gsa-training/opt/config.json) · [只读复核](../../../results/20261225-gsa-training/verify.py)

## 实验顺序

1. 本页的 **adapt** 重新划分训练场景并微调编码器。[原始冻结版](../README.md) 单独保留。
2. [combined](ablation/README.md) 以 adapt 为起点，比较蒸馏、记忆纠正和分阶段解冻。
3. [anneal](forks/README.md) 从 combined 继续，比较岔路重采样、困难动作排序、一次早停纠正、记忆重置、蒸馏衰减。
4. 固定 anneal 后，[学习率与记忆](preserve/README.md)、[停止排序](arrival/README.md)、[停止监督比例](balance/README.md)、[父策略蒸馏](anchor/README.md)、[轨迹内排序](stoprank/README.md)、[教师扰动](clean/README.md)、[按路线分组](scope/README.md)、[近目标软标签](nearstop/README.md)和[半量标签](halfstop/README.md)只产生开发集结果。[farstop](farstop/README.md) 仅有预注册计划与代码。

## 公开代码与运行归档

前三级保留实际训练与评测源码。后续消融同时提供生成器和生成后的 Python 文件，便于直接查看各组真实训练逻辑。部分脚本依赖同一实验的完整父断点、原始清单、运行目录及相同的 WSL 挂载。公开结果包含摘要和计数，无法替代这些文件。缺少祖先状态时不要绕过校验或从头续训。不同组有同名核验脚本，按各组文档在独立目录组装。

后续消融的公开存储检查从环境读取经独立核验的 G 盘 ext4 卷 UUID（`GSA_VOLUME_UUID`）、WSL 根分区文件系统 ID（`GSA_ROOT_FSID`，可用 0x 十六进制）及 E 盘 VHDX 的 inode（`GSA_VHD_INODE`）。原始私有路径改用当前用户主目录。磁盘缺失、身份不符或空间不足时仍拒绝写入。[六处文件的版本摘要](../../../results/20261225-gsa-training/storage-sources.json)区分运行原稿与公开版。生成器只接受原始归档，不能直接用公开摘要重建私有运行目录。

## 离线检查

从仓库根目录运行。训练单元测试使用 Python 3.11、PyTorch 和 NumPy，不读取正式数据或调用 GPU。

```bash
python3.11 results/20261225-gsa-training/verify.py
cd experiments/gsa-route-transformer/training
export PYTHONPATH="$(find "$PWD" -maxdepth 1 -type d | paste -sd ':' -)"
python3.11 -B -m unittest $(find . -name 'test_*.py' -exec basename {} .py \; | sort)
```

## 编码器微调

本轮以 [bb09984](https://github.com/BabyDrangoner/vln-memory-experiments/commit/bb099841033f898f8144a281d6803055515a12a1) 为起点，只改训练。GR-DUET 的五个编码模块、CLIP B/16 预提取特征、[Route Transformer](../../route-transformer/src/model.py)、[记忆查询与实际移动](../src/fast_val.py)、COVER 停点、15 步上限、batch 4 和指标实现均保持原样。推理仍然没有原 SAP 头、外部教师或第二个模型。

## 训练设计

- [划分清单](../../route-transformer/src/roster.json) 中 train_fit 的 49 个场景提供 11,149 条 R2R 指令和 912,876 条增强指令。两种数据都按场景过滤，交替取样。另 12 个场景的 2,890 条指令用于开发。这些场景可能出现在公开预训练中。本轮不继承用过全部 61 个场景的旧 40k 策略。
- 共享 256 步预热，只训练 1,864,129 个决策参数。两个分支从同一个完整断点继续到 512 步，共用抽样排列与随机数起点。对照组继续冻结编码器，微调组开放全局和局部图文编码器及语言末三层，开放的模块启用训练模式。词嵌入和全景编码始终固定。
- 微调组共有 98,842,563 个可训练参数。AdamW 的决策层、图文层、语言层峰值学习率分别为 1.6e-4、1e-5、4e-6。每组开启后线性预热 96 步，再余弦衰减到峰值的 10%。全局梯度范数上限 40，权重衰减 0.01，视觉特征 dropout 0.4。
- 每步包含 4 条专家轨迹和 4 条模型采样轨迹。使用和原策略相同的参考路径及最短路纠正标签。交叉熵按轨迹求和后除以 4，教师项权重在前 2,000 步从 1 线性降到 0.2，采样项权重为 1。全景固定，逐步反传图文梯度，文本梯度累积后只通过语言编码器反传一次。
- 512 步两组均跑相同的 192 条短测，每个开发场景 16 条。短测不参与选模。微调组在 2k、8k、16k、28k、40k 跑完整开发集。按 SR + SPL 最高选模，同分选较早一步。冻结组只用于检验早期微调的效果。

## 评测与判定

先锁定唯一候选的 SHA-256，再分别用 627、628、629 三种指令排列评测 3 组 Validation 和 8 组 Test。三种顺序使用同一份训练权重。各组按顺序取均值，主比较对八组等权。按照 [Memoir 主表](https://arxiv.org/pdf/2510.08553#page=9) 和[附录五个用户分项](https://arxiv.org/pdf/2510.08553#page=21)的已发表数值计算，八组平均 SR 为 63.525%，SPL 为 58.5125%。两个指标都高于该参考才算均值超过。逐项对照另外保留，避免把平均提升误读为每项都提升。论文中的三次运行和本实验同权重换序不完全等价。

## 运行

使用 Python 3.11 和[原实验环境](../README.md)。需要已组装的原始 B16 运行目录及其 `runs/b16-627/config.json`、`fit`、`geom`、`src/roster.json`。原始资产和运行源码必须通过 [refit.py](refit.py) 的摘要检查。原训练 checkpoint 不作为输入。将本目录复制到新的 WSL 实验目录并将[论文数据](../../../results/20261224-gsa-route-transformer/paper.json)放在该目录。进入原始运行环境后设置 `STUDY` 为新目录的绝对路径。

```bash
python "$STUDY/check_train.py"
bash "$STUDY/paired.sh" "$STUDY"
python "$STUDY/pipeline.py" "$STUDY"
```

[check_train.py](check_train.py) 只在临时目录验证训练、恢复和解冻梯度。配对完成后可在任意时刻运行 `pipeline.py`。若配对仍在运行，脚本等待两组完成。运行后在 `pair.json` 出现时可以用以下命令验证同源断点、抽样顺序与逐条配对成绩。

```bash
python "$STUDY/audit_pair.py" "$STUDY"
```

断点包含决策层和所有微调过的编码器权重、固定参数来源的校验值、AdamW 状态、学习率步数、数据排列及偏移和各随机数状态。固定参数按原始摘要加载。新断点不覆盖旧断点。中断后通过 `pipeline.py` 读取最后完整断点，匹配 SHA、源码、模型、数据和采样状态后续训。配对脚本仅用于首次启动。检查 `status.json`、`access.jsonl`、`development.json`、`selection.json` 与 `reports.json` 可区分正在训练、已选模和正式评测阶段。测试日志与报告中的评测单位均为一组指令及一种顺序。

仓库内的离线检查为 `python3.11 test_study.py`。它核对场景划分、关键前向源码、缺组拒绝逻辑和论文比较计算。
