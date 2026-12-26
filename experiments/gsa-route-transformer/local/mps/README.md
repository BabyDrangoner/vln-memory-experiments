# Mac 上按输入尺寸分档训练

[测试记录和逐步对照](../../../../results/20261226-gsa-mps-fix/README.md) · [早期瓶颈分析](../../../../results/20261226-gsa-mac-profile/README.md) · [原训练入口和数据准备](../README.md)

`train_mps.py` 只针对本机 FarStop 训练。两种模式都在 MPS 上运行冻结的 GR-DUET 编码器，沿用相同的 `Trial.advance` 轨迹采样、跨指令记忆、目标和优化器设置。训练数据仅来自 train_fit。

| 参数 | Router、固定参考策略、反向与 AdamW | 适用场景 |
|---|---|---|
| `--router-device cpu` | CPU | 推荐用于 M5 上的小批量训练 |
| `--router-device mps` | MPS | 需要训练参数驻留在 GPU 时使用，默认选项 |

两种模式的导航控制、动作采样和小型损失函数仍在 CPU 上运行。保持原始 CUDA、CPU 与普通 MPS 入口不变，新的分档入口只恢复自己生成的完整断点。

## 使用方法

按[上级目录的说明](../README.md)设置工作目录、数据路径和已组装的运行目录。从仓库根目录执行。新环境单独安装，已有的 2.5.1 环境也可运行分档代码，不能跨版本恢复。

```bash
set -euo pipefail
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
mps="$PWD/experiments/gsa-route-transformer/local/mps"
uv venv --python 3.11 "$WORK/venv-mps"
py="$WORK/venv-mps/bin/python"
uv pip install --python "$py" -r "$mps/requirements.txt"
args=("$mps/train_mps.py" --runtime "$WORK/runtime" --data "$DATA"
      --weights "$WEIGHTS" --features "$FEATURES" --candidates "$CANDIDATES"
      --seed 627 --limit 0 --router-device cpu --output "$WORK/packed-hybrid")
"$py" "${args[@]}" --steps 24
```

`--limit 0` 使用完整的两个训练采样池。未提供时每路各取 128 条合格指令用于冒烟。确认输出与本次运行的 SHA-256 匹配后，可以在原目录续训到累计第 100 步。

```bash
sha=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' \
      "$WORK/packed-hybrid/step-00000024/checkpoint.json")
"$py" "${args[@]}" --steps 100 --resume "$sha"
```

切换 Router 设备、改动分档参数或修改输入资产时，请在新目录启动。原 `local/train.py` 的断点仍使用原入口和原环境恢复。分档入口在原始配置的基础上，另记录优化代码版本、源码摘要、依赖清单摘要、分档参数和 Router 设备。恢复会检查配置信息、步骤和最新断点的 SHA-256。

## 实现要点

1. 每次导航前向使用原 `State.fill` 构造候选和观测，直接写入按尺寸向上取整的缓冲区。文本、全景、全局图节点、全局动作、局部动作分别以 80、40、32、24、16 为单位。候选超出档位时扩容，保留原始动作编号。历史宽度遵循原模型限制，训练图最大邻居数为 13，未超出 15 个有效方向的容量。
2. 图与 Router 都在 MPS 时保留 8 行，减少反向传播的形状变化。CPU 运行 Router 时，编码器根据剩余轨迹使用 2、4、6、8 行，CPU 只读取有效行。原始槽位决定历史写入与回读位置，已结束轨迹不能回到活动集合。
3. 只对原始有效批次的全景特征执行 dropout，之后再补齐，避免额外消耗随机数。每个无效行保留可用的注意力键，防止全掩码产生非有限值。训练标签、采样、损失和记忆写入只使用有效行。GPU Router 的输出在保留梯度连接的情况下裁回真实动作数。
4. 复用冻结编码器的全景模块、权重和计算顺序，直接使用观测掩码，避免按本步最大长度重新构造变长掩码。图映射包含完整的 15 步历史维度，未使用位置的映射权重为零。机器人看到的视点和指令语义不变。不同计算布局仍可能带来浮点舍入差异。
