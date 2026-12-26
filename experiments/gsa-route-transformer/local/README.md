# Mac 本机训练 GSA-R2R

[冒烟记录](../../../results/20261226-gsa-mac-smoke/README.md) · [FarStop 原实验](../training/farstop/README.md) · [M5 上的 CPU 与 MPS 性能分析](../../../results/20261226-gsa-mac-profile/README.md) · [MPS 分档训练与验证](mps/README.md) · [Mac 2,000 步训练报告](../../../results/20261226-gsa-mac-2000/README.md)

用真实的 B/16 全景、GR-DUET 和 Route Transformer 做闭环训练。只从 49 个 `train_fit` 场景采样，不调用开发集、Validation 或 Test。默认只跑两次更新，分别覆盖训练指令和 PREVALENT 增强指令。可以显式选择 CPU 或 Apple GPU 的 MPS 后端。

## 本机实验与原实验的边界

- 本机用发布的 GR-DUET 权重冻结 177,927,170 个参数。按 seed 初始化 Router 的 1,864,129 个参数，移除两个辅助读出头。把初始 Router 复制成固定参考策略，AdamW 从零开始，学习率固定为 1e-5。原 FarStop 从 anneal 第 41,856 步继承参数和训练状态。本机的参考策略尚未学会导航，只能用这个实验验证训练流程。
- 沿用原始 `batch.State`、观测编码、跨指令全景记忆、近终点 STOP 软标签、岔路排序、门控 KL 与 FarStop 损失。每步 4 条教师轨迹和 4 条策略轨迹，最长 15 个状态。每条轨迹对距终点至少 3 米且仍可移动的状态，选取 STOP 概率最高的一次施加额外监督。
- 训练几何由固定候选缓存和连通图重建，校验邻居、36 视角投影和角度，按 MatterSim 首次可见顺序排列。无需在 Mac 编译 MatterSim。运行时不读取历史模拟器 pickle，也不声称与 WSL 缓存逐字节相同。
- 编码器用 FP32 前向，保留原批处理输出的半精度往返转换。MPS 上用等价显式公式计算 Router 的 LayerNorm，避开 PyTorch 2.5 的非有限反向梯度。观测同步拷贝，小型动作掩码、损失和采样在 CPU 计算，梯度沿 logits 回传到 MPS。两种设备独立建目录，不跨设备恢复。

## 准备环境

在仓库根目录运行。需要 Python 3.11、Git 和 uv。运行目录放在仓库外，先设置以下路径。

| 环境变量 | 内容 |
|---|---|
| `WORK` | 本机独立工作目录 |
| `GRAPH_UTILS` | 原实验固定的 Scale-VLN `map_nav_src/models/graph_utils.py` |
| `DATA` | 含 `annotations/ESA_Dataset/Train/R2R_train_enc.json`、`annotations/R2R_prevalent_aug_train_enc.json` 及 `connectivity_full` 的 R2R 目录 |
| `FEATURES` | 原始 CLIP ViT-B/16 HDF5 或已核验、覆盖所有训练视点的 MP3D 子集 |
| `WEIGHTS` | 发布的 `grduet_tssm_dropout.pt` |
| `CANDIDATES` | 固定的 `scanvp_candview_relangles.json` |

依赖和文件摘要由 [requirements.txt](requirements.txt)、[数据校验](mac_data.py)、[几何校验](mac_geometry.py) 和 [发布清单](../sources.json) 约束。只需组装一次运行目录。无需把数据、密钥和权重放进 Git。

```bash
set -euo pipefail
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
gsa="$PWD/experiments/gsa-route-transformer"
local_dir="$gsa/local"
uv venv --python 3.11 "$WORK/venv"
py="$WORK/venv/bin/python"
uv pip install --python "$py" -r "$local_dir/requirements.txt"
"$py" "$gsa/release.py" assemble --graph-utils "$GRAPH_UTILS" --output "$WORK/runtime"
"$py" -m unittest discover -s "$local_dir"
```

## 训练与恢复对照

以下使用 Bash，接上面的变量。先用 `cpu` 验证，在新目录用 `mps` 可复测 Apple GPU。设置 `--limit 0` 会读取完整的 11,149 条原始指令与 912,876 条增强指令作为采样池。默认值 128 只使用每个来源的前 128 条合格指令。

```bash
device=cpu
run="$WORK/$device-split"
args=("$local_dir/train.py" --runtime "$WORK/runtime" --data "$DATA"
      --features "$FEATURES" --weights "$WEIGHTS" --candidates "$CANDIDATES"
      --device "$device" --limit 0 --seed 627)
"$py" "${args[@]}" --output "$run" --steps 2
```

确认上一步输出的 SHA-256 与本次要恢复的断点一致。下面的 `--steps 4` 表示累计到 4 步。最后两个命令独立执行连续训练，并逐项比对最终状态。

```bash
sha=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' \
      "$run/step-00000002/checkpoint.json")
"$py" "${args[@]}" --output "$run" --steps 4 --resume "$sha"
"$py" "${args[@]}" --output "$WORK/$device-continuous" --steps 4
"$py" "$local_dir/tools/compare.py" "$WORK/$device-continuous" "$run"
```

每个进程单独写入 `metrics-*.jsonl`。断点默认每 320 步及结束时保存，可用 `--save-every` 调整。每份全量采样池的早期断点约 32 MiB，记忆增长会增加体积。写入前检查剩余磁盘，低于 1 GiB 时拒绝继续写入。写完读回并校验，再整体发布到 `step-XXXXXXXX`。保留旧断点。

断点包含 Router、固定参考策略、AdamW、两路采样顺序和游标、全景记忆与所有用到的 RNG。冻结编码器从固定 SHA 的源文件重载。恢复时必须提供最新完整断点的 SHA，源码、运行环境、种子和数据身份必须一致。错误直接退出。新实验使用新目录，不能直接接续 CUDA 实验。
