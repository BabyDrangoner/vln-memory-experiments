# 在 RTX 4060 上复现 GSA-R2R FarStop 训练加速

[测速与数值核对](../../../results/20261226-gsa-cuda/README.md) · [原始训练器](../training/farstop/farstop_trial.py) · [原始 Router](../../route-transformer/src/model.py)

这里复现 4060 已有的 FarStop 续训窗口。从 anneal 的累计第 41,856 步恢复，最多再走 320 步。只有 1,864,129 个 Router 参数更新。冻结的 GR-DUET 保持 BF16 autocast，Router 保持 FP32。每次更新包含 4 条教师轨迹与 4 条采样轨迹，交替读取原始和增强数据，最长 15 次决策。仅在 49 个 train_fit 场景内工作。

## 选用执行方式

| `--layout` | 保留的计算与改动 | 用途 |
|---|---|---|
| `native` | 直接调用原 FarStopTrial.advance | 基线，也是命令行默认值 |
| `script` | 冻结编码器维持动态尺寸，脚本化跨模态层，按轨迹合并损失与梯度，FP32 Router 用 CUDA Graph | 推荐测速与训练 |
| `policy-script` | 脚本化编码器和在线 Router 图回放，训练阶段按实际规模执行 | 补充实验，使用下文的补充提交 |
| `faithful-script` | 同样加速观测编码，使用原本的逐时刻计算图和损失归约 | 与 `native` 同时加 `--deterministic` 做严格复核 |
| `batch` | 只合并训练时的 Router、参考策略与损失计算 | 归因 |
| `cache` / `transfer` / `dynamic` | 在 batch 上分别加冻结权重缓存、合并拷贝与掩码复用、两项一起开 | 归因 |
| `policy` / `replay` | 在 dynamic 上回放在线 Router，或同时回放在线与训练 Router | 归因 |
| `kv` | 在 script 上额外缓存同一批活跃指令的 Key 和 Value，逐层区分两种编码器 | 归因 |
| `throughput` | 进一步对 BF16 编码器分档补齐并回放 | 速度探索，会改变采样路线 |

其他分档对照有 `packed`、`graph`、`split`、`cached-graph` 和 `cached-split`。`faithful` 保留原损失归约，只优化特征计算与投影缓存。`faithful-kv` 增加脚本化编码与指令投影缓存。部分路径的规约顺序和张量尺寸有差别，不能按权重哈希直接互换实验身份。

## 校验工作环境

需要已部署 4060 的 WSL 环境。代码依赖 [原训练档案](../training/README.md)、20261223 运行时中的 `activate.sh`、训练特征与几何缓存、20261224 的 opt 和 ablate、20261225 的 forks 与 farstop 目录。需先以只读方式挂载原训练镜像，使 `$X/activate.sh` 在 WSL 中可读。如果运行时已部署在其他目录，先指定 `GSA_RUNTIME`。原始输入保持只读。新目录、虚拟环境和检查点位于 Linux 文件系统。仓库不含这些权重、数据或虚拟环境。路径入口见 [runtime.sh](runtime.sh)。

主试验固定在下方的 REV。尺寸回放使用 `a4ba1c4ee3731d2aaf70aab54fa7ebe470798455`，最终权重的动作概率复核使用 `764efae7c7e953c58605c1453363f865435f157f`。复现 `policy-script` 补充实验时，换用 `cd0546609be218ae3cbb1f1370865132baf03f80` 并在新目录执行。

从工作树根目录运行下列 Bash 命令。用归档提交构建独立目录，保证报告和续跑使用相同的代码身份。

```bash
set -euo pipefail
REV=5921095b0d9787bc8e0e6a5264848ec39b9df2d6
RUN="$(mktemp -d "$HOME/projects/gsa-cuda-check.XXXXXXXX")"
SRC="$RUN/src"
mkdir "$SRC"
git archive "$REV:experiments/gsa-route-transformer/cuda" | tar -xf - -C "$SRC"
printf '%s\n' "$REV" > "$SRC/REVISION"
set +u
source "$SRC/runtime.sh"
python -B -m unittest discover -s "$SRC" -v
python -Bu "$SRC/bench.py" "$RUN/before" --steps 100 --layout native
python -Bu "$SRC/bench.py" "$RUN/after" --steps 100 --layout script
```

[bench.py](bench.py) 核对原程序清单、配置、父检查点、训练时钟和记忆时钟。每次运行单独创建目录，留存 `identity.json`、逐步 `steps.jsonl` 和带文件摘要的 `summary.json`。程序以进程锁排除同一用户的并发基准。显存从恢复完成后开始统计，首轮分配与图捕获计入计时。默认不写权重。

## 完整状态与续跑

写入 WSL 根文件系统前需要核实实际承载发行版的宿主卷，以及对应的 VHDX inode 和根文件系统 ID。先核对下方列出的发行版安装路径、镜像和挂载信息，沿用已登记的三个环境变量。不要把运行时检测到的未知卷直接登记成可信卷。

```bash
powershell.exe -NoProfile -Command 'Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss | Get-ItemProperty | Select-Object DistributionName,BasePath'
findmnt -T "$RUN"
df -B1 "$RUN" /mnt/e
stat -c '%i %n' /mnt/e/wsl/Ubuntu-24.04/ext4.vhdx
python -c 'import os;print(hex(os.statvfs("/").f_fsid))'
printenv GSA_HOST_VOLUME GSA_VHD_INODE GSA_ROOT_FSID
```

[restart.py](restart.py) 校验 Linux 目录余量、挂载和宿主盘余量。检查点沿用原有的分拆格式。冻结权重与冻结的优化器状态按 SHA-256 从只读父档案恢复。新增文件含 Router 参数、AdamW 状态、采样流、跨指令记忆、训练与调度时钟、统计和随机状态。写入后重组、逐项校验并保留摘要。迁移时必须一并保留父档案与同目录元数据。

```bash
python -Bu "$SRC/bench.py" "$RUN/prefix" --layout script --steps 32 --deterministic --save
CHECKPOINT="$RUN/prefix/step-00032.pt"
DIGEST=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$RUN/prefix/summary.json")
test "$DIGEST" = "$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)"
python -Bu "$SRC/bench.py" "$RUN/continued" --layout script --steps 64 --deterministic --save \
  --resume "$CHECKPOINT" --sha256 "$DIGEST"
```

`--steps` 是从 anneal 起算的目标，以上续跑新增 32 步。恢复时必须保留原代码、运行设置、父档案、配置文件、标记与数据身份。校验异常直接退出。复核工具只读取本实验生成、通过独立摘要检查的可信本地权重。

完整复现推荐版或原版的 320 步计时，在已确认存储身份的独立目录内执行以下命令。每个版本从相同的 anneal 检查点恢复。第一轮保存两份可恢复状态，其余轮次只记录计时和摘要。

```bash
python -Bu "$SRC/matrix.py" "$RUN/matrix" --round 1 --save-pair
python -Bu "$SRC/matrix.py" "$RUN/matrix" --round 2
python -Bu "$SRC/matrix.py" "$RUN/matrix" --round 3
```

如果只训练推荐版，在独立输出目录运行 `python -Bu "$SRC/bench.py" "$RUN/script320" --layout script --steps 320 --save`。保留原版逐时刻计算图的严格对照需要两次运行，分别使用 `--layout native --deterministic` 和 `--layout faithful-script --deterministic`。

## 重做性能分析

```bash
python -Bu "$SRC/bench.py" "$RUN/phase-native" --mode phases --layout native --steps 24
python -Bu "$SRC/bench.py" "$RUN/phase-script" --mode phases --layout script --steps 24
python -Bu "$SRC/parity.py" "$RUN/parity-script.json" --layout script --steps 100
# NSYS 可设成 nsys 二进制的绝对路径
bash "$SRC/trace.sh" "$RUN/trace" script 5
python "$SRC/analysis/nsys.py" "$RUN/trace"
```

- [probe_shapes.py](probe_shapes.py) 从原始训练的前 6 次更新采集一次 Router 输入、权重与损失的上游梯度。选用上述尺寸回放提交，在新目录内执行 `python -Bu "$SRC/probe_shapes.py" "$RUN/router-axes.json"`。六种尺寸设置各用两个独立进程，按正序和倒序各测一次。只在内存里传递同一份张量，不落盘保存训练样本。
- [profile_tools.py](profile_tools.py) 在模块进出时同步 CUDA，扣除子调用耗时。分段诊断自带额外同步。端到端速度只使用普通训练运行。
- [trace.sh](trace.sh) 在预热后单独抓取一次更新，按节点追踪 CUDA Graph。[Nsight Systems 参数](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [parity.py](parity.py) 固定原始特征、采样决策和训练梯度作为下一步的起点。比较同一输入下的候选掩码、特征、logits、首选动作、损失及梯度。
- [compare_actions.py](compare_actions.py) 用 320 步里出现过的 1,280 条教师轨迹对照两个最终策略。两次传入 `--snapshot FILE SHA256`，第一个是基线。关闭 dropout，以原编码器产生一次共同输入，只检查动作分布。
- [matrix.py](matrix.py) 用 `--round 1`、`--round 2`、`--round 3` 分别执行三个独立轮次。每轮对同一输出根目录下的新名称逐一运行，`--save-pair` 只为 320 步的两组生成检查点。输出根目录同样接受磁盘校验。报告采用首轮存盘，另外两轮只保留小型结果。
- [analysis/aggregate.py](analysis/aggregate.py) 在本机只读镜像上汇总本次试验。使用 Python 3.11、PyTorch 和 NumPy，参数依次为原始镜像目录和全新的汇总目录。它依赖本地未入库的原始日志、Nsight SQLite 与权重。

## 离线复核

从仓库根目录执行 `python3 experiments/gsa-route-transformer/cuda/analysis/check_release.py`。只用 Python 标准库即可从报告表格重算每轮步时、P95、状态吞吐量与配对关系，并检查交互报告的内嵌数据。完整的权重比对需要本地的原始检查点和可信摘要，见 [verify.py](verify.py)。
