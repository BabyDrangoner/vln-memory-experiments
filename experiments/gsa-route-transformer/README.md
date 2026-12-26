# GSA-R2R · GR-DUET B16 + Route Transformer

[后续训练和消融](training/README.md) · [三顺序结果](../../results/20261225-gsa-training/README.md) · [历史 627 结果与论文对照](../../results/20261224-gsa-route-transformer/README.md) · [训练配置](../../results/20261224-gsa-route-transformer/config.json) · [源码映射和校验值](sources.json) · [Mac 本机训练](local/README.md) · [RTX 4060 训练加速](cuda/README.md)

本页记录最初的冻结编码器实验，在 GSA-R2R 上单独训练动作策略。沿用 Memoir 发布的 GR-DUET 编码器和 CLIP ViT-B/16 特征。冻结 177,927,170 个编码参数，从随机初始化训练 1,864,129 个决策参数。未加载 H14 权重、IR2R 下游权重或 Memoir 世界模型。

- [编码器](src/gr.py) 加载词嵌入、语言编码器、全景嵌入和全局、局部图编码模块。[批量前向](src/batch.py) 由当前可见的观测构造状态。[图编码](src/evaluate.py) 使用 GR-DUET 节点类型嵌入。
- [Route Transformer](../route-transformer/src/model.py) 为 STOP 和每个合法目的地构造查询，读取上下文并比较动作，共享打分层。[全景记忆](../h14-memory/planner.py) 在同一个场景内跨指令保留已访问视点，读取已存全景时机器人可以不移动。[终点解码](../route-transformer/lab/terminal.py) 只使用已观测图。
- [训练](src/train_gsa_rt.py) 交替使用 14,039 条训练指令与 1,069,620 条 PREVALENT 增强指令。每次优化包含 4 条教师轨迹和 4 条策略采样轨迹，损失权重分别为 0.2 和 1。学习率 1e-5，特征 dropout 0.4，共 40,000 步。
- [评测](src/suite.py) 在 Validation Residential Basic 上用 seed 627 比较 16k、28k、40k，以 SR + SPL 最高者为准，同分取较早的权重。固定模型后对 3 个验证组、8 个测试组分别按 627、628、629 排列场景内指令。每次并行至多 4 个场景。三种顺序共用一次训练的权重。

## 复现环境

在 Linux / WSL 的独立工作目录运行。原环境使用 Python 3.11.16、PyTorch 2.5.1+cu121、Transformers 4.44.2、NumPy 1.26.4、NetworkX 3.6.1、h5py 3.16.0、ijson 3.6.0、gym 0.26.2、dtw-python 1.5.3、jsonlines、einops 和 requests。需要兼容的 CUDA GPU 及可导入的 MatterSim。保留 Python 断言。以下命令从仓库根目录执行。

```bash
set -euo pipefail
rt="$PWD/experiments/gsa-route-transformer"
python "$rt/release.py" verify
python "$rt/test_release.py"
```

设置以下环境变量。

| 变量 | 输入 |
|---|---|
| `GSA_RUN` | 尚未创建的绝对路径，放置独立运行副本和输出 |
| `GRAPH_UTILS` | [ScaleVLN 固定版本](https://github.com/wz0919/ScaleVLN/tree/3bdff0da2216066cade2e7923c4ad0b5c36d6592) 的 `VLN-DUET/map_nav_src/models/graph_utils.py`，只复用图运算 |
| `R2R_DATA` | 可选。[Memoir 固定版本](https://huggingface.co/datasets/xyz9911/Memoir/tree/4fb5ed6685645065b5cf637b6b2239183471c856) 对应的 R2R 目录，内含 `annotations`、`connectivity_full`、`features` 和 `pretrained` |

有本地数据时，组装工具只链接清单中的文件。若没有数据，先不设置 `R2R_DATA`，由下载脚本获取标注、图、预训练权重和完整特征。预检会核验所有输入文件的 SHA-256，并拒绝标注目录下的 `._*.json` 隐藏文件和额外的 HDF5 文件。

```bash
if [[ -n "${R2R_DATA:-}" ]]; then
  python "$rt/release.py" assemble --output "$GSA_RUN" \
    --graph-utils "$GRAPH_UTILS" --data-root "$R2R_DATA"
else
  python "$rt/release.py" assemble --output "$GSA_RUN" --graph-utils "$GRAPH_UTILS"
  python "$GSA_RUN/src/data.py"
  python "$GSA_RUN/src/assets.py"
  python "$rt/release.py" verify --run "$GSA_RUN"
fi

cd "$GSA_RUN"
export PYTHONPATH="$PWD/src:$PWD/scale:$PWD/Memoir${PYTHONPATH:+:$PYTHONPATH}"
export MEMOIR_DATASETS="$PWD/datasets" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import MatterSim, suite, torch; print(torch.cuda.get_device_name(0), suite.CHECKS)'
python -u src/geometry.py
python -u src/prepare_train.py
python -u src/sanity.py
```

[几何缓存](src/geometry.py) 通过 MatterSim 重建邻接关系，训练时仅在观测相应视点后使用。[训练缓存](src/prepare_train.py) 只处理训练标注。评测通过 [MatterSim 闭环交互](src/fast_val.py) 记录物理路径，[评分器](../../nav_src/envs/r2r/gsa_env.py) 以终点误差严格小于 3 米为成功标准。

## 新训练与评测

```bash
python -u src/train_gsa_rt.py --seed 627 --out runs/b16-627 --end 40000
python -u src/check_val.py
python -u src/suite.py
```

`check_val.py` 用 32 条训练指令核对批量和逐条推理结果。选模与报告由 `suite.py` 完成，结果写到运行目录的 `results/summary.json`。若评测中断，确认原进程已退出，在同一目录再次运行 `python -u src/suite.py`。保留已有的分组身份、路径分块及候选权重，恢复时会校验分块的 SHA-256 并重建未完成的场景记忆。

## 只读核对断点

在已完成组装并准备好训练缓存的运行目录中，用 [check_resume.py](check_resume.py) 加载可信的完整断点。它核对参数、AdamW 状态、两路采样顺序、随机数状态与训练步数，不执行优化。以下 SHA-256 仅对应本次归档权重。复现新训练时应改用新实验已核验的摘要。

```bash
python "$rt/check_resume.py" runs/b16-627/iter-40000.pt \
  --sha256 45e725d7c110dc0d764f01d97a780dafb9368e1f5cbe15a8289ef38731a830ad
```

## 训练中断时严格恢复

完整断点包含策略、AdamW、两路样本排列及游标、Python、NumPy 和 PyTorch 的 CPU / CUDA 随机数状态。恢复前保留备份，确保原训练进程已结束。仅加载自己核验过的可信断点。在同一环境和运行目录使用以下命令，避免重复执行新训练命令。

```bash
set -euo pipefail
out=runs/b16-627
read -r file sha < <(python - <<'PY'
import json
from pathlib import Path
d = Path('runs/b16-627')
record = json.loads((d / 'latest.json').read_bytes())
assert record['file'] == f"iter-{record['step']:05d}.pt"
assert record == json.loads((d / record['file']).with_suffix('.json').read_bytes())
assert record['step'] < 40000
print(record['file'], record['sha256'])
PY
)
python -u src/train_gsa_rt.py --seed 627 --out "$out" --end 40000 \
  --resume "$out/$file" --sha "$sha"
```

恢复会核验文件摘要与完整配置。若中断发生在保存间隔内，旧日志可能含有断点以后的步数，统计时应保留原记录并区分重跑区间。历史实验第 12,000 步从 T4 迁移至 RTX 4060，只有设备名字段变更，原始和迁移后的断点摘要见[迁移记录](../../results/20261224-gsa-route-transformer/migration.json)。跨设备训练可能产生不同数值。该仓库不含数据集或权重。
