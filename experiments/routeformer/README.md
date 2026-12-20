# RouteFormer · 三层双路线解码器

[验证与配对比较](../../results/20261219-routeformer/README.md) · [训练曲线与消融](../../results/20261219-routeformer/training.md) · [矢量图](figure/routeformer.pdf) · [制图源码](figure/README.md)

当 H14 的前两条移动路线指向不同岔路时，RouteFormer 可以用两侧的历史全景比较路线。推理共享冻结的 H14 编码器，保留 V2 停点策略。2026-12-19 在 RTX 4060 Laptop 上完成的单种子验证得到 82.55% SR 和 78.25% SPL。

![冻结的 H14 编码器以蓝色表示，可训练的路线解码器与预测头以绿色表示，无参数操作为灰色](figure/routeformer.png)

## 从观测到动作

1. [policy.py](policy.py) 复用 H14 的导航图、候选和跨指令记忆。每个 tour 持有独立的历史全景。虚拟查询不计作物理移动，遇到未知点或最终提交停点时，按已知图行走并计入中间经过的所有视点。原有 V2 GoalField 负责最终停点。
2. H14 首选为移动、前两条移动路径首跳不同、两锚点的全景均来自更早的指令且分差小于 4 时，才调用解码器。每条指令最多调用两次，改选一次后停用。其余移动直接遵循 H14。
3. [features.py](features.py) 沿已观测有向边，从每个锚点分别搜索三跳。排除当前查询点、另一锚点、未拍照节点和本条指令新增的全景。合并两侧邻域，复用 H14 的 36 方向全景编码、语言编码及带图距离偏置的全局编码。仅缓存与语言无关的全景向量。原有姿态缓存的前向计数未包含此处额外的编码开销。
4. [route.py](route.py) 用锚点表征、首个语言 token 和 18 维几何及决策特征生成两个路线 token。三层解码器的宽度是 256，每层有四个注意力头，依次执行语言交叉注意力、带掩码的记忆交叉注意力、两条路线间的自注意力和前馈网络。每个子层带预归一化与残差。第 1、2、3 层分别能直接读到锚点外 1、2、3 跳，另有可学习空节点。图编码器已联合编码两侧节点，路线间也能交换信息，因此跳数只约束该层的直接读取。首跳夹角余弦、图距离和三种范围的 Jaccard 重叠率构成自注意力的关系偏置。
5. 共享输出头给每条路线产生成功 logit 和效率 logit。成功 logit 加上可学习正系数乘中心化的 H14 原始分数，再用 sigmoid 得到 p。预测 SPL 等于 p 乘以效率 logit 的 sigmoid。按 p + 0.15 × 预测 SPL 选路，平分时选 A。成败差异头只贡献训练损失。整个决策无需 Memoir 教师、第二套视觉语言主干或在线试走两条路径。

## 离线核对

从仓库根目录运行。第一条仅使用 Python 3.11 标准库，校验训练源文件、冻结配置、评测程序、逐 tour 指标和配对变化。第二条使用 PyTorch 和 NumPy，检查路线互换、补齐、掩码和三层邻域。两者都不需要 GPU、权重或导航数据。

~~~sh
python experiments/routeformer/release.py verify
python -B experiments/routeformer/test_route.py -v
~~~

## 组装冻结模型

[基础环境](../h14-memory/README.md)提供 H14、视觉特征、MatterSim 和数据说明。另需同一目录中的 V2 停点权重 head.pt 和第 13 轮的路线权重 deploy.pt。[部署清单](../../results/20261219-routeformer/bundle-digests.json)记录两个文件的 SHA-256。组装命令会校验权重，复制[共享组件](../h14-counter/core/)、本版模型和评测脚本到新目录。该命令不会启动验证。

~~~sh
python experiments/routeformer/release.py assemble --heads "$ROUTEFORMER_HEADS" --output runs/routeformer-frozen
~~~

[冻结的评测入口](formal/evaluate.py)依赖 H14 运行环境和对应的研究登记。原实验编号已核销。这里保留的[运行身份](formal/identity.json)用于复核。

## 训练与闭环复核

- [prepare.py](prepare.py) 顺序重放早前的 H14 V2 反事实采集记录。每个岔路仅使用当时已经采集的输入，A 是原生续走，B 是从同一前缀改走另一条路的续走。两者最终的成功和 SPL 仅作监督。特征先量化为 FP16，路线训练和部署均以 FP32 计算。
- [fit.py](fit.py) 使用五个 train_fit 面板。目标按成功、SPL、两路线效用差、不同成败对的排序、是否成败不同、同成败对的 H14 先验 KL 加权。权重依次为 1、0.65、0.4、0.25、0.25、0.2。选模只看 train_dev discovery 原生前缀的首次切换回放，先比成功数、再比 SPL，再偏好更少的切换和较早的轮次。冻结后才在 confirm 上统计。回放不能重现后一条指令受到的记忆变化。
- [drive.py](drive.py) 使用同一部署包从 tour 起点闭环行走。[audit_dev.py](audit_dev.py) 对齐两个面板的逐条结果。开发集复用基座可能见过的训练场景，适合调试新增解码器。
- 运行环境和版本见 [revision.json](revision.json) 与实验记录里的训练清单。依赖同机器上已有的 ScaleVLN H14、MatterSim、IR2R 标注及图、视觉特征和 h14-counter-20261213/collect1 归档。脚本依赖已配置的 WSL 环境，无法只用本目录从零启动。

在新的 WSL 实验目录中放置本目录的训练脚本、revision.json 和 go.sh。每次用新的输出名。下列命令以 bash 为例。

~~~sh
bash go.sh prepare.py --out /dev/shm/routeformer-20261219-v1
bash go.sh fit.py --data /dev/shm/routeformer-20261219-v1 --out trained
~~~

完整训练状态 state.pt 包含模型、AdamW、进度、历史、随机数状态、训练配置、源文件与输入 SHA。严格续训需要从本地归档恢复七份原始输入和完整训练状态。以下命令仅适用于原始训练计划和对应的状态文件。

~~~sh
bash go.sh fit.py --data /dev/shm/routeformer-20261219-v1 --out continued \
  --resume trained/state.pt \
  --resume-sha256 62f39352b88b10dae06c9ff68e3b1992b404346c900f4a608842bacd3dcbf093
~~~

[package.py](package.py) 在 Mac 上通过 pack 组装模型，校验当前训练源文件与 fit1 的哈希，复用旧 collect1/core 中的 head.pt、goal.py、signals.py、forks.py 和 V2 配置。部署目录需包含 model 子目录以及 drive.py、go.sh、revision.json。闭环命令为下列两条。

~~~sh
bash go.sh drive.py discovery discovery 0 6 0
bash go.sh drive.py confirm confirm 0 6 0
~~~

取回两组输出后，用 [package.py](package.py) 的 summarize 和 [audit_dev.py](audit_dev.py) 比较闭环结果。

## 原始研究工作区

[登记与核验脚本](formal/experiment.py)和[配对汇总脚本](summarize.py)按原工作区路径归档，依赖原 scripts/routeformer_20261219 目录、旧实验的核验工具、研究协议、访问账本与本地逐条轨迹。这里保留原文件和运行路径以便对照冻结记录。仓库内的离线核对请使用 [release.py](release.py)。模型权重、训练输入、完整账本和原始导航轨迹留在实验环境。
