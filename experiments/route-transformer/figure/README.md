# H14-Route Transformer 架构图

本图对应 BabyDrangoner/vln-memory-experiments 的 experiments/route-transformer，版本 8a9ae9462d2b006222413b127e39d4571d8f91bd。选用 selection.json 记录的 step-cover 配置，微调第 4 轮，权重 SHA-256 为 a61d75eaa8766da9f908269c1342373dc61e5893726b776286ca6408496bc713。

## 阅读图示

- **(a) 整体前向**。蓝色编码器在训练中冻结，绿色模块共有 1,864,129 个可训练参数。灰色操作没有可学习参数，记忆池内容仍随导航更新。机器人在每次行程中按视点保留实拍全景特征与已观测边。若查询命中，当前位置可以和查询视点不同。若未命中，先实际移动，再采集并写入。每条指令重新建立导航图及停点历史。单个线性层接收 576 维表征，对停止与全部合法前沿动作逐一打分。部署时不调用原 Global SAP、Local SAP、Dynamic Fusion 三个头。
- **(b) 三个注意力块**。全局块和局部块并行读取指令，动作块读取局部表征。每块包括交叉注意力、自注意力和前馈网络，采用前置层归一化与可学习缩放的残差连接。全局输入还包含 0.15 倍的几何投影。矩阵 A 将停止与直达动作按视点对应，远端动作汇总指向已访问邻居的方向。direct 表示是否直接匹配，count 是对应方向数。D 为候选间的图距离。动作块以 2A 为交叉注意力偏置，以 −min(D, 30)/12 为自注意力偏置。
- **训练虚线**。微调在训练轨迹上纠正偏离目标的动作，用 KL 散度与均方误差约束模型偏离原策略的程度。损失仅在训练时计算。
- **(c) 停点选择示例**。初始停点 A 由本条指令中各查询视点最近一次的停止概率决定。区域分布另由原始停止分数和末轮前沿分数合并后，以温度 2.5 归一化。候选停点必须已经拍摄、沿已观测有向边可达，并在初始停点的 3 米以内。计算邻域覆盖时使用已观测图的无向距离，严格小于 3 米。每多走 1 米扣 0.03，最优净增益超过 0.07 才更换停点。最终实际移动里程计入导航开销。图中 A、B、C 的概率为演示值，非评测轨迹。以 2 米为相邻点间距，A 覆盖 A、B，B 可额外覆盖 C，净增益为 0.24。该步骤不额外调用视觉编码器。

对应实现可查阅 [模型前向](https://github.com/BabyDrangoner/vln-memory-experiments/blob/8a9ae9462d2b006222413b127e39d4571d8f91bd/experiments/route-transformer/src/model.py)、[微调目标](https://github.com/BabyDrangoner/vln-memory-experiments/blob/8a9ae9462d2b006222413b127e39d4571d8f91bd/experiments/route-transformer/lab/fit.py) 和 [停点选择](https://github.com/BabyDrangoner/vln-memory-experiments/blob/8a9ae9462d2b006222413b127e39d4571d8f91bd/experiments/route-transformer/lab/terminal.py)。

## 编辑与编译

architecture.tex 为两种语言共用的 TikZ 图。用 \iN{英文}{中文} 修改文字。panorama.tex 是独立的全景矢量插图。page.tex 负责裁切画布与字体。figure.tex 包含双栏论文的英文插图和图注示例。

在当前目录使用 TeX Live 编译。中文依赖 xeCJK 和 Fandol 字体。如需导出 PNG，另需 pdftoppm。

~~~sh
pdflatex -halt-on-error route-transformer-en.tex
xelatex -halt-on-error route-transformer-zh.tex
pdftoppm -png -singlefile -scale-to 3600 route-transformer-en.pdf route-transformer-en
pdftoppm -png -singlefile -scale-to 3600 route-transformer-zh.pdf route-transformer-zh
~~~
