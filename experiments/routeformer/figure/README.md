# RouteFormer 三层版本训练状态图

蓝色框代表冻结的 H14 语言、全景和多模态图编码器。绿色框代表有梯度更新的路线 token 生成器、三层 Transformer 和两个预测头。红色虚线箭头指向只在训练中使用的成对结果预测头。灰色框表示无可学习参数的记忆状态或操作，记忆内容仍可随导航更新。圆点、菱形和紫色共享节点沿用路线标记。

图中关系偏置的投影层可训练，计算几何关系和跳数掩码的规则固定。此图对应原三层模型，不包括后续六层版本的分阶段解冻。

![RouteFormer 训练状态图](routeformer.png)

[矢量 PDF](routeformer.pdf) · [模型实现](../README.md) · [训练与消融](../../../results/20261219-routeformer/training.md)

## 编译

在此目录运行以下命令。独立图由 architecture.tex 和 panorama.tex 绘制。figure.tex 提供双栏论文中的插图及英文图注示例。

~~~sh
pdflatex -halt-on-error routeformer.tex
pdftoppm -singlefile -png -scale-to 2300 routeformer.pdf routeformer
pdflatex -halt-on-error example.tex
~~~
