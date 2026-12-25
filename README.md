# MNIST 手写数字分类与错误复核

同一份分层划分上比较 8 种基础分类器。每种分类器比较两组参数，分别执行三折交叉验证。独立验证集用于确定基础模型、优化方案及人工复核门槛。测试集共 10,000 张，基础 CNN 错 134 张，三个优化网络做概率平均后错 102 张。

## 本地复现

建议使用 64 位 Python 3.12。以下命令均在本项目根目录运行。Windows PowerShell 可直接使用虚拟环境中的 Python，避免修改系统的脚本执行策略。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe figures.py
.\.venv\Scripts\python.exe verify.py
```

训练脚本默认使用 CPU，设置分层划分种子 2026，完整拟合训练集 55,000 张，独立验证 5,000 张。模型训练过程中会覆盖同目录下的同名结果。保留原始结果时可先复制整个项目，再在副本运行。机器的线程配置及库版本可能影响耗时和末位数值。

已有 results/ 时，直接运行 `python verify.py` 可用本地保存的预测重新检查指标、样本划分、错图、复核数量和配对差异。运行 `python figures.py` 会调用本地原始图像重建图表。中文图题可使用微软雅黑、黑体或 Noto Sans CJK SC。

## 数据与实验口径

数据说明见 [MNIST](https://www.tensorflow.org/datasets/catalog/mnist)。本地 data/ 中有四个原始 IDX 压缩文件。程序先校验文件完整性，缺文件时自动从公开镜像下载。也可以把官方四个压缩文件手动放入 data/ 后离线运行。仓库忽略原始数据、虚拟环境和缓存。

训练集内部抽取 9,000 张进行分层三折搜索。八种模型的 48 条逐折记录均保留在 results/。神经网络调参时训练 5 轮，全量拟合时训练 10 轮。各算法以验证宏 F1 比较。在本次数据和参数下，CNN 胜出。若跨环境重跑后最佳模型家族变化，脚本会提示检查其适用的优化分支。

正则化、额外卷积、主成分重建及三次独立初始化的均值方案均在验证集上比较。确定方案后读取测试数据。复核门槛取验证集最大类别概率的第 251 个升序值。最高概率低于门槛的测试图像进入送审组。送审组中包含的错误只表示有机会被纠正的数量。

## 结果文件

| 内容 | 文件 |
| --- | --- |
| 训练及验证图像行号 | results/split.npz |
| 数据核查和特征对照 | results/eda.json、results/features.json |
| 交叉验证、参数与逐轮曲线 | results/ 中以 cv、history 开头的 CSV 及参数 JSON |
| 全部验证与测试指标 | results/validation.csv、results/test_metrics.csv |
| 每张图的真实标签及各模型的十类预测概率 | results/predictions.npz |
| 逐类指标、置信度分段与极端错例 | results/by_class.csv、results/confidence.csv、results/examples.csv |
| 混淆矩阵、复核及配对重抽样 | results/confusion_matrix.csv、results/audit.json |
| 报告插图 | figures/ |

CSV 使用 UTF-8，测试样本索引从 0 开始。混淆矩阵的行是真实数字，列是预测数字，顺序均为 0 至 9。可在 examples.csv 中查到报告所展示的原图索引。

