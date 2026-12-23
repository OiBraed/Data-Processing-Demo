train_cnn_demo 具体功能拆解（generate_dummy_data用于生成合成数据，仅用于演示代码流程，不代表真实实验数据。result内有原实验3的结果展示。）

数据扫描与按文件划分

扫描目录下的 .xls/.xlsx 文件，根据文件名判断是 normal 还是 fault。
用 train_test_split 按文件级别划分训练/测试集，避免同一个文件的切片同时出现在训练和测试里导致数据泄漏。

信号预处理与切片

读每个 Excel 的前三列作为 3 通道信号（ch1/ch2/ch3）。
用 gaussian_filter1d 做高斯平滑去噪。
按固定长度 N=512 切片，每个文件最多取 20 个切片，非重叠截取。

2D CNN 分类模型

输入形状是 [batch, 3, 512, 1]（3通道 × 切片长度）。
经过多层 Conv2d + BatchNorm + ReLU + MaxPool + AdaptiveAvgPool，最后通过 Dropout + 全连接层输出 1 个值，用 BCEWithLogitsLoss 做二分类。

训练策略

Adam 优化器，学习率 1e-3，批大小 32，训练 10 个 epoch。
保存测试集准确率最高的模型权重。

评估方式

切片级准确率：每个 512 长度切片单独预测，计算准确率与 F1 值。
每轮输出 loss、test_acc、f1，并在训练结束后记录最佳测试准确率。

结果输出

写入 results.csv（最佳测试准确率、epoch 数、切片长度、训练耗时）。
画出训练 Loss 和测试 Accuracy 曲线保存为 PNG。