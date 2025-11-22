# HW2

## 总结与说明：

最后使用hidden_dim=128的resnet作为分类器，训练300个epoch后在50k张图的训练集和10k测试集上的acc为：
```bash
Train Accuracy: 99.14%
Val Accuracy: 95.11%
```
其中训练集实际是49k，1k张训练时被抽出用来测试训练结果，希望找出best_model，但遗憾的是1k张图并不足以反映模型能力，而数量再增长（比如到10k），那么训练集的数目就太少了，影响到训练效果。

1k张并非有意设计，只是实验时这一组参数的训练效果最优，训练集上的拟合程度和测试集上的泛化程度比较均衡，所以作为结果提交。

最终测试集依然是CIFAR-10的10k张图片，训练过程中没有泄露。

## 训练
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py \
	--use-val true \
	--val-size 1000
```
- `--use-val false` 可关闭验证划分，使用全部样本训练。
- `output/` 下会生成：
	- `checkpoint/model_epoch_*.pth`（阶段性权重）
	- `checkpoint/model_best.pth` 与 `model_final.pth`
	- `loss_log.txt`、`val_log.txt`、`loss_plot.png`

## 训练配置

为了加速，在4张卡上数据并行，hidden_dim=128时单卡占用8g，hidden_dim=64时占用2g。

## 推理与可视化
```bash
python infer.py
```
- 输出训练/验证准确率。
- 在 `output/infer_visualize/` 下保存 10 张预测正确 + 2 张预测错误样例及 3x4 汇总图。
