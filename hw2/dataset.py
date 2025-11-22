# 加载CIFAR10数据集
# torchvision.datasets.CIFAR10(download=True) 

import torchvision.transforms as transforms
import torchvision.datasets as datasets
import os
import numpy as np

class Cutout(object):
    def __init__(self, length):
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)

        # 随机中心点
        y = np.random.randint(h)
        x = np.random.randint(w)

        # 计算方块区域
        y1 = np.clip(y - self.length // 2, 0, h)
        y2 = np.clip(y + self.length // 2, 0, h)
        x1 = np.clip(x - self.length // 2, 0, w)
        x2 = np.clip(x + self.length // 2, 0, w)

        # 把这个区域全设为 0
        img[:, y1:y2, x1:x2] = 0
        return img


class CIFAR10Dataset(datasets.CIFAR10):
    def __init__(self, root, train=True, transform=None, target_transform=None, download=True):
        # 数据增强
        if train == True:
            transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                Cutout(length=16),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        super().__init__(root=root, train=train, transform=transform, target_transform=target_transform, download=download)
    