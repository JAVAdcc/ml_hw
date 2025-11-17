import numpy as np


def computeCost(X, y, theta):
    """
    计算代价函数
    :param X: 样本矩阵，行数为样本数量，列数为自变量 [n, d]
    :param y: 结果样本，行数为样本数量 [n, 1]
    :param theta: 权重向量，行数为1 [1, d]
    :return: 该theta对应的代价
    """
    theta = theta.reshape(1, -1)
    m = X.shape[0]  # 样本数量m
    
    y_hat = X @ theta.T
    J = (1 / (2*m)) * np.sum(np.square(y_hat - y))

    return J
