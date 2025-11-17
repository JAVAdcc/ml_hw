import numpy as np


def featureNormalize(X):
    """
    特征缩放
    :param X: 
    :return: 
    """
    X_norm = X
    mu = np.zeros((1, X.shape[1]))
    sigma = np.zeros((1, X.shape[1]))
    pass

    return X_norm, mu, sigma
