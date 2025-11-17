import matplotlib.pyplot as plt


def plotData(x, y):
    """
    绘制散点图
    :param x:  x
    :param y:  y
    :return: None
    """
    plt.rcParams['font.family'] = 'Heiti TC' 
    plt.scatter(x, y, marker='x', c='red')
    plt.xlabel('城市人口')
    plt.ylabel('餐车利润')
    plt.title('城市人口与餐车利润关系图')
    plt.show()

