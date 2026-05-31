import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from ALS.Learn_graph.plot_graph import plot_graph

def set_graph(N, sparsity=1.0, plotON=True, normalized=True,self=False,duijiaoguiyi=True):   #给出了一些矩阵相关的可选参数
    """
    随机生成一个图的邻接矩阵（A）。

    参数：
        N (int): 节点数量
        sparsity (float): 图的稀疏性，范围为 [0, 1]，值越低图越稀疏（非零元素越少）
        plotON (bool): 是否绘制生成的图形
        normalized (bool): 是否对邻接矩阵的列进行归一化

    返回：
        numpy.ndarray: 生成的邻接矩阵 A
    """
    if self==False:
        # 控制字体显示
        plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用黑体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        # 初始化邻接矩阵为零矩阵
        A = np.zeros((N, N))

        for i in range(N):
            # 随机生成 (N-1) 个随机数作为连接权重
            r = np.random.rand(N - 1)

            # 根据稀疏性设置 (1-sparsity)*(N-1) 个条目为零
            num = max(min(N - 1 - int(np.floor(sparsity * (N - 1))), N - 2), 0)
            zero_indices = np.random.choice(N - 1, size=num, replace=False)  # 随机选择部分索引置零
            r[zero_indices] = 0

            # 将 r 插入到邻接矩阵的第 i 列，确保没有自环（对角线元素为零）
            A[:, i] = np.insert(r, i, 0)

        if normalized:
            # 对邻接矩阵的列进行归一化处理
            column_norm = np.sqrt(np.sum(A ** 2, axis=0))
            A = A / column_norm

        if plotON:
            # 绘制生成的图形
            plot_graph(A)
            plt.title(f'sparsity = {sparsity}, N = {N}')
            plt.show()

        # A = np.zeros((10, 10))
        # for i in range(10):
        #     A[i][i] = 0.5
        # A[1][0] = 0.866
        # A[2][1] = 0.866
        # A[3][2] = 0.866
        # A[4][3] = 0.866
        # A[5][4] = 0.866
        # A[6][5] = 0.866
        # A[7][6] = 0.866
        # A[8][7] = 0.866
        # A[9][8] = 0.866
        # A[0][9] = 0.866
        return A

    elif self=='old':
        # 控制字体显示
        plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用黑体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        # 初始化邻接矩阵为零矩阵
        A = np.zeros((N, N))

        for i in range(N):
            # 随机生成 (N) 个随机数作为连接权重
            r = np.random.rand(N)

            # 根据稀疏性设置 (1-sparsity)*(N) 个条目为零
            num = max(min(N - int(np.floor(sparsity * (N))), N - 1), 0)
            zero_indices = np.random.choice(N, size=num, replace=False)  # 随机选择部分索引置零
            r[zero_indices] = 0

            # 将 r 插入到邻接矩阵的第 i 列，确保没有自环（对角线元素为零）
            A[:, i] = r

        if normalized:

            # 深拷贝矩阵以避免修改原数据
            A = A.copy()
            N = A.shape[0]

            # 1. 列归一化（排除对角线元素）
            # 保存原始对角线值，并将矩阵对角线置零以计算列范数
            original_diag = np.diag(A).copy()
            np.fill_diagonal(A, 0)

            # 计算每列的L2范数（忽略对角线）
            column_norm = np.sqrt(np.sum(A ** 2, axis=0))
            column_norm[column_norm == 0] = 1  # 处理零范数

            # 执行列归一化（含原始对角线元素）
            A = A / column_norm

            # 恢复原始对角线值（未归一化的部分）
            np.fill_diagonal(A, original_diag)

            if duijiaoguiyi==True:
                # 2. 对角线L1归一化
                diag_elements = np.diag(A).copy()
                l1_norm = np.sum(np.abs(diag_elements))
                if l1_norm != 0:
                    diag_elements_normalized = diag_elements / l1_norm
                    np.fill_diagonal(A, diag_elements_normalized)


        if plotON:
            # 绘制生成的图形
            plot_graph(A)
            plt.title(f'sparsity = {sparsity}, N = {N}')
            plt.show()

        return A

    elif self=='new':
        # 控制字体显示
        plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用黑体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        # 初始化邻接矩阵为零矩阵
        A = np.zeros((N, N))

        for i in range(N):
            # 随机生成 (N) 个随机数作为连接权重
            r = np.random.rand(N)

            # 根据稀疏性设置 (1-sparsity)*(N) 个条目为零
            num = max(min(N - int(np.floor(sparsity * (N))), N - 1), 0)
            zero_indices = np.random.choice(N, size=num, replace=False)  # 随机选择部分索引置零
            r[zero_indices] = 0
            # 将 r 插入到邻接矩阵的第 i 列，确保没有自环（对角线元素为零）
            A[:, i] = r
            A[i][i]=A[i][i]*1000

        # if normalized:
        #     # 对邻接矩阵的列进行归一化处理
        #     column_norm = np.sqrt(np.sum(A ** 2, axis=0))
        #     A = A / column_norm

        if plotON:
            # 绘制生成的图形
            plot_graph(A)
            plt.title(f'sparsity = {sparsity}, N = {N}')
            plt.show()

        return A

