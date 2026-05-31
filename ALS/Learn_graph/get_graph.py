"""
作用存疑，目前尚不知道什么意思,检索发现貌似没有脚本用到这个函数
"""

import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import lsq_linear
from reform_E import reform_E

def get_graph(all_A, all_b):
    """
    使用约束优化估计邻接矩阵 E。

    参数：
    all_A -- 邻接矩阵集合，大小为 N x N x M。
    all_b -- 常数项集合，大小为 N x M。

    返回：
    E -- 估计的邻接矩阵。
    """
    N = all_b.shape[0]  # 获取节点数量
    E_temp = np.zeros((N - 1, N))  # 临时存储邻接矩阵估计值

    for i in range(N):
        A = all_A[:, :, i]
        b = all_b[:, i]
        E_temp[:, i] = get_e(A, b, 'none')  # 计算每个节点的邻接矩阵

    E = reform_E(E_temp)  # 整理结果
    return E


def get_e(A, b, opt):
    """
    计算单个节点的邻接矩阵。

    参数：
    A -- 邻接矩阵。
    b -- 常数项向量。
    opt -- 优化方法，选择不同的计算方式来解决线性方程组。

    返回：
    e -- 计算得到的邻接矩阵。
    """
    N = len(b) + 1  # 节点数
    if opt == 'none':
        e = np.linalg.solve(A, b)  # 直接求解线性方程
    elif opt == 'normalized':
        # 正则化方法
        D = np.eye(N - 2, N - 2)
        D = np.vstack([D, -np.ones((1, N - 2))])  # 添加约束
        r = np.zeros(N - 2)
        r = np.append(r, 1)  # 约束向量

        AA = D.T @ A @ D
        bb = D.T @ A @ r + D.T @ b
        x = np.linalg.solve(AA, -bb)  # 求解正则化方程

        e = r + D @ x  # 返回最终结果
    elif opt == 'lsqlin':
        # 使用最小二乘法（线性规划）
        C = cholesky(A)  # 对A进行Cholesky分解
        d = -np.linalg.solve(C, b)  # 求解d

        Aeq = np.ones((1, N - 1))  # 约束矩阵
        beq = 1  # 约束向量
        lb = np.zeros(N - 1)  # 下界
        ub = np.ones(N - 1)  # 上界

        x0 = np.random.randn(d.shape[0])  # 初始猜测
        result = lsq_linear(C, d, bounds=(lb, ub), A_eq=Aeq, b_eq=beq, x0=x0)
        e = result.x  # 求解结果

    return e
