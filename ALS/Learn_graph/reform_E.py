"""
提取上三角下三角并和在一起，对角线设置为0（重整邻接矩阵函数）
"""

import numpy as np


def reform_E(E):
    """
    将线性系统得到的邻接矩阵结果转化为实际的邻接矩阵。

    参数：
    E -- 临时邻接矩阵，大小为 (N-1) x N。

    返回：
    E -- 转换后的对称邻接矩阵，主对角线为零。
    """
    N = len(E) + 1  # 计算节点数，E 的长度为 N-1

    # 提取上三角矩阵（不包含主对角线）
    U = np.triu(E, 1)

    # 计算下三角矩阵 D
    D = E - U

    # 构建最终的对称矩阵，主对角线为零
    E_final = np.vstack([np.hstack([U, np.zeros((N - 1, 1))]),
                         np.zeros((1, N))]) + np.hstack([np.zeros((N - 1, 1)), np.vstack([np.zeros((1, N)), D])])

    return E_final