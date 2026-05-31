import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.linalg import lstsq, pinv
from scipy.sparse import identity
import sys


# 假设L_curve_standard_form和L_curve在其他模块中实现

def estimate_graph(B,H,y,d_cur,c, system_params=None, reg_method='None', optimOpts=None, warmStart=None):
    """
    估计图的邻接矩阵A_adj

    参数:
        B (list of np.ndarray): 每个元素形状为(N, d*(L-1)*M, n)
        y (np.ndarray): 观测向量，形状为(N*d*(L-1)*M, )
        c (np.ndarray): 核系数向量，形状为(n,)
        system_params (dict): 包含N, d, L, M参数
        reg_method (str): 正则化方法，可选'None', 'pinv', 'lsqnonneg', 'lsqlin', 'ID', 'RKHS', 'RKHS_plain'
        optimOpts: 优化选项（暂未实现）
        warmStart: 热启动初始值（暂未实现）

    返回:
        A_adj (np.ndarray): 邻接矩阵，形状为(N, N)
        stats_solver (list): 求解统计信息（暂未完全实现）
    """
    # 参数默认值处理
    system_params = system_params or {}
    N = system_params.get('N', 1)
    d = system_params.get('d', 1)
    L = system_params.get('L', 1)
    M = system_params.get('M', 1)
    stats_solver = []

    # 初始化邻接矩阵
    A_adj = np.zeros((N, N))

    # 重塑y为b矩阵 [d*(L-1)*M, N]
    b = y.reshape((N, d, L - 1, M))
    b = np.transpose(b, (1, 2, 3, 0))  # [d, L-1, M, N]
    b = b.reshape((d * (L - 1) * M, N))  # [d*(L-1)*M, N]

    c = c.reshape(-1, 1)  # 转换为列向量 [n, 1]  #-1是自动计算的占位符
    d_cur = d_cur.reshape(-1, 1)

    # 约束矩阵（仅用于lsqlin方法）
    constraintMat = -identity(N).tocsc()  # 稀疏对角矩阵
    constraintVec = np.zeros(N)

    # 并行处理每个节点i（此处简化为顺序循环，实际可用joblib并行）
    cond_Graph=[]
    for i in range(N):
        B_i = B[i]  # B[i].shape = (N, dLM, n)
        H_i=H[i]    #H[i].shape=(dLM,n)
        # 计算A_i: pagemtimes(c', permute(B[i], [3,1,2])) -> (1, N, dLM) 再转置为 (dLM, N)
        B_i_permuted = np.transpose(B_i, (2, 0, 1))  # [n, N, dLM]
        H_i_permuted = H_i.T               #[n,dLM]
        A_i = np.tensordot(c.T, B_i_permuted, axes=1)  # [1, N, dLM]
        L_i=np.tensordot(d_cur.T, H_i_permuted, axes=1)    # 1*n \times n*dLM = 1,dLM

        A_i = A_i.squeeze(0).T  # [dLM, N]

        #实验时要注意下这里的维度

        L_i = L_i.squeeze(0).T  #[dLM]
        b_i = b[:, i]-L_i  # [dLM,]

        # 根据正则化方法选择求解器
        if reg_method == 'None':
            A_adj_row, _, _, _ = lstsq(A_i, b_i)
        elif reg_method == 'pinv':
            A_adj_row = pinv(A_i) @ b_i
        elif reg_method == 'lsqnonneg':
            A_adj_row, _ = nnls(A_i, b_i)
        elif reg_method == 'lsqlin':
            # 使用非负约束示例，具体约束需自定义
            res = lsq_linear(A_i, b_i, bounds=(0, np.inf))
            A_adj_row = res.x
        # elif reg_method == 'ID':
        #     _, A_adj_row = L_curve_standard_form(A_i, b_i, 0)
        # elif reg_method in ['RKHS', 'RKHS_plain']:
        #     _, A_adj_row = L_curve(A_i, b_i, 'RKHS', 0)
        else:
            raise ValueError(f"未知正则化方法: {reg_method}")

        cond_i= np.linalg.cond(A_i)
        cond_Graph.append(cond_i)

        A_adj[i, :] = A_adj_row
    # 转置以匹配Matlab的输出形状
    A_adj = A_adj.T

    return A_adj, stats_solver,cond_Graph