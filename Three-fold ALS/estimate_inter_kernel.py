import numpy as np
from scipy.linalg import lstsq
from argparse import Namespace
from regularization.my_reg.L_curve_standard_form import L_curve_standard_form
from regularization.my_reg.random_svd import solve_ill_conditioned
from regularization.my_reg.L_curve import L_curve
# 假设其他自定义函数如L_curve_standard_form和L_curve在其它模块中实现

def estimate_kernel(B,H,y,b_cur,A_cur, **kwargs):
    """
    估计核函数的系数，通过构建并求解线性系统A_kernel @ c = y

    参数:
        B (list of np.ndarray): 每个元素是形状为(N, dLM, n)的三维数组
        y (np.ndarray): 观测向量，形状为(N*dLM,)
        A_cur (np.ndarray): 当前邻接矩阵，形状为(N, N)(按列向量的形式传入)
        dict_mat: 字典矩阵，用于正则化方法（具体作用依赖于实现）
        *varargin: 可变参数，用于传递正则化方法等选项

    返回:
        c (np.ndarray): 核函数的系数向量，形状为(n,)
        A_kernel (np.ndarray): 设计矩阵，形状为(N*dLM, n)
        y (np.ndarray): 同输入的y
        condA (float): 矩阵A_kernel的条件数（仅在test_regON为True时计算）
    """

    reg_method=kwargs.get('reg_method', 'None')
    test_regON=kwargs.get('test_regON', False)
    system_params=kwargs.get('system_params', [])
    dict_mat=kwargs.get('dict_mat', None)

    N, dLM, n = B[0].shape
    A_adj = A_cur.T  # 计算邻接矩阵的转置，这里变为了行对应的邻接矩阵

    # 计算A_adj与B的乘积
    processed_B = []
    for i in range(N):
        # 提取A_adj的第i行，形状(1, N)
        A_row = A_adj[i, :].reshape(1, -1)
        # 执行矩阵乘法，B[i].shape = (N, dLM, n)
        # 结果形状应为(1, dLM, n)，压缩后( dLM, n)
        product = np.einsum('ij,jkl->ikl',A_row, B[i])  # (1, dLM, n)
        product = np.squeeze(product, axis=0)  # (dLM, n)
        processed_B.append(product)

    # 构建A_kernel矩阵

    A_kernel = np.vstack(processed_B)  # (N*dLM, n)
    # print(f'vstack_inter_A_kernel{A_kernel.shape}')    (N*dLM,n)


    #需要检查这里的维度！！！！！！！！！！！！！！！！！！！！！！
    l=np.tensordot(H,b_cur,axes=1)
    # print(f'l{l.shape}')   #(N,d(L-1)M)

    l=l.reshape(-1)
    # print(f'reshape_l{l.shape}') # (N*dLM,)
    y = y.reshape(-1)
    # print(f'y_reshape{y.shape}')    #(N*dLM,)
    y=y-l
    # print(f'y-l{y.shape}')

    # 求解线性系统
    if reg_method == 'None':                         #最小二乘法
        c, _, _, _ = lstsq(A_kernel, y)
    elif reg_method == 'pinv':                       #伪逆
        c = np.linalg.pinv(A_kernel) @ y
    elif reg_method == 'lsqminnorm':                  #非负最小二乘法
        c = np.linalg.lstsq(A_kernel, y, rcond=None)[0]
    elif reg_method == 'ID':
        Abar = A_kernel.T @ A_kernel
        bbar = A_kernel.T @ y
        # 假设L_curve_standard_form存在并处理
        _, c = L_curve_standard_form(Abar, bbar, 0)
    elif reg_method == 'randomSvd':
        c=solve_ill_conditioned(A_kernel, y)
    elif reg_method == 'RKHS':
        Abar = A_kernel.T @ A_kernel
        bbar = A_kernel.T @ y
        # 假设L_curve存在并处理dict_mat
        _, c = L_curve(Abar, bbar, 'RKHS', 0, dict_mat)
    else:
        raise ValueError(f"未知的正则化方法: {reg_method}")

    # 计算条件数（如果需要）
    condA = np.linalg.cond(A_kernel) if test_regON else 0

    return c, A_kernel, y, condA