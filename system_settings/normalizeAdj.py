#这段代码的主要作用是对一个邻接矩阵A的列进行归一化，参数为1时作欧几里得范数参数为mat时作frobenius范数，后续的两个参数控制稀疏化程度，默认没有下界消除和零元素
import numpy as np

def normalize_adj(A, normalization_type, A_sparsity_thres=0, A_sparsity_prior=1,self=False,duijiao=True):
    """
    对邻接矩阵的列进行归一化。

    参数：
        A: numpy.ndarray
            邻接矩阵。
        normalization_type: int 或 str
            归一化方式：
            - 1: 按列的欧几里得范数归一化。
            - 'mat': 按 Frobenius 范数归一化整个矩阵。
        A_sparsity_thres: float, 可选
            稀疏化的阈值，小于此值的元素将被置零。
        A_sparsity_prior: float, 可选
            稀疏度优先级，用于控制每行的非零元素个数。

    返回：
        A: numpy.ndarray
            归一化后的邻接矩阵。
        cols_norm: numpy.ndarray 或 None
            如果选择按列归一化，返回列的范数；否则返回 None。
    """
    N = A.shape[0]
    cols_norm = None

    # 稀疏化处理
    if A_sparsity_prior < 1:
        for i in range(N):
            # 找到行中最小的若干元素的索引，并将其置零
            sorted_indices = np.argsort(A[i, :])
            zero_indices = sorted_indices[:int(np.floor(N - 1 - A_sparsity_prior * (N - 1)))]
            A[i, zero_indices] = 0

    if A_sparsity_thres > 0:
        A = A * (np.abs(A) > A_sparsity_thres)

    if self=='old':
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

        if duijiao:
            # 2. 对角线L1归一化
            diag_elements = np.diag(A).copy()
            l1_norm = np.sqrt(np.sum(np.abs(diag_elements**2)))

            if l1_norm != 0:
                diag_elements_normalized = diag_elements / l1_norm
                np.fill_diagonal(A, diag_elements_normalized)




    elif self=='new':
        column_norm = np.sqrt(np.sum(A ** 2, axis=0))
        column_norm[column_norm == 0] = 1
        A = A / column_norm



    return A, cols_norm