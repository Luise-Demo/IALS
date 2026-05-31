import numpy as np
import sympy as sp

def build_B_tensor(dyn_sys, learning_setup, paths,self=False):
    """
    构建数据驱动的张量 B、dX 和 dX_L。

    参数：
    dyn_sys -- 包含动力学系统参数的字典，包含 N (节点数), d (维度), L (时间步数), dt (时间步长) 等。
    learning_setup -- 学习设置，包含字典 (basis functions)。
    paths -- 轨迹路径，列表，包含 M 条轨迹，每条轨迹大小为 N x d x L。

    返回：
    B -- 包含每个节点的基函数应用结果的张量，大小为 N x (d*(L-1)*M) x n。
    dX -- 每个时间步长的变化量，大小为 N*M*d*(L-1) x 1。
    dX_L -- 如果需要，返回计算的 dX_L 向量，大小为 N*M*d*(L-1) x 1。
    """
    """
    原注释：在内部构造一个大小为N×d×L×M×N×n的数据驱动张量B_tmp，以及大小为N×d×(L-1)×M×1的左侧向量y。
           % B是由N个单元组成的单元数组，每个单元大小为N×(d×(L-1)×M)×n
           % dX的尺寸为N×d×(L-1)×M×1
           % 计算成本: MN²dLn，其中常数项很可能由单点基函数求值成本主导
           % 若在M维度实现理想并行化，复杂度可降至N²dLn
           % 当前实施方案通过N维度的理想并行化，可将复杂度降至MNdL*n
    """
    if self==False:
        M = len(paths)
        d = dyn_sys['d']
        N = dyn_sys['N']
        L = dyn_sys['L']
        basis = learning_setup['dict']
        n = len(basis)

        x = sp.symbols('x')

        # 创建张量 B
        B = [None] * N  # 初始化一个大小为 N 的列表

        for i in range(N):  # 遍历每个节点
            Btmp = np.zeros((N, d, L - 1, M, n), dtype=np.float32)  # 创建一个临时张量，这里实际就是单个节点的张量
            for m in range(M):  # 遍历每条轨迹
                X = paths[m]  # 当前路径
                Xi = X[i, :, :]  # 获取第 i 个节点的轨迹
                dif = Xi - X  # 计算差异（这里使用了广播机制，得到Xi与其他节点的坐标差，维度为N*d*L）
                dif = dif[:, :, :L - 1]  # 保留前 L-1 时间步的数据
                dis = np.sqrt(np.sum(dif ** 2, axis=1))  # 在维度d上计算欧氏距离
                divdistimesdif = dif / dis[:, np.newaxis, :]  # 新增一轴确保维度对齐，随后完成归一化的差异
                dis = dis[:, np.newaxis, :]
                for k in range(n):  # 遍历所有基函数
                    f = basis[k]
                    f = sp.lambdify(x, f, 'numpy')
                    K_phi = f(dis) * divdistimesdif  # 计算基函数的值
                    K_phi[np.isnan(K_phi)] = 0  # 处理 NaN 值
                    Btmp[:, :, :, m, k] = K_phi.astype(np.float32)  # 将结果存储到临时张量中

            # 转置并重塑 Btmp，这里为什么要这样调换索引值               （有待测试）
            Btmp = np.transpose(Btmp, (0, 3, 1, 2, 4))
            B[i] = Btmp.reshape(N, M * d * (L - 1), n).astype(np.float64)  # 重塑为最终形状并存储

        # 计算 dX 向量
        dX = np.zeros((N, M, d, L - 1), dtype=np.float64)
        dt = dyn_sys['dt']

        for m in range(M):  # 遍历每条轨迹
            dX[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算每个时间步的变化量

        dX = dX.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        # 计算 dX_L 向量（如果需要）
        dX_L = None
        if 'dX_L' in dyn_sys:  # 如果需要返回 dX_L
            dX_L = np.zeros((N, M, d, L - 1), dtype=np.float64)
            dt = dyn_sys['T'] / dyn_sys['L']

            for m in range(M):  # 遍历每条轨迹
                dX_L[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算变化量

            dX_L = dX_L.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        return B, dX, dX_L  # 返回结果
    elif self=='old':
        M = len(paths)
        d = dyn_sys['d']
        N = dyn_sys['N']
        L = dyn_sys['L']
        basis = learning_setup['dict']
        n = len(basis)

        '---------------------------------------'
        x = sp.symbols('x')
        # alfa=1
        # ##beta=0.5,gama=1
        # beta=0
        # gama=0
        # theta=10

        # H=alfa*x-beta*x**3+gama*sp.Piecewise((x-theta,x>theta),(0,True))

        H=x-x**3

        # 创建张量 B
        B = [None] * N  # 初始化一个大小为 N 的列表

        for i in range(N):  # 遍历每个节点
            Btmp = np.zeros((N, d, L - 1, M, n), dtype=np.float32)  # 创建一个临时张量，这里实际就是单个节点的张量
            for m in range(M):  # 遍历每条轨迹
                X = paths[m]  # 当前路径
                Xi = X[i, :, :]  # 获取第 i 个节点的轨迹
                dif = Xi - X  # 计算差异（这里使用了广播机制，得到Xi与其他节点的坐标差，维度为N*d*L）
                dif = dif[:, :, :L - 1]  # 保留前 L-1 时间步的数据
                dis = np.sqrt(np.sum(dif ** 2, axis=1))  # 在维度d上计算欧氏距离
                divdistimesdif = dif / dis[:, np.newaxis, :]  # 新增一轴确保维度对齐，随后完成归一化的差异
                dis = dis[:, np.newaxis, :]
                for k in range(n):  # 遍历所有基函数
                    f = basis[k]
                    f = sp.lambdify(x, f, 'numpy')
                    h=sp.lambdify(x, H, 'numpy')
                    K_phi = f(dis) * divdistimesdif  # 计算基函数的值
                    K_phi[np.isnan(K_phi)] = 0  # 处理 NaN 值
                    K_phi[i,:,:]+=h(Xi[:,:L-1])
                    Btmp[:, :, :, m, k] = K_phi.astype(np.float32)  # 将结果存储到临时张量中

            # 转置并重塑 Btmp，这里为什么要这样调换索引值               （有待测试）
            Btmp = np.transpose(Btmp, (0, 3, 1, 2, 4))
            B[i] = Btmp.reshape(N, M * d * (L - 1), n).astype(np.float64)  # 重塑为最终形状并存储

        # 计算 dX 向量
        dX = np.zeros((N, M, d, L - 1), dtype=np.float64)
        dt = dyn_sys['dt']

        for m in range(M):  # 遍历每条轨迹
            dX[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算每个时间步的变化量

        dX = dX.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        # 计算 dX_L 向量（如果需要）
        dX_L = None
        if 'dX_L' in dyn_sys:  # 如果需要返回 dX_L
            dX_L = np.zeros((N, M, d, L - 1), dtype=np.float64)
            dt = dyn_sys['T'] / dyn_sys['L']

            for m in range(M):  # 遍历每条轨迹
                dX_L[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算变化量

            dX_L = dX_L.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        return B, dX, dX_L  # 返回结果
    elif self=='new':
        M = len(paths)
        d = dyn_sys['d']
        N = dyn_sys['N']
        L = dyn_sys['L']
        basis = learning_setup['dict']
        n = len(basis)

        x = sp.symbols('x')
        # H=[0*x,0*x,0*x,0*x,0*x,0*x,0*x,x,x**2,x**3]
        # H2=[0*x,0*x,0*x,0*x,0*x,0*x,0*x,x,x**2,x**3]
        # H=[0*x,0*x,0*x,0*x,0*x,0*x,0*x,x,sp.cos(x),1/(1+sp.exp(-x))]
        # H2=[0*x,0*x,0*x,0*x,0*x,0*x,0*x,x,sp.cos(x),1/(1+sp.exp(-x))]
        H = [0 * x, 0 * x, x, x**3]
        H2 = [0 * x, 0 * x, x, x**3]
        # H=[0, -x]
        # H2=[0,-x]
        # H=[0*x,x,x**3]
        # H2=[0*x,x,x**3]


        H_sympy=[]
        H2_sympy=[]
        for i in range(len(H)):
            H_sympy.append(sp.lambdify(x, H[i], 'numpy'))
            H2_sympy.append(sp.lambdify(x, H2[i], 'numpy'))

        # 创建张量 B
        B = [None] * N  # 初始化一个大小为 N 的列表

        for i in range(N):  # 遍历每个节点
            Btmp = np.zeros((N, d, L - 1, M, n), dtype=np.float32)  # 创建一个临时张量，这里实际就是单个节点的张量
            for m in range(M):  # 遍历每条轨迹
                X = paths[m]  # 当前路径
                Xi = X[i, :, :]  # 获取第 i 个节点的轨迹
                dif = Xi - X  # 计算差异（这里使用了广播机制，得到Xi与其他节点的坐标差，维度为N*d*L）
                dif = dif[:, :, :L - 1]  # 保留前 L-1 时间步的数据
                dis = np.sqrt(np.sum(dif ** 2, axis=1))  # 在维度d上计算欧氏距离
                divdistimesdif = dif / dis[:, np.newaxis, :]  # 新增一轴确保维度对齐，随后完成归一化的差异
                dis = dis[:, np.newaxis, :]
                for k in range(n):  # 遍历所有基函数
                    f = basis[k]
                    f = sp.lambdify(x, f, 'numpy')
                    K_phi = f(dis) * divdistimesdif  # 计算基函数的值
                    K_phi[np.isnan(K_phi)] = 0  # 处理 NaN 值
                    K_phi[i, :, :] += H_sympy[k](Xi[:, :L - 1])
                    Btmp[:, :, :, m, k] = K_phi.astype(np.float32)  # 将结果存储到临时张量中

            # 转置并重塑 Btmp，这里为什么要这样调换索引值               ）
            Btmp = np.transpose(Btmp, (0, 3, 1, 2, 4))
            B[i] = Btmp.reshape(N, M * d * (L - 1), n).astype(np.float64)  # 重塑为最终形状并存储

        # 计算 dX 向量
        dX = np.zeros((N, M, d, L - 1), dtype=np.float64)
        dt = dyn_sys['dt']


        for m in range(M):  # 遍历每条轨迹
            dX[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算每个时间步的变化量

        dX = dX.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        # 计算 dX_L 向量（如果需要）
        dX_L = None
        if 'dX_L' in dyn_sys:  # 如果需要返回 dX_L
            dX_L = np.zeros((N, M, d, L - 1), dtype=np.float64)
            dt = dyn_sys['T'] / dyn_sys['L']

            for m in range(M):  # 遍历每条轨迹
                dX_L[:, m, :, :] = (paths[m][:, :, 1:] - paths[m][:, :, :-1]) / dt  # 计算变化量

            dX_L = dX_L.reshape(N * M * d * (L - 1), 1)  # 重塑为列向量

        return B, dX, dX_L  # 返回结果

