import numpy as np
import sympy as sp
from system_settings.learing_settings import learning_settings
from system_settings.get_kernel_from_c import  get_kernel_from_c
from functools import partial

def test_TALS_mean_square_err(dyn_sys,matrix,vector,kernel,Local_vector,Local_kernel,data_ori):
    '''
    :param dyn_sys: 粒子系统基本参数
    :param matrix: 矩阵
    :param vector: 向量
    :param kernel: 这里的kernel指的是核函数名
    :param Local_vector: 向量
    :param Local_kernel: kernel指的是核函数的名字
    :param data_ori:
    :return:
    '''

    # 设置核函数
    learning_setup = learning_settings(kernel)
    learning_setup['c'] = vector
    kernel, _, kernel_sympy = get_kernel_from_c(learning_setup['c'], learning_setup['dict'])

    Local_learning_setup=learning_settings(Local_kernel)
    Local_learning_setup['c'] = Local_vector
    Local_kernel,_,Local_kernel_sympy=get_kernel_from_c(Local_learning_setup['c'],Local_learning_setup['dict'])


    # 设置粒子系统
    dyn_sys['phi_kernel'] = kernel
    dyn_sys['phi_kernel_sympy'] = kernel_sympy
    dyn_sys['A'] =matrix
    dyn_sys['Local_kernel']=Local_kernel
    dyn_sys['Local_kernel_sympy']=Local_kernel_sympy


    """
    给出一个时间点所有节点的初始点x0，返回所有节点的点对X
    X的数据格式为X[N,d,(0,1)],N代表第几个节点，d代表维度（这里是1），（0）是代表初始节点。1代表估计节点
    """
    def graphforward_perdot(dyn_sys, X0):
        x = sp.Symbol('x')
        X0 = X0[:, :, 0]
        # 加载参数
        T = dyn_sys['T']
        dt = dyn_sys['dt']
        L = dyn_sys['L']
        d = dyn_sys['d']
        N = dyn_sys['N']
        viscosity = dyn_sys['viscosity']
        A = dyn_sys['A']
        phi_kernel = dyn_sys['phi_kernel']
        phi_kernel_sympy = dyn_sys['phi_kernel_sympy']
        phi_kernel_for_PS_sympy = sp.Piecewise(
            (0, sp.Eq(x, 0)),
            (phi_kernel_sympy / sp.Abs(x), True)  # 直接依赖 Piecewise 的条件跳过分母为0的分支
        )
        phi_kernel_for_PS_lambda = sp.lambdify(x, phi_kernel_for_PS_sympy, 'numpy')

        Local_phi_kernel=dyn_sys['Local_kernel']

        # 右侧函数,注意这里的E视为是A的转置（即E用列存储节点间关系）
        def RHSfn(x, E, kernel,Local_kernel):
            N, d = x.shape
            dx = np.zeros_like(x)  # zero_like:仿照形参的格式构造一个值全为0的数组
            for i in range(N):
                dif = x[i, :] - x
                dis = np.linalg.norm(dif, axis=1, keepdims=True)
                Kphi = kernel(dis) * dif
                Kphi[np.isnan(Kphi)] = 0

                Hphi=Local_kernel(x[i,:])
                Hphi[np.isnan(Hphi)] = 0
                dx[i, :] = E[:, i].T @ Kphi+Hphi
            return dx

        RHS = partial(RHSfn, E=A, kernel=phi_kernel_for_PS_lambda,Local_kernel=Local_phi_kernel)

        # 使用 Runge-Kutta 4 方法积分系统

        x_pair = myrk4(X0, dt, RHS)
        return x_pair

    def myrk4(x0, dt, RHS):
        """
        使用 Runge-Kutta 4 方法对系统进行积分

        参数：
        x0 -- N,1,2
        dt -- 时间步长
        RHS -- 右侧函数
        tN -- 时间步数

        返回：
        x -- 计算得到的路径
        """
        N, d = x0.shape
        x = np.zeros((N, d, 2))
        x[:, :, 0] = x0
        deltax = RHS(x0)
        x0 = x0 + dt * (deltax)
        x[:, :, 1] = x0
        return x

    # df = pd.read_csv(data_ori)
    #data = df.iloc[:, 1:].values

    data = np.load(data_ori)
    data = data[0]

    data = data[:, :30001]
    data=data.T
    #data的格式应当是N*L
    n_nodes = data.shape[1]  # 节点数量N
    # result 是一个列表，列表有L-1个元素，其元素都是一个列表[N,1,2],N是节点，2的第一位是当前节点，第二位是下一节点
    result = []

    # 遍历所有相邻行对
    for i in range(len(data) - 1):
        # 合并相邻两行，形状变为(N, 2)
        paired = np.stack([data[i], data[i + 1]], axis=1)
        # 调整形状为(N, 1, 2)
        paired_reshaped = paired.reshape(n_nodes, 1, 2)
        # 转换为列表并添加到结果
        result.append(paired_reshaped)

    # result 是一个列表，列表有L-1个元素，其元素都是一个列表[N,1,2]
    # print(f"原始的下一步result结果是{result[0][:,0,1]}")
    err_list = []
    for k in range(len(result)):
        destiny = graphforward_perdot(dyn_sys, result[k])
        err = result[k][:, 0, 1] - destiny[:, 0, 1]
        err_list.append(err)
    mean_squared_error = []
    for i in range(dyn_sys['N']):
        sum = 0
        for j in range(len(err_list)):
            sum += err_list[j][i] ** 2
        sum = sum / len(err_list)
        mean_squared_error.append(sum)

    total = 0
    for i in range(len(mean_squared_error)):
        total = total + mean_squared_error[i]
    ave = total / len(mean_squared_error)
    print(ave)
    return ave, mean_squared_error

if __name__ == '__main__':
    # 原始数据
    data_ori = '../cal_on_eeg/EEG数据/HUP123_ictal_train_freq_200.npy'

    dyn_sys = {}
    dyn_sys['N'] = 117
    dyn_sys['d']=1
    # 观测与训练数据参数
    dyn_sys['L'] = 30001  # 时间轴上的观测点数
    M = 1  # 轨迹数量（原Matlab代码中定义在case外部）

    # 动力学系统参数
    dyn_sys['d'] = 1  # 粒子状态维度
    dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
    dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型
    dyn_sys['dt'] = 0.005  # 时间步长（秒）
    dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
    dyn_sys['obs_std'] = 1e-3  # 观测噪声标准差（设为0可测试一致性）

    #dyn matrix vector kernel localvector localkernel data

    #计算参数导入
    num=11
    matrix=np.load(f'matrix{num}.npy')
    vector=np.load(f'c_vector{num}.npy')
    Local_vector=np.load(f'b_vector{num}.npy')

    kernel_type='Polynomial+activation function'
    Hkernel_type = 'fourier'


    test_TALS_mean_square_err(dyn_sys,matrix,vector,kernel_type,Local_vector,Hkernel_type,data_ori)




