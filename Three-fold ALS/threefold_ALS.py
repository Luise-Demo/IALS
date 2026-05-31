import numpy as np
import sympy as sp
import time
from scipy.optimize import lsq_linear
from system_settings.normalizeAdj import normalize_adj
from system_settings.set_graph import set_graph
#小知识:函数名中加了-会导致函数无法在外界引用。
from build_threefold_ALS_Btensor import build_three_fold_B_tensor
from estimate_matrix import estimate_graph
from estimate_inter_kernel import estimate_kernel
from estimate_Local_kernel import estimate_Local_kernel

from ALS.Learn_kernel.combine_dict_coef import combine_dict_coef
from compute_error.getPathTestError import getPathTestError
from cal_on_eeg.test_mean_square_err  import test_mean_square_err
from ALS.Learn_kernel.combine_dict__sympycoef import combine_dict_sympy_coef

def learn_kernel_graph_TALS(training_paths, dyn_sys, learning_set,H_learning_set,**kwargs):
    """
    A是保持按列对应交互（节点i到其他节点的交互）

    通过交替最小二乘法（ALS）估计图的邻接矩阵和交互核的系数。
    11111111111
    注意这里输出的Akenel_cond的第一个元素我们设置为了直接的初始矩阵A_hat,从第二个元素起是A_kernel

    参数：
    training_paths -- 训练数据路径，列表，包含多个路径，每个路径的形状为 (N, d, L)。
    dyn_sys -- 动力学系统信息，字典，包含 N（节点数）、d（维度）、M（路径数）、L（时间步数）等。
    learning_set -- 学习设置，包含字典（基函数）和其他学习参数。
    kwargs -- 其他可选参数，如最大迭代次数、正则化方法、停止阈值等。#代表可变参数个数

    返回：
    est -- 结果字典，包含邻接矩阵（A）、交互核系数（c）及时间统计信息。
    """
    # 初始化输入参数
    niter = kwargs.get('niter', 50)  # 最大迭代次数
    normalizeON = kwargs.get('normalizeON', 1)  # 是否进行归一化
    plotON = kwargs.get('plotON', 0)  # 是否绘图
    reg_methodK = kwargs.get('reg_methodK', 'None')  # 交互核方法
    reg_methodA = kwargs.get('reg_methodA', 'None')  # 图方法
    reg_methodH= kwargs.get('reg_methodH', 'None')   #局部核方法
    A_sparsity_thres = kwargs.get('A_sparsity_thres', 0)  # 邻接矩阵稀疏性阈值
    A_sparsity_prior = kwargs.get('A_sparsity_prior', 1)  # 邻接矩阵稀疏性优先级
    test_paths = kwargs.get('test_paths', [])  # 测试路径
    stop_thres_testpaths = kwargs.get('stop_thres_testpaths', float('inf'))  # 测试路径停止阈值
    stop_thres_relDelta_c = kwargs.get('stop_thres_relDelta_c', float('inf'))  # 核系数停止阈值
    stop_thres_relDelta_A = kwargs.get('stop_thres_relDelta_A', float('inf'))  # 邻接矩阵停止阈值

    # 记录时间
    est = {'time': {}}
    est['time']['ALS'] = time.time()

    system_params = {
        'N': dyn_sys['N'],
        'd': dyn_sys['d'],
        'M': len(training_paths),
        'L': training_paths[0].shape[2]
    }

    # 初始化估计值
    c_hat = np.abs(np.random.randn(learning_set['n'])) #leaningset.n是dict的长度
    b_hat=np.abs(np.random.randn(H_learning_set['n']))

    A_hat = set_graph(dyn_sys['N'], plotON=0)  # 初始化图的邻接矩阵

    # 构建数据张量，并在est的time的build_B_tensor中计入构建时间
    est['time']['build_B_tensor'] = time.time()
    '---------------------------------------------------------------'
    #这里的dX实际上是dX/dt
    B,H,dX,_ = build_three_fold_B_tensor(dyn_sys, learning_set,H_learning_set,training_paths)
    est['time']['build_B_tensor'] = time.time() - est['time']['build_B_tensor']
    print(f"搭建张量的时间是：{est['time']['build_B_tensor']}")

    # 初始化统计信息
    est['stats'] = {
        'c_hat': [c_hat],
        'A_hat': [A_hat],
        'b_hat': [b_hat]
    }
    est['cond_c']=[]
    est['cond_b']=[]
    est['cond_Graph']=[]
    est['dyn_sys'] = dyn_sys
    c_err_set = []
    A_err_set = []
    b_err_set = []
    mean_square_err_list = []
    ave_list = []

    # 如果提供了测试路径，计算初始测试误差
    if test_paths:
        est['time']['testpaths'] = time.time()
        est['stats']['pathTestErr'], _, est['stats']['meanL2traj'] = getPathTestError(dyn_sys, learning_set, A_hat,
                                                                                      c_hat, test_paths)
        est['time']['testpaths'] = time.time() - est['time']['testpaths']

    # 设置图优化的选项
    # if reg_methodA == 'lsqnonneg':
    #     optimOptsA = {'TolX': 10 * max(c_hat.size) * 1e-4}
    # elif reg_methodA == 'lsqlin':
    #     optimOptsA = {'TolX': 10 * max(c_hat.size) * 1e-4}
    # else:
    #     optimOptsA = {}

    # ALS 迭代


    dict_mat=None
    debug=1

    #记录最小误差是多少
    min_err = np.inf

    #这里的number是用来记录最优解在第几次迭代出现的
    number = -1

    for q in range(niter):                     #niter是最大迭代次数
        # 更新交互核系数，dictmat作用存疑（似乎与L_Curve相关，其他地方未用到），test——regon决定是否计算条件数
        c_hat, _, _, cond_c = estimate_kernel(B,H,dX,b_hat,A_hat, dict_mat=dict_mat, reg_method=reg_methodK,
                                             system_params=system_params, test_regON=1)

        # 更新邻接矩阵
        A_hat, _ ,cond_Graph= estimate_graph(B,H,dX,b_hat ,c_hat, reg_method=reg_methodA, system_params=system_params,
                                  warmStart=None)
        # 归一化邻接矩阵，这里的归一化要重新设计
        A_hat, _ = normalize_adj(A_hat, normalizeON, A_sparsity_thres, A_sparsity_prior, self='old',duijiao='False')

        #更新局部核函数
        b_hat,_,_,cond_b=estimate_Local_kernel(B,H,dX,c_hat,A_hat,dict_mat=dict_mat,reg_method=reg_methodH,system_params=system_params,test_regON=1)

        # 记录当前步的信息
        est['stats']['c_hat'].append(c_hat)
        est['stats']['A_hat'].append(A_hat)
        est['stats']['b_hat'].append(b_hat)
        est['cond_b'].append(cond_b)
        est['cond_c'].append(cond_c)
        est['cond_Graph'].append(cond_Graph)

        if debug:
            print(q)
            np.save(f'matrix{q}.npy', A_hat)
            np.save(f'c_vector{q}.npy', c_hat)
            np.save(f'b_vector{q}.npy', b_hat)
            # np.save(f'b100a200_0811_class3_reg=None_niter={niter}_matrix_{q}.npy', A_hat)
            # np.save(f'b100a200_0811_class3_reg=None_niter={niter}_vector_{q}.npy', c_hat)



        # 检查停止条件
        relDelta_c = np.linalg.norm(est['stats']['c_hat'][-1] - est['stats']['c_hat'][-2]) / np.linalg.norm(
            est['stats']['c_hat'][-2])
        relDelta_A = np.linalg.norm(est['stats']['A_hat'][-1] - est['stats']['A_hat'][-2], 'fro') / np.linalg.norm(
            est['stats']['A_hat'][-2], 'fro')
        relDelta_b=np.linalg.norm(est['stats']['b_hat'][-1]-est['stats']['b_hat'][-2]) / np.linalg.norm(est['stats']['b_hat'][-2])
        c_err_set.append(relDelta_c)
        A_err_set.append(relDelta_A)
        b_err_set.append(relDelta_b)
        stop_satisfied = (relDelta_c < stop_thres_relDelta_c) and (relDelta_A < stop_thres_relDelta_A) and (relDelta_b<stop_thres_relDelta_c)

        # if q==9:
        #     x = sp.symbols('x')
        #     H = [0 * x, 0 * x, 0 * x, 0 * x, 0 * x, 0 * x, 0 * x, x, x ** 2, x ** 3]
        #     H2 = [0 * x, 0 * x, 0 * x, 0 * x, 0 * x, 0 * x, 0 * x, x, x ** 2, x ** 3]
        #
        #     with np.errstate(divide='ignore', invalid='ignore'):
        #         ave, mean_square_err = test_mean_square_err(A_hat, c_hat, 'Test',
        #                                                     'seeg数据/HUP188_ictal_fazuoqiqianhou10s_run_01.csv',
        #                                                     self='new', Local_kernel=[H, H2])
        #
        #     if ave < 0.0001:
        #         flag_meansquare = True
        #
        #     if ave < min_err:
        #         min_err = ave
        #         number = q
        #
        #     mean_square_err_list.append(mean_square_err)
        #     ave_list.append(ave)
        #     print(ave)



        if stop_thres_testpaths < float('inf') and test_paths:                     #ps：这里的inf是无穷的意思，故只要小于，说明有阈值上限
            est['stats']['pathTestErr'], _, est['stats']['meanL2traj'] = getPathTestError(dyn_sys, learning_set, A_hat,
                                                                                          c_hat, test_paths)
            stop_satisfied &= (abs(est['stats']['pathTestErr']) * est['stats']['meanL2traj'] < stop_thres_testpaths)  #按位与并赋值操作，需满足该行所有条件
                                                                                               #这里通过乘以 meanL2traj（轨迹的平均幅值），将误差归一化。例如，幅值大的轨迹允许较大绝对误差，而幅值小的轨迹需更严格限制。

        if stop_satisfied :
            break

    # 如果没有逐步归一化，则在最后进行归一化
    if not normalizeON:
        A_hat = normalize_adj(A_hat, 1,self='new')
        c_hat, _, _ = estimate_kernel(B, dX, A_hat, reg_method=reg_methodK, system_params=system_params)
        np.save(f'HUP188_new-self_6ge_kernel=Local_120130_test_reg=None_niter={niter}_task=ictal_matrix_final.npy', A_hat)
        np.save(f'HUP188_new-self_6ge_kernel=Local_120130_test_reg=None_niter={niter}_task=ictal_vector_final.npy', c_hat)

    # 记录总时间
    est['time']['ALS'] = time.time() - est['time']['ALS']
    est['ALS_n_iter'] = q
    est['A'] = A_hat
    est['c'] = c_hat
    est['phi_kernel'] = combine_dict_coef(learning_set, c_hat)
    est['phi_kernel_sympy']=combine_dict_sympy_coef(learning_set, c_hat)
    np.save(f'cond_b.npy',est['cond_b'])

    #这里存储的是计算b，c时用的None，因此会生成一个矩阵条件数（最小二乘法没有这个）
    np.save(f'cond_c.npy',est['cond_c'])
    np.save(f'cond_Graph.npy',est['cond_Graph'])
    np.save('c_err', c_err_set)
    np.save('A_err', A_err_set)
    np.save('b_err', b_err_set)
    # np.save('mean_square_err', mean_square_err_list)
    # np.save('ave_err', ave_list)

    if test_paths:
        est['pathTestErr'] = est['stats']['pathTestErr'][-1]
        est['meanL2traj'] = est['stats']['meanL2traj'][-1]

    if plotON:
        print(f"ALS 迭代次数: {q+1}")
        # print(f'最优的误差是对应q={number},他的值为err={ave_list[number]},也即{min_err}')
    return est