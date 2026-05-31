import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
import pandas as pd
from system_settings.system_setting import system_settings
from compute_error.get_Z_from_E_c import get_Z_from_E_c
from system_settings.learing_settings import learning_settings
from generate_data.get_paths import get_paths
from ALS.learn_kernel_graph_ALS import learn_kernel_graph_ALS
from ORALS.learn_kernel_graph_ORALS_B import learn_kernel_graph_ORALS_B
from regularization.update_dict_mat import update_dict_mat
from generate_data.generate_pred_path import generate_pred_path
from compute_error.kernel_err import kernel_err
from compute_error.traj_err import traj_err
from compute_error.graph_err import graph_err


if __name__ == '__main__':

    #这里是一些打印选项：
    np.set_printoptions(suppress=True, precision=4)


    options = 'spiral'  # 该配置展示螺旋形轨迹生成


    # 系统配置字典（对应Matlab的dyn_sys结构体）
    dyn_sys = {}
    if options == 'spiral':
        # 手动设置初始条件（10个粒子的一维坐标）
        X0 = np.array([0.5241, 0.3560, 0.9517, 0.0557, 0.8728, 0.2870, 0.6836, 0.9951, 0.6742, 0.6197])

        # 创建10x10邻接矩阵并设置连接关系（注意Python索引从0开始）
        A = np.zeros((10, 10))
        # for i in range(10):
        #     A[i][i] = 0.5
        # A[1][0]=0.866
        # A[2][1]=0.866
        # A[3][2]=0.866
        # A[4][3]=0.866
        # A[5][4]=0.866
        # A[6][5]=0.866
        # A[7][6]=0.866
        # A[8][7]=0.866
        # A[9][8]=0.866
        # A[0][9]=0.866




        # 观测与训练数据参数
        for i in range(10):
            A[i][i]=0.316
        A[1][0]=0.866
        A[2][0]=0.5
        A[2][1]=0.866
        A[3][1]=0.5
        A[3][2]=0.866
        A[4][2]=0.5
        A[4][3]=0.866
        A[5][3]=0.5
        A[5][4]=0.866
        A[6][4]=0.5
        A[6][5]=0.866
        A[7][5]=0.5
        A[7][6]=0.866
        A[8][6]=0.5
        A[8][7]=0.866
        A[9][7]=0.5
        A[9][8]=0.866
        A[0][8]=0.5
        A[0][9]=0.866
        A[1][9]=0.5
        print(A)

        dyn_sys['L'] = 50  # 时间轴上的观测点数
        M = 1000  # 轨迹数量（原Matlab代码中定义在case外部）

        # 动力学系统参数
        dyn_sys['N'] = 10  # 粒子数量
        dyn_sys['d'] = 1  # 粒子状态维度（2D平面）
        dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
        dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型

        #有必要的话这里也可以调整到与SEEG的需求相同
        dyn_sys['dt'] = 1e-4  # 时间步长（秒）
        dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
        dyn_sys['obs_std'] = 0 # 观测噪声标准差（设为0可测试一致性）

        # 系统设置函数（此处保留原Matlab函数名，需在Python中另行实现）
        # 假设 system_settings 是一个处理系统参数的函数
        dyn_sys = system_settings(dyn_sys)

        # 设置邻接矩阵（覆盖可能的随机图）
        # dyn_sys.A = set_graph(dyn_sys.N, 'sparsity', 0.4, 'plotON', 0)
        dyn_sys['A'] = A  # 手动定义的影响图结构


    # two_clusters 场景配置
    kernel_type = 'Test'
    learning_setup = learning_settings(kernel_type, dyn_sys)
    # Z is the product of A and c
    learning_setup['Z_true'] = get_Z_from_E_c(dyn_sys['A'], learning_setup['c'])

    #注意这里设置了dyn_sys的phi_kernel,一般的dynsys是没有这个参数的
    dyn_sys['phi_kernel'] = learning_setup['phi_kernel']
    dyn_sys['phi_kernel_sympy']=learning_setup['phi_kernel_sympy']
    dyn_sys['n'] = learning_setup['n']

    " store the true parameters for later comparison"
    true_para={}
    true_para['A']=dyn_sys['A']
    true_para['phi_kernel']=learning_setup['phi_kernel']
    true_para['phi_kernel_sympy']=learning_setup['phi_kernel_sympy']

    #Generate training and testing paths,#注意这里的trainingPathsObj 是一个字典，包含path(路径+噪声+观测噪声)，forcing_noise(随机噪声)、obs_noise(观测噪声)
    #这里还要注意的是生成的时间节点取了前L个（包含x0，不包含最后一个节点，这也就意味着最后一次的噪声实际未被使用？）
    print(f"\n生成轨迹数据中，M = {M}...", end='', flush=True)
    start_time = time.time()
    with np.errstate(divide='ignore', invalid='ignore'):
        trainingPathsObj = get_paths(dyn_sys, M, ParforProgressON=False, saveON=True, loadON=False,learning_setup=learning_setup,self=True)
    elapsed = time.time() - start_time
    print(f"完成（耗时：{elapsed:.2f}秒）.", end='')

    estALS = learn_kernel_graph_ALS(training_paths=trainingPathsObj['paths'], dyn_sys=dyn_sys,
                                    learning_set=learning_setup, niter=10,
                                    stop_thres_testpaths=dyn_sys['viscosity'] * 10, stop_thres_relDelta_c=1e-6,
                                    stop_thres_relDelta_A=1e-6,
                                    normalizeON=1, reg_methodK='None', reg_methodA='lsqnonneg', A_sparsity_thres=0,
                                    A_sparsity_prior=1, test_paths=[], plotON=True)

    print(estALS['A'])
    print(estALS['c'])