import numpy as np
import pandas as pd
from system_settings.system_setting import system_settings
from threefold_ALS import learn_kernel_graph_TALS
from system_settings.learing_settings import learning_settings
from regularization.update_dict_mat import update_dict_mat

dyn_sys={}
dyn_sys['N']=117
# 观测与训练数据参数
dyn_sys['L'] =10001   # 时间轴上的观测点数
M = 1  # 轨迹数量（原Matlab代码中定义在case外部）

# 动力学系统参数
dyn_sys['d'] = 1  # 粒子状态维度
dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型
dyn_sys['dt'] = 0.005  # 时间步长（秒）
dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
dyn_sys['obs_std'] = 1e-3  # 观测噪声标准差（设为0可测试一致性）

#----将电信号数据转化为轨迹数据-------------
data=np.load('../cal_on_eeg/EEG数据/HUP123_ictal_train_freq_200.npy')
data=data[0]
# print(data.shape)
data = data[:, :10001]
data=data*1e6
# print(data.shape)
path = data[:, np.newaxis, :]  # 扩展维度为 (161, 1, L)
path=[path]
# print(path[0].shape)
dyn_sys=system_settings(dyn_sys)
'----------------------------------------------'

#这里得到的结果是交互核函数
kernel_type='Polynomial+activation function'
learning_setup=learning_settings(kernel_type)


#这里得到的结果就是局部核函数和系数向量（实际上只用核函数）
Hkernel_type='fourier'
H_learning_setup=learning_settings(Hkernel_type)


#!!!!!!!运行之前记得修改存储地址！！!!!!!!
estALS=learn_kernel_graph_TALS(training_paths=path,dyn_sys=dyn_sys,learning_set=learning_setup,H_learning_set=H_learning_setup,niter=20,
                                  stop_thres_testpaths=dyn_sys['viscosity']*10,stop_thres_relDelta_c=1e-3,stop_thres_relDelta_A=1e-3,
                                  normalizeON=1,reg_methodK='None',reg_methodA='lsqnonneg',regmethodH='None',A_sparsity_thres=0,
                                  A_sparsity_prior=1,test_paths=[],plotON=True)

print(f"实验总时间:{estALS['time']['ALS']} s")