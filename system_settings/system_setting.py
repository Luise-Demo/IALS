import numpy as np
import os
from .set_graph import set_graph
from .set_particle_initial_all_dim import set_particle_initial_all_dim
def system_settings(dyn_sys=None):
    """
    设置动态系统（IPS）及其参数

    参数：
        dyn_sys (dict): 包含动态系统设置的字典。如果未提供，则初始化默认值。

    返回：
        dict: 包含完整动态系统参数的字典
    """
    if dyn_sys is None:
        dyn_sys = {}

    # 动态系统的基本参数
    dyn_sys.setdefault("N", 6)  # 代理的数量
    dyn_sys.setdefault("d", 2)  # 每个节点状态向量的维度
    dyn_sys.setdefault("dt", 0.001)  # 模拟的时间步长
    dyn_sys.setdefault("T", 1)  # 总模拟时间
    dyn_sys.setdefault("viscosity", 0)  # 粘性系数（噪声强度）

    # 观测设置
    dyn_sys.setdefault("obs_std", 1e-3)  # 观测噪声标准差
    dyn_sys.setdefault("L", 10)  # 在 [0, T] 内的观测点数量
    dyn_sys.setdefault("tgrid", np.linspace(0, dyn_sys["T"], dyn_sys["L"]))  # 时间网格

    # 图的参数设置
    dyn_sys.setdefault("sparsity", 0.5)  # 稀疏率
    if "A" not in dyn_sys:
        dyn_sys["A"] = set_graph(dyn_sys["N"], sparsity=dyn_sys["sparsity"], plotON=False)  # 生成影响图

    # 初始条件设置
    dyn_sys.setdefault("initial", "N_0_5")  # 初始条件类型
    if "X0" not in dyn_sys:
        dyn_sys["X0"] = set_particle_initial_all_dim(dyn_sys["N"], dyn_sys["d"], dyn_sys["initial"])  # 生成初始条件


    # 数据存储目录设置
    if 'SAVE_DIR' not in dyn_sys:
        # 获取用户主目录并拼接路径
        home_dir ="D:/PythonProject"
        save_dir = os.path.join(home_dir, 'IPS_Graph_data')
        dyn_sys['SAVE_DIR'] = save_dir

        # 自动创建目录（exist_ok=True避免重复创建报错）
        os.makedirs(save_dir, exist_ok=True)

        # 创建图表子目录
        save_dir_fig = os.path.join(save_dir, 'figures')
        dyn_sys['SAVE_DIR_fig'] = save_dir_fig
        os.makedirs(save_dir_fig, exist_ok=True)

    #  论文图表目录设置
    if 'PAPER_FIG_DIR' not in dyn_sys:
        # 获取当前工作目录的父目录
        current_dir = os.getcwd()
        parent_dir = os.path.dirname(current_dir)  # 直接获取父目录

        # 组合路径
        paper_fig_dir = os.path.join(parent_dir, 'figures')
        dyn_sys['PAPER_FIG_DIR'] = paper_fig_dir

    return dyn_sys