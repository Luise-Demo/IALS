import numpy as np
#这个代码用于初始化代理的状态，可以设置代理的数量维度和初始分布，并返回一个分布
def set_particle_initial_all_dim(N, d, InitialConditions):
    """
    根据初始条件生成粒子系统的初始分布。

    参数：
        N (int): 粒子数量。
        d (int): 每个粒子的维度。
        InitialConditions (str 或 np.ndarray): 初始条件，可以是字符串（分布类型）或一个 N×d 的数组。
            支持的字符串格式：
                - "N_mu_sigma": 正态分布，均值为 mu，标准差为 sigma。
                - "DN_mu_sigma": 双正态分布，两个正态分布均值分别为 +mu 和 -mu。
                - "Unif_a_b": 均匀分布，范围为 [a, b]^d。

    返回：
        np.ndarray: 粒子系统的初始分布，大小为 N×d。
    """
    if isinstance(InitialConditions, str):  # 如果初始条件是字符串，根据对应的分布生成
        parts = InitialConditions.split('_')
        if parts[0] == 'N':  # 正态分布
            mu = float(parts[1])
            sigma = float(parts[2])
            X0 = np.random.normal(loc=mu, scale=sigma, size=(N, d))
        elif parts[0] == 'DN':  # 双正态分布
            mu = float(parts[1])
            sigma = float(parts[2])
            N1 = N // 2
            X0_pos = np.random.normal(loc=mu, scale=sigma, size=(N1, d))
            X0_neg = np.random.normal(loc=-mu, scale=sigma, size=(N - N1, d))
            X0 = np.vstack((X0_pos, X0_neg))  # 合并两个分布
            np.random.shuffle(X0)  # 打乱顺序
        elif parts[0] == 'Unif':  # 均匀分布
            a = float(parts[1])
            b = float(parts[2])
            X0 = np.random.uniform(low=a, high=b, size=(N, d))
        else:
            raise ValueError(f"未知的初始条件格式：{InitialConditions}")
    elif isinstance(InitialConditions, np.ndarray):  # 如果是数组，直接返回
        X0 = InitialConditions
    else:
        raise TypeError("InitialConditions 必须是字符串或 numpy.ndarray 类型")

    return X0

if __name__ == '__main__':
    print(set_particle_initial_all_dim(15, 5, 'N_0_0.01'))