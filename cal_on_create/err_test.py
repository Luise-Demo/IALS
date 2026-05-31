import numpy as np
import sympy as sp
from system_settings.learing_settings import learning_settings
from system_settings.get_kernel_from_c import  get_kernel_from_c
from functools import partial
import pandas as pd
import matplotlib.pyplot as plt
import pickle
def draw_mean_square_err(matrix,vector,path,kernel,data_ori,plotOn=True,self=False,Local_kernel=None):
    if self==False:
        # 数据导入
        data_matirx = matrix  # 替换为你的文件路径
        data_vector = vector

        # 设置核函数
        learning_setup = learning_settings('huifuqi')
        learning_setup['c'] = data_vector
        # with open("sympy_list.pkl", "rb") as f:
        #     list=pickle.load(f)
        # learning_setup['dict']=list
        kernel, _, kernel_sympy = get_kernel_from_c(learning_setup['c'], learning_setup['dict'])
        # 设置粒子系统
        dyn_sys = {}
        dyn_sys['N'] = 161
        # 观测与训练数据参数
        dyn_sys['L'] = 5121  # 时间轴上的观测点数
        M = 1  # 轨迹数量（原Matlab代码中定义在case外部）

        # 动力学系统参数
        dyn_sys['d'] = 1  # 粒子状态维度
        dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
        dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型
        dyn_sys['dt'] = 0.001953  # 时间步长（秒）
        dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
        dyn_sys['obs_std'] = 1e-3  # 观测噪声标准差（设为0可测试一致性）
        dyn_sys['phi_kernel'] = kernel
        dyn_sys['phi_kernel_sympy'] = kernel_sympy
        dyn_sys['A'] = data_matirx

        """
        给出所有节点的初始点x0，返回所有节点的点对X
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

            # 右侧函数,注意这里的E视为是A的转置（即E用列存储节点间关系）
            def RHSfn(x, E, kernel):
                N, d = x.shape
                dx = np.zeros_like(x)  # zero_like:仿照形参的格式构造一个值全为0的数组
                for i in range(N):
                    dif = x[i, :] - x
                    dis = np.linalg.norm(dif, axis=1, keepdims=True)
                    Kphi = kernel(dis) * dif
                    Kphi[np.isnan(Kphi)] = 0

                    dx[i, :] = E[:, i].T @ Kphi
                return dx

            RHS = partial(RHSfn, E=A, kernel=phi_kernel_for_PS_lambda)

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

        df = pd.read_csv(f'seeg数据/HUP188_未压缩_130_140_task_ictal_run_01_data.csv')
        data = df.iloc[:, 1:].values

        n_nodes = data.shape[1]  # 节点数量N

        result = []

        # 遍历所有相邻行对
        for i in range(len(data) - 1):
            # 合并相邻两行，形状变为(N, 2)
            paired = np.stack([data[i], data[i + 1]], axis=1)
            # 调整形状为(N, 1, 2)
            paired_reshaped = paired.reshape(n_nodes, 1, 2)
            # 转换为列表并添加到结果
            result.append(paired_reshaped)

        # result 是一个列表，列表有15300-1个元素，其元素都是一个列表
        # print(f"原始的下一步result结果是{result[0][:,0,1]}")

        destiny = graphforward_perdot(dyn_sys, result[0])
        print(f"计算的result是{destiny}")

        print(f"误差是{result[0][:, 0, 1] - destiny[:, 0, 1]}")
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

        print(len(mean_squared_error))
        # 读取CSV文件（假设第一行为列标题）
        df = pd.read_csv("seeg数据/HUP188_未压缩_130_140_task_ictal_run_01_data.csv")

        # 提取列标题到列表
        column_names = df.columns.tolist()
        column_names = column_names[1:]

        plt.figure(figsize=(40, 8))
        bars = plt.bar(column_names, mean_squared_error)
        for bar in bars:
            height = bar.get_height()  # 获取柱高（数值）
            plt.text(
                bar.get_x() + bar.get_width() / 2,  # 水平居中
                height + 0.005,  # 垂直偏移（避免与柱顶重叠）
                f"{height:.1f}",  # 格式化数值（保留两位小数）
                ha="center",  # 水平居中对齐
                va="bottom",  # 垂直底部对齐
                fontsize=6,  # 字体大小
                rotation=45  # 标签旋转角度（可选）
            )
        plt.xlabel("Node Names", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.title("Basic Bar Chart (161 Nodes)")
        plt.xticks(
            range(len(column_names)),
            column_names,
            rotation=90,  # 垂直旋转标签
            fontsize=6,  # 缩小字体
            ha="center",  # 水平对齐
            va="top"  # 垂直对齐
        )
        plt.tight_layout()
        plt.savefig(path)
        plt.show()
    elif self=='old':
        # 数据导入
        data_matirx = matrix
        data_vector = vector
        c_sum=0
        x=sp.symbols('x')
        local_kernel=sp.lambdify(x,Local_kernel,'numpy')
        for i in range(len(data_vector)):
            c_sum += data_vector[i]
        # 设置核函数
        learning_setup = learning_settings(kernel)
        learning_setup['c'] = data_vector
        # with open("sympy_list.pkl", "rb") as f:
        #     list=pickle.load(f)
        # learning_setup['dict']=list
        kernel, _, kernel_sympy = get_kernel_from_c(learning_setup['c'], learning_setup['dict'])
        # 设置粒子系统
        dyn_sys = {}
        dyn_sys['N'] = 161
        # 观测与训练数据参数
        dyn_sys['L'] = 15300  # 时间轴上的观测点数
        M = 1  # 轨迹数量（原Matlab代码中定义在case外部）

        # 动力学系统参数
        dyn_sys['d'] = 1  # 粒子状态维度
        dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
        dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型
        dyn_sys['dt'] = 0.019608  # 时间步长（秒）
        dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
        dyn_sys['obs_std'] = 1e-3  # 观测噪声标准差（设为0可测试一致性）
        dyn_sys['phi_kernel'] = kernel
        dyn_sys['phi_kernel_sympy'] = kernel_sympy
        dyn_sys['A'] = data_matirx

        """
        给出所有节点的初始点x0，返回所有节点的点对X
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

            # 右侧函数,注意这里的E视为是A的转置（即E用列存储节点间关系）
            def RHSfn(x, E, kernel):
                N, d = x.shape
                dx = np.zeros_like(x)  # zero_like:仿照形参的格式构造一个值全为0的数组
                for i in range(N):
                    dif = x[i, :] - x
                    dis = np.linalg.norm(dif, axis=1, keepdims=True)
                    Kphi = kernel(dis) * dif
                    Kphi[np.isnan(Kphi)] = 0

                    dx[i, :] = E[:, i].T @ Kphi
                return dx

            RHS = partial(RHSfn, E=A, kernel=phi_kernel_for_PS_lambda)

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
            for i in range(N):
                x[i, :, 1] = c_sum*local_kernel(x[i,:,0])*data_matirx[i][i]*dt
            x0 = x0 + dt * (deltax)
            x[:, :, 1] += x0
            return x
        '---------------------------------------------'
        df = pd.read_csv(data_ori)
        data = df.iloc[:, 1:].values

        n_nodes = data.shape[1]  # 节点数量N

        result = []

        # 遍历所有相邻行对
        for i in range(len(data) - 1):
            # 合并相邻两行，形状变为(N, 2)
            paired = np.stack([data[i], data[i + 1]], axis=1)
            # 调整形状为(N, 1, 2)
            paired_reshaped = paired.reshape(n_nodes, 1, 2)
            # 转换为列表并添加到结果
            result.append(paired_reshaped)

        # result 是一个列表，列表有15300-1个元素，其元素都是一个列表
        # print(f"原始的下一步result结果是{result[0][:,0,1]}")

        destiny = graphforward_perdot(dyn_sys, result[0])
        print(f"计算的result是{destiny}")

        print(f"误差是{result[0][:, 0, 1] - destiny[:, 0, 1]}")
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


        # 读取CSV文件（假设第一行为列标题）
        df = pd.read_csv(data_ori)

        # 提取列标题到列表
        column_names = df.columns.tolist()
        column_names = column_names[1:]

        plt.figure(figsize=(40, 8))
        bars = plt.bar(column_names, mean_squared_error)
        for bar in bars:
            height = bar.get_height()  # 获取柱高（数值）
            plt.text(
                bar.get_x() + bar.get_width() / 2,  # 水平居中
                height + 0.005,  # 垂直偏移（避免与柱顶重叠）
                f"{height:.1f}",  # 格式化数值（保留两位小数）
                ha="center",  # 水平居中对齐
                va="bottom",  # 垂直底部对齐
                fontsize=6,  # 字体大小
                rotation=45  # 标签旋转角度（可选）
            )
        plt.xlabel("Node Names", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.title("Basic Bar Chart (161 Nodes)")
        plt.xticks(
            range(len(column_names)),
            column_names,
            rotation=90,  # 垂直旋转标签
            fontsize=6,  # 缩小字体
            ha="center",  # 水平对齐
            va="top"  # 垂直对齐
        )
        plt.tight_layout()
        print(path)
        plt.savefig(path)
        plt.show()
    elif self=='new':
        data_matirx = matrix
        data_vector = vector
        x = sp.symbols('x')
        local_kernel = []
        for i in range(len(Local_kernel)):
            local_kernel.append(sp.lambdify(x, Local_kernel[i], 'numpy'))

        # 设置核函数
        learning_setup = learning_settings(kernel)
        learning_setup['c'] = data_vector
        # with open("sympy_list.pkl", "rb") as f:
        #     list=pickle.load(f)
        # learning_setup['dict']=list
        kernel, _, kernel_sympy = get_kernel_from_c(learning_setup['c'], learning_setup['dict'])

        # 设置粒子系统
        dyn_sys = {}
        dyn_sys['N'] = 161
        # 观测与训练数据参数
        dyn_sys['L'] = 5121  # 时间轴上的观测点数
        M = 1  # 轨迹数量（原Matlab代码中定义在case外部）

        # 动力学系统参数
        dyn_sys['d'] = 1  # 粒子状态维度
        dyn_sys['viscosity'] = 1e-3  # 粘滞系数（控制随机扰动强度）
        dyn_sys['initial'] = 'Unif_0_1'  # 初始分布类型
        dyn_sys['dt'] = 0.001953  # 时间步长（秒）
        dyn_sys['T'] = dyn_sys['dt'] * (dyn_sys['L'] - 1)  # 总时长=步长*(点数-1)
        dyn_sys['obs_std'] = 1e-3  # 观测噪声标准差（设为0可测试一致性）
        dyn_sys['phi_kernel'] = kernel
        dyn_sys['phi_kernel_sympy'] = kernel_sympy
        dyn_sys['A'] = data_matirx

        """
        给出所有节点的初始点x0，返回所有节点的点对X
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

            # 右侧函数,注意这里的E视为是A的转置（即E用列存储节点间关系）
            def RHSfn(x, E, kernel):
                N, d = x.shape
                dx = np.zeros_like(x)  # zero_like:仿照形参的格式构造一个值全为0的数组
                for i in range(N):
                    dif = x[i, :] - x
                    dis = np.linalg.norm(dif, axis=1, keepdims=True)
                    Kphi = kernel(dis) * dif
                    Kphi[np.isnan(Kphi)] = 0

                    dx[i, :] = E[:, i].T @ Kphi
                return dx

            RHS = partial(RHSfn, E=A, kernel=phi_kernel_for_PS_lambda)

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
            for i in range(N):
                for k in range(len(local_kernel)):
                    x[i,:,1]+=data_matirx[i][i]*data_vector[k]*local_kernel[k](x[i,:,0])*dt
            x0 = x0 + dt * (deltax)
            x[:, :, 1] += x0
            return x

        df = pd.read_csv(data_ori)
        data = df.iloc[:, 1:].values

        n_nodes = data.shape[1]  # 节点数量N

        result = []

        # 遍历所有相邻行对
        for i in range(len(data) - 1):
            # 合并相邻两行，形状变为(N, 2)
            paired = np.stack([data[i], data[i + 1]], axis=1)
            # 调整形状为(N, 1, 2)
            paired_reshaped = paired.reshape(n_nodes, 1, 2)
            # 转换为列表并添加到结果
            result.append(paired_reshaped)

        # result 是一个列表，列表有15300-1个元素，其元素都是一个列表
        # print(f"原始的下一步result结果是{result[0][:,0,1]}")

        destiny = graphforward_perdot(dyn_sys, result[0])
        print(f"计算的result是{destiny}")

        print(f"误差是{result[0][:, 0, 1] - destiny[:, 0, 1]}")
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

        # 读取CSV文件（假设第一行为列标题）
        df = pd.read_csv(data_ori)

        # 提取列标题到列表
        column_names = df.columns.tolist()
        column_names = column_names[1:]

        plt.figure(figsize=(40, 8))
        bars = plt.bar(column_names, mean_squared_error)
        for bar in bars:
            height = bar.get_height()  # 获取柱高（数值）
            plt.text(
                bar.get_x() + bar.get_width() / 2,  # 水平居中
                height + 0.005,  # 垂直偏移（避免与柱顶重叠）
                f"{height:.1f}",  # 格式化数值（保留两位小数）
                ha="center",  # 水平居中对齐
                va="bottom",  # 垂直底部对齐
                fontsize=6,  # 字体大小
                rotation=45  # 标签旋转角度（可选）
            )
        plt.xlabel("Node Names", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.title("Basic Bar Chart (161 Nodes)")
        plt.xticks(
            range(len(column_names)),
            column_names,
            rotation=90,  # 垂直旋转标签
            fontsize=6,  # 缩小字体
            ha="center",  # 水平对齐
            va="top"  # 垂直对齐
        )
        plt.tight_layout()
        print(path)
        plt.savefig(path)
        plt.show()




