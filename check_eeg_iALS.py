import os
from pathlib import Path

import numpy as np
import warnings
import json
import sympy as sp
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm, ListedColormap
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import gaussian_kde
from matplotlib.patches import Patch
from typing import Any, Dict, Tuple, Union

from system_settings.get_kernle_IALS import get_kernel_from_c_IALS
from system_settings.learing_settings import learning_settings
from system_settings.system_setting import system_settings




def _moving_average_same(x, win):
    """简单滑动平均，输出长度与输入一致"""
    if win is None or win <= 1:
        return x
    kernel = np.ones(win, dtype=float) / win
    return np.convolve(x, kernel, mode="same")

def voltage_to_paths(
    df,
    fs=512,
    band=(80, 150),          # 你可改：例如 (4, 8), (8, 13), (13, 30), (30, 80), (80, 150)
    mode="logpower",         # "envelope" / "power" / "logpower"
    order=4,
    smooth_sec=0.25,         # 平滑时间窗（秒），想更“动力学”就加大一点；想更细就减小
    zscore=False,            # 是否按通道做zscore
    baseline_slice=None,     # 例如 slice(0, 30*fs) 用前30秒做baseline；None则用全段
    eps=1e-12,
    dtype=np.float32,
):
    """
    返回：paths=[path]，其中 path.shape = (n_channels, 1, L)
    """
    # df: 第一列可能是时间戳，所以从第2列开始取电极电压
    data = df.iloc[:, 1:].to_numpy(dtype=float)   # (L, n_channels)
    if np.isnan(data).any():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    L, n_channels = data.shape
    X = data.T  # (n_channels, L)

    low, high = band
    if low <= 0 or high >= fs / 2:
        raise ValueError(f"band={band} 不合法：要求 0 < low < high < fs/2 (= {fs/2})")

    # 带通滤波（零相位，避免引入延迟）
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")

    # 平滑窗口点数
    smooth_win = int(round(smooth_sec * fs)) if smooth_sec is not None else 1
    smooth_win = max(smooth_win, 1)

    feat = np.empty((n_channels, L), dtype=float)

    for ch in range(n_channels):
        xb = sosfiltfilt(sos, X[ch])        # 带通后的信号
        env = np.abs(hilbert(xb))           # 包络

        if mode == "envelope":
            f = env
        elif mode == "power":
            f = env ** 2
        elif mode == "logpower":
            f = np.log(env ** 2 + eps)
        else:
            raise ValueError("mode 只能是 'envelope'/'power'/'logpower'")

        # 平滑（推荐：让它更像“慢动力学状态”）
        f = _moving_average_same(f, smooth_win)

        feat[ch] = f

    # 可选：按通道做 z-score（让不同电极尺度可比，系数/矩阵更可解释）
    if zscore:
        if baseline_slice is None:
            base = feat
        else:
            base = feat[:, baseline_slice]
        mu = base.mean(axis=1, keepdims=True)
        sd = base.std(axis=1, keepdims=True) + 1e-8
        feat = (feat - mu) / sd

    # 输出成你要的形状 (n_channels, 1, L)
    path = feat[:, np.newaxis, :].astype(dtype)  # (161, 1, L)
    paths = [path]
    return paths


def draw_heat_map(matrixA,status_descript,save_on=False):
    '''
    输入矩阵和矩阵的描述
    '''

    # 发作间期的核数据
    matrix_a = matrixA
    # 提取标题参数
    ROOT = Path(__file__).resolve().parents[1]  # 当前脚本所在目录；需要时可改 parents[1]/[2]
    file_path = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_task_未压缩_ictal_run_01_data.csv"
    df = pd.read_csv(file_path)

    # 提取列标题到列表
    column_names = df.columns.tolist()
    column_names = column_names[1:]

    # 转换为DataFrame（可选，方便标签管理）
    df = pd.DataFrame(
        data=matrix_a,
        index=[column_names],
        columns=[column_names]
    )
    status_description = status_descript

    COLOR_MAP = {
        # 基础状态
        'n/a': '#CCCCCC',
        'N/A': '#CCCCCC',
        'resect': '#2E86C1',  # 手术蓝
        'soz': '#E74C3C',  # 发作红

        # 复合状态（排序后统一标识）
        'resect,soz': '#8E44AD',  # 复合紫 (RAL 4007)
        'soz,resect': '#8E44AD'  # 与resect,soz统一
    }

    # 如需自定义颜色映射
    cmap = ListedColormap(["white", *sns.color_palette("viridis", 128)])

    fig, ax = plt.subplots(figsize=(60, 60))

    # 生成热图
    heatmap = sns.heatmap(
        df,
        annot=False,  # 在单元格中显示数值
        fmt=".2f",  # 数值格式（保留两位小数）
        # cmap="viridis",     # 颜色映射方案（可选：coolwarm, magma, etc）
        cmap=cmap,
        norm=LogNorm(vmin=1e-3, vmax=matrix_a.max()),  # 非线性色阶,配合自定义颜色使用
        vmin=0,  # 颜色范围最小值
        vmax=1,  # 颜色范围最大值
        # linewidths=0.5,     # 单元格边框宽度
        # linecolor="",  # 单元格边框颜色
        mask=(df == 0),
        linecolor="gray",  # 配合自定义颜色使用
        linewidth=0.1,
        ax=ax,
        cbar_kws={"label": "Interaction Strength"}  # 颜色条标签
    )

    def set_label_color(labels, axis):
        for label in labels:
            node = label.get_text()
            status = status_description.get(node, 'n/a')
            label.set_color(COLOR_MAP[status])
            label.set_fontsize(12)
            if axis == 'x':
                label.set_rotation(90)
                label.set_ha('right')

    set_label_color(ax.get_xticklabels(), axis='x')
    set_label_color(ax.get_yticklabels(), axis='y')

    if save_on==True:
        plt.savefig("heatmap_HUP188_self_120130_ictal_ictal.png", dpi=400, bbox_inches='tight')
    # 设置标题和标签
    plt.title("Interaction Strength Heatmap (Column-Normalized)", fontsize=14, pad=20)
    plt.xlabel("Target Node", fontsize=12)
    plt.ylabel("Source Node", fontsize=12)

    plt.tight_layout()
    plt.show()

def check_whether_soz(matrixA,status_descript,mode):
    matrix_a = matrixA
    # 提取标题参数
    status_description = status_descript

    # 直接用 status_description 的 key 作为行/列名
    column_names = list(status_description.keys())

    # 可选：做个一致性检查，避免维度不匹配
    if matrix_a.shape[0] != len(column_names) or matrix_a.shape[1] != len(column_names):
        raise ValueError(
            f"matrix_a shape={matrix_a.shape} 与标题数量={len(column_names)} 不一致"
        )

    np.fill_diagonal(matrix_a, 0)

    # 建议别再复用 df 这个名字，避免和原始表混淆
    mat_df = pd.DataFrame(
        data=matrix_a,
        index=column_names,
        columns=column_names
    )

    # 步骤1：提取有效索引
    soz_indices = [k for k, v in status_description.items() if v == 'soz' or v == 'resect,soz']  # 18个soz或者soz且resect
    na_indices = [k for k, v in status_description.items() if v == 'N/A']  # 122个n/a
    resect_indices = [k for k, v in status_description.items() if v == 'resect']  # 21个resect

    # 步骤2：过滤存在于DataFrame中的索引
    valid_soz = mat_df.index.intersection(soz_indices)
    valid_na = mat_df.columns.intersection(na_indices)

    # 步骤3：计算交互值总和
    if mode=='soz':
        if not valid_soz.empty and not valid_na.empty:
            sub_df = mat_df.loc[valid_soz, valid_na]
            sum_per_soz = sub_df.sum(axis=1)
            result_soz2na = sum_per_soz.to_dict()
            sub_df = mat_df.loc[valid_na, valid_soz]
            sum_per_na = sub_df.sum(axis=0)
            result_na2soz = sum_per_na.to_dict()
            result = {key: [result_na2soz[key] - result_soz2na[key], status_description[key]] for key in result_soz2na}

            total = sum(v[0] for v in result.values())
            print("sum of numeric parts =", total)

            print('na2soz-soz2na (soz入减出,期望负)')
            print(result)
    elif mode=='NA':
        if not valid_soz.empty and not valid_na.empty:
            sub_df = mat_df.loc[valid_na, valid_soz]
            sum_per_na = sub_df.sum(axis=1)
            result_na2soz = sum_per_na.to_dict()
            sub_df = mat_df.loc[valid_soz, valid_na]
            sum_per_na = sub_df.sum(axis=0)
            result_soz2na = sum_per_na.to_dict()
            result = {key: [result_soz2na[key] - result_na2soz[key], status_description[key]] for key in result_soz2na}

            total = sum(v[0] for v in result.values())
            print("sum of numeric parts =", total)

            print('soz2na-na2soz (NA入减出，期望正)')
            print(result)

# -------------------- 计算 pairwise 距离范围（给 phi(r) 的横轴用） --------------------
def cal_pairwise_dist_range(paths_list):
    # paths_list: list of (N,d,L)
    max_final = -np.inf
    min_final = np.inf

    for P in paths_list:
        if not isinstance(P, np.ndarray) or P.ndim != 3:
            continue
        N, d, L = P.shape
        for t in range(L):
            X = P[:, :, t]                  # (N,d)
            for j in range(N):
                dif = X[j, :] - X           # (N,d)
                dis = np.linalg.norm(dif, axis=1)  # (N,)
                max_final = max(max_final, np.max(dis))
                min_final = min(min_final, np.min(dis))

    return float(max_final), float(min_final)

def cal3(ori):
    l1 = len(ori[0])
    l2 = len(ori[0][0])
    l3 = len(ori[0][0][0])
    distances = []  # To store the distances

    for i in range(l3-1):
        x = ori[0][:,:,i]
        N = l1
        for j in range(N):
            dif = x[j, :] - x
            dis = np.linalg.norm(dif, axis=1, keepdims=False)
            distances.extend(dis)  # Add the distances to the list

    return np.array(distances)  # Return the distances as a NumPy array

def load_status_dict(json_path: Union[str, Path]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    兼容两种输入：
    1) json_path 为文件路径（str/Path），从文件读取 JSON
    2) json_path 为 JSON 字符串，直接解析

    返回: (status_dict, meta)
    """
    # Path -> str
    if isinstance(json_path, Path):
        s = str(json_path)
    else:
        s = json_path

    # 优先当作“存在的文件路径”处理
    p = Path(s)
    if p.exists() and p.is_file():
        text = p.read_text(encoding="utf-8")
        payload = json.loads(text)
    else:
        # 否则当作 JSON 字符串处理
        payload = json.loads(s)

    return payload["status_dict"], payload.get("meta", {})

# -------------------- 只画一个函数的 plot4 --------------------
def plot4(min_x, max_x,
          func,                    # 只画一个函数
          ker_type='inter',        # 'inter' -> phi(r), 'local' -> L(x)
          n=1000,
          save_prefix=None,
          label="Learned",
          ori=None,                # ✅ 新增：原始数据，用于密度估计
          rho_compress_factor=10.0 # ✅ 新增：右轴ρ的压缩因子（越大越“贴底”）
          ):

    # ---------- 主曲线 ----------
    x_grid = np.linspace(min_x, max_x, n)
    y = func(x_grid)

    finite = np.isfinite(y)
    x_plot = x_grid[finite]
    y_plot = y[finite]

    fig, ax = plt.subplots(figsize=(8, 6))
    line, = ax.plot(x_plot, y_plot, label=label, linewidth=1.5)

    # ---------- 计算密度 ρ（用于阴影）----------
    r_grid, rho = None, None
    if ori is not None:
        if ker_type == 'inter':
            # ρ(r)：对距离做 KDE
            print('startcal')
            distances = cal3(ori)  # 你已有的函数
            print('finishcal')
            distances = np.asarray(distances).ravel()
            distances = distances[np.isfinite(distances)]

            print(distances.size)
            if distances.size > 1:
                r_min = max(min_x, float(np.min(distances)))
                r_max = min(max_x, float(np.max(distances)))
                print('max-min')

                if r_max > r_min:
                    r_grid = np.linspace(r_min, r_max, 400)
                    kde = gaussian_kde(distances)
                    rho = kde(r_grid)
            print('inter kde')

        elif ker_type == 'local':
            # ρ(x)：对 ori 本身做 KDE
            paths = np.asarray(ori).ravel()
            paths = paths[np.isfinite(paths)]

            if paths.size > 1:
                r_min = max(min_x, float(np.min(paths)))
                r_max = min(max_x, float(np.max(paths)))
                if r_max > r_min:
                    r_grid = np.linspace(r_min, r_max, 400)
                    kde = gaussian_kde(paths)
                    rho = kde(r_grid)

    # ---------- 坐标轴标签 ----------
    if ker_type == 'inter':
        ax.set_xlabel("r")
        ax.set_ylabel(r"$\phi(r)$")
    else:
        ax.set_xlabel("x")
        ax.set_ylabel(r"$L(x)$")

    ax.grid(True, linestyle="--", alpha=0.4)

    # ---------- 画密度阴影（右轴）----------
    rho_proxy = None
    if (r_grid is not None) and (rho is not None):
        ax_rho = ax.twinx()
        ax_rho.fill_between(r_grid, 0, rho, alpha=0.3, color="gray")

        max_rho = float(np.max(rho))
        ymax = (max_rho * float(rho_compress_factor)) if max_rho > 0 else 1.0
        ax_rho.set_ylim(0.0, ymax)
        ax_rho.set_ylabel(r"$\rho$", color="gray")
        ax_rho.tick_params(axis='y', labelcolor="gray")
        ax_rho.set_xlim(min_x, max_x)

        rho_proxy = Patch(facecolor='gray', alpha=0.3, label=r"$\rho$")

    # ---------- legend（把ρ也加进去）----------
    handles = [line]
    labels = [label]
    if rho_proxy is not None:
        handles.append(rho_proxy)
        labels.append(r"$\rho$")
    ax.legend(handles=handles, labels=labels, frameon=True)

    plt.tight_layout()

    # ---------- 保存 ----------
    if save_prefix is not None:
        fname = os.path.join(save_dir, f"{save_prefix}.png")
        plt.savefig(fname, dpi=500)
        print("saved:", fname)

    plt.show()

# -------------------- 误差曲线 --------------------
def plot_err(A_err, c_err, labels=('A_err', 'c_err'), use_log=True):
    s1 = np.asarray(A_err, dtype=float)
    s2 = np.asarray(c_err, dtype=float)

    x1 = np.arange(1, len(s1) + 1)
    x2 = np.arange(1, len(s2) + 1)

    if use_log:
        s1 = np.ma.masked_less_equal(s1, 0.0)
        s2 = np.ma.masked_less_equal(s2, 0.0)

    plt.figure()
    if use_log:
        plt.semilogy(x1, s1, marker='o', lw=1.8, label=labels[0])
        plt.semilogy(x2, s2, marker='o', lw=1.8, label=labels[1])
    else:
        plt.plot(x1, s1, marker='o', lw=1.8, label=labels[0])
        plt.plot(x2, s2, marker='o', lw=1.8, label=labels[1])

    plt.xlabel('Iterations')
    plt.ylabel('err')
    plt.grid(True, which='both' if use_log else 'major', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# -------------------- 轨迹图（原样保留） --------------------
def plot_trajs_ndl(X, dim: int = 0, dt: float = 1.0, t0: float = 0.0,
                   show_legend: bool = True, title: str | None = None):
    X = np.asarray(X, dtype=float)

    if X.ndim == 3:
        N, d, L = X.shape
        Y = X[:, dim, :]
    elif X.ndim == 2:
        N, L = X.shape
        Y = X
    else:
        raise ValueError(f"期望 (N,d,L) 或 (N,L)，当前形状: {X.shape}")

    t = t0 + np.arange(L) * dt

    plt.figure()
    for i in range(N):
        yi = Y[i]
        valid = np.isfinite(yi)
        plt.plot(t[valid], yi[valid], label=f"N{i}")

    plt.xlabel("Time" if dt == 1.0 and t0 == 0.0 else "t")
    plt.ylabel("value")
    if title:
        plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    if show_legend and N <= 15:
        plt.legend(ncol=2)
    plt.show()

def cal3(ori):
    l1 = len(ori[0])
    l2 = len(ori[0][0])
    l3 = len(ori[0][0][0])
    distances = []  # To store the distances

    for i in range(l3-1):
        x = ori[0][:,:,i]
        N = l1
        for j in range(N):
            dif = x[j, :] - x
            dis = np.linalg.norm(dif, axis=1, keepdims=False)
            distances.extend(dis)  # Add the distances to the list

    return np.array(distances)  # Return the distances as a NumPy array

if __name__ == '__main__':
    plot_heat_map=1
    plot_soz=0

    plot_kernel=1
    chongzheng=0
    plot_A=0

    # -------------------- 基础配置 --------------------
    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)

    num = 29

    phi_type = 'tanh_zscore_5x2'
    L_type = 'Polynomial+activation function'

    print(f'phi_type:{phi_type}, L_type:{L_type}')

    ROOT = Path(__file__).resolve().parents[1]
    file_path = ROOT / "cal_on_eeg" / "seeg数据" / 'ictal' /"HUP188_feat_80-150Hz_ictal.xlsx"

    basis_dir=ROOT / "cal_on_realdata" / "result"/'final_eeg_results_IALS' /'HUP188'/'phi_Polynomial+activation function_local_tanh_zscore_5x2'
    matrix = np.load(basis_dir / f'matrix{num}.npy')
    c_vector = np.load(basis_dir/f'vector{num}.npy')


    phi, phi_sympy, local, local_sympy = get_kernel_from_c_IALS(
        c_vector,
        learning_settings(phi_type)['dict'],
        learning_settings(L_type)['dict']
    )

    # -------------------- 读取数据 --------------------
    if chongzheng==1:
        df = pd.read_csv(file_path)
        paths = voltage_to_paths(
            df,
            fs=512,
            band=(80, 150),
            mode="logpower",
            smooth_sec=0.125,
            zscore=True,  # 推荐打开
            baseline_slice=None  # 或 slice(0, 30*512) 用前30秒当baseline
        )
    elif chongzheng==0:
        df = pd.read_excel(file_path)
        data = df.iloc[:, 1:].values  # 形状为 (L, 161)，L为时间点数量

        # 转换为形状 (161, 1, L)
        data_transposed = data.T  # 转置为 (161, L)
        path = data_transposed[:, np.newaxis, :]  # 扩展维度为 (161, 1, L)
        paths = [path]

    # -------------------- 计算第 i 条轨迹的范围（可选） --------------------
    i_idx = 0
    vals_i = []
    for g in paths:
        if isinstance(g, np.ndarray) and g.ndim == 3 and i_idx < g.shape[0]:
            vals_i.append(g[i_idx, :, :].reshape(-1))
    concat_i = np.concatenate(vals_i) if len(vals_i) else np.array([np.nan])
    x_min_i = float(np.nanmin(concat_i))
    x_max_i = float(np.nanmax(concat_i))

    # -------------------- 生成 local_kernel_i --------------------
    x = sp.Symbol('x', real=True)

    coef = np.trace(matrix) / matrix.shape[0]
    print(f'coef = {coef}')

    local_kernel_i_sympy = coef * local_sympy
    local_kernel_i = sp.lambdify(x, local_kernel_i_sympy, 'numpy')

    ## ==================== draw_local ====================##
    if plot_kernel:
        phi_max, phi_min = cal_pairwise_dist_range(paths)
        # phi_min=0
        # phi_max=3
        print("phi_max, phi_min =", phi_max, phi_min)
        print("x_min,x_max",x_min_i,x_max_i)

        # 1) 画交互核 phi(r)
        plot4(phi_min, phi_max, phi,ori=paths, ker_type='inter',label="phi")

        # 2) 如果你也想画局部核 L(x)，用这一句（x轴用该通道取值范围）
        plot4(x_min_i, x_max_i, local_kernel_i,ori=paths, ker_type='local', label="L ")


    ##============== draw_heat_map and check soz ===============
    if plot_heat_map==True:
        json_path = ROOT/'cal_on_eeg'/'seeg数据'/"status_description"/'good_channel_status'/"sub-HUP188/ses-presurgery/sub-HUP188_ses-presurgery_task-ictal_acq-seeg_run-01_good_status_description.json"
        status_dict, meta = load_status_dict(json_path)
        draw_heat_map(matrix,status_dict)

