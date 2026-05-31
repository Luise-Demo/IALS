import numpy as np
import pandas as pd
import sympy as sp
import os
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, hilbert




def split_paths_by_len(paths, seg_len, step=None, drop_last=True, pad=False, pad_value=0.0):
    """
    paths: list, 每个元素形状 (N, d, L)
    seg_len: 每段长度 Lm
    step: 步长；None 表示不重叠(step=seg_len)，否则可做重叠窗口
    drop_last: True 丢掉不够一段的尾巴；False 则保留（需要 pad=True 才能等长）
    pad: True 时将最后不足 seg_len 的段补齐到 seg_len
    """
    out = []
    step = seg_len if step is None else step

    for path in paths:
        N, d, L = path.shape
        t = 0
        while t < L:
            seg = path[:, :, t:t+seg_len]  # (N,d,<=seg_len)
            if seg.shape[2] < seg_len:
                if pad:
                    pad_width = seg_len - seg.shape[2]
                    seg = np.pad(seg, ((0,0),(0,0),(0,pad_width)),
                                 mode="constant", constant_values=pad_value)
                elif drop_last:
                    break
            out.append(seg)
            t += step
    return out

def _moving_average_same(x: np.ndarray, win: int) -> np.ndarray:
    """移动平均（same length）"""
    if win <= 1:
        return x
    k = np.ones(win, dtype=float) / float(win)
    return np.convolve(x, k, mode="same")

def _df_to_X(df: pd.DataFrame) -> np.ndarray:
    """
    df -> X, shape: (n_channels, L)
    默认第1列是时间，其余列是通道电压/信号
    """
    data = df.iloc[:, 1:].to_numpy(dtype=float)  # (L, n_channels)
    if np.isnan(data).any() or np.isinf(data).any():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data.T  # (n_channels, L)

def _extract_feat(
    X: np.ndarray,
    sos,
    smooth_win: int,
    mode: str,
    eps: float
) -> np.ndarray:
    """
    X: (n_channels, L) -> feat: (n_channels, L)
    """
    n_channels, L = X.shape
    feat = np.empty((n_channels, L), dtype=float)

    for ch in range(n_channels):
        xb = sosfiltfilt(sos, X[ch])        # 带通（零相位）
        env = np.abs(hilbert(xb))           # 包络

        if mode == "envelope":
            f = env
        elif mode == "power":
            f = env ** 2
        elif mode == "logpower":
            f = np.log(env ** 2 + eps)
        else:
            raise ValueError("mode 只能是 'envelope'/'power'/'logpower'")

        f = _moving_average_same(f, smooth_win)
        feat[ch] = f

    return feat

def _read_table(path) -> pd.DataFrame:
    path = str(path)
    p = path.lower()
    if p.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)

# -------------------------
# main function (改造版)
# -------------------------
def voltage_to_paths(
    df: pd.DataFrame,
    fs: int = 512,
    band=(80, 150),
    mode: str = "logpower",
    order: int = 4,
    smooth_sec: float = 0.125,
    zscore: bool = True,
    baseline_df: pd.DataFrame | None = None,   #
    eps: float = 1e-12,
    dtype=np.float32,
):
    """
    对 df 做 bandpower 特征，并（可选）使用 baseline_df 的统计量进行 z-score
    返回：
      paths=[path], path.shape=(n_channels, 1, L)
      feat_df: 与 df 同列结构（时间列 + 各通道列）
    """
    low, high = band
    if low <= 0 or high >= fs / 2:
        raise ValueError(f"band={band} 不合法：要求 0 < low < high < fs/2 (= {fs/2})")

    # 设计带通滤波器（sos更稳定）
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")

    # 平滑窗口点数
    smooth_win = int(round(smooth_sec * fs)) if smooth_sec is not None else 1
    smooth_win = max(smooth_win, 1)

    # 1) df 特征
    X = _df_to_X(df)  # (n_channels, L)
    feat = _extract_feat(X, sos=sos, smooth_win=smooth_win, mode=mode, eps=eps)

    # 2) baseline（来自 baseline_df）
    if zscore:
        if baseline_df is None:
            raise ValueError("zscore=True 时必须提供 baseline_df（例如 interictal 的 excelA 全段）")

        Xb = _df_to_X(baseline_df)
        base_feat = _extract_feat(Xb, sos=sos, smooth_win=smooth_win, mode=mode, eps=eps)

        mu = base_feat.mean(axis=1, keepdims=True)
        sd = base_feat.std(axis=1, keepdims=True) + 1e-8
        feat = (feat - mu) / sd

    # 输出 paths
    path = feat[:, np.newaxis, :].astype(dtype)  # (n_channels, 1, L)
    paths = [path]

    # 输出成与 df 相同的“表格格式”：时间列 + 通道列
    feat_df = pd.DataFrame(feat.T, columns=df.columns[1:])
    feat_df.insert(0, df.columns[0], df.iloc[:, 0].to_numpy())

    return paths, feat_df

# -------------------------
# run (你只需改这三行路径)
# -------------------------
if __name__ == "__main__":
    mode = 'cal'
    # if mode == 'tmp':
    #     ROOT = Path(__file__).resolve().parents[1]  # 当前脚本所在目录；需要时可改 parents[1]/[2]
    #     excelA_path = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_未压缩_task_interictal_run_01_data.csv"  # interictal：全段baseline
    #     excelB_path = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_task_未压缩_ictal_run_01_data.csv"  # ictal：全段数据
    #     c = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_ictal_110-140.xlsx"  # 输出保存位置
    #
    #     fs = 512
    #     # 读入数据
    #     dfB_full = _read_table(excelB_path)
    #
    #     t_raw = dfB_full.iloc[:, 0].to_numpy(dtype=float)
    #     mask_raw = (t_raw >= 110.0) & (t_raw <= 140.0)
    #     dfB_win = dfB_full.loc[mask_raw].copy().reset_index(drop=True)
    #     c.parent.mkdir(parents=True, exist_ok=True)
    #     dfB_win.to_excel(str(c), index=False)

    if mode == 'save':
        print('save')
        ROOT = Path(__file__).resolve().parents[1]  # 当前脚本所在目录；需要时可改 parents[1]/[2]
        excelA_path = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_未压缩_task_interictal_run_01_data.csv"   # interictal：全段baseline
        excelB_path = ROOT / "cal_on_eeg" / "seeg数据" / "HUP188_task_未压缩_ictal_run_01_data.csv"   # ictal：全段数据
        c = ROOT / "cal_on_eeg"/ "seeg数据"/ "HUP188_voltage_80-150HZ_interictal_110-140.xlsx"   # 输出保存位置

        fs = 512

        # 读入数据
        dfA = _read_table(excelA_path)
        dfB_full = _read_table(excelA_path)

        # 对 B 全段提特征，并用 A 全段做 baseline z-score
        paths_full, dfB_feat_full = voltage_to_paths(
            df=dfB_full,
            fs=fs,
            band=(80, 150),
            mode="logpower",
            smooth_sec=0.125,
            zscore=True   ,
            baseline_df=dfA,
        )

        # 从处理后的特征里截取 110-140s（时间列可信，直接按时间切）
        t = dfB_feat_full.iloc[:, 0].to_numpy(dtype=float)
        mask = (t >= 110.0) & (t <= 140.0)
        dfB_feat_win = dfB_feat_full.loc[mask].reset_index(drop=True)

        # 保存到 c（Excel）
        c.parent.mkdir(parents=True, exist_ok=True)
        dfB_feat_win.to_excel(str(c), index=False)
        print("saved:", c)

        # # 如果你也想得到 window 对应的 paths（161,1,Lwin）
        # feat_win = dfB_feat_win.iloc[:, 1:].to_numpy(dtype=float).T  # (n_channels, Lwin)
        # paths_win = [feat_win[:, np.newaxis, :].astype(np.float32)]
        # print("paths_full shape:", paths_full[0].shape)
        # print("paths_win  shape:", paths_win[0].shape)