import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# =========================
# 0) 配置：核函数顺序（用于画图更整齐）
# =========================
KERNEL_DISPLAY = {
    "5-fourier": "Fourier-5",
    "5-Polynomial": "Poly-5",
    "PhiPhysio": "Physio",
    "Polynomial+activation function": "Poly+Act",
}

# 建议：固定顺序（如果你的 summary.csv 中核名一致）
KERNEL_ORDER = [
    "5-fourier",
    "5-Polynomial",
    "PhiPhysio",
    "Polynomial+activation function",
]


def plot_figX_from_summary(
    summary_csv: Path,
    out_path: Path,
    metric_col: str = "NRMSE_over_std",
    metric_as_percent: bool = True,
    jitter_sd: float = 0.03,      # 散点抖动
    scatter_alpha: float = 0.65,  # 散点透明度
    fig_width: float = 8.,      # 与 Fig Y 同宽
    fig_height: float = 3.0
):
    df = pd.read_csv(summary_csv)
    df["kernel"] = df["phi_kernel"].astype(str)

    # 固定核顺序
    order = [k for k in KERNEL_ORDER if k in df["kernel"].unique()]
    if not order:
        order = sorted(df["kernel"].unique())

    # patient x kernel
    pv = df.pivot_table(index="patient", columns="kernel", values=metric_col, aggfunc="mean")
    pv = pv.reindex(columns=order)

    y = pv.copy()
    if metric_as_percent:
        y = y * 100.0

    xlabels = [KERNEL_DISPLAY.get(k, k) for k in order]

    # =========================
    # 单 panel figure：总宽度保持和 Fig Y 一致
    # =========================
    fig = plt.figure(figsize=(fig_width, fig_height))

    # 居中放置一个轴： [left, bottom, width, height]
    # 这样上半部分虽然只有一个 panel，但整体版式与下半图更对称
    ax = fig.add_axes([0.12, 0.18, 0.76, 0.72])

    # =========================
    # 仅保留箱线图 + 规整散点
    # =========================
    data = [y[c].dropna().values for c in order]
    ax.boxplot(data, labels=xlabels, showfliers=True)

    rng = np.random.default_rng(0)
    for i, c in enumerate(order, start=1):
        vals = y[c].dropna().values
        if len(vals) == 0:
            continue
        jitter = rng.normal(0, jitter_sd, size=len(vals))
        ax.scatter(
            np.full_like(vals, i, dtype=float) + jitter,
            vals,
            s=22,
            alpha=scatter_alpha,
        )

    ax.set_xticklabels(xlabels)

    # 取消纵坐标文字与标题文字
    ax.set_ylabel("")
    ax.set_title("")

    ax.grid(True, alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved Fig X:", out_path)


# =========================
# 2) 读取每个 run_dir 下的 per-node 数组（支持 npz 或 npy）
# =========================
def _find_one(run_dir: Path, patterns):
    for pat in patterns:
        hits = list(run_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def load_per_node_arrays(run_dir: Path):
    """
    期望得到：
      RMAE_raw_per_node, RMAE_tau_per_node, MAE_per_node, Bias_per_node
    支持：
      - run_dir/metrics_arrays.npz （推荐）
      - run_dir 下若干 .npy（用通配符匹配）
    """
    npz = run_dir / "metrics_arrays.npz"
    if npz.exists():
        z = np.load(npz)
        return {
            "RMAE_raw_per_node": z["RMAE_raw_per_node"],
            "RMAE_tau_per_node": z["RMAE_tau_per_node"],
            "MAE_per_node": z["MAE_per_node"],
            "Bias_per_node": z["Bias_per_node"],
        }

    # 若是单独 .npy 文件
    f_raw = _find_one(run_dir, ["*RMAE_raw_per_node*.npy", "*RMAEraw*.npy", "*rmae_raw*.npy"])
    f_tau = _find_one(run_dir, ["*RMAE_tau_per_node*.npy", "*RMAEtau*.npy", "*rmae_tau*.npy"])
    f_mae = _find_one(run_dir, ["*MAE_per_node*.npy", "*mae_per_node*.npy"])
    f_bias = _find_one(run_dir, ["*Bias_per_node*.npy", "*bias_per_node*.npy"])

    missing = [name for name, f in [("raw", f_raw), ("tau", f_tau), ("mae", f_mae), ("bias", f_bias)] if f is None]
    if missing:
        raise FileNotFoundError(f"Missing per-node npy files in {run_dir}: {missing}")

    return {
        "RMAE_raw_per_node": np.load(f_raw),
        "RMAE_tau_per_node": np.load(f_tau),
        "MAE_per_node": np.load(f_mae),
        "Bias_per_node": np.load(f_bias),
    }


# =========================
# 3) Fig Y：代表性患者的节点级误差与偏置（你给的三联图）
# =========================
def plot_figY_patient_node_metrics(
    base_dir: Path,
    patient: int,
    phi_kernel: str,
    local_kernel: str,
    out_path: Path,
    fig_width: float = 8.0,    # 节点数减少后，宽度缩小
    fig_height: float = 3,   # 单张图高度可适当紧凑
    show_xlabel: bool = False
):
    run_dir = base_dir / f"HUP{patient}" / f"phi_{phi_kernel}_local_{local_kernel}"
    arrays = load_per_node_arrays(run_dir)

    r_raw = arrays["RMAE_raw_per_node"].astype(float)
    r_tau = arrays["RMAE_tau_per_node"].astype(float)
    bias  = arrays["Bias_per_node"].astype(float)

    N = len(bias)
    x = np.arange(N)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 自动拆分输出文件名
    out_path_rmae = out_path.with_name(out_path.stem + "_rmae" + out_path.suffix)
    out_path_bias = out_path.with_name(out_path.stem + "_bias" + out_path.suffix)

    # =========================
    # Figure 1: RMAE per node
    # =========================
    fig1, ax1 = plt.subplots(figsize=(fig_width, fig_height))

    ax1.bar(x, r_raw, alpha=0.7, width=0.8, label="RMAE_raw")
    ax1.bar(x, r_tau, alpha=0.5, width=0.8, label=r"RMAE$_{\tau}$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=2, fontsize=9, frameon=False)

    if show_xlabel:
        ax1.set_xlabel("Node index")
    else:
        ax1.set_xlabel("")
        ax1.set_xticklabels([])

    fig1.tight_layout()
    fig1.savefig(out_path_rmae, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # =========================
    # Figure 2: Bias per node
    # =========================
    fig2, ax2 = plt.subplots(figsize=(fig_width+0.3, fig_height))

    ax2.bar(x, bias, alpha=0.7, width=0.8)
    ax2.axhline(0.0, linewidth=1, color="black")
    ax2.grid(True, alpha=0.3)

    if show_xlabel:
        ax2.set_xlabel("Node index")
    else:
        ax2.set_xlabel("")
        ax2.set_xticklabels([])

    fig2.tight_layout()
    fig2.savefig(out_path_bias, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print("saved Fig Y (RMAE):", out_path_rmae)
    print("saved Fig Y (Bias):", out_path_bias)


# =========================
# 4) 可选：自动选“代表性患者/核”
#    - 选每个患者的最佳核（NRMSE最小）
#    - 再选离全体中位数最近的患者作为“代表”
# =========================
def pick_representative_case(summary_csv: Path, metric_col="NRMSE_over_std"):
    df = pd.read_csv(summary_csv)
    df["kernel"] = df["phi_kernel"].astype(str)

    # 每个患者选最优核（metric最小）
    idx = df.groupby("patient")[metric_col].idxmin()
    best = df.loc[idx].copy()

    # 直接选误差最小的患者
    row = best.loc[best[metric_col].idxmin()]

    return int(row["patient"]), str(row["phi_kernel"]), str(row["local_kernel"]), float(row[metric_col])


# =========================
# 5) main：你只要改 base_dir / summary_csv / 输出路径
# =========================
if __name__ == "__main__":
    ROOT=Path(__file__).resolve().parent
    # 你上传的汇总表（把路径改成你本地/服务器实际位置）
    summary_csv =Path("result/final_eeg_results_IALS/summary.csv")

    # 结果根目录：包含 HUPxxx/phi_..._local_.../ 的那个目录
    base_dir = Path("result") / "final_eeg_results_IALS"

    out_dir = Path("paper_figs")
    out_dir.mkdir(parents=True, exist_ok=True)

  #  ---- Fig X（跨患者汇总）----
    plot_figX_from_summary(
        summary_csv=summary_csv,
        out_path=out_dir / "FigX_cohort_NRMSE.png",
        metric_col="NRMSE_over_std",
        metric_as_percent=True,
    )

    # ---- Fig Y（代表性患者节点级）----
    pid, phi, local, val = pick_representative_case(summary_csv, metric_col="NRMSE_over_std")
    print(f"[Representative] patient={pid}, phi={phi}, local={local}, NRMSE_over_std={val:.4f}")
    pid = 133
    local = 'LocalSmallStrong'
    phi = 'PhiPhysio'

    plot_figY_patient_node_metrics(
        base_dir=base_dir,
        patient=pid,
        phi_kernel=phi,
        local_kernel=local,
        out_path=out_dir / f"FigY_HUP{pid}_node_metrics.png",
    )
