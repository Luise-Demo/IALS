import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# =========================
# 0. 基本配置
# =========================
DICT_COL = "phi_kernel"
NET_COL = "SOZ_total_net_in_minus_out_expect_negative"
NSOZ_COL = "n_soz"
PATIENT_COL = "patient"

# 图中显示顺序（固定）
DICT_ORDER = ["Poly+Act", "Poly-5", "Fourier-5", "Physio"]

# CSV / Excel 中真实字典名 -> 图中简写
RAW_TO_SHORT = {
    "polynomial+activation function": "Poly+Act",
    "5-polynomial": "Poly-5",
    "5-fourier": "Fourier-5",
    "phiphysio": "Physio",
}

# JCP风格：低饱和、印刷友好
DICT_COLORS = {
    "Poly+Act":   "#2F4B7C",  # muted navy
    "Poly-5":     "#6C8EBF",  # soft blue
    "Fourier-5":  "#8A6F5A",  # muted brown
    "Physio":     "#4F7C6A",  # muted green
}
DICT_MARKERS = {
    "Poly+Act": "o",
    "Poly-5": "s",
    "Fourier-5": "^",
    "Physio": "D",
}

NEG_COLOR = "#2F4B7C"       # mean < 0
POS_COLOR = "#B36A5E"       # mean >= 0
ZERO_LINE_COLOR = "#6E6E6E"
GRID_COLOR = "#EAEAEA"
SPINE_COLOR = "#7A7A7A"
CONNECT_LINE_COLOR = "#CFCFCF"


def canonicalize_raw_dict_name(x):
    """
    将 CSV 中真实字典名规范到图中简写。
    允许存在：
    - 前后空格
    - 单双引号
    - 大小写差异
    - 短横线样式差异
    """
    s = str(x).strip()
    s = s.strip("'").strip('"').strip()
    s = s.replace("–", "-").replace("—", "-")
    s_key = " ".join(s.split()).casefold()

    if s_key not in RAW_TO_SHORT:
        raise ValueError(
            f"检测到未知字典名: {x}\n"
            f"规范化后为: {s_key}\n"
            f"当前允许的原始字典名为: {list(RAW_TO_SHORT.keys())}"
        )
    return RAW_TO_SHORT[s_key]


def apply_publication_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.linewidth": 0.8,
        "axes.edgecolor": SPINE_COLOR,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })


def beautify_axis(ax, show_left_labels=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.7)
    ax.set_axisbelow(True)

    # 不显示横纵轴标题
    ax.set_xlabel("")
    ax.set_ylabel("")

    if not show_left_labels:
        ax.tick_params(axis="y", which="both", left=False, labelleft=False)


def load_and_prepare(csv_path: Path):
    df = pd.read_csv(csv_path)

    required_cols = [DICT_COL, NET_COL, NSOZ_COL, PATIENT_COL]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必要列: {col}")

    df = df.copy()

    # 真实字典名 -> 简写
    df["dict_short"] = df[DICT_COL].map(canonicalize_raw_dict_name)

    # 固定图中顺序
    df = df[df["dict_short"].isin(DICT_ORDER)].copy()
    df["dict_short"] = pd.Categorical(
        df["dict_short"],
        categories=DICT_ORDER,
        ordered=True
    )

    # per-SOZ-node net
    df["net_per_soz_node"] = df[NET_COL] / df[NSOZ_COL]

    # 按 patient mean 从负到正排序，供 7a / 7b 共用
    stats = (
        df.groupby(PATIENT_COL, observed=False)["net_per_soz_node"]
        .agg(mu="mean")
        .reset_index()
        .sort_values("mu")
        .reset_index(drop=True)
    )
    patient_order = stats[PATIENT_COL].tolist()

    df[PATIENT_COL] = pd.Categorical(
        df[PATIENT_COL],
        categories=patient_order,
        ordered=True
    )

    stats = (
        df.groupby(PATIENT_COL, observed=False)["net_per_soz_node"]
        .agg(mu="mean")
        .reset_index()
    )
    stats[PATIENT_COL] = pd.Categorical(
        stats[PATIENT_COL],
        categories=patient_order,
        ordered=True
    )
    stats = stats.sort_values(PATIENT_COL).reset_index(drop=True)

    y = np.arange(len(patient_order))
    y_map = {p: i for i, p in enumerate(patient_order)}
    df["y"] = df[PATIENT_COL].map(y_map).astype(float)
    stats["y"] = stats[PATIENT_COL].map(y_map).astype(float)

    return df, stats, patient_order


def plot_figure7a(df: pd.DataFrame, patient_order, basis_dir: Path):
    """
    7a: 四个字典各自的原始值在 0 两侧的分布
    - 不做上下错开
    - 同一患者四个点保持在同一条水平线上
    - 用短线连接同一患者的四个点
    """
    fig, ax = plt.subplots(figsize=(6.8, 8.2))

    # 先画每个患者的短连接线（按 x 从小到大连接）
    for p in patient_order:
        sub = df[df[PATIENT_COL] == p].copy().sort_values("net_per_soz_node")
        if len(sub) >= 2:
            y0 = float(sub["y"].iloc[0])
            ax.plot(
                sub["net_per_soz_node"].to_numpy(),
                np.full(len(sub), y0),
                color=CONNECT_LINE_COLOR,
                linewidth=1.1,
                alpha=0.85,
                zorder=1
            )

    # 再按 dictionary 画点；不做 y 方向偏移
    for d in DICT_ORDER:
        sub = df[df["dict_short"] == d].copy().sort_values(PATIENT_COL)

        ax.scatter(
            sub["net_per_soz_node"],
            sub["y"],
            s=34,
            marker=DICT_MARKERS[d],
            color=DICT_COLORS[d],
            edgecolors="white",
            linewidths=0.55,
            alpha=0.96,
            label=d,
            zorder=3
        )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1.2,
        color=ZERO_LINE_COLOR,
        dashes=(4, 3),
        zorder=0
    )

    ax.set_yticks(np.arange(len(patient_order)))
    ax.set_yticklabels(patient_order)

    # 左上角图例：显示简写，固定顺序
    ax.legend(
        loc="upper left",
        ncol=2,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.2,
        fontsize=10
    )

    beautify_axis(ax, show_left_labels=True)

    xa_min = df["net_per_soz_node"].min()
    xa_max = df["net_per_soz_node"].max()
    xr = xa_max - xa_min if xa_max > xa_min else 1.0
    ax.set_xlim(xa_min - 0.06 * xr, xa_max + 0.08 * xr)
    ax.set_ylim(-0.7, len(patient_order) - 0.3)

    plt.tight_layout()

    out_png = basis_dir / "figure7a_jcp_style.png"
    out_pdf = basis_dir / "figure7a_jcp_style.pdf"
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.show()


def plot_figure7b(stats: pd.DataFrame, patient_order, basis_dir: Path):
    """
    7b: 每个患者跨四字典平均值在 0 两侧的情况
    - 不画区间
    - 用 lollipop / stem 风格
    - 左下角只保留 n 和 mean<0 比例
    """
    fig, ax = plt.subplots(figsize=(4.8, 8.2))

    mu = stats["mu"].to_numpy()
    yy = stats["y"].to_numpy()

    for x, y0 in zip(mu, yy):
        c = NEG_COLOR if x < 0 else POS_COLOR

        ax.hlines(
            y0,
            xmin=min(0, x),
            xmax=max(0, x),
            color=c,
            linewidth=1.6,
            alpha=0.82,
            zorder=1
        )

        ax.scatter(
            x,
            y0,
            s=42,
            color=c,
            edgecolors="white",
            linewidths=0.6,
            zorder=2
        )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1.2,
        color=ZERO_LINE_COLOR,
        dashes=(4, 3),
        zorder=0
    )

    # 左下角说明
    n_sub = len(stats)
    n_mean_neg = int((stats["mu"] < 0).sum())
    txt = f"n={n_sub}  |  mean<0: {n_mean_neg}/{n_sub} ({n_mean_neg / n_sub:.0%})"
    ax.text(
        0.02, 0.015, txt,
        transform=ax.transAxes,
        fontsize=10,
        va="bottom"
    )

    ax.set_yticks(np.arange(len(patient_order)))
    ax.set_yticklabels(patient_order)

    beautify_axis(ax, show_left_labels=True)

    xb_min = min(mu.min(), 0)
    xb_max = max(mu.max(), 0)
    xr = xb_max - xb_min if xb_max > xb_min else 1.0
    ax.set_xlim(xb_min - 0.08 * xr, xb_max + 0.08 * xr)
    ax.set_ylim(-0.7, len(patient_order) - 0.3)

    plt.tight_layout()

    out_png = basis_dir / "figure7b_jcp_style.png"
    out_pdf = basis_dir / "figure7b_jcp_style.pdf"
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    apply_publication_style()

    ROOT = Path(__file__).resolve().parents[1]
    basis_dir = ROOT / "cal_on_realdata" / "result" / "final_eeg_results_IALS"
    csv_path = basis_dir / "flow_summary.csv"

    df, stats, patient_order = load_and_prepare(csv_path)

    plot_figure7a(df, patient_order, basis_dir)
    plot_figure7b(stats, patient_order, basis_dir)