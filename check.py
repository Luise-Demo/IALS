import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import seaborn as sns
from matplotlib.colors import ListedColormap, LogNorm
import matplotlib.gridspec as gridspec

def load_matrix_npy(path: Path, zero_diag=True) -> np.ndarray:
    A = np.load(path).astype(float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square 2D, got {A.shape} from {path}")
    if zero_diag:
        A = A.copy()
        np.fill_diagonal(A, 0.0)
    return A


def common_vmax(A_list, q=99, nonneg=True):
    vals = np.concatenate([A.ravel() for A in A_list])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    if nonneg:
        vals = vals[vals >= 0]
        if len(vals) == 0:
            return 1.0
        return float(np.percentile(vals, q))
    else:
        return float(np.percentile(np.abs(vals), q))


# ----------------------------
# 2) Plot: 4 heatmaps (same scale)
# ----------------------------
def plot_A_grid(A_dict, out_png: Path, title="Learned interaction matrices A", nonneg=True):
    names = list(A_dict.keys())
    A_list = [A_dict[n] for n in names]

    vmax = common_vmax(A_list, q=99, nonneg=nonneg)
    vmin = 0.0 if nonneg else -vmax

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), squeeze=False)
    axes = axes.ravel()

    for i, name in enumerate(names):
        ax = axes[i]
        im = ax.imshow(A_dict[name], aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("source j"); ax.set_ylabel("target i")

    # single colorbar
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax)
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("saved:", out_png)


# ----------------------------
# 3) Plot: difference maps vs a reference kernel
# ----------------------------
def plot_A_diff_grid(A_dict, ref_name: str, out_png: Path, title=None):
    if ref_name not in A_dict:
        raise ValueError(f"ref_name={ref_name} not in {list(A_dict.keys())}")

    A_ref = A_dict[ref_name]
    names = [k for k in A_dict.keys() if k != ref_name]
    diffs = [A_dict[n] - A_ref for n in names]

    vmax = common_vmax(diffs, q=99, nonneg=False)
    vmin = -vmax

    fig, axes = plt.subplots(1, len(names), figsize=(5*len(names), 4), squeeze=False)
    axes = axes.ravel()

    for i, name in enumerate(names):
        ax = axes[i]
        im = ax.imshow(A_dict[name] - A_ref, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(f"{name} - {ref_name}")
        ax.set_xticks([]); ax.set_yticks([])

    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax)

    if title is None:
        title = f"Difference maps relative to {ref_name}"
    fig.suptitle(title, y=1.02)
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)


# ----------------------------
# 4) Plot: edge-wise std across kernels (where A is unstable)
# ----------------------------
def plot_A_std_heatmap(A_dict, out_png: Path, title="Edge-wise std across kernels"):
    A_stack = np.stack(list(A_dict.values()), axis=0)  # (K, N, N)
    A_std = A_stack.std(axis=0)

    vmax = common_vmax([A_std], q=99, nonneg=True)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(A_std, aspect="auto", vmin=0.0, vmax=vmax)
    plt.title(title)
    plt.xticks([]); plt.yticks([])
    plt.xlabel("source j"); plt.ylabel("target i")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


# ----------------------------
# 5) Plot: Frobenius distance bar (quantify difference)
# ----------------------------
def plot_frobenius_bar(A_dict, ref_name: str, out_png: Path, normalized=True):
    if ref_name not in A_dict:
        raise ValueError(f"ref_name={ref_name} not in {list(A_dict.keys())}")
    A_ref = A_dict[ref_name]
    denom = np.linalg.norm(A_ref, ord="fro") + 1e-12

    names, dists = [], []
    for name, A in A_dict.items():
        if name == ref_name:
            continue
        d = np.linalg.norm(A - A_ref, ord="fro")
        if normalized:
            d = d / denom
        names.append(name)
        dists.append(d)

    plt.figure(figsize=(7, 4))
    x = np.arange(len(names))
    plt.bar(x, dists)
    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylabel("||A - A_ref||_F / ||A_ref||_F" if normalized else "||A - A_ref||_F")
    plt.title(f"Matrix discrepancy vs reference ({ref_name})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)

# ----------------------------
# 0) IO
# ----------------------------
def load_json_file(file_path: Path):
    try:
        if not file_path.exists():
            raise FileNotFoundError(str(file_path))
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] failed to read {file_path}: {e}")
        return {}


def read_flows(json_path: Path) -> dict:
    payload = load_json_file(json_path)
    flows = payload.get("flows", {})
    if not flows:
        raise ValueError(f"No 'flows' in {json_path}")
    return flows


# ----------------------------
# 1) Extract per-node net vectors
# ----------------------------
def _extract_net_series(flows: dict, mode: str) -> pd.Series:
    """
    mode: "soz" or "NA"
    returns: pd.Series indexed by node name, values = net
    """
    per_node = flows.get(mode, {}).get("per_node", {})
    if not per_node:
        return pd.Series(dtype=float)

    # key names in your compute_flow_dicts
    if mode == "soz":
        net_key = "net_in_minus_out_expect_negative"
    elif mode == "NA":
        net_key = "net_in_minus_out_expect_positive"
    else:
        raise ValueError("mode must be 'soz' or 'NA'")

    data = {}
    for node, rec in per_node.items():
        if net_key in rec:
            data[str(node)] = float(rec[net_key])
        else:
            # fallback: find any key containing "net"
            cand = [k for k in rec.keys() if "net" in k.lower()]
            if cand:
                data[str(node)] = float(rec[cand[0]])

    return pd.Series(data, dtype=float).sort_index()


def _extract_in_out_series(flows: dict, mode: str) -> tuple[pd.Series, pd.Series]:
    """
    returns (in_series, out_series) for each node in mode group
    """
    per_node = flows.get(mode, {}).get("per_node", {})
    if not per_node:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    if mode == "soz":
        in_key, out_key = "in_NA_to_SOZ", "out_SOZ_to_NA"
    elif mode == "NA":
        in_key, out_key = "in_SOZ_to_NA", "out_NA_to_SOZ"
    else:
        raise ValueError("mode must be 'soz' or 'NA'")

    ins, outs = {}, {}
    for node, rec in per_node.items():
        if in_key in rec:
            ins[str(node)] = float(rec[in_key])
        if out_key in rec:
            outs[str(node)] = float(rec[out_key])

    return pd.Series(ins, dtype=float).sort_index(), pd.Series(outs, dtype=float).sort_index()


def _extract_totals(flows: dict, mode: str) -> dict:
    return flows.get(mode, {}).get("totals", {})


# ----------------------------
# 2) Build aligned DataFrames across kernels
# ----------------------------
def build_net_df(flow_paths: dict[str, Path], mode: str) -> pd.DataFrame:
    """
    flow_paths: {kernel_name: json_path}
    mode: "soz" or "NA"
    returns: DataFrame index=node, columns=kernel_name, values=net
    """
    series_list = []
    for name, p in flow_paths.items():
        flows = read_flows(p)
        s = _extract_net_series(flows, mode=mode)
        s.name = name
        series_list.append(s)

    if not series_list:
        return pd.DataFrame()

    df = pd.concat(series_list, axis=1)  # outer join by node
    return df


def build_totals_df(flow_paths: dict[str, Path], mode: str) -> pd.DataFrame:
    rows = []
    for name, p in flow_paths.items():
        flows = read_flows(p)
        totals = _extract_totals(flows, mode=mode)
        totals = {k: totals.get(k, np.nan) for k in totals.keys()}
        totals["kernel"] = name
        rows.append(totals)
    return pd.DataFrame(rows).set_index("kernel")


# ----------------------------
# 3) Plot helpers
# ----------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_per_node_net_overlay(df_net: pd.DataFrame, out_png: Path):
    """
    df_net: index=node, columns=kernels, values=net

    要求：
    1) 显示所有节点；
    2) 不显示 x 轴节点名；
    3) 线条较细；
    4) 使用与图7一致的配色；
    5) 图例放左上角；
    6) 保留外边框；
    7) y=0 使用有颜色的实线；
    8) 去掉 ylabel。
    """
    if df_net.empty:
        print("[INFO] empty df_net")
        return

    color_map = {
        "Poly+Act":   "#2F4B7C",
        "Poly-5":     "#6C8EBF",
        "Fourier-5":  "#8A6F5A",
        "Physio":     "#4F7C6A",

        # 兼容旧命名
        "Poly+act":      "#2F4B7C",
        "5-Polynomial":  "#6C8EBF",
        "5-fourier":     "#8A6F5A",
        "PhiPhysio":     "#4F7C6A",
    }

    order = df_net.mean(axis=1).sort_values().index
    dfp = df_net.loc[order]

    x = np.arange(len(dfp.index))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#666666",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, ax = plt.subplots(figsize=(10.5, 4.2))

    preferred_order = ["Fourier-5", "Poly-5", "Physio", "Poly+Act"]
    cols = list(dfp.columns)
    ordered_cols = [c for c in preferred_order if c in cols] + [c for c in cols if c not in preferred_order]

    for col in ordered_cols:
        ax.plot(
            x,
            dfp[col].values,
            color=color_map.get(col, "#444444"),
            linewidth=0.9,
            marker="o",
            markersize=1.8,
            alpha=0.90,
            label=col,
            zorder=2
        )

    # y=0 参考线：有颜色的实线
    ax.axhline(
        0.0,
        color="#B22222",
        linestyle="-",
        linewidth=1.2,
        zorder=1
    )

    ax.set_xlim(x.min(), x.max())
    ax.set_xticks([])

    # 去掉 ylabel
    ax.set_ylabel("")
    ax.set_title("")

    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.grid(axis="x", visible=False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#777777")
        spine.set_linewidth(0.8)

    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=8,
        frameon=True,
        facecolor="white",
        edgecolor="#999999",
        framealpha=1.0,
        handlelength=2.0,
        columnspacing=1.0
    )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)


def plot_net_boxplot(df_net: pd.DataFrame, title: str, out_png: Path):
    if df_net.empty:
        return
    plt.figure(figsize=(8, 4))
    data = [df_net[c].dropna().values for c in df_net.columns]
    plt.boxplot(data, labels=df_net.columns, showfliers=True)
    plt.axhline(0.0, linewidth=1)
    plt.ylabel("net (in - out)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)


def plot_pairwise_scatter(df_net: pd.DataFrame, title: str, out_png: Path, ref_kernel: str | None = None):
    """
    Show that per-node net is nearly identical across kernels.
    Uses ref_kernel vs others.
    """
    if df_net.empty or df_net.shape[1] < 2:
        return

    cols = list(df_net.columns)
    if ref_kernel is None or ref_kernel not in cols:
        ref_kernel = cols[0]

    others = [c for c in cols if c != ref_kernel]
    n = len(others)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    # shared limits
    vals = df_net[cols].to_numpy().ravel()
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return
    vmin, vmax = np.percentile(vals, [1, 99])
    pad = 0.05 * (vmax - vmin + 1e-12)
    lo, hi = vmin - pad, vmax + pad

    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows), squeeze=False)
    axes = axes.ravel()

    for i, c in enumerate(others):
        ax = axes[i]
        xy = df_net[[ref_kernel, c]].dropna()
        ax.scatter(xy[ref_kernel].values, xy[c].values, s=18)
        ax.plot([lo, hi], [lo, hi], linewidth=1)  # y=x
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{ref_kernel} net")
        ax.set_ylabel(f"{c} net")
        ax.set_title(f"{c}")
        ax.grid(True, alpha=0.3)

    # hide unused
    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)


def plot_totals_bars(df_totals: pd.DataFrame, keys: list[str], title: str, out_png: Path):
    if df_totals.empty:
        return
    plt.figure(figsize=(10, 4))
    x = np.arange(len(df_totals.index))
    width = 0.8 / max(1, len(keys))
    for i, k in enumerate(keys):
        if k not in df_totals.columns:
            continue
        plt.bar(x + i*width, df_totals[k].values, width=width, label=k)

    plt.xticks(x + 0.4, df_totals.index, rotation=30, ha="right")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("saved:", out_png)

def build_net_df_combined(flow_paths: dict[str, Path]) -> pd.DataFrame:
    """
    Returns:
      df_net: DataFrame with MultiIndex (group, node), columns = kernels, values = net
              group in {"SOZ", "NA"}
    """
    frames = []
    for kname, p in flow_paths.items():
        flows = read_flows(p)

        s_soz = _extract_net_series(flows, mode="soz")
        s_na  = _extract_net_series(flows, mode="NA")

        # MultiIndex (group, node)
        dfk = pd.concat(
            [s_soz, s_na],
            keys=["SOZ", "NA"],
            names=["group", "node"]
        ).to_frame(name=kname)

        frames.append(dfk)

    if not frames:
        return pd.DataFrame()

    df_net = pd.concat(frames, axis=1)  # outer join
    return df_net


# ----------------------------
# NEW) Plot: sorted forest/lollipop for per-node net consistency across kernels
# ----------------------------
def plot_net_sorted_forest(
    ax,
    df_net: pd.DataFrame,
    title: str,
    show_inset_corr: bool = True,
    ref_line_zero: bool = True,
):
    """
    df_net: index=(group,node), columns=kernels, values=net
    Visual:
      - small points: each kernel's per-node net (with slight y jitter)
      - big point + horizontal errorbar: mean ± std across kernels
      - SOZ nodes highlighted by marker style
      - y axis is "node rank" (no labels by default to avoid clutter)
    """
    if df_net.empty:
        ax.text(0.5, 0.5, "[empty df_net]", ha="center", va="center")
        ax.set_axis_off()
        return

    cols = list(df_net.columns)

    # per-node mean/std across kernels
    mu = df_net.mean(axis=1, skipna=True)
    sd = df_net.std(axis=1, skipna=True).fillna(0.0)

    # sort nodes by mean for alignment
    order = mu.sort_values().index
    dfp = df_net.loc[order]
    mu = mu.loc[order]
    sd = sd.loc[order]

    N = len(dfp.index)
    y = np.arange(N).astype(float)

    # group mask (SOZ vs NA)
    groups = pd.Index([idx[0] for idx in dfp.index])
    is_soz = (groups == "SOZ")

    # jitter for kernel points
    rng = np.random.default_rng(0)
    y_jit = {c: y + rng.uniform(-0.12, 0.12, size=N) for c in cols}

    # plot kernel points (small)
    for c in cols:
        ax.scatter(dfp[c].values, y_jit[c], s=12, alpha=0.55, label=c)

    # plot mean ± sd (forest)
    # SOZ: circle; NA: square
    # draw NA first then SOZ on top (for visibility)
    for mask, marker, ms, z in [(~is_soz, "s", 4.5, 2), (is_soz, "o", 5.5, 3)]:
        ax.errorbar(
            mu.values[mask],
            y[mask],
            xerr=sd.values[mask],
            fmt=marker,
            markersize=ms,
            capsize=1.8,
            linewidth=1.0,
            zorder=z
        )

    if ref_line_zero:
        ax.axvline(0.0, linestyle="--", linewidth=1.0)

    ax.set_title(title)
    ax.set_xlabel("per-node net (in - out)")
    ax.set_ylabel("node (sorted by mean net)")
    ax.set_yticks([])  # too many nodes to label; keep clean
    ax.grid(True, alpha=0.25)

    # legend (avoid too crowded: show kernels + SOZ/NA markers)
    # custom handles
    from matplotlib.lines import Line2D
    custom = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6, label="SOZ nodes"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=6, label="NA nodes"),
    ]
    # kernel handles: use first few if too many
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(custom + handles, [h.get_label() for h in custom] + labels,
              fontsize=8, ncol=2, loc="lower right", frameon=True)

    # optional: inset correlation among kernels (consistency summary)
    if show_inset_corr and len(cols) >= 2:
        corr = df_net[cols].corr(method="spearman")
        axins = ax.inset_axes([0.03, 0.05, 0.28, 0.42])  # [x0,y0,w,h] in axis fraction
        im = axins.imshow(corr.values, vmin=0.0, vmax=1.0, aspect="auto")
        axins.set_title("Spearman\ncorr", fontsize=8)
        axins.set_xticks(range(len(cols))); axins.set_yticks(range(len(cols)))
        axins.set_xticklabels(cols, rotation=90, fontsize=6)
        axins.set_yticklabels(cols, fontsize=6)
        # tiny colorbar
        cax = ax.inset_axes([0.32, 0.05, 0.015, 0.42])
        plt.colorbar(im, cax=cax)
        cax.tick_params(labelsize=6)


# ----------------------------
# NEW) Panel B: 4 A heatmaps (same scale) + per-node net forest (same patient)
# ----------------------------
def plot_panelB_matrix_plus_net(
    A_dict: dict[str, np.ndarray],
    df_net_combined: pd.DataFrame,
    out_png: Path,
    title: str,
    nonneg_A: bool = True,
):
    """
    Panel B:
      (Top) 2x2 heatmaps of A across kernels (common color scale)
      (Bottom) per-node net sorted forest/lollipop across kernels, SOZ vs NA highlighted
    """
    names = list(A_dict.keys())
    if len(names) != 4:
        raise ValueError(f"Panel B expects 4 kernels, got {len(names)}: {names}")

    A_list = [A_dict[n] for n in names]
    vmax = common_vmax(A_list, q=99, nonneg=nonneg_A)
    vmin = 0.0 if nonneg_A else -vmax

    fig = plt.figure(figsize=(12.5, 9.0))
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[1.0, 1.0, 1.25],
        hspace=0.25,
        wspace=0.15
    )

    # ---- (B1) 4 heatmaps ----
    heat_axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]

    im = None
    for ax, name in zip(heat_axes, names):
        im = ax.imshow(A_dict[name], aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("source $j$")
        ax.set_ylabel("target $i$")

    # shared colorbar for heatmaps
    cax = fig.add_axes([0.92, 0.43, 0.018, 0.45])
    fig.colorbar(im, cax=cax)

    # ---- (B2) net forest (SOZ+NA) ----
    ax_net = fig.add_subplot(gs[2, :])
    plot_net_sorted_forest(
        ax_net,
        df_net_combined,
        title="Functional projection: per-node net across kernels (SOZ highlighted)",
        show_inset_corr=True
    )

    fig.suptitle(title, y=0.98, fontsize=13)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)

def plot_A_grid_logviridis(
    A_dict: dict[str, np.ndarray],
    out_png: Path,
    title: str = "Learned interaction matrices A",
    q: float = 99,            # 用于统一 vmax 的分位数（稳健，避免极端值拉爆色标）
    vmin: float = 1e-3,       # LogNorm 下的最小正数
):
    """
    只绘制 2x2 四个热图：
      - cmap: white + viridis(128)
      - norm: LogNorm(vmin, vmax)  (四图共用)
      - mask: A==0
      - linecolor/linewidth: gray/0.1
      - 不显示 ticks，不叠加点/文字
    """
    names = list(A_dict.keys())
    if len(names) != 4:
        raise ValueError(f"Expected 4 kernels in A_dict, got {len(names)}: {names}")

    A_list = [A_dict[n] for n in names]

    # ---- 统一 vmax（对齐你 draw_heat_map 的 “LogNorm(vmin, vmax=max)” 思路，但做成四图共用）----
    vals = np.concatenate([A.ravel() for A in A_list])
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]  # LogNorm 必须 >0
    if len(vals) == 0:
        vmax = vmin * 10
    else:
        vmax = float(np.percentile(vals, q))
        vmax = max(vmax, vmin * 10)  # 防止 vmax 太小导致色标退化

    # ---- 你原代码的 cmap：0/被 mask 的地方呈白色，其余用 viridis ----
    cmap = ListedColormap(["white", *sns.color_palette("viridis", 128)])
    norm = LogNorm(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), squeeze=False)
    axes = axes.ravel()

    hm = None
    for ax, name in zip(axes, names):
        A = A_dict[name]
        dfA = pd.DataFrame(A)  # 不用节点名标签的话这样最干净
        hm = sns.heatmap(
            dfA,
            annot=False,
            cmap=cmap,
            norm=norm,
            mask=(dfA == 0),
            linecolor="gray",
            linewidths=0.1,
            cbar=False,         # 单独做一个共享 colorbar
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("source $j$")
        ax.set_ylabel("target $i$")

    # ---- 共享 colorbar（取任意一个 heatmap 的 QuadMesh）----
    # seaborn heatmap 的 mappable 在 ax.collections[0]
    mappable = axes[0].collections[0]
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cb = fig.colorbar(mappable, cax=cax)


    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)
def _common_lognorm(A_list, q=99, vmin=1e-3):
    vals = np.concatenate([A.ravel() for A in A_list])
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]  # LogNorm needs positive
    if len(vals) == 0:
        vmax = vmin * 10
    else:
        vmax = float(np.percentile(vals, q))
        vmax = max(vmax, vmin * 10)
    return LogNorm(vmin=vmin, vmax=vmax)


def _frobenius_discrepancy(A_dict, ref_name, normalized=True):
    if ref_name not in A_dict:
        raise ValueError(f"ref_name={ref_name} not in {list(A_dict.keys())}")
    A_ref = A_dict[ref_name]
    denom = np.linalg.norm(A_ref, ord="fro") + 1e-12
    rows = []
    for name, A in A_dict.items():
        if name == ref_name:
            continue
        d = np.linalg.norm(A - A_ref, ord="fro")
        if normalized:
            d = d / denom
        rows.append((name, float(d)))
    return rows

def _vertical_label(s: str, mode: str = "chars") -> str:
    """
    mode:
      - "chars": 每个字符换行（最严格纵向）
      - "words": 按非空格分词后逐词换行（适合 '5-Polynomial' 这种含符号的名字）
    """
    if mode == "chars":
        return "\n".join(list(s))
    elif mode == "words":
        # 用常见分隔符切一下，再逐段换行；同时保留分隔符信息
        # 简单稳健：直接把 '-' 和 '+' 两侧加换行
        s2 = s.replace("+", "\n+\n").replace("-", "\n-\n")
        return s2
    else:
        raise ValueError("mode must be 'chars' or 'words'")

def plot_A_grid_with_discrepancy_bar(
    A_dict: dict[str, np.ndarray],
    out_png: Path,
    ref_name: str = "PhiPhysio",
    title: str = "",
    q: float = 99,
    vmin: float = 1e-3,
    normalized: bool = True,
    bar_sort: bool = True,
    show_values: bool = True,
):
    """
    左：2×2 A heatmaps（同色标、LogNorm、mask=0、细网格）
    右：相对 ref 的差异条形图（横向 barh，美化版）
    """
    names = list(A_dict.keys())
    if len(names) != 4:
        raise ValueError(f"Expected 4 kernels, got {len(names)}: {names}")
    if ref_name not in A_dict:
        ref_name = names[0]

    A_list = [A_dict[n] for n in names]
    norm = _common_lognorm(A_list, q=q, vmin=vmin)
    cmap = ListedColormap(["white", *sns.color_palette("viridis", 128)])

    # ---- discrepancy data ----
    rows = _frobenius_discrepancy(A_dict, ref_name=ref_name, normalized=normalized)
    if bar_sort:
        rows = sorted(rows, key=lambda x: x[1])  # small -> large

    bar_names = [r[0] for r in rows]
    bar_vals  = np.array([r[1] for r in rows], dtype=float)

    # ---- layout: left heatmaps, right bar ----
    fig = plt.figure(figsize=(13.5, 6.5))
    outer = gridspec.GridSpec(1, 2, width_ratios=[2.35, 1.0], wspace=0.40)  # ✅ 加大左右间距

    # left: 2x2 heatmaps
    left = outer[0].subgridspec(2, 2, wspace=0.08, hspace=0.12)
    heat_axes = [
        fig.add_subplot(left[0, 0]),
        fig.add_subplot(left[0, 1]),
        fig.add_subplot(left[1, 0]),
        fig.add_subplot(left[1, 1]),
    ]

    mappable = None
    for ax, name in zip(heat_axes, names):
        A = A_dict[name]
        dfA = pd.DataFrame(A)

        sns.heatmap(
            dfA,
            cmap=cmap,
            norm=norm,
            mask=(dfA == 0),
            linecolor="gray",
            linewidths=0.1,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        mappable = ax.collections[0]

    # ✅ shared colorbar for heatmaps (方案A：绑定在 heat_axes 上，用 pad 控制间距)
    cb = fig.colorbar(
        mappable,
        ax=heat_axes,
        fraction=0.03,   # colorbar 厚度
        pad=0.04         # ✅ 热图与 colorbar 的间距（可调大到 0.06~0.08）
    )

    # right: discrepancy bar (beautified)
    axb = fig.add_subplot(outer[1])

    y = np.arange(len(bar_names))
    axb.barh(y, bar_vals)

    xlabel = r"$\|A-A_{\mathrm{ref}}\|_F/\|A_{\mathrm{ref}}\|_F$" if normalized else r"$\|A-A_{\mathrm{ref}}\|_F$"
    axb.set_xlabel(xlabel)

    # grid + remove spines (clean look)
    axb.grid(True, axis="x", alpha=0.25)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)

    # value labels
    if show_values:
        xmax = bar_vals.max() if len(bar_vals) else 1.0
        padv = 0.02 * (xmax + 1e-12)
        axb.set_xlim(0, xmax + 6 * padv)
        for yi, v in zip(y, bar_vals):
            axb.text(v + 2 * padv, yi, f"{v:.2f}", va="center", fontsize=9)

    # overall title (保留你的逻辑：你删掉标题就传 title="" 即可)
    if title:
        fig.suptitle(title, y=0.98, fontsize=13)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_png)

# ----------------------------
# 4) Main (one patient)
# ----------------------------
if __name__ == "__main__":
    # ============================
    # 0) Paths / config
    # ============================
    ROOT_DIR = Path(__file__).resolve().parent

    # choose ONE base_dir (keep the last one as effective)
    base_dir = ROOT_DIR / "result" / "final_eeg_results_IALS"

    HUP = 185   # change here
    num = 29    # which matrix{num}.npy to visualize

    flow_paths = {
        "5-fourier":     base_dir / f"HUP{HUP}" / "phi_5-fourier_local_5-fourier" / "flow_results.json",
        "5-Polynomial":  base_dir / f"HUP{HUP}" / "phi_5-Polynomial_local_5-Polynomial" / "flow_results.json",
        "PhiPhysio":     base_dir / f"HUP{HUP}" / "phi_PhiPhysio_local_LocalSmallStrong" / "flow_results.json",
        "Poly+Act":      base_dir / f"HUP{HUP}" / "phi_Polynomial+activation function_local_tanh_zscore_5x2" / "flow_results.json",
    }

    matrix_paths = {
        "5-fourier":     base_dir / f"HUP{HUP}" / "phi_5-fourier_local_5-fourier" / f"matrix{num}.npy",
        "5-Polynomial":  base_dir / f"HUP{HUP}" / "phi_5-Polynomial_local_5-Polynomial" / f"matrix{num}.npy",
        "PhiPhysio":     base_dir / f"HUP{HUP}" / "phi_PhiPhysio_local_LocalSmallStrong" / f"matrix{num}.npy",
        "Poly+Act":      base_dir / f"HUP{HUP}" / "phi_Polynomial+activation function_local_tanh_zscore_5x2" / f"matrix{num}.npy",
    }

    # ============================
    # 1) Sanity check IO
    # ============================
    missing = []
    for k, p in flow_paths.items():
        if not p.exists():
            missing.append(("flow", k, str(p)))
    for k, p in matrix_paths.items():
        if not p.exists():
            missing.append(("matrix", k, str(p)))

    if missing:
        print("[ERROR] Missing required files:")
        for typ, k, p in missing:
            print(f"  - {typ:6s} | {k:10s} | {p}")
        raise SystemExit(1)

    # ============================
    # 2) Load A (4 kernels)
    # ============================
    A_dict = {name: load_matrix_npy(p, zero_diag=True) for name, p in matrix_paths.items()}

    # ============================
    # 3) Build per-node net DF (SOZ + NA) across kernels
    #     This produces a MultiIndex DF: index=(group,node), columns=kernels
    # ============================
    df_net_combined = build_net_df_combined(flow_paths)

    if df_net_combined.empty:
        print("[WARN] df_net_combined is empty. Check 'flows'->'soz/NA'->'per_node' keys in JSON.")
        # still allow plotting A-only (optional)
        # raise SystemExit(1)

    out_dir = ROOT_DIR / "plots_matrix" / f"HUP{HUP}" / f"matrix{num}"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_A_grid_with_discrepancy_bar(
        A_dict=A_dict,
        out_png=out_dir / "A_grid_plus_discrepancy_bar.png",
        ref_name="5-fourier",
        title=f"HUP{HUP} |heatmaps + Frobenius discrepancy",
        q=99,
        vmin=1e-3,
        normalized=True,
        bar_sort=True,
        show_values=True,
    )

    # ============================
    # (Optional) Keep old extra diagnostics if you still want them
    # ============================
    # 1) A-only quick diagnostics (if needed)
    # out_dir_A = ROOT_DIR / "plots_matrix" / f"HUP{HUP}" / f"matrix{num}"
    # out_dir_A.mkdir(parents=True, exist_ok=True)
    # plot_A_grid(A_dict, out_png=out_dir_A / "A_grid.png",
    #             title=f"HUP{HUP} | matrix{num} | A across kernels", nonneg=True)
    # ref = "PhiPhysio"
    # plot_A_diff_grid(A_dict, ref_name=ref, out_png=out_dir_A / "A_diff_vs_ref.png",
    #                  title=f"HUP{HUP} | matrix{num} | A_k - A_{ref}")
    # plot_A_std_heatmap(A_dict, out_png=out_dir_A / "A_edgewise_std.png",
    #                    title=f"HUP{HUP} | matrix{num} | std_k(A_ij) across kernels")
    # plot_frobenius_bar(A_dict, ref_name=ref, out_png=out_dir_A / "A_frobenius_bar.png", normalized=True)
    # print("Extra A-diagnostics saved to:", out_dir_A)

    # # 2) Flow-only diagnostics (if needed)
    out_dir_flow = ROOT_DIR / "plots_flow" / f"HUP{HUP}"
    out_dir_flow.mkdir(parents=True, exist_ok=True)
    #
    df_soz_net = build_net_df(flow_paths, mode="NA")
    #
    # plot_per_node_net_overlay(
    #     df_soz_net,
    #     out_png=out_dir_flow / "NA_net_overlay.png",
    # )
    plot_pairwise_scatter(df_soz_net,
        title='',
        out_png=out_dir_flow / "NA_net_pairwise_scatter.png",
        ref_kernel="PhiPhysio")
    print("Extra flow-diagnostics saved to:", out_dir_flow)

