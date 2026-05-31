import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from pathlib import Path


# =========================================================
# 1) IO
# =========================================================
def load_matrix_npy(path: Path, zero_diag: bool = True) -> np.ndarray:
    A = np.load(path).astype(float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square 2D, got {A.shape} from {path}")
    if zero_diag:
        A = A.copy()
        np.fill_diagonal(A, 0.0)
    return A


# =========================================================
# 2) Utilities
# =========================================================
def reorder_by_reference(A_dict: dict[str, np.ndarray], ref_name: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    用参考矩阵的节点强度统一排序，保证所有 dict 使用同一节点顺序。
    """
    if ref_name not in A_dict:
        raise ValueError(f"ref_name={ref_name} not in {list(A_dict.keys())}")

    A_ref = A_dict[ref_name]
    score = A_ref.sum(axis=0) + A_ref.sum(axis=1)
    order = np.argsort(score)[::-1]

    A_sorted = {
        k: A[np.ix_(order, order)]
        for k, A in A_dict.items()
    }
    return A_sorted, order


def best_local_patch(diff_signed: np.ndarray, patch_size: int = 10) -> tuple[int, int, int, int]:
    """
    在 signed difference 上寻找局部 Frobenius 范数最大的 patch。
    只返回 patch 坐标，不返回任何分数。
    """
    n, m = diff_signed.shape
    if n < patch_size or m < patch_size:
        raise ValueError(f"patch_size={patch_size} is larger than matrix shape {diff_signed.shape}")

    best_score = -np.inf
    best = (0, patch_size, 0, patch_size)

    for r0 in range(n - patch_size + 1):
        r1 = r0 + patch_size
        for c0 in range(m - patch_size + 1):
            c1 = c0 + patch_size
            block = diff_signed[r0:r1, c0:c1]
            score = np.linalg.norm(block, ord="fro")
            if score > best_score:
                best_score = score
                best = (r0, r1, c0, c1)

    return best


def common_abs_vmax(diff_abs_list: list[np.ndarray], q: float = 99.0) -> float:
    """
    所有绝对值差分图共用同一个色标上限。
    """
    vals = np.concatenate([D.ravel() for D in diff_abs_list])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    vmax = float(np.percentile(vals, q))
    return max(vmax, 1e-8)


def white_to_blue_cmap():
    """
    单调顺序色图：
      0 -> 白色
      小值 -> 浅蓝
      大值 -> 深蓝
    """
    base = plt.get_cmap("Blues")
    colors = base(np.linspace(0.0, 0.88, 256))
    colors[0] = np.array([1, 1, 1, 1])  # 强制 0 为纯白
    return LinearSegmentedColormap.from_list("white_to_blue", colors)


# =========================================================
# 3) Plot
# =========================================================
def plot_three_local_absdiff_panels(
    A_dict: dict[str, np.ndarray],
    ref_name: str,
    out_png: Path,
    out_pdf: Path | None = None,
    patch_size: int = 10,
    q: float = 99.0,
):
    """
    生成 3 个 10x10 局部绝对值差分热图 + 1 个共享 colorbar。
    在每张图下方加上指定 xlabel。
    """
    if ref_name not in A_dict:
        raise ValueError(f"ref_name={ref_name} not in {list(A_dict.keys())}")

    # -----------------------------------------------------
    # 全局统一排序
    # -----------------------------------------------------
    A_dict_sorted, _ = reorder_by_reference(A_dict, ref_name=ref_name)
    A_ref = A_dict_sorted[ref_name]

    preferred_order = ["Fourier-5", "Poly-5", "Physio", "Poly+Act"]
    ordered_names = [n for n in preferred_order if n in A_dict_sorted]
    other_names = [n for n in ordered_names if n != ref_name]

    if len(other_names) != 3:
        raise ValueError(f"Expected exactly 3 non-reference dicts, got {len(other_names)}: {other_names}")

    # -----------------------------------------------------
    # 计算绝对值差分与局部 patch
    # -----------------------------------------------------
    patch_list = []
    all_abs_diffs = []

    for name in other_names:
        diff_signed = A_dict_sorted[name] - A_ref
        diff_abs = np.abs(diff_signed)
        all_abs_diffs.append(diff_abs)

        r0, r1, c0, c1 = best_local_patch(diff_signed, patch_size=patch_size)
        patch_abs = diff_abs[r0:r1, c0:c1]
        patch_list.append(patch_abs)

    # -----------------------------------------------------
    # 统一色标
    # -----------------------------------------------------
    vmax = common_abs_vmax(all_abs_diffs, q=q)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = white_to_blue_cmap()

    # -----------------------------------------------------
    # 学术风格参数
    # -----------------------------------------------------
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#666666",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    # 你指定的三个 xlabel（按从左到右固定顺序）
    panel_xlabels = [
        "5-fourier  87.3%",
        "5-Polynomial  24.8%",
        "Poly+Act  53.3%",
    ]

    # 3 个热图 + 右侧共享 colorbar
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    im = None
    for ax, patch_abs, xl in zip(axes, patch_list, panel_xlabels):
        im = ax.imshow(
            patch_abs,
            cmap=cmap,
            norm=norm,
            aspect="equal",
            interpolation="nearest"
        )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.set_xlabel(xl, fontsize=10, labelpad=8)

        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color("#666666")

    # 手动添加共享 colorbar
    fig.subplots_adjust(left=0.04, right=0.88, top=0.98, bottom=0.16, wspace=0.08)
    cax = fig.add_axes([0.90, 0.20, 0.022, 0.64])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("saved:", out_png)
    if out_pdf is not None:
        print("saved:", out_pdf)


# =========================================================
# 4) Main
# =========================================================
if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parent
    base_dir = ROOT_DIR / "result" / "final_eeg_results_IALS"

    HUP = 185
    num = 29

    matrix_paths = {
        "Fourier-5": base_dir / f"HUP{HUP}" / "phi_5-fourier_local_5-fourier" / f"matrix{num}.npy",
        "Poly-5":    base_dir / f"HUP{HUP}" / "phi_5-Polynomial_local_5-Polynomial" / f"matrix{num}.npy",
        "Physio":    base_dir / f"HUP{HUP}" / "phi_PhiPhysio_local_LocalSmallStrong" / f"matrix{num}.npy",
        "Poly+Act":  base_dir / f"HUP{HUP}" / "phi_Polynomial+activation function_local_tanh_zscore_5x2" / f"matrix{num}.npy",
    }

    ref_name = "Physio"

    missing = [str(p) for p in matrix_paths.values() if not p.exists()]
    if missing:
        print("[ERROR] Missing required files:")
        for p in missing:
            print("  -", p)
        raise SystemExit(1)

    A_dict = {
        name: load_matrix_npy(path, zero_diag=True)
        for name, path in matrix_paths.items()
    }

    out_dir = ROOT_DIR / "plots_matrix" / f"HUP{HUP}" / f"matrix{num}"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_three_local_absdiff_panels(
        A_dict=A_dict,
        ref_name=ref_name,
        out_png=out_dir / "local_absdiff_3panels.png",
        out_pdf=out_dir / "local_absdiff_3panels.pdf",
        patch_size=10,
        q=99.0,
    )