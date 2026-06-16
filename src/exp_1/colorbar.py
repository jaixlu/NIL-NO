import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

mpl.rcParams.update({
    "font.family": "DejaVu Sans",   # 可改成 "Times New Roman" 等
    "font.size": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
})

def make_colorbar(
    vmin, vmax, label, orientation,
    out_pdf, out_png,
    cmap="jet",
    tick_count=6,
    dpi_png=600,
    transparent=True,
    side="right",          # 仅对竖版生效："right" or "left"
):
    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    if orientation == "vertical":
        fig = plt.figure(figsize=(1.15, 3.4))
        cax = fig.add_axes([0.42, 0.08, 0.18, 0.86*1.5])
    elif orientation == "horizontal":
        fig = plt.figure(figsize=(3.4, 1.0))
        cax = fig.add_axes([0.08, 0.45, 0.86*1.5, 0.22])
    else:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")

    cb = fig.colorbar(sm, cax=cax, orientation=orientation)

    ticks = [vmin + i * (vmax - vmin) / (tick_count - 1) for i in range(tick_count)]
    cb.set_ticks(ticks)

    # 小刻度
    if orientation == "vertical":
        cb.ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
    else:
        cb.ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))

    cb.set_label(label, fontsize=10, labelpad=6)

    cb.ax.tick_params(which="major", length=3.5, width=0.8, labelsize=9, pad=2)
    cb.ax.tick_params(which="minor", length=2.0, width=0.6)
    cb.outline.set_linewidth(0.8)

    # =========================
    # 关键：竖版左右侧切换
    # =========================
    if orientation == "vertical":
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right' for vertical colorbar")

        cb.ax.yaxis.set_ticks_position(side)
        cb.ax.yaxis.set_label_position(side)

        # 确保刻度只显示在指定侧（更“期刊化”）
        if side == "left":
            cb.ax.tick_params(left=True, right=False)
        else:
            cb.ax.tick_params(left=False, right=True)

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02, transparent=transparent)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.02, dpi=dpi_png, transparent=transparent)
    plt.close(fig)

# 竖版：右侧（原版）
make_colorbar(
    vmin=0, vmax=150,
    label="Stress(MPa)",
    orientation="vertical",
    out_pdf="../../results/colorbar_stress_0_150_vertical_right.pdf",
    out_png="../../results/colorbar_stress_0_150_vertical_right.png",
    tick_count=6,
    side="right"
)

# 竖版：左侧（新增）
make_colorbar(
    vmin=0, vmax=150,
    label="Stress(MPa)",
    orientation="vertical",
    out_pdf="../../results/colorbar_stress_0_150_vertical_left.pdf",
    out_png="../../results/colorbar_stress_0_150_vertical_left.png",
    tick_count=6,
    side="left"
)

# 横版保持不变
make_colorbar(
    vmin=0, vmax=30,
    label="Error(MPa)",
    orientation="horizontal",
    out_pdf="../../results/colorbar_error_0_30_horizontal.pdf",
    out_png="../../results/colorbar_error_0_30_horizontal.png",
    tick_count=6
)

print("Done. Exported vertical (left/right) + horizontal.")
