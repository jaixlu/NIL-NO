# -*- coding: utf-8 -*-
"""
Exp1 barplots (4-panel): ID/OOD x (Rel_L2 / Max_Stress_Rel_Err)

Input: an Excel file laid out like your screenshot (Sec-2/Sec-4/Sec-6 blocks).
Output: PNG + optional PDF/SVG.

Dependencies:
  pip install pandas openpyxl matplotlib
"""

from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =======================
# User config
# =======================
XLSX_PATH = Path("D:\第六篇论文代码及文献\论文撰写\第四章实验图\实验一-相同外形外推实验表格.xlsx")  # <-- 修改成你的路径
OUT_DIR = Path("D:\第六篇论文代码及文献\论文撰写\第四章实验图\exp1_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS = ["Sec-2", "Sec-4", "Sec-6"]
METHODS = ["our", "DeepOnet", "Geo-FNO", "NROM"]

# 期刊友好的配色（色盲友好-ish）
PALETTE = {
    "our": "#1b9e77",
    "DeepOnet": "#d95f02",
    "Geo-FNO": "#7570b3",
    "NROM": "#e7298a",
}

# 你表格里列的位置（按你截图的结构）
# col 0: method
# col 1: ID Rel_L2
# col 2: ID Max_Stress_Rel_Err
# col 4: OOD Rel_L2
# col 5: OOD Max_Stress_Rel_Err
COL_ID_REL_L2 = 1
COL_ID_MAX_STRESS = 2
COL_OOD_REL_L2 = 4
COL_OOD_MAX_STRESS = 5


# =======================
# Parsing helpers
# =======================
def _is_section_cell(x) -> bool:
    return isinstance(x, str) and re.match(r"^\s*Sec-\d+\s*$", x) is not None


def _is_method_cell(x) -> bool:
    return isinstance(x, str) and x.strip() in METHODS


def parse_exp1_table(xlsx_path: Path) -> pd.DataFrame:
    """
    Parse the screenshot-style Excel into a tidy dataframe:
      columns: section, method, ID_Rel_L2, ID_MaxStressRelErr, OOD_Rel_L2, OOD_MaxStressRelErr
    """
    df_raw = pd.read_excel(xlsx_path, header=None, engine="openpyxl")

    records = []
    for sec in SECTIONS:
        # 找到 Sec-x 这一行
        sec_rows = df_raw.index[df_raw[0] == sec].tolist()
        if not sec_rows:
            raise ValueError(f"Cannot find section row '{sec}' in first column. "
                             f"Check the excel layout or adjust the parser.")
        r0 = sec_rows[0]

        # 通常 r0+1 是表头，r0+2 开始是方法行
        r = r0 + 2
        while r < len(df_raw):
            cell0 = df_raw.iat[r, 0]
            if _is_section_cell(cell0) or (isinstance(cell0, str) and cell0.strip() == "") or pd.isna(cell0):
                # 到下一个分区或空行就结束
                break

            if _is_method_cell(cell0):
                m = cell0.strip()
                try:
                    rec = {
                        "section": sec,
                        "method": m,
                        "ID_Rel_L2": float(df_raw.iat[r, COL_ID_REL_L2]),
                        "ID_MaxStressRelErr": float(df_raw.iat[r, COL_ID_MAX_STRESS]),
                        "OOD_Rel_L2": float(df_raw.iat[r, COL_OOD_REL_L2]),
                        "OOD_MaxStressRelErr": float(df_raw.iat[r, COL_OOD_MAX_STRESS]),
                    }
                except Exception as e:
                    raise ValueError(
                        f"Failed to parse numeric metrics at row={r} section={sec} method={cell0}. "
                        f"Maybe the column indices differ from assumptions. Original error: {e}"
                    )
                records.append(rec)

            r += 1

    tidy = pd.DataFrame.from_records(records)
    # 校验：每个 section 是否都有四个方法
    for sec in SECTIONS:
        got = tidy[tidy["section"] == sec]["method"].tolist()
        missing = [m for m in METHODS if m not in got]
        if missing:
            raise ValueError(f"Section {sec} missing methods: {missing}. Parsed methods: {got}")
    return tidy


# =======================
# Plotting
# =======================
def plot_4panel_grouped_bars(tidy: pd.DataFrame, out_dir: Path) -> Path:
    """
    Create 2x2 subplots (ID/OOD x metric), grouped bars by section and method.
    """
    # Make matrices: shape (n_sections, n_methods)
    def mat_for(col: str) -> np.ndarray:
        mat = np.zeros((len(SECTIONS), len(METHODS)), dtype=float)
        for i, sec in enumerate(SECTIONS):
            for j, m in enumerate(METHODS):
                mat[i, j] = tidy[(tidy.section == sec) & (tidy.method == m)][col].values[0]
        return mat

    mats = {
        "ID_Rel_L2": mat_for("ID_Rel_L2"),
        "OOD_Rel_L2": mat_for("OOD_Rel_L2"),
        "ID_MaxStressRelErr": mat_for("ID_MaxStressRelErr"),
        "OOD_MaxStressRelErr": mat_for("OOD_MaxStressRelErr"),
    }

    # Figure style: academic-clean
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 15,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 13,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=300)  # 2x2 panel as requested

    panels = [
        ("ID_Rel_L2", "(a) ID(In-Distribution): Rel_L2", "Rel_L2"),
        ("OOD_Rel_L2", "(b) OOD-High(Extrapolation): Rel_L2", "Rel_L2"),
        ("ID_MaxStressRelErr", "(c) ID(In-Distribution): Max_Stress_Rel_Err", "Max_Stress_Rel_Err"),
        ("OOD_MaxStressRelErr", "(d) OOD-High(Extrapolation): Max_Stress_Rel_Err", "Max_Stress_Rel_Err"),
    ]

    x = np.arange(len(SECTIONS))
    width = 0.18
    offsets = [(j - (len(METHODS) - 1) / 2) * width for j in range(len(METHODS))]

    for ax, (key, title, ylabel) in zip(axes.flatten(), panels):
        mat = mats[key]
        for j, m in enumerate(METHODS):
            ax.bar(
                x + offsets[j],
                mat[:, j],
                width=width,
                label=m,
                color=PALETTE[m],
                edgecolor="black",
                linewidth=0.6,
            )

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("Sec-", "sec") for s in SECTIONS])
        ax.set_ylabel(ylabel)

        # subtle grid + clean spines
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Put one shared legend for the whole figure (cleaner for papers)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])  # leave space for legend

    out_png = out_dir / "Exp1_4Panel_Barplots.png"
    fig.savefig(out_png, bbox_inches="tight")
    # Optional vector output (recommended for journals)
    out_pdf = out_dir / "Exp1_4Panel_Barplots.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    tidy = parse_exp1_table(XLSX_PATH)
    out = plot_4panel_grouped_bars(tidy, OUT_DIR)
    print("Saved:", out)
    print("Also saved:", OUT_DIR / "Exp1_4Panel_Barplots.pdf")


if __name__ == "__main__":
    main()
