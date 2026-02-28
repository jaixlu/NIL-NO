import os, json
import numpy as np
import pandas as pd

from scipy.interpolate import LinearNDInterpolator, CloughTocher2DInterpolator, NearestNDInterpolator

def pca_project_to_2d(X):
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    basis = Vt[:2].T  # (3,2)
    U = Xc @ basis
    return U, mean.reshape(-1), basis

def project_xyz_to_uv(xyz, mean, basis):
    return (xyz - mean.reshape(1, 3)) @ basis  # (N,2)

def interp_stress_to_template(uv_case, sig_case, uv_template):
    sig_case = sig_case.reshape(-1)

    # smoother if possible
    try:
        itp = CloughTocher2DInterpolator(uv_case, sig_case)
        pred = itp(uv_template)
    except Exception:
        itp = LinearNDInterpolator(uv_case, sig_case)
        pred = itp(uv_template)

    pred = np.asarray(pred, dtype=np.float64)

    # fill NaNs outside convex hull
    if np.any(np.isnan(pred)):
        nn = NearestNDInterpolator(uv_case, sig_case)
        pred_nn = nn(uv_template)
        pred[np.isnan(pred)] = pred_nn[np.isnan(pred)]
    return pred

def convert_one_section(coord_stress_csv, load_csv, out_dir, section_id: int,
                        xyz_cols_idx=(2,3,4),  # 0-based: 第3/4/5列是xyz（默认）
                        ):
    """
    coord_stress_csv (JY_*_processed):
      col0: case
      col1: stress (真实应力)
      col2.. : xyz ... (默认取 col2,3,4 作为 x,y,z)
    load_csv (JY_*):
      col0: case
      col1..: Fx,Fy,Fz,Mx,My,Mz,Fr,Mr (8维)
    """
    os.makedirs(out_dir, exist_ok=True)

    cs = pd.read_csv(coord_stress_csv)
    ld = pd.read_csv(load_csv)

    # --- 列定义（按你最新说明） ---
    case_col = cs.columns[0]
    stress_col = cs.columns[1]
    x_col = cs.columns[xyz_cols_idx[0]]
    y_col = cs.columns[xyz_cols_idx[1]]
    z_col = cs.columns[xyz_cols_idx[2]]

    load_case_col = ld.columns[0]
    load_cols = list(ld.columns[1:])  # 8维载荷

    # --- 工况对齐 ---
    cases = sorted(list(set(cs[case_col]).intersection(set(ld[load_case_col]))))
    if not cases:
        raise ValueError(f"[sec{section_id}] coord_stress 与 load 表没有共同工况名，请检查。")

    # --- 模板：第一个工况 ---
    cid0 = cases[0]
    sub0 = cs[cs[case_col] == cid0][[x_col, y_col, z_col, stress_col]].copy()
    sub0 = sub0.sort_values([x_col, y_col, z_col], kind="mergesort")

    xyz_template = sub0[[x_col, y_col, z_col]].to_numpy(dtype=np.float64)
    np.save(os.path.join(out_dir, f"XYZ_sec{section_id}.npy"), xyz_template.astype(np.float32))
    n_template = xyz_template.shape[0]

    uv_template, mean, basis = pca_project_to_2d(xyz_template)
    uv_min, uv_max = uv_template.min(0, keepdims=True), uv_template.max(0, keepdims=True)
    uv_template_norm = (uv_template - uv_min) / (uv_max - uv_min + 1e-12)

    # --- 每个工况：插值到模板点 ---
    Sigma_cols = []
    for cid in cases:
        sub = cs[cs[case_col] == cid][[x_col, y_col, z_col, stress_col]].copy()
        sub = sub.sort_values([x_col, y_col, z_col], kind="mergesort")

        xyz = sub[[x_col, y_col, z_col]].to_numpy(dtype=np.float64)
        sig = sub[[stress_col]].to_numpy(dtype=np.float64).reshape(-1)

        uv_case = project_xyz_to_uv(xyz, mean, basis)
        sig_on_tpl = interp_stress_to_template(uv_case, sig, uv_template)
        Sigma_cols.append(sig_on_tpl.astype(np.float32))

    Sigma = np.stack(Sigma_cols, axis=1)  # (Ntpl, Nsample)
    ns = len(cases)

    # --- XY 存盘格式：建议存成 (Npoint,2,Nsample) 以匹配 v2 的 permute(2,0,1) ---
    XY = np.zeros((n_template, 2, ns), dtype=np.float32)
    XY[:, :, :] = uv_template_norm[:, :, None]  # (Ntpl,2,1) broadcast -> (Ntpl,2,Ns)

    # rr: (8,Nsample)
    ld_idx = ld.set_index(load_case_col).loc[cases]
    rr = ld_idx[load_cols].to_numpy(dtype=np.float32).T

    # --- sanity check：应力范围 ---
    sig_min, sig_max = float(np.min(Sigma)), float(np.max(Sigma))
    neg_ratio = float(np.mean(Sigma < 0))
    print(f"[sec{section_id}] Sigma range: {sig_min:.3f} ~ {sig_max:.3f}, neg_ratio={neg_ratio:.4f}")

    # --- 保存（带 section_id） ---
    np.save(os.path.join(out_dir, f"XY_sec{section_id}.npy"), XY)
    np.save(os.path.join(out_dir, f"Sigma_sec{section_id}.npy"), Sigma)
    np.save(os.path.join(out_dir, f"rr_sec{section_id}.npy"), rr)

    meta = {
        "section_id": section_id,
        "coord_stress_csv": os.path.basename(coord_stress_csv),
        "load_csv": os.path.basename(load_csv),
        "cases": [str(c) for c in cases],
        "template_case": str(cid0),
        "npoints_template": int(n_template),
        "nsamples": int(ns),
        "rr_dim": int(rr.shape[0]),
        "xyz_cols": [x_col, y_col, z_col],
        "stress_col": stress_col,
        "pca_mean": mean.tolist(),
        "pca_basis": basis.tolist(),
        "uv_min": uv_min.reshape(-1).tolist(),
        "uv_max": uv_max.reshape(-1).tolist(),
        "note": "Stress read from column 2; xyz from later columns; resampled to template via 2D interpolation."
    }
    with open(os.path.join(out_dir, f"meta_sec{section_id}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] sec{section_id} -> {out_dir} | XY {XY.shape} Sigma {Sigma.shape} rr {rr.shape}")

def main():
    RAW_DIR = "../Data/raw"          # 你索引的7个截面文件所在目录
    OUT_ROOT = "processed"   # 总输出目录
    os.makedirs(OUT_ROOT, exist_ok=True)

    for sid in range(1, 8):
        coord_path = os.path.join(RAW_DIR, "stress_and_coord", f"JY_{sid}_processed.csv")
        load_path  = os.path.join(RAW_DIR, "force", f"JY_{sid}.csv")

        if not os.path.exists(coord_path):
            raise FileNotFoundError(f"missing: {coord_path}")
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"missing: {load_path}")

        out_dir = os.path.join(OUT_ROOT, f"sec{sid}")
        convert_one_section(coord_path, load_path, out_dir, sid)

if __name__ == "__main__":
    main()
