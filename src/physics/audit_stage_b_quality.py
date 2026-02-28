import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.train.dataset import build_dataset
from src.physics.saint_venant import SaintVenantModule
from src.physics.analytical_solver import MinimumPotentialSolver


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_stage_a_artifacts(processed_dir, device):
    """
    Load Stage-A artifacts for each section:
      C:     (k_can, k_geo)
      evecs:  (N, k_geo)
      area:   (N, 1)
      hks:    (N, T)
      nodes:  (N, 3)
    """
    sec_map = {}
    for fn in os.listdir(processed_dir):
        if not (fn.startswith("section_") and fn.endswith("_geo.pt")):
            continue
        sec_id = int(fn.split("_")[1])
        path = os.path.join(processed_dir, fn)

        try:
            data = torch.load(path, map_location=device, weights_only=False)
        except Exception:
            data = torch.load(path, map_location=device)

        def to_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.float().to(device)
            return torch.from_numpy(x).float().to(device)

        C = to_tensor(data["C"])
        evecs = to_tensor(data["evecs"])
        nodes = to_tensor(data["nodes"])
        hks = to_tensor(data["hks"])

        if "area_weights" in data:
            area = to_tensor(data["area_weights"])
        else:
            area = torch.ones(nodes.shape[0], device=device)

        if area.dim() == 1:
            area = area.unsqueeze(-1)

        sec_map[sec_id] = dict(C=C, evecs=evecs, nodes=nodes, hks=hks, area=area)

    return sec_map


def mass_project(evecs, area, signal):
    """
    alpha = Phi^T M f
    evecs: (N, k), area: (N, 1), signal: (N, C)
    """
    if area.dim() == 1:
        area = area.unsqueeze(-1)
    return evecs.transpose(0, 1) @ (signal * area)


def to_canonical(P_phys, C, evecs, area):
    alpha = mass_project(evecs, area, P_phys)   # (k_geo, 3)
    return C @ alpha                            # (k_can, 3)


def low_freq_ratio(P_can, k0):
    eps = 1e-12
    e_all = float((P_can ** 2).sum().item())
    e_low = float((P_can[:k0, :] ** 2).sum().item())
    return e_low / (e_all + eps)


def mmd_rbf(X, Y, sigma=None):
    """
    Maximum Mean Discrepancy with RBF kernel.
    Uses median heuristic if sigma is None.
    """
    n = X.shape[0]
    m = Y.shape[0]
    if n == 0 or m == 0:
        return float("nan")

    XX = np.sum(X**2, axis=1, keepdims=True)
    YY = np.sum(Y**2, axis=1, keepdims=True)

    Dxx = XX + XX.T - 2 * X @ X.T
    Dyy = YY + YY.T - 2 * Y @ Y.T
    Dxy = XX + YY.T - 2 * X @ Y.T

    if sigma is None:
        dists = np.concatenate([Dxy.flatten(), Dxx.flatten(), Dyy.flatten()])
        dists = dists[dists > 0]
        sigma = np.sqrt(0.5 * np.median(dists)) if dists.size > 0 else 1.0

    gamma = 1.0 / (2.0 * sigma**2 + 1e-12)
    Kxx = np.exp(-gamma * Dxx)
    Kyy = np.exp(-gamma * Dyy)
    Kxy = np.exp(-gamma * Dxy)

    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    mmd = Kxx.sum() / (n * (n - 1) + 1e-12) + Kyy.sum() / (m * (m - 1) + 1e-12) - 2.0 * Kxy.mean()
    return float(mmd)


def main():
    set_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Config ---
    data_root = "../../data"
    phase1_root = "../../"
    processed_dir = os.path.join(phase1_root, "src/geometry/data/processed/geometry")
    ckpt_path = os.path.join(phase1_root, "src/physics/data/checkpoints/stage_b_saint_venant_final.pth")

    HOLDOUT_SEC_ID = 0
    k0 = 16
    max_per_group = 256  # subsample for MMD

    # --- Load dataset & stage-A ---
    dataset = build_dataset(data_root)
    sec_map = load_stage_a_artifacts(processed_dir, device=device)

    # --- Load Stage-B model (with dataset force stats) ---
    force_stats = {
        "mean": dataset.stats["force_mean"].float().to(device),
        "std": dataset.stats["force_std"].float().to(device),
    }
    model = SaintVenantModule(force_stats=force_stats).to(device).eval()

    if os.path.exists(ckpt_path):
        try:
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception:
            state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"[Audit] Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[Audit] WARNING: checkpoint not found: {ckpt_path}")

    # Baseline solver (no learning)
    solver = MinimumPotentialSolver().to(device).eval()

    rows = []
    Z_train, Z_test = [], []
    Z_train_base, Z_test_base = [], []

    for i in tqdm(range(len(dataset)), desc="[Audit] Scanning"):
        s = dataset[i]
        sec_id = int(s["sec_id"].item())
        if sec_id not in sec_map:
            continue

        geo = sec_map[sec_id]
        nodes = geo["nodes"]          # (N,3)
        hks = geo["hks"]              # (N,T)
        area = geo["area"]            # (N,1)
        C = geo["C"]
        evecs = geo["evecs"]

        forces = s["forces"].float().view(1, -1).to(device)[:, :6]
        scale = s["geo_scale"].float().view(1).to(device)

        # Stage-B prediction
        with torch.no_grad():
            P_pred, losses = model(
                nodes.unsqueeze(0),
                hks.unsqueeze(0),
                forces,
                area.unsqueeze(0),
                scale,
                true_stress=None
            )
            P_pred = P_pred.squeeze(0)  # (N,3)

        # Baseline
        with torch.no_grad():
            P_base = solver(nodes.unsqueeze(0), forces[:, :3], forces[:, 3:6], area.unsqueeze(0), scale).squeeze(0)

        # Canonical coefficients (correct mass projection)
        P_can = to_canonical(P_pred, C, evecs, area)
        P_can_base = to_canonical(P_base, C, evecs, area)

        Elow = low_freq_ratio(P_can, k0=k0)
        Elow_base = low_freq_ratio(P_can_base, k0=k0)

        # Feature vector for distribution checks (normalize out magnitude)
        z = P_can[:k0, :].reshape(-1).detach().cpu().numpy()
        z_base = P_can_base[:k0, :].reshape(-1).detach().cpu().numpy()
        z = z / (np.linalg.norm(z) + 1e-12)
        z_base = z_base / (np.linalg.norm(z_base) + 1e-12)

        if sec_id == HOLDOUT_SEC_ID:
            Z_test.append(z); Z_test_base.append(z_base)
        else:
            Z_train.append(z); Z_train_base.append(z_base)

        rows.append({
            "sec_id": sec_id,
            "Elow": Elow,
            "Elow_base": Elow_base,
            "relF": float(losses.get("loss_F", torch.tensor(float("nan"))).item()),
            "relM": float(losses.get("loss_M", torch.tensor(float("nan"))).item()),
            "proj_rel": float(losses.get("proj_rel", torch.tensor(float("nan"))).item()),
            "res": float(losses.get("res", torch.tensor(float("nan"))).item()),
        })

    if len(rows) == 0:
        print("[Audit] No valid samples found.")
        return

    def summary(arr):
        arr = np.asarray(arr, dtype=np.float64)
        return dict(mean=float(np.mean(arr)),
                    median=float(np.median(arr)),
                    p10=float(np.quantile(arr, 0.10)),
                    p90=float(np.quantile(arr, 0.90)))

    Elow_all = [r["Elow"] for r in rows]
    Elow_base_all = [r["Elow_base"] for r in rows]

    print("\n[Audit] Low-frequency ratio (model):", summary(Elow_all))
    print("[Audit] Low-frequency ratio (base ):", summary(Elow_base_all))

    # MMD train vs test
    def subsample(Z):
        if len(Z) <= max_per_group:
            return np.asarray(Z)
        idx = np.random.choice(len(Z), max_per_group, replace=False)
        return np.asarray([Z[j] for j in idx])

    Zt = subsample(Z_train); Zv = subsample(Z_test)
    Zt0 = subsample(Z_train_base); Zv0 = subsample(Z_test_base)

    mmd_model = mmd_rbf(Zt, Zv, sigma=None)
    mmd_base = mmd_rbf(Zt0, Zv0, sigma=None)
    print(f"\n[Audit] MMD(train,test) model={mmd_model:.6f} | base={mmd_base:.6f} | ratio={mmd_model/(mmd_base+1e-12):.3f}")

    # Plots
    out_dir = os.path.join(data_root, "src/physics/data/audit")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    plt.hist(Elow_base_all, bins=40, alpha=0.7, label="base")
    plt.hist(Elow_all, bins=40, alpha=0.7, label="model")
    plt.xlabel(f"E_low (k0={k0})")
    plt.ylabel("count")
    plt.title("Canonical Low-frequency Energy Ratio")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Elow_hist_k0_{k0}.png"), dpi=160)
    plt.close()

    np.save(os.path.join(out_dir, "audit_rows.npy"), rows)
    print(f"[Audit] Saved plots & rows to: {out_dir}")


if __name__ == "__main__":
    main()
