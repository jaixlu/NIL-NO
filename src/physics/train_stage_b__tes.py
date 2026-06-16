import os
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.physics.saint_venant import SaintVenantModule
from src.train.dataset import build_dataset


# ----------------------------
# utils: MMD (RBF)
# ----------------------------
def _rbf_kernel(X, Y, sigma):
    # X: (n,d), Y:(m,d)
    XX = (X * X).sum(dim=1, keepdim=True)
    YY = (Y * Y).sum(dim=1, keepdim=True).T
    dist2 = XX + YY - 2.0 * (X @ Y.T)
    return torch.exp(-dist2 / (2.0 * sigma * sigma + 1e-12))


def mmd_rbf(X, Y, sigma=None):
    # median heuristic
    with torch.no_grad():
        if sigma is None:
            Z = torch.cat([X, Y], dim=0)
            # sample for speed
            if Z.shape[0] > 256:
                idx = torch.randperm(Z.shape[0])[:256]
                Zs = Z[idx]
            else:
                Zs = Z
            D = torch.cdist(Zs, Zs, p=2)
            med = torch.median(D[D > 0])
            sigma = med.item() if torch.isfinite(med) else 1.0
            sigma = max(sigma, 1e-6)

    Kxx = _rbf_kernel(X, X, sigma).mean()
    Kyy = _rbf_kernel(Y, Y, sigma).mean()
    Kxy = _rbf_kernel(X, Y, sigma).mean()
    return (Kxx + Kyy - 2.0 * Kxy).item()


# ----------------------------
# Stage-A artifacts loader
# ----------------------------
def load_stage_a_map(stage_a_dir, device="cpu"):
    """
    Load per-section geometry artifacts:
      hks, area_weights, evecs, C
    Expected: <stage_a_dir>/section_<sec_id>_geo.pt
    """
    data_map = {}
    if not os.path.exists(stage_a_dir):
        raise FileNotFoundError(f"Stage-A directory not found: {stage_a_dir}")

    for fn in os.listdir(stage_a_dir):
        if not (fn.startswith("section_") and fn.endswith(".pt")):
            continue
        parts = fn.replace(".pt", "").split("_")
        try:
            sec_id = int(parts[1])
        except Exception:
            continue

        path = os.path.join(stage_a_dir, fn)
        try:
            data = torch.load(path, map_location=device, weights_only=False)
        except Exception:
            data = torch.load(path, map_location=device)

        def to_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.float()
            return torch.from_numpy(x).float()

        hks = to_tensor(data["hks"])                  # (N,T)
        area = to_tensor(data.get("area_weights", np.ones((hks.shape[0], 1), dtype=np.float32)))
        if area.dim() == 1:
            area = area.unsqueeze(-1)                # (N,1)

        evecs = to_tensor(data["evecs"])              # (N,k_geo)
        C = to_tensor(data["C"])                      # (k_can,k_geo)

        data_map[sec_id] = {"hks": hks, "area": area, "evecs": evecs, "C": C}

    if len(data_map) == 0:
        raise RuntimeError(f"No section_*.pt found in {stage_a_dir}")

    return data_map


# ----------------------------
# Dataset wrapper
# ----------------------------
class StageBDataset(Dataset):
    def __init__(self, base_dataset, stage_a_map):
        self.base = base_dataset
        self.stage_a = stage_a_map

        # pre-cache sec_id for split
        self.sec_ids = []
        for i in range(len(self.base)):
            sid = int(self.base[i]["sec_id"].item()) if isinstance(self.base[i]["sec_id"], torch.Tensor) else int(self.base[i]["sec_id"])
            self.sec_ids.append(sid)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        s = self.base[idx]
        sec_id = int(s["sec_id"].item()) if isinstance(s["sec_id"], torch.Tensor) else int(s["sec_id"])
        geo = self.stage_a[sec_id]

        nodes = s["nodes"].float()                 # (N,3)
        forces = s["forces"].float()[:6]           # (6,)
        stresses = s["stresses"].float()           # (N,1)
        scale = s["geo_scale"].float()             # scalar tensor

        hks = geo["hks"]                           # (N,T)
        area = geo["area"]                         # (N,1)

        return nodes, hks, forces, stresses, area, scale, sec_id


# ----------------------------
# Canonical low-frequency ratio
# ----------------------------
def low_freq_ratio_pcan(P_can, k0: int = 32, eps: float = 1e-12):
    # P_can: (k_can,3)
    E = (P_can ** 2).sum(dim=-1)  # (k_can,)
    num = E[:k0].sum()
    den = E.sum() + eps
    return (num / den)


def pcan_from_p(nodes_batch, p_batch, geo, device):
    """
    Convert nodal force field p (B,N,3) to canonical coefficients P_can (B,k_can,3).
    IMPORTANT: Here we treat p as nodal integrated forces, thus alpha = Phi^T p.
    """
    assert p_batch.shape[0] == 1, "Set batch_size=1 for Stage-B audit/training (variable sec_id)."
    p = p_batch.squeeze(0)  # (N,3)
    evecs = geo["evecs"].to(device)  # (N,k_geo)
    C = geo["C"].to(device)          # (k_can,k_geo)

    alpha_local = evecs.T @ p         # (k_geo,3)
    P_can = C @ alpha_local           # (k_can,3)
    return P_can


# ----------------------------
# Training
# ----------------------------
def main():
    # ---- paths (robust project root) ----
    this_dir = os.path.dirname(os.path.abspath(__file__))         # .../src/physics
    project_root = os.path.abspath(os.path.join(this_dir, "../.."))
    data_root = os.path.join(project_root, "data")
    stage_a_dir = os.path.join(project_root, "src", "geometry", "data", "processed", "geometry")
    ckpt_dir = os.path.join(project_root, "src", "physics", "data", "checkpoints")
    audit_dir = os.path.join(project_root, "src", "physics", "data", "audit_stage_b")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    HOLDOUT_SEC_ID = 0
    BATCH_SIZE = 1
    EPOCHS = 10
    LR = 1e-3
    # loss weights (mechanism-first)

    w_res = 1.0
    w_proj = 1.0
    w_low = 1.0
    w_gamma = 0.05
    w_smooth = 0.02
    w_shape = 0.0   # keep 0 unless你明确要弱监督

    k_low = 32       # low-freq band for E_low
    k_mmd = 32       # low-freq band for MMD feature

    # ---- load dataset & stats ----
    base = build_dataset(data_root)  # provides normalized forces/stresses + stats
    stats = base.stats
    # === [修改点] 传递 min/max 而非 mean/std ===
    force_stats = {"min": stats["force_min"], "max": stats["force_max"]}
    stress_stats = {"min": stats["stress_min"], "max": stats["stress_max"]}

    # ---- load stage-A artifacts ----
    stage_a_map = load_stage_a_map(stage_a_dir, device="cpu")
    ds = StageBDataset(base, stage_a_map)

    # ---- split by section ----
    train_idx = [i for i, sid in enumerate(ds.sec_ids) if sid != HOLDOUT_SEC_ID]
    test_idx = [i for i, sid in enumerate(ds.sec_ids) if sid == HOLDOUT_SEC_ID]

    print(f"[Stage-B] Total valid samples: {len(ds)} | train: {len(train_idx)} | test: {len(test_idx)}")

    train_dl = DataLoader(Subset(ds, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(Subset(ds, test_idx), batch_size=BATCH_SIZE, shuffle=False)

    # ---- init model ----
    # geo_dim = nodes(3) + hks(T)
    sample0 = ds[0]
    T_hks = sample0[1].shape[1]
    model = SaintVenantModule(geo_dim=3 + T_hks, force_stats=force_stats, stress_stats=stress_stats).to(device)

    opt = optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "test_loss": [], "E_low_test": [], "proj_test": [], "res_test": []}

    def run_epoch(dl, train=True):
        model.train(train)
        total = 0.0
        cnt = 0

        agg = {"relF": 0.0, "relM": 0.0, "res": 0.0, "proj_rel": 0.0, "E_low": 0.0}
        for nodes, hks, forces, stresses, area, scale, sec_id in tqdm(dl, disable=not train):
            nodes = nodes.to(device)
            hks = hks.to(device)
            forces = forces.to(device)
            stresses = stresses.to(device)
            area = area.to(device)
            scale = scale.to(device)
            sec_id_int = int(sec_id[0])

            geo = stage_a_map[sec_id_int]

            if train:
                p_final, losses, _ = model(nodes, hks, forces, area, scale, true_stress=None, return_debug=True)
            else:
                with torch.no_grad():
                    p_final, losses, _ = model(nodes, hks, forces, area, scale, true_stress=None, return_debug=True)

            # canonical low-frequency penalty (differentiable)
            P_can = pcan_from_p(nodes, p_final, geo, device)
            E_low = low_freq_ratio_pcan(P_can, k0=k_low)
            loss_low = (1.0 - E_low) ** 2

            loss = (w_res * losses["res"] +
                    w_proj * losses["proj_rel"] +
                    w_low * loss_low +
                    w_gamma * losses["loss_gamma_amp"] +
                    w_smooth * losses["loss_smooth"] +
                    w_shape * losses["loss_shape"])

            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            total += loss.item()
            cnt += 1

            agg["relF"] += float(losses["relF"])
            agg["relM"] += float(losses["relM"])
            agg["res"] += float(losses["res"])
            agg["proj_rel"] += float(losses["proj_rel"])
            agg["E_low"] += float(E_low.detach())

        for k in agg:
            agg[k] /= max(cnt, 1)
        return total / max(cnt, 1), agg

    # ---- helper: MMD audit ----
    @torch.no_grad()
    def audit_mmd(num_samples=128):
        model.eval()
        # sample some indices
        tr = random.sample(train_idx, min(num_samples, len(train_idx)))
        te = random.sample(test_idx, min(num_samples, len(test_idx)))

        def collect_Z(idxs, use_base=False):
            Z = []
            for ii in idxs:
                nodes, hks, forces, stresses, area, scale, sec_id = ds[ii]
                sec_id = int(sec_id)
                geo = stage_a_map[sec_id]
                nodes = nodes.unsqueeze(0).to(device)
                hks = hks.unsqueeze(0).to(device)
                forces = forces.unsqueeze(0).to(device)
                area = area.unsqueeze(0).to(device)
                scale = scale.unsqueeze(0).to(device)

                p_final, _, dbg = model(nodes, hks, forces, area, scale, true_stress=None, return_debug=True)
                p_use = dbg["p_base"] if use_base else p_final
                P_can = pcan_from_p(nodes, p_use, geo, device)  # (k_can,3)

                z = P_can[:k_mmd, :].reshape(-1)                # (k_mmd*3,)
                z = z / (torch.norm(z) + 1e-12)                 # normalize magnitude
                Z.append(z.detach().cpu())
            Z = torch.stack(Z, dim=0)
            return Z

        Ztr_m = collect_Z(tr, use_base=False)
        Zte_m = collect_Z(te, use_base=False)
        Ztr_b = collect_Z(tr, use_base=True)
        Zte_b = collect_Z(te, use_base=True)

        mmd_model = mmd_rbf(Ztr_m, Zte_m, sigma=None)
        mmd_base = mmd_rbf(Ztr_b, Zte_b, sigma=None)
        ratio = (mmd_model / (mmd_base + 1e-12))
        return mmd_model, mmd_base, ratio

    # ---- train loop ----
    for ep in range(1, EPOCHS + 1):
        train_loss, tr = run_epoch(train_dl, train=True)
        test_loss, te = run_epoch(test_dl, train=False)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["E_low_test"].append(te["E_low"])
        history["proj_test"].append(te["proj_rel"])
        history["res_test"].append(te["res"])

        # summary
        print(
            f"[Stage-B] Epoch {ep:03d} | "
            f"TrainLoss={train_loss:.6f} TestLoss={test_loss:.6f} | "
            f"Test relF={te['relF']:.2e} relM={te['relM']:.2e} res={te['res']:.3e} proj_rel={te['proj_rel']:.3e} "
            f"E_low={te['E_low']:.3f}"
        )

        # periodic MMD audit
        if ep % 10 == 0 and len(test_idx) > 0:
            mmd_model, mmd_base, ratio = audit_mmd(num_samples=128)
            print(f"[Audit] MMD(train,test) model={mmd_model:.6f} | base={mmd_base:.6f} | ratio={ratio:.3f}")

        # save best (by mechanism metrics, not by corr)
        if ep in [1, 10, 20, 40, 60, EPOCHS]:
            ckpt_path = os.path.join(ckpt_dir, f"stage_b_saint_venant_ep{ep:03d}.pth")
            torch.save(model.state_dict(), ckpt_path)

    # final save
    final_path = os.path.join(ckpt_dir, "stage_b_saint_venant_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"[Stage-B] Saved final checkpoint: {final_path}")

    # ---- plot curves ----
    fig = plt.figure(figsize=(10, 4))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["test_loss"], label="test_loss")
    plt.legend()
    plt.title("Stage-B Training Loss")
    plt.grid(True)
    fig.savefig(os.path.join(audit_dir, "stage_b_loss.png"), dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 4))
    plt.plot(history["E_low_test"], label="E_low_test")
    plt.plot(history["proj_test"], label="proj_rel_test")
    plt.plot(history["res_test"], label="res_test")
    plt.legend()
    plt.title("Stage-B Mechanism Metrics (Test)")
    plt.grid(True)
    fig.savefig(os.path.join(audit_dir, "stage_b_mech_metrics.png"), dpi=200)
    plt.close(fig)

    print(f"[Stage-B] Saved audit plots to: {audit_dir}")


if __name__ == "__main__":
    main()
