import os
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.physics.saint_venant import SaintVenantModule
from src.train.dataset import build_dataset


def load_stage_a_geo(processed_dir: str, sec_id: int, device: str):
    path = os.path.join(processed_dir, f"section_{sec_id}_geo.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Stage-A geo not found: {path}")

    try:
        data = torch.load(path, map_location=device, weights_only=False)
    except Exception:
        data = torch.load(path, map_location=device)

    def to_tensor(x):
        if isinstance(x, torch.Tensor):
            return x.float().to(device)
        return torch.from_numpy(x).float().to(device)

    out = {
        'nodes': to_tensor(data['nodes']),      # (N,3)
        'hks': to_tensor(data['hks']),          # (N,T)
        'evecs': to_tensor(data['evecs']),      # (N,k_geo)
        'C': to_tensor(data['C']),              # (k_can,k_geo)
    }
    if 'area_weights' in data:
        area = to_tensor(data['area_weights'])
    else:
        area = torch.ones(out['nodes'].shape[0], device=device)
    if area.dim() == 1:
        area = area.unsqueeze(-1)
    out['area'] = area  # (N,1)
    return out


def energy_ratio_low_freq(coeff: torch.Tensor, k0: int = 16, eps: float = 1e-12):
    K = coeff.shape[0]
    k0 = min(int(k0), K)
    e_all = torch.sum(coeff ** 2)
    e_low = torch.sum(coeff[:k0] ** 2)
    return float((e_low / (e_all + eps)).item())


def save_pointcloud_3view(nodes_np, values, title, save_path, s=10):
    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    sc1 = ax1.scatter(nodes_np[:, 0], nodes_np[:, 1], c=values, s=s)
    ax1.set_title(title + " (XY)")
    plt.colorbar(sc1, ax=ax1)
    ax1.set_aspect('equal', 'box')

    ax2 = fig.add_subplot(1, 3, 2)
    sc2 = ax2.scatter(nodes_np[:, 0], nodes_np[:, 2], c=values, s=s)
    ax2.set_title(title + " (XZ)")
    plt.colorbar(sc2, ax=ax2)
    ax2.set_aspect('equal', 'box')

    ax3 = fig.add_subplot(1, 3, 3)
    sc3 = ax3.scatter(nodes_np[:, 1], nodes_np[:, 2], c=values, s=s)
    ax3.set_title(title + " (YZ)")
    plt.colorbar(sc3, ax=ax3)
    ax3.set_aspect('equal', 'box')

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def audit_stage_b(
    data_root="../../data",
    geometry_processed="../../src/geometry/data/processed/geometry",
    ckpt_path="../../src/physics/data/checkpoints/stage_b_saint_venant_final.pth",
    out_dir="data/audit_stage_b",
    holdout_sec_id: Optional[int] = None,
    max_samples: int = 300,
    low_k0: int = 16,
    vis_first_k: int = 8,
):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cases"), exist_ok=True)

    dataset = build_dataset(data_root)

    # === [修改点 1] 获取 Min/Max Stats ===
    force_stats = {
        'min': dataset.stats['force_min'].float().to(device),
        'max': dataset.stats['force_max'].float().to(device),
    }
    stress_stats = {
        'min': dataset.stats['stress_min'].float().to(device),
        'max': dataset.stats['stress_max'].float().to(device),
    }

    model = SaintVenantModule(force_stats=force_stats, stress_stats=stress_stats).to(device)
    if os.path.exists(ckpt_path):
        try:
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
        except Exception:
            state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"[Audit] Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[Audit] WARNING: checkpoint not found: {ckpt_path} (using random weights)")

    model.eval()

    geo_cache = {}

    def get_geo(sec_id):
        if sec_id not in geo_cache:
            geo_cache[sec_id] = load_stage_a_geo(geometry_processed, sec_id, device)
        return geo_cache[sec_id]

    logs = {
        'corr_shape': [],
        'relF': [],
        'relM': [],
        'gamma_min': [],
        'gamma_max': [],
        'gamma_mean': [],
        'alpha_entropy': [],
        'E_low_Pcan': [],
    }

    alpha_all = []
    idxs = list(range(len(dataset)))
    if holdout_sec_id is not None:
        idxs = [i for i in idxs if int(dataset[i]['sec_id'].item()) == int(holdout_sec_id)]
    idxs = idxs[:max_samples]

    vis_count = 0

    for i in tqdm(idxs, desc="[Audit] Running"):
        sample = dataset[i]
        sec_id = int(sample['sec_id'].item())

        geo = get_geo(sec_id)
        N = geo['nodes'].shape[0]

        nodes = geo['nodes'].unsqueeze(0)
        hks = geo['hks'].unsqueeze(0)
        area = geo['area'].unsqueeze(0)

        forces = sample['forces'].float().view(1, -1)[:, :6].to(device)
        stress = sample['stresses'].float().view(1, -1)[:, :N].to(device)
        scale = sample['geo_scale'].view(1).to(device)

        with torch.no_grad():
            p, losses = model(nodes, hks, forces, area, scale, true_stress=stress, return_debug=True)

        logs['corr_shape'].append(float(losses['corr_shape'].item()))
        logs['relF'].append(float(losses['loss_F'].item()))
        logs['relM'].append(float(losses['loss_M'].item()))
        logs['gamma_min'].append(float(losses['gamma_min'].item()))
        logs['gamma_max'].append(float(losses['gamma_max'].item()))
        logs['gamma_mean'].append(float(losses['gamma_mean'].item()))
        logs['alpha_entropy'].append(float(losses['alpha_entropy'].item()))

        # Canonical low-frequency energy ratio (P_can)
        P_phys = p.squeeze(0)
        alpha_P_local = geo['evecs'].T @ P_phys
        P_can = geo['C'] @ alpha_P_local
        logs['E_low_Pcan'].append(energy_ratio_low_freq(P_can, k0=low_k0))

        alpha_all.append(losses['debug']['alpha'][0].numpy())

        if vis_count < vis_first_k:
            nodes_np = geo['nodes'].detach().cpu().numpy()
            gamma = losses['debug']['gamma'][0].squeeze(-1).numpy()
            log_gamma = losses['debug']['log_gamma'][0].squeeze(-1).numpy()

            traction = (P_phys / (geo['area'] + 1e-12)).norm(dim=-1).detach().cpu().numpy()
            true_stress_phys = (stress * stress_stats['std'] + stress_stats['mean']).squeeze(0).detach().cpu().numpy()
            true_mag = np.abs(true_stress_phys)

            case_dir = os.path.join(out_dir, "cases", f"idx_{i:05d}_sec_{sec_id}")
            os.makedirs(case_dir, exist_ok=True)

            save_pointcloud_3view(nodes_np, gamma, "gamma", os.path.join(case_dir, "gamma.png"))
            save_pointcloud_3view(nodes_np, log_gamma, "log_gamma", os.path.join(case_dir, "log_gamma.png"))
            save_pointcloud_3view(nodes_np, traction, "||traction||", os.path.join(case_dir, "traction_mag.png"))
            save_pointcloud_3view(nodes_np, true_mag, "|stress| (GT)", os.path.join(case_dir, "stress_mag_gt.png"))

            np.savetxt(os.path.join(case_dir, "alpha.txt"), alpha_all[-1])
            vis_count += 1

    def mean(x): return float(np.mean(x)) if len(x) else float('nan')
    summary = {k: mean(v) for k, v in logs.items()}
    print("\n[Audit] Summary:")
    for k, v in summary.items():
        print(f"  {k:>12s}: {v:.6f}")

    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    def save_hist(arr, title, fname, bins=40):
        plt.figure(figsize=(6,4))
        plt.hist(arr, bins=bins)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=160)
        plt.close()

    save_hist(logs['corr_shape'], "Shape correlation (higher is better)", "hist_corr_shape.png")
    save_hist(np.log10(np.array(logs['relF']) + 1e-12), "log10(relF) (should be very small)", "hist_log_relF.png")
    save_hist(np.log10(np.array(logs['relM']) + 1e-12), "log10(relM) (should be very small)", "hist_log_relM.png")
    save_hist(logs['E_low_Pcan'], f"Low-frequency energy ratio of P_can (k0={low_k0})", "hist_E_low_Pcan.png")
    save_hist(logs['alpha_entropy'], "MoE gate entropy (higher = more mixed)", "hist_alpha_entropy.png")

    alpha_all = np.stack(alpha_all, axis=0) if len(alpha_all) else None
    if alpha_all is not None:
        plt.figure(figsize=(7,4))
        plt.plot(alpha_all.mean(axis=0), marker='o')
        plt.title("Mean MoE gating weights across samples")
        plt.xlabel("mode index")
        plt.ylabel("mean alpha")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "alpha_mean.png"), dpi=160)
        plt.close()

    print(f"\n[Audit] Saved outputs to: {out_dir}")


if __name__ == "__main__":
    audit_stage_b()
