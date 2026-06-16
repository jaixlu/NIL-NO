import torch
import os

# Import Stage B Model Definition
from src.physics.saint_venant import SaintVenantModule


class DataBridge:
    """
    DataBridge: Middleware connecting Stage A (Geometry), Stage B (Physics), and Stage C (Operator)

    IMPORTANT (Mass-orthonormal basis):
      - Stage-A LBO eigenvectors are M-orthonormal: Phi^T M Phi = I
      - Therefore projection MUST be alpha = Phi^T M f, not Phi^T f.
    """

    def __init__(self, data_root, device='cuda', lowpass_k=None):
        self.device = device
        self.geo_cache = {}  # Memory cache
        self.lowpass_k = lowpass_k  # Optional low-pass cutoff in canonical domain

        # Path configuration
        self.processed_dir = os.path.join(data_root, 'src/geometry/data/processed/geometry')

        # --- Load Stage B Pre-trained Model ---
        # Initialize model (force_stats are expected to be loaded via state_dict; strict=False)
        self.phys_model = SaintVenantModule().to(device)

        ckpt_path = os.path.join(data_root, 'src/physics/data/checkpoints/stage_b_saint_venant_final.pth')

        if os.path.exists(ckpt_path):
            try:
                state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
            except Exception:
                state_dict = torch.load(ckpt_path, map_location=device)

            self.phys_model.load_state_dict(state_dict, strict=False)
            print("[Bridge] Stage B physics model loaded.")
        else:
            print(f"[Bridge] WARNING: Checkpoint not found at {ckpt_path}. Using random weights!")

        self.phys_model.eval()

    def get_section_geo(self, sec_id):
        """Load or retrieve Stage A geometry data from cache"""
        sec_id = int(sec_id)

        if sec_id not in self.geo_cache:
            path = os.path.join(self.processed_dir, f'section_{sec_id}_geo.pt')
            if not os.path.exists(path):
                raise FileNotFoundError(f"Stage A data not found: {path}. Please run precompute_stage_a.py first.")

            # Load .pt file
            try:
                data = torch.load(path, map_location=self.device, weights_only=False)
            except Exception:
                data = torch.load(path, map_location=self.device)

            # Helper to convert to tensor
            def to_tensor(x):
                if not isinstance(x, torch.Tensor):
                    return torch.from_numpy(x).float().to(self.device)
                return x.float().to(self.device)

            C_map = to_tensor(data['C'])  # (k_can, k_geo)
            alpha_probes = to_tensor(data['alpha_probes'])  # (k_geo, S)
            evecs = to_tensor(data['evecs'])  # (N, k_geo)
            hks_spatial = to_tensor(data['hks'])  # (N, T)
            nodes = to_tensor(data['nodes'])  # (N, 3)

            # Load Area Weights (mass diagonal)
            if 'area_weights' in data:
                area = to_tensor(data['area_weights'])
            else:
                area = torch.ones(hks_spatial.shape[0], device=self.device)

            # Ensure area is (N, 1)
            if area.dim() == 1:
                area = area.unsqueeze(-1)

            # Precompute Input 1: Geometry Fingerprint T_can = C @ alpha_probes
            T_can = torch.matmul(C_map, alpha_probes)  # (k_can, S)

            self.geo_cache[sec_id] = {
                'C': C_map,
                'evecs': evecs,
                'hks': hks_spatial,
                'nodes': nodes,
                'area': area,
                'T_can': T_can
            }

        return self.geo_cache[sec_id]

    @staticmethod
    def _mass_project(evecs, area, signal):
        """
        Mass-weighted projection: alpha = Phi^T M f
        evecs: (N, k_geo)
        area : (N, 1)
        signal: (N, C)
        """
        return torch.matmul(evecs.transpose(0, 1), signal * area)

    def process_batch(self, batch_data):
        """
        Process a DataLoader batch to generate Stage C inputs.
        Args:
            batch_data: Dictionary from custom_collate
        """
        # Extract data from batch dict
        batch_forces = batch_data['forces'].to(self.device)  # (B, 6)
        batch_stresses = batch_data['stresses']  # List of Tensors (variable length)
        batch_sec_ids = batch_data['sec_id']  # Tensor
        batch_scales = batch_data['geo_scale'].to(self.device)  # (B,)

        B = batch_forces.shape[0]

        # Containers
        list_T_can = []
        list_P_can = []
        list_S_can = []
        batch_info = []

        for i in range(B):
            sec_id = int(batch_sec_ids[i].item())
            geo_data = self.get_section_geo(sec_id)

            N_real = geo_data['nodes'].shape[0]

            # --- 1. Geometry Input ---
            list_T_can.append(geo_data['T_can'])

            # --- 2. Load Input P_can (Invoke Stage B Model) ---
            curr_nodes = geo_data['nodes'].unsqueeze(0)   # (1, N, 3)
            curr_hks = geo_data['hks'].unsqueeze(0)       # (1, N, T)
            curr_force = batch_forces[i:i + 1, :6]        # (1, 6)

            curr_area = geo_data['area'].unsqueeze(0)     # (1, N, 1)
            curr_scale = batch_scales[i].view(1)          # (1,)

            with torch.no_grad():
                P_phys_raw, _ = self.phys_model(
                    curr_nodes,
                    curr_hks,
                    curr_force,
                    curr_area,
                    curr_scale,
                    true_stress=None
                )
                P_phys = P_phys_raw.squeeze(0)  # (N, 3)

            # --- Correct Mass Projection: alpha = Phi^T M P_phys ---
            alpha_P_local = self._mass_project(geo_data['evecs'], geo_data['area'], P_phys)  # (k_geo, 3)
            P_can = torch.matmul(geo_data['C'], alpha_P_local)                               # (k_can, 3)

            if self.lowpass_k is not None and 0 < self.lowpass_k < P_can.shape[0]:
                P_can = P_can.clone()
                P_can[self.lowpass_k:, :] = 0.0

            list_P_can.append(P_can)

            # --- 3. Ground Truth (Physical Only) ---
            # [Optimization] 直接传递物理值，不再投影到谱空间
            curr_stress_tensor = batch_stresses[i].to(self.device)
            S_true = curr_stress_tensor[:N_real]

            if S_true.dim() == 1:
                S_true = S_true.unsqueeze(-1)

            # [已删除 S_can 计算代码]

            batch_info.append({
                'evecs': geo_data['evecs'],
                'C': geo_data['C'],
                'area': geo_data['area'],
                'S_true_phys': S_true  # 保持传递归一化后的物理真值
            })

            # Stack Inputs
        T_can_tensor = torch.stack(list_T_can)
        P_can_tensor = torch.stack(list_P_can)

        # S_can_tensor 不再返回，返回 None 占位
        return (T_can_tensor, P_can_tensor), None, batch_info
