import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from glob import glob
import pandas as pd  # 用于生成漂亮的表格

# --- 路径配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 数据路径
DATA_DIR = os.path.join(current_dir, 'data', 'processed', 'geometry')
SAVE_DIR = os.path.join(current_dir, 'quality_report_full')
os.makedirs(SAVE_DIR, exist_ok=True)


class Phase1Validator:
    def __init__(self, data_dir, save_dir):
        self.data_dir = data_dir
        self.save_dir = save_dir
        self.pt_files = sorted(glob(os.path.join(data_dir, 'section_*_geo.pt')))

        if not self.pt_files:
            raise FileNotFoundError(f"No .pt files found in {data_dir}. Run precompute_stage_a.py first.")

        # 提取所有 ID
        self.sec_ids = sorted([int(f.split('_')[-2]) for f in self.pt_files])
        print(f"[Init] Found {len(self.sec_ids)} sections: {self.sec_ids}")

        self.metrics_log = []  # 存储定量指标

    def load_data(self, sec_id):
        path = os.path.join(self.data_dir, f'section_{sec_id}_geo.pt')
        try:
            data = torch.load(path, map_location='cpu')
            return data
        except Exception as e:
            print(f"[Error] Failed to load section {sec_id}: {e}")
            return None

    def plot_3d(self, ax, nodes, values, title, cmap='coolwarm'):
        """通用 3D 散点绘图助手"""
        # 移除极值防止颜色偏移 (Robust Scaling)
        vmin = np.percentile(values, 2)
        vmax = np.percentile(values, 98)

        sc = ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                        c=values, cmap=cmap, s=5, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis('off')
        ax.view_init(elev=20, azim=45)
        return sc

    # ==========================================
    # 核心检查逻辑
    # ==========================================
    def run_checks(self, sec_id, data):
        """计算定量指标"""
        metrics = {'Sec_ID': sec_id}

        # --- 1. LBO Check ---
        evecs = data['evecs']
        if isinstance(evecs, np.ndarray): evecs = torch.from_numpy(evecs)

        # Mass Matrix
        if 'area_weights' in data:
            M_vec = data['area_weights']
            if isinstance(M_vec, np.ndarray): M_vec = torch.from_numpy(M_vec)
        else:
            M_vec = torch.ones(evecs.shape[0])

        # A. 零模态检查 (Evec 0 std)
        std_0 = torch.std(evecs[:, 0]).item()
        metrics['Evec0_Std'] = std_0
        metrics['LBO_Zero_Pass'] = std_0 > 1e-2  # 必须变化，不能是常数

        # B. 正交性 (Max Error)
        inner_prod = (evecs.T * M_vec.unsqueeze(0)) @ evecs
        identity = torch.eye(inner_prod.shape[0])
        ortho_err = torch.max(torch.abs(inner_prod - identity)).item()
        metrics['LBO_Ortho_Err'] = ortho_err
        metrics['LBO_Ortho_Pass'] = ortho_err < 1e-2

        # C. 范围 (Evec 0 Range)
        v_min, v_max = evecs[:, 0].min().item(), evecs[:, 0].max().item()
        metrics['Evec0_Min'] = v_min
        metrics['Evec0_Max'] = v_max
        # 检查是否全正或全负
        is_centered = (v_min < -0.1) and (v_max > 0.1)
        metrics['LBO_Centered_Pass'] = is_centered

        # --- 2. HKS Check ---
        hks = data['hks']
        if isinstance(hks, torch.Tensor): hks = hks.numpy()
        metrics['HKS_Min'] = hks.min()
        metrics['HKS_NaN'] = np.isnan(hks).any()

        # --- 3. C Matrix Check ---
        C = data['C']
        if isinstance(C, np.ndarray): C = torch.from_numpy(C)

        k = min(C.shape)
        diag_energy = torch.norm(torch.diag(C)[:k])
        total_energy = torch.norm(C)
        ratio = (diag_energy / (total_energy + 1e-8)).item()
        metrics['C_Diag_Ratio'] = ratio
        metrics['C_Pass'] = ratio > 0.25  # 宽松标准

        self.metrics_log.append(metrics)
        return metrics

    # ==========================================
    # 可视化 1: 单体体检报告 (Individual)
    # ==========================================
    def visualize_individual(self, sec_id, data, metrics):
        """生成单张包含所有关键特征的图"""
        nodes = data['nodes']
        evecs = data['evecs']
        hks = data['hks']
        C = data['C']

        # 恢复 Probes 空间场
        alpha = data['alpha_probes']
        if isinstance(alpha, np.ndarray): alpha = torch.from_numpy(alpha)
        if isinstance(evecs, np.ndarray):
            evecs_t = torch.from_numpy(evecs)
        else:
            evecs_t = evecs
        probes_spatial = torch.matmul(evecs_t, alpha).numpy()

        fig = plt.figure(figsize=(18, 10))

        # 1. LBO Evec 0 (Low Freq)
        ax1 = fig.add_subplot(2, 4, 1, projection='3d')
        self.plot_3d(ax1, nodes, evecs[:, 0], f"Eigvec 0\nStd:{metrics['Evec0_Std']:.2f}")

        # 2. LBO Evec 3 (Mid Freq)
        ax2 = fig.add_subplot(2, 4, 2, projection='3d')
        self.plot_3d(ax2, nodes, evecs[:, 3], "Eigvec 3")

        # 3. Probe 0 (X Coord)
        ax3 = fig.add_subplot(2, 4, 3, projection='3d')
        self.plot_3d(ax3, nodes, probes_spatial[:, 0], "Probe X (Global)", cmap='magma')

        # 4. Probe 3 (Gaussian)
        gauss_idx = 3
        ax4 = fig.add_subplot(2, 4, 4, projection='3d')
        self.plot_3d(ax4, nodes, probes_spatial[:, gauss_idx], "Probe Gauss (Local)", cmap='Reds')

        # 5. HKS (t=0)
        ax5 = fig.add_subplot(2, 4, 5, projection='3d')
        self.plot_3d(ax5, nodes, hks[:, 0], "HKS (t=small)", cmap='hot')

        # 6. C Matrix
        ax6 = fig.add_subplot(2, 4, 6)
        im = ax6.imshow(C, aspect='auto', cmap='viridis', vmin=-0.5, vmax=0.5)
        ax6.set_title(f"C Matrix\nDiag Ratio: {metrics['C_Diag_Ratio']:.2f}")
        plt.colorbar(im, ax=ax6)

        # 7. 文本报告
        ax7 = fig.add_subplot(2, 4, (7, 8))
        ax7.axis('off')
        text_str = f"Section {sec_id} Health Report:\n"
        text_str += "-" * 30 + "\n"
        text_str += f"LBO Ortho Err: {metrics['LBO_Ortho_Err']:.2e} [{'PASS' if metrics['LBO_Ortho_Pass'] else 'FAIL'}]\n"
        text_str += f"Zero Mode:     {'Changed' if metrics['LBO_Zero_Pass'] else 'CONSTANT (FAIL)'}\n"
        text_str += f"Sign Centered: {'YES' if metrics['LBO_Centered_Pass'] else 'NO (FAIL)'} [{metrics['Evec0_Min']:.1f}, {metrics['Evec0_Max']:.1f}]\n"
        text_str += f"HKS Valid:     {'YES' if not metrics['HKS_NaN'] else 'NO (NaN)'}\n"
        text_str += f"Mapping C:     {'GOOD' if metrics['C_Pass'] else 'BAD (Noisy)'}\n"

        # 根据状态设置颜色
        status_color = 'green' if (
                    metrics['LBO_Ortho_Pass'] and metrics['C_Pass'] and metrics['LBO_Centered_Pass']) else 'red'

        ax7.text(0.1, 0.5, text_str, fontsize=12, family='monospace', color='black',
                 bbox=dict(facecolor=status_color, alpha=0.1))

        plt.suptitle(f"Individual Check: Section {sec_id}", fontsize=16)
        plt.savefig(os.path.join(self.save_dir, f'Report_Sec_{sec_id}.png'), bbox_inches='tight')
        plt.close()

    # ==========================================
    # 可视化 2: 对齐检查 (Alignment vs Reference)
    # ==========================================
    def visualize_alignment(self, ref_id, target_id, d_ref, d_tgt):
        """对比两个截面的关键特征是否一致"""
        nodes_ref = d_ref['nodes']
        nodes_tgt = d_tgt['nodes']

        # 恢复 Gaussian Probe
        evecs_r = d_ref['evecs'] if isinstance(d_ref['evecs'], torch.Tensor) else torch.from_numpy(d_ref['evecs'])
        alpha_r = d_ref['alpha_probes'] if isinstance(d_ref['alpha_probes'], torch.Tensor) else torch.from_numpy(
            d_ref['alpha_probes'])
        probe_r = torch.matmul(evecs_r, alpha_r)[:, 3].numpy()

        evecs_t = d_tgt['evecs'] if isinstance(d_tgt['evecs'], torch.Tensor) else torch.from_numpy(d_tgt['evecs'])
        alpha_t = d_tgt['alpha_probes'] if isinstance(d_tgt['alpha_probes'], torch.Tensor) else torch.from_numpy(
            d_tgt['alpha_probes'])
        probe_t = torch.matmul(evecs_t, alpha_t)[:, 3].numpy()

        fig = plt.figure(figsize=(12, 6))

        # 1. Evec 0 Contrast
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        self.plot_3d(ax1, nodes_ref, d_ref['evecs'][:, 0], f"Ref Sec {ref_id} Eig 0")

        ax2 = fig.add_subplot(2, 2, 2, projection='3d')
        self.plot_3d(ax2, nodes_tgt, d_tgt['evecs'][:, 0], f"Tgt Sec {target_id} Eig 0\n(Check Sign)")

        # 2. Gaussian Probe Contrast
        ax3 = fig.add_subplot(2, 2, 3, projection='3d')
        self.plot_3d(ax3, nodes_ref, probe_r, f"Ref Sec {ref_id} Gauss Probe", cmap='Reds')

        ax4 = fig.add_subplot(2, 2, 4, projection='3d')
        self.plot_3d(ax4, nodes_tgt, probe_t, f"Tgt Sec {target_id} Gauss Probe\n(Check Position)", cmap='Reds')

        plt.suptitle(f"Alignment Check: Sec {ref_id} vs Sec {target_id}", y=0.95)
        plt.savefig(os.path.join(self.save_dir, f'Align_Sec{ref_id}_vs_Sec{target_id}.png'), bbox_inches='tight')
        plt.close()

    def run_full_scan(self):
        print("Starting Full Body Scan for Sections:", self.sec_ids)

        data_cache = {}

        # 1. 遍历所有截面进行单体检查
        for sid in self.sec_ids:
            data = self.load_data(sid)
            if data is None: continue

            data_cache[sid] = data
            metrics = self.run_checks(sid, data)
            self.visualize_individual(sid, data, metrics)
            print(f"  > Section {sid} processed.")

        # 2. 生成 CSV 报告
        df = pd.DataFrame(self.metrics_log)
        csv_path = os.path.join(self.save_dir, 'summary_metrics.csv')
        df.to_csv(csv_path, index=False)
        print(f"\n[Summary] Metrics saved to {csv_path}")
        print(
            df[['Sec_ID', 'LBO_Ortho_Pass', 'LBO_Zero_Pass', 'LBO_Centered_Pass', 'C_Diag_Ratio', 'C_Pass']].to_string(
                index=False))

        # 3. 对齐检查 (以第一个有效截面为基准)
        if len(self.sec_ids) > 1:
            ref_id = self.sec_ids[0]
            print(f"\n[Alignment] Checking consistency against Reference Sec {ref_id}...")

            for tgt_id in self.sec_ids[1:]:
                self.visualize_alignment(ref_id, tgt_id, data_cache[ref_id], data_cache[tgt_id])
                print(f"  > Ref {ref_id} vs Tgt {tgt_id} done.")


if __name__ == "__main__":
    validator = Phase1Validator(DATA_DIR, SAVE_DIR)
    validator.run_full_scan()