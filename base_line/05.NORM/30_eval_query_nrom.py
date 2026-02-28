# -*- coding: utf-8 -*-
"""
30_eval_query_nrom_exp3.py

实验3 / M4：载荷外推 OOD（LOFO + 危险度分层）—— NROM/MeshNO baseline 评估脚本

【核心目标】
- 对每个 fold_sec{t}（目标截面）分别评估 setting ∈ {k0,k5}
- 在目标截面内划分两类 Query：
    * query_id   : ID (Low+Mid) pool 去掉 support 后的剩余工况
    * query_high : OOD-High（危险度 Top ood_ratio）
- 对每个样本计算论文指标，并输出 per-sample CSV
- 生成 Top-N best / Top-N worst 的应力云图三联图（GT / Pred / |Err|）
  * 可视化严格复用实验一的 visualize_worst_case（与 Ours/DeepONet 对齐）

【不使用 argparse】
全部配置在本文件顶部 CONFIG 字典内修改。

【目录约定（与训练脚本一致）】
run_dir/
  Splits/
    fold_secX/{base_train.json, support_k5.json, query_id.json, query_high.json, meta.json, ...}
  fold_secX/
    k0/Checkpoints/{best.pt,last.pt}
    k5/Checkpoints/{best.pt,last.pt}
    ...

评估输出（本脚本写入）
run_dir/fold_secX/<setting>/
  eval/
    query_id_<setting>.csv
    query_high_<setting>.csv
  figures/
    query_id_best10/ , query_id_worst10/
    query_high_best10/ , query_high_worst10/

"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch

# =========================================================
# 0) 配置（只改这里）
# =========================================================

CONFIG: Dict[str, Any] = {
    # 训练输出根目录（10_train_joint_nrom_exp3.py 的 run_dir）
    "run_dir": "../results/05.NORM",

    # 要评估哪些 setting（建议两个都跑，后续 Fig Gain 需要 k0 与 k5）
    "settings": ["k5"],

    # folds：None=自动扫描 run_dir 下 fold_sec*；或手动指定 [1,2,3]
    "folds": None,

    # 读取哪个 checkpoint： "best.pt" / "last.pt"
    "ckpt_name": "last.pt",

    # 推理 batch size
    "batch_size": 16,

    # best/worst 可视化数量
    "n_best": 1,
    "n_worst": 1,

    # 选择 best/worst 的排序指标（越小越好）
    "rank_by": "Rel_L2",

    # 是否保存预测/真值数组（调试用）
    "save_pred_npz": False,

    # 设备
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    # 可视化开关
    "viz_enabled": True,
}


# =========================================================
# 1) import 路径修正（与训练脚本一致，防止找不到模块）
# =========================================================

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_THIS_DIR)
if _PROJ_DIR not in sys.path:
    sys.path.insert(0, _PROJ_DIR)
_MODELS_DIR = os.path.join(_PROJ_DIR, "models")
if os.path.isdir(_MODELS_DIR) and _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

# exp2_utils_nrom：读取 .mat / 缓存 / danger score
from exp2_utils_nrom import (
    SectionData,
    build_section_cache,
    calculate_domination_score,
)

# exp3_utils_nrom：读取实验3 splits（query_id / query_high）
from exp3_utils_nrom import load_fold_splits_m4

# 指标与应力云图（与实验一/我们的模型一致）
from exp1_utils import EngineeringMetrics, visualize_worst_case

# NROM / MeshNO
try:
    from core.utilsLNO import MeshNO  # type: ignore
except Exception:
    from utilsLNO import MeshNO  # type: ignore

# LBO basis：与训练脚本一致
from lapy import Solver, TetMesh


# =========================================================
# 2) Basis 计算（从训练/实验2评估脚本复制的最小集合）
# =========================================================

def _fix_elements(elements: np.ndarray) -> np.ndarray:
    e = np.asarray(elements).astype(np.int64)
    if e.min() == 1:
        e = e - 1
    return e


def build_sin_dlo_basis(n: int, modes: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """1D Dirichlet Laplacian 的解析正交正弦基（很快）。"""
    j = torch.arange(1, n + 1, device=device, dtype=torch.float32).unsqueeze(1)  # (n,1)
    k = torch.arange(1, modes + 1, device=device, dtype=torch.float32).unsqueeze(0)  # (1,modes)
    E = torch.sqrt(torch.tensor(2.0 / (n + 1), device=device)) * torch.sin(np.pi * j * k / (n + 1))
    E_inv = E.transpose(0, 1).contiguous()
    return E, E_inv


def compute_lbo_basis(
    nodes: np.ndarray,
    elements: np.ndarray,
    lbo_k: int,
    modes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nodes64 = np.asarray(nodes, dtype=np.float64)
    elems = _fix_elements(elements)
    mesh = TetMesh(nodes64, elems)
    fem = Solver(mesh)

    ret = fem.eigs(k=int(lbo_k))
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        _, eigvecs = ret
    else:
        eigvecs = ret
    eigvecs = np.asarray(eigvecs, dtype=np.float32)
    if eigvecs.ndim != 2 or eigvecs.shape[0] != nodes64.shape[0]:
        raise RuntimeError(f"Unexpected eigvecs shape: {eigvecs.shape}")

    LBO = torch.tensor(eigvecs[:, : int(modes)], dtype=torch.float32, device=device)  # (Np,modes)
    MtM = LBO.transpose(0, 1) @ LBO
    INV = torch.linalg.solve(MtM, LBO.transpose(0, 1))  # (modes,Np)
    return LBO, INV


def get_or_compute_basis(
    sec: SectionData,
    sid: int,
    basis_dir: Path,
    lbo_k: int,
    modes: int,
    device: torch.device,
    cache_basis: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """优先复用训练阶段缓存的 basis；如果缺失再计算。"""
    if sec.elements is None:
        raise RuntimeError(
            f"[NROM] sec{sid} 的 .mat 缺少 elements，无法计算 LBO basis。\n"
            f"请确认数据转换脚本把 elements(Ne,4) 保存进每个 sec 的 .mat。"
        )

    Np = int(sec.stress.shape[1])
    basis_dir.mkdir(parents=True, exist_ok=True)
    basis_file = basis_dir / f"sec{sid}_lbo{int(lbo_k)}_modes{int(modes)}_Np{Np}.pt"

    if cache_basis and basis_file.exists():
        payload = torch.load(str(basis_file), map_location="cpu")
        LBO = payload["LBO_MATRIX"].to(device)
        INV = payload["LBO_INVERSE"].to(device)
        E = payload.get("E", None)
        Einv = payload.get("E_inverse", None)
        if E is None or Einv is None:
            E, Einv = build_sin_dlo_basis(n=Np, modes=int(modes), device=device)
        else:
            E = E.to(device)
            Einv = Einv.to(device)
        return LBO, INV, E, Einv

    LBO, INV = compute_lbo_basis(sec.nodes, sec.elements, lbo_k=int(lbo_k), modes=int(modes), device=device)
    E, Einv = build_sin_dlo_basis(n=Np, modes=int(modes), device=device)

    if cache_basis:
        torch.save(
            {
                "LBO_MATRIX": LBO.detach().cpu(),
                "LBO_INVERSE": INV.detach().cpu(),
                "E": E.detach().cpu(),
                "E_inverse": Einv.detach().cpu(),
                "nodes": torch.tensor(sec.nodes, dtype=torch.float32),
            },
            str(basis_file),
        )

    return LBO, INV, E, Einv


def set_meshno_basis(
    model: MeshNO,
    LBO_MATRIX: torch.Tensor,
    LBO_INVERSE: torch.Tensor,
    E: torch.Tensor,
    E_inverse: torch.Tensor,
) -> None:
    """把某个截面的 basis 注入到 MeshNO（最小侵入式：直接替换属性）。"""
    model.LBO_MATRIX = LBO_MATRIX
    model.LBO_INVERSE = LBO_INVERSE
    model.LBO1D_MATRIX = E
    model.LBO1D_INVERSE = E_inverse
    model.nodes = int(LBO_MATRIX.shape[0])

    if hasattr(model, "conv1") and hasattr(model.conv1, "basis"):
        model.conv1.basis = LBO_MATRIX

    for name in ["conv2", "conv3"]:
        if hasattr(model, name):
            conv = getattr(model, name)
            if hasattr(conv, "LBO_MATRIX"):
                conv.LBO_MATRIX = LBO_MATRIX
            if hasattr(conv, "LBO_INVERSE"):
                conv.LBO_INVERSE = LBO_INVERSE


# =========================================================
# 3) IO/辅助
# =========================================================

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _find_folds(run_dir: str) -> List[int]:
    out: List[int] = []
    for name in os.listdir(run_dir):
        m = re.match(r"fold_sec(\d+)$", name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def _encode_x(x: torch.Tensor, x_mean: torch.Tensor, x_std: torch.Tensor) -> torch.Tensor:
    return (x - x_mean) / (x_std + 1e-12)


def _decode_y(y_norm: torch.Tensor, y_mean: float, y_std: float) -> torch.Tensor:
    return y_norm * float(y_std) + float(y_mean)


def _build_risk_percentile(danger_score: np.ndarray) -> np.ndarray:
    """把 danger_score 转成 0~100 的 Risk_Pct（在同一截面内相对排序）。"""
    s = np.asarray(danger_score, dtype=float)
    Ns = int(s.size)
    if Ns <= 1:
        return np.zeros_like(s, dtype=float)

    # 低->高排序后的 rank
    order = np.argsort(s, kind="mergesort")
    rank = np.empty_like(order, dtype=float)
    rank[order] = np.arange(Ns, dtype=float)

    pct = 100.0 * rank / float(max(1, Ns - 1))
    return pct


def _pick_best_worst(rows: List[Dict[str, Any]], metric_key: str, n_best: int, n_worst: int) -> Tuple[List[int], List[int]]:
    vals = [(i, float(r.get(metric_key, np.nan))) for i, r in enumerate(rows)]
    vals = [(i, v) for i, v in vals if np.isfinite(v)]
    vals.sort(key=lambda x: x[1])  # 越小越好
    best = [i for i, _ in vals[: max(0, min(n_best, len(vals))) ]]
    worst = [i for i, _ in vals[-max(0, min(n_worst, len(vals))) :]]
    worst = list(reversed(worst))  # 从最差开始
    return best, worst


# =========================================================
# 4) 模型构建/加载
# =========================================================

def _load_checkpoint(ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    return torch.load(str(ckpt_path), map_location=str(device))


def _build_model_from_ckpt(
    *,
    ckpt: Dict[str, Any],
    sec: SectionData,
    basis_dir: Path,
    device: torch.device,
) -> MeshNO:
    cfg = ckpt.get("config", {})
    modes = int(cfg.get("modes", ckpt.get("basis_meta", {}).get("modes", 64)))
    width = int(cfg.get("width", 64))
    lbo_k = int(cfg.get("lbo_k", ckpt.get("basis_meta", {}).get("lbo_k", 128)))

    LBO, INV, E, Einv = get_or_compute_basis(
        sec=sec,
        sid=int(sec.sec_id),
        basis_dir=basis_dir,
        lbo_k=lbo_k,
        modes=modes,
        device=device,
        cache_basis=True,
    )

    model = MeshNO(
        modes=modes,
        width=width,
        LBO_MATRIX=LBO,
        LBO_INVERSE=INV,
        E=E,
        E_inverse=Einv,
        in_channels=8,
    ).to(device)

    set_meshno_basis(model, LBO, INV, E, Einv)

    state = ckpt.get("state_dict", None)
    if state is None:
        raise KeyError("checkpoint missing 'state_dict'")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# =========================================================
# 5) 评估某个 fold + setting
# =========================================================

def _eval_group(
    *,
    group_name: str,
    local_indices: List[int],
    sec: SectionData,
    model: MeshNO,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: float,
    y_std: float,
    danger_score: np.ndarray,
    risk_pct: np.ndarray,
    device: torch.device,
    batch_size: int,
    out_eval_dir: Path,
    out_fig_dir: Path,
    setting: str,
    rank_by: str,
    n_best: int,
    n_worst: int,
    viz_enabled: bool,
    save_pred_npz: bool,
) -> None:
    if len(local_indices) == 0:
        print(f"[Eval][Warn] {group_name} is empty, skip.")
        return

    # tensors
    X = torch.tensor(sec.force8[local_indices], dtype=torch.float32, device=device)  # (N,8)
    Xn = _encode_x(X, x_mean, x_std)

    preds: List[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, Xn.shape[0], int(batch_size)):
            xb = Xn[i0 : i0 + int(batch_size)]
            yb_norm = model(xb)  # (B,Np,1)
            yb = _decode_y(yb_norm, y_mean=y_mean, y_std=y_std)
            preds.append(yb.detach().cpu().numpy())

    Y_pred = np.concatenate(preds, axis=0).squeeze(-1)  # (N,Np)
    Y_true = np.asarray(sec.stress[local_indices], dtype=np.float32)  # (N,Np)
    nodes = np.asarray(sec.nodes, dtype=np.float32)

    # per-sample metrics
    rows: List[Dict[str, Any]] = []
    for j, local_i in enumerate(local_indices):
        y_t = Y_true[j]
        y_p = Y_pred[j]
        m = EngineeringMetrics.compute(y_p, y_t, nodes=nodes)

        row: Dict[str, Any] = {
            "Fold": int(sec.sec_id),
            "Setting": str(setting),
            "Query_Group": str(group_name),
            "Sec_ID": int(sec.sec_id),
            "Local_Idx": int(local_i),
            "Case_ID": int(sec.case_ids[local_i]),
            "Danger_Score": float(danger_score[local_i]) if np.isfinite(danger_score[local_i]) else float("nan"),
            "Risk_Pct": float(risk_pct[local_i]) if np.isfinite(risk_pct[local_i]) else float("nan"),
        }
        row.update(m)
        rows.append(row)

    df = pd.DataFrame(rows)

    # 输出 CSV
    _ensure_dir(out_eval_dir)
    out_csv = out_eval_dir / f"{group_name}_{setting}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Eval] fold_sec{sec.sec_id} {setting} {group_name} -> {out_csv}")

    if bool(save_pred_npz):
        np.savez_compressed(
            str(out_eval_dir / f"{group_name}_pred_{setting}.npz"),
            local_indices=np.asarray(local_indices, dtype=np.int64),
            case_ids=np.asarray(sec.case_ids[local_indices], dtype=np.int64),
            y_pred=Y_pred.astype(np.float32),
            y_true=Y_true.astype(np.float32),
        )

    if not bool(viz_enabled):
        return

    # Top-N best/worst（三联图）
    best_idx, worst_idx = _pick_best_worst(rows, metric_key=str(rank_by), n_best=int(n_best), n_worst=int(n_worst))

    best_dir = out_fig_dir / f"{group_name}_best10"
    worst_dir = out_fig_dir / f"{group_name}_worst10"
    _ensure_dir(best_dir)
    _ensure_dir(worst_dir)

    def _render(indices: List[int], out_dir: Path, prefix: str) -> None:
        for rank, ridx in enumerate(indices, start=1):
            r = rows[ridx]
            local_i = int(r["Local_Idx"])

            # 重新 forward 1 次（避免顺序问题；rank 数量很小）
            x = torch.tensor(sec.force8[local_i : local_i + 1], dtype=torch.float32, device=device)
            x = _encode_x(x, x_mean, x_std)
            with torch.no_grad():
                y_norm = model(x)
                y = _decode_y(y_norm, y_mean=y_mean, y_std=y_std)

            y_pred = y.detach().cpu().numpy().squeeze(0).squeeze(-1)
            y_true = np.asarray(sec.stress[local_i], dtype=np.float32)

            metrics = {k: r.get(k, None) for k in ["Rel_L2", "E_max", "P95", "Top1_MAE", "Max_Stress_Rel_Err", "Peak_Loc_Err", "cosin"]}
            metrics["Case_ID"] = int(r["Case_ID"])
            metrics["Rank"] = int(rank)
            metrics["Query_Group"] = str(group_name)
            metrics["Setting"] = str(setting)
            metrics["Sec_ID"] = int(sec.sec_id)

            fname = f"{prefix}_rank{rank:02d}_case{int(r['Case_ID'])}.png"
            save_path = out_dir / fname

            visualize_worst_case(
                nodes=sec.nodes,
                y_true=y_true,
                y_pred=y_pred,
                danger_score=float(r.get("Danger_Score", 0.0)),
                metrics=metrics,
                save_path=str(save_path),
            )

    _render(best_idx, best_dir, prefix="best")
    _render(worst_idx, worst_dir, prefix="worst")

    print(f"[Fig] {group_name} best -> {best_dir}")
    print(f"[Fig] {group_name} worst -> {worst_dir}")


def eval_one_fold_setting(
    *,
    run_dir: Path,
    target_sec: int,
    setting: str,
    sec_cache: Dict[int, SectionData],
    device: torch.device,
    batch_size: int,
    ckpt_name: str,
    n_best: int,
    n_worst: int,
    rank_by: str,
    viz_enabled: bool,
    save_pred_npz: bool,
) -> None:
    fold_dir = run_dir / f"fold_sec{int(target_sec)}" / setting
    ckpt_path = fold_dir / "Checkpoints" / ckpt_name
    basis_dir = fold_dir / "Basis"

    # splits -> query_id / query_high
    splits_dir = run_dir / "Splits"
    _, _, query_id_pairs, query_high_pairs, meta = load_fold_splits_m4(str(splits_dir), int(target_sec))
    query_id_local = [int(p["idx"]) for p in query_id_pairs]
    query_high_local = [int(p["idx"]) for p in query_high_pairs]

    # target section data
    sec = sec_cache[int(target_sec)]

    # danger score（domination score）
    danger = calculate_domination_score(sec.rr8)  # (Ns,)
    risk_pct = _build_risk_percentile(danger)

    # load ckpt & model
    ckpt = _load_checkpoint(ckpt_path, device=device)
    model = _build_model_from_ckpt(ckpt=ckpt, sec=sec, basis_dir=basis_dir, device=device)

    # norm stats：优先用 ckpt（训练脚本保存的 norm）
    norm = ckpt.get("norm", {})
    x_mean = torch.tensor(norm.get("x_mean", np.zeros(8)), dtype=torch.float32, device=device).view(1, -1)
    x_std = torch.tensor(norm.get("x_std", np.ones(8)), dtype=torch.float32, device=device).view(1, -1)
    y_mean = float(norm.get("y_mean", 0.0))
    y_std = float(norm.get("y_std", 1.0))

    # 输出目录
    out_eval_dir = fold_dir / "eval"
    out_fig_dir = fold_dir / "figures"
    _ensure_dir(out_eval_dir)
    _ensure_dir(out_fig_dir)

    # 分组评估
    _eval_group(
        group_name="query_id",
        local_indices=query_id_local,
        sec=sec,
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        danger_score=danger,
        risk_pct=risk_pct,
        device=device,
        batch_size=batch_size,
        out_eval_dir=out_eval_dir,
        out_fig_dir=out_fig_dir,
        setting=setting,
        rank_by=rank_by,
        n_best=n_best,
        n_worst=n_worst,
        viz_enabled=viz_enabled,
        save_pred_npz=save_pred_npz,
    )

    _eval_group(
        group_name="query_high",
        local_indices=query_high_local,
        sec=sec,
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        danger_score=danger,
        risk_pct=risk_pct,
        device=device,
        batch_size=batch_size,
        out_eval_dir=out_eval_dir,
        out_fig_dir=out_fig_dir,
        setting=setting,
        rank_by=rank_by,
        n_best=n_best,
        n_worst=n_worst,
        viz_enabled=viz_enabled,
        save_pred_npz=save_pred_npz,
    )


def main() -> None:
    run_dir = Path(str(CONFIG["run_dir"]))
    if not run_dir.exists():
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    device = torch.device(str(CONFIG.get("device", "cpu")))
    settings = [str(x) for x in CONFIG.get("settings", ["k5"]) ]
    ckpt_name = str(CONFIG.get("ckpt_name", "best.pt"))

    # folds
    if CONFIG.get("folds", None) is None:
        folds = _find_folds(str(run_dir))
    else:
        folds = sorted([int(x) for x in CONFIG.get("folds")])  # type: ignore

    if len(folds) == 0:
        raise RuntimeError(f"No fold_sec* found under: {run_dir}")

    # mat_dir：优先读取 run_dir/config.json（训练脚本会保存）
    mat_dir: Optional[str] = None
    cfg_json = run_dir / "config.json"
    if cfg_json.exists():
        try:
            import json
            with open(cfg_json, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            mat_dir = cfg.get("mat_dir", None)
        except Exception:
            mat_dir = None
    if mat_dir is None:
        # 兜底：你可以直接在这里手动改
        mat_dir = str((run_dir.parent / "Data" / "05.NORM").resolve())

    print(f"[Eval] mat_dir = {mat_dir}")
    sec_cache = build_section_cache(mat_dir=mat_dir, section_ids=folds, force_channels=8, verbose=True)

    for sec in folds:
        for setting in settings:
            try:
                eval_one_fold_setting(
                    run_dir=run_dir,
                    target_sec=int(sec),
                    setting=setting,
                    sec_cache=sec_cache,
                    device=device,
                    batch_size=int(CONFIG.get("batch_size", 16)),
                    ckpt_name=ckpt_name,
                    n_best=int(CONFIG.get("n_best", 10)),
                    n_worst=int(CONFIG.get("n_worst", 10)),
                    rank_by=str(CONFIG.get("rank_by", "Rel_L2")),
                    viz_enabled=bool(CONFIG.get("viz_enabled", True)),
                    save_pred_npz=bool(CONFIG.get("save_pred_npz", False)),
                )
            except Exception as e:
                print(f"[Eval][Warn] fold_sec{sec} {setting} failed: {e}")


if __name__ == "__main__":
    main()
