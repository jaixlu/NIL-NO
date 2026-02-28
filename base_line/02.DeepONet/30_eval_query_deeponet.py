# -*- coding: utf-8 -*-
"""
30_eval_query_deeponet.py  (Exp3 / M4)

DeepONet baseline 的实验三评估脚本：
- 评估逻辑严格沿用实验二（trunk 输入永远是二维 (Np,3)，与 deeponet_torch.py einsum 对齐）
- 实验三只改变数据划分：读取 splits/fold_XX 或 splits/fold_secX 下的 query_high_idx / query_id_idx
- 输出协议对齐 Ours（便于后续统一 summarize & 拼图）：
  1) per-sample CSV:
     <run_dir>/fold_XX/metrics_m4/query_high_k5.csv
     <run_dir>/fold_XX/metrics_m4/query_id_k5.csv（若有）
  2) best/worst 三联云图（GT/Pred/Err，严格复用实验一风格）:
     <run_dir>/figures_m4/fold_XX/query_high/k5/best10_Rel_L2/*.png
     <run_dir>/figures_m4/fold_XX/query_high/k5/worst10_Rel_L2/*.png

注意：
- 本脚本不负责 splits 生成，只读取 10_train_joint_deeponet.py 产生的 splits
- ckpt 可选 best / last / auto
"""

from __future__ import annotations

import os
import json
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import pandas as pd

from model.deeponet_torch import DeepONetCartesian
import exp2_utils_deeponet as U
import exp1_utils  # 用于风险分数 domination score


# =========================================================
# 0) CONFIG：只改这里
# =========================================================
CONFIG: Dict[str, Any] = {
    "run_dir": "../results/02.DeepOnet/run_20260123_112036",     # 10_train_joint_deeponet.py 的 run_dir

    # folds:
    # - None：自动扫描 splits 下 fold_XX / fold_secX
    # - 或手动指定 [0,1,2] (fold_id) / [target_sec-1,...]
    "folds": None,

    # 评估哪些 setting
    "settings": ["k5"],

    # 评估哪些 query group（实验三）
    "query_groups": ["query_high", "query_id"],

    # 评估用哪个 ckpt：best / last / auto（先best后last）
    "ckpt_choice": "best",

    # batch 推理
    "batch_size": 32,

    # 可视化
    "viz": {
        "enabled": True,
        "viz_groups": ["query_high", "query_id"],  # 建议只画 high（你也可加 query_id）
        "plot_settings": ["k5"],
        "rank_by": "Rel_L2",
        "n_best": 10,
        "n_worst": 10,
    },

    # 覆盖输出
    "overwrite_csv": True,
    "overwrite_fig": True,

    # 可选：保存预测数组（debug 用）
    "save_pred_npz": False,
}


# =========================================================
# 1) helpers（尽量复用实验二的风格）
# =========================================================

def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _load_run_config(run_dir: str) -> dict:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _scan_folds_from_splits(splits_dir: str) -> List[int]:
    """返回 fold_id（0..）"""
    if not os.path.isdir(splits_dir):
        return []
    fold_ids: List[int] = []
    for name in os.listdir(splits_dir):
        if name.startswith("fold_"):
            try:
                fold_ids.append(int(name.split("_")[1]))
            except Exception:
                pass
        if name.startswith("fold_sec"):
            # fold_sec1 -> fold_id=0
            try:
                sec = int(name.replace("fold_sec", ""))
                fold_ids.append(sec - 1)
            except Exception:
                pass
    return sorted(set(fold_ids))


def _fold_id_to_target_sec(fold_id: int) -> int:
    return int(fold_id) + 1


def _try_read_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_split_m4(run_dir: str, fold_id: int) -> Dict[str, Any]:
    """
    支持两种 splits 组织：
    A) splits/fold_XX/  内含 query_high_idx.npy / query_id_idx.npy / meta.json
    B) splits/fold_secX/ 内含上述 npy 或旧的 fold_secX.json
    """
    target_sec = _fold_id_to_target_sec(fold_id)

    cand_dirs = [
        os.path.join(run_dir, "splits", f"fold_{fold_id:02d}"),
        os.path.join(run_dir, "splits", f"fold_sec{target_sec}"),
        os.path.join(run_dir, "splits", f"fold_sec{target_sec:02d}"),
    ]

    split_dir = None
    for d in cand_dirs:
        if os.path.isdir(d):
            split_dir = d
            break

    out: Dict[str, Any] = {"fold_id": fold_id, "target_sec": target_sec, "meta": {}}

    # A) 文件夹 + npy
    if split_dir is not None:
        meta = _try_read_json(os.path.join(split_dir, "meta.json")) or {}
        out["meta"] = meta

        def _load_npy(name: str) -> List[int]:
            p = os.path.join(split_dir, name)
            if not os.path.isfile(p):
                return []
            arr = np.load(p)
            return [int(x) for x in np.asarray(arr).reshape(-1).tolist()]

        out["query_high_idx"] = _load_npy("query_high_idx.npy")
        out["query_id_idx"] = _load_npy("query_id_idx.npy")
        out["support_k5_idx"] = _load_npy("support_k5_idx.npy") or _load_npy("support_idx.npy")
        return out

    # B) 兜底旧 json：fold_secX.json（当成 query_high）
    json_path = os.path.join(run_dir, "splits", f"fold_sec{target_sec}.json")
    if os.path.isfile(json_path):
        split = U.load_split_json(json_path)
        out["meta"] = split
        out["query_high_idx"] = [int(i) for i in split.get("query_idx", [])]
        out["query_id_idx"] = []
        out["support_k5_idx"] = [int(i) for i in split.get("support_idx", [])]
        return out

    raise FileNotFoundError(f"找不到 splits：{cand_dirs} 或 {json_path}")


def _resolve_ckpt_path(run_dir: str, fold_id: int, setting: str, ckpt_choice: str) -> str:
    target_sec = _fold_id_to_target_sec(fold_id)

    cand_bases = [
        os.path.join(run_dir, f"fold_sec{target_sec}", setting, "checkpoints"),
        os.path.join(run_dir, f"fold_{fold_id:02d}", setting, "checkpoints"),
    ]

    name_map = {
        "best": ["best_model.pth", f"best_{setting}.pth", "best_k5.pth", "best_k0.pth"],
        "last": ["last_model.pth", f"last_{setting}.pth", "last_k5.pth", "last_k0.pth"],
    }

    def _pick(which: str) -> Optional[str]:
        for base in cand_bases:
            for fn in name_map.get(which, []):
                p = os.path.join(base, fn)
                if os.path.isfile(p):
                    return p
        return None

    ckpt_choice = str(ckpt_choice).lower().strip()
    if ckpt_choice == "auto":
        p = _pick("best") or _pick("last")
        if p is None:
            raise FileNotFoundError(f"[auto] 找不到 ckpt，搜索目录：{cand_bases}")
        return p

    p = _pick(ckpt_choice)
    if p is None:
        raise FileNotFoundError(f"找不到 ckpt={ckpt_choice}，搜索目录：{cand_bases}")
    return p


def _load_ckpt_and_model(ckpt_path: str, device: str) -> Tuple[dict, DeepONetCartesian]:
    """完全沿用实验二的加载方式"""
    ckpt = torch.load(ckpt_path, map_location=device)
    branch_layers = ckpt["branch_layers"]
    trunk_layers = ckpt["trunk_layers"]
    act = ckpt.get("act", "relu")
    model = DeepONetCartesian(branch_layers, trunk_layers, act=act).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return ckpt, model


def _encode_force(force8: np.ndarray, norm: dict) -> torch.Tensor:
    """沿用实验二"""
    mean = torch.tensor(norm["force_mean"], dtype=torch.float32)
    std = torch.tensor(norm["force_std"], dtype=torch.float32)
    f = torch.from_numpy(force8.astype(np.float32))
    return (f - mean) / (std + 1e-6)


def _encode_nodes(nodes: np.ndarray, norm: dict) -> torch.Tensor:
    """沿用实验二：线性变换 a*x+b"""
    a = float(norm["nodes_a"])
    b = float(norm["nodes_b"])
    return torch.from_numpy((a * nodes.astype(np.float32) + b).astype(np.float32))


def _decode_stress(y_n: torch.Tensor, norm: dict) -> np.ndarray:
    """沿用实验二"""
    mean = float(norm["stress_mean"])
    std = float(norm["stress_std"])
    return (y_n.detach().cpu().numpy() * std + mean).astype(np.float32)


def _compute_risk_score_and_pct(force8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    风险分数：使用你们实验一 domination score（与实验三 OOD 划分一致）
    风险百分位：0~100
    """
    scores = exp1_utils.calculate_domination_score_standalone(np.abs(force8))
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    order = np.argsort(scores)  # low -> high
    rank = np.empty_like(order)
    rank[order] = np.arange(len(scores))

    if len(scores) <= 1:
        pct = np.zeros_like(scores, dtype=np.float32)
    else:
        pct = 100.0 * rank.astype(np.float32) / float(len(scores) - 1)

    return scores, pct


def _global_idx(sec_id: int, local_idx: int) -> int:
    return int(sec_id) * 1_000_000 + int(local_idx)


def _write_split_meta(run_dir: str, fold_id: int, target_sec: int, meta: dict) -> None:
    fold_dir = ensure_dir(os.path.join(run_dir, f"fold_{fold_id:02d}"))
    path = os.path.join(fold_dir, "split_meta.json")
    payload = {
        "fold_id": int(fold_id),
        "target_sec": int(target_sec),
        "section_name": meta.get("target_section_name", f"sec{target_sec}"),
        "meta": meta,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# =========================================================
# 2) eval one group（实验二风格 + 输出协议对齐）
# =========================================================

@torch.no_grad()
def eval_one_group(
    *,
    sec_mat: U.SectionMat,
    model: DeepONetCartesian,
    norm: dict,
    device: str,
    fold_id: int,
    target_sec: int,
    setting: str,
    qname: str,
    q_idx: List[int],
    risk_score: np.ndarray,
    risk_pct: np.ndarray,
    out_csv: str,
    fig_root: str,
    cfg: Dict[str, Any],
) -> None:
    ensure_dir(os.path.dirname(out_csv))

    if (not bool(cfg["overwrite_csv"])) and os.path.isfile(out_csv):
        print(f"[Skip CSV] {out_csv}")
        return

    # encode（严格实验二：trunk 永远 2D (Np,3)）
    force_n = _encode_force(sec_mat.force, norm)              # (Ns,8) on CPU
    trunk = _encode_nodes(sec_mat.nodes, norm).to(device)     # (Np,3) on device

    y_true_all = sec_mat.stress

    rows: List[dict] = []
    batch_size = int(cfg["batch_size"])
    q = torch.tensor(q_idx, dtype=torch.long)

    # batch forward（严格实验二：model(f_b, trunk)，trunk 不带 batch 维）
    for i0 in range(0, len(q_idx), batch_size):
        idx = q[i0:i0 + batch_size]
        f_b = force_n[idx].to(device)  # (B,8)

        pred_n = model(f_b, trunk)     # (B,Np) ✅
        pred = _decode_stress(pred_n, norm)  # (B,Np)

        for j, case_i in enumerate(idx.tolist()):
            y_true = y_true_all[case_i]
            y_pred = pred[j]

            m = U.compute_metrics(y_pred=y_pred, y_true=y_true, nodes=sec_mat.nodes, sec_id=target_sec)

            row = {
                "Fold": int(fold_id),
                "Setting": str(setting),
                "Query_Group": str(qname),
                "Global_Idx": int(_global_idx(target_sec, int(case_i))),
                "Sec_ID": int(target_sec),
                "Load_ID": int(sec_mat.case_ids[case_i]),
                "Risk_Score": float(risk_score[case_i]),
                "Risk_Pct": float(risk_pct[case_i]),
            }
            row.update(m)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[Saved CSV] {out_csv} | n={len(df)}")

    # 可选：保存 pred/true（debug）
    if bool(cfg.get("save_pred_npz", False)):
        np.savez_compressed(
            out_csv.replace(".csv", "_pred.npz"),
            query_idx=np.asarray(q_idx, dtype=np.int64),
            y_true=np.asarray([y_true_all[i] for i in q_idx], dtype=np.float32),
        )

    # 可视化 best/worst（严格实验二：单样本也 model(f_one, trunk)）
    viz = cfg["viz"]
    if not viz.get("enabled", True):
        return
    if (qname not in viz.get("viz_groups", [])) or (setting not in viz.get("plot_settings", [])):
        return
    if df.empty:
        return

    rank_by = str(viz.get("rank_by", "Rel_L2"))
    n_best = int(viz.get("n_best", 10))
    n_worst = int(viz.get("n_worst", 10))

    case_rows = rows
    best_idx, worst_idx = U.pick_best_worst(case_rows, metric_key=rank_by, n_best=n_best, n_worst=n_worst)

    # 输出目录对齐 Ours：figures_m4/fold_XX/query_high/k5/best10_Rel_L2
    fold_tag = f"fold_{fold_id:02d}"
    best_dir = ensure_dir(os.path.join(fig_root, fold_tag, qname, setting, f"best{len(best_idx)}_{rank_by}"))
    worst_dir = ensure_dir(os.path.join(fig_root, fold_tag, qname, setting, f"worst{len(worst_idx)}_{rank_by}"))

    def _render(subset: List[int], out_dir: str, prefix: str):
        for rank, ridx in enumerate(subset, start=1):
            r = case_rows[ridx]
            local_case_i = int(r["Global_Idx"]) % 1_000_000

            f_one = force_n[local_case_i:local_case_i + 1].to(device)  # (1,8)
            pred_n1 = model(f_one, trunk)                               # (1,Np) ✅
            y_pred = _decode_stress(pred_n1, norm)[0]
            y_true = y_true_all[local_case_i]

            metrics = {k: r[k] for k in r.keys() if k not in ["Risk_Score", "Risk_Pct"]}
            metrics["Rank"] = rank

            fname = f"{prefix}_rank{rank:02d}_sec{target_sec}_load{int(r['Load_ID'])}.png"
            save_path = os.path.join(out_dir, fname)

            if (not bool(cfg["overwrite_fig"])) and os.path.isfile(save_path):
                continue

            U.visualize_triplet_cloud(
                nodes=sec_mat.nodes,
                y_true=y_true,
                y_pred=y_pred,
                danger_score=float(r["Risk_Score"]),
                metrics=metrics,
                save_path=save_path,
            )

    _render(best_idx, best_dir, "best")
    _render(worst_idx, worst_dir, "worst")
    print(f"[Fig] best -> {best_dir}")
    print(f"[Fig] worst -> {worst_dir}")


# =========================================================
# 3) main
# =========================================================

def main(config: dict | None = None) -> None:
    cfg = CONFIG if config is None else config
    run_dir = str(cfg["run_dir"])
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    # 读训练 config 获取 mat_dir / sections
    train_cfg = _load_run_config(run_dir)
    mat_dir = str(train_cfg.get("mat_dir", ""))
    if not mat_dir:
        raise RuntimeError("run_dir/config.json 里缺少 mat_dir")
    sections = [int(s) for s in train_cfg.get("sections", [1,2,3,4,5,6,7])]
    mat_map = U.list_section_mat_files(mat_dir, sections)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits_dir = os.path.join(run_dir, "splits")
    folds = cfg.get("folds", None)
    if folds is None:
        folds = _scan_folds_from_splits(splits_dir)
    folds = [int(x) for x in folds]
    if not folds:
        raise RuntimeError(f"未找到 folds，请检查：{splits_dir}")

    settings = [str(s) for s in cfg.get("settings", ["k5"])]
    qgroups = [str(q) for q in cfg.get("query_groups", ["query_high"])]

    # 输出根目录（对齐 Ours）
    fig_root = ensure_dir(os.path.join(run_dir, "figures_m4"))

    print(f"[Config] run_dir={run_dir}")
    print(f"[Config] folds={folds} settings={settings} qgroups={qgroups}")
    print(f"[Config] ckpt_choice={cfg.get('ckpt_choice','best')} device={device}")

    for fold_id in folds:
        target_sec = _fold_id_to_target_sec(fold_id)

        # splits
        split = _load_split_m4(run_dir, fold_id)
        meta = split.get("meta", {})
        _write_split_meta(run_dir, fold_id, target_sec, meta)

        qmap = {
            "query_high": split.get("query_high_idx", []),
            "query_id": split.get("query_id_idx", []),
        }

        # load section mat
        sec_mat = U.load_section_mat(mat_map[target_sec], sec_id=target_sec)

        # 风险分数/百分位（全截面）
        risk_score, risk_pct = _compute_risk_score_and_pct(np.asarray(sec_mat.force, dtype=np.float32))

        for setting in settings:
            ckpt_path = _resolve_ckpt_path(run_dir, fold_id, setting, str(cfg.get("ckpt_choice", "best")))
            ckpt, model = _load_ckpt_and_model(ckpt_path, device)
            norm = ckpt["norm"]

            print(f"\n[Fold] {fold_id:02d} (sec={target_sec}) setting={setting}")
            print(f"[CKPT] {ckpt_path}")

            fold_dir = ensure_dir(os.path.join(run_dir, f"fold_{fold_id:02d}"))
            metrics_dir = ensure_dir(os.path.join(fold_dir, "metrics_m4"))

            for qname in qgroups:
                q_idx = [int(i) for i in qmap.get(qname, [])]
                if not q_idx:
                    print(f"[Skip] empty group: {qname}")
                    continue

                out_csv = os.path.join(metrics_dir, f"{qname}_{setting}.csv")
                eval_one_group(
                    sec_mat=sec_mat,
                    model=model,
                    norm=norm,
                    device=device,
                    fold_id=fold_id,
                    target_sec=target_sec,
                    setting=setting,
                    qname=qname,
                    q_idx=q_idx,
                    risk_score=risk_score,
                    risk_pct=risk_pct,
                    out_csv=out_csv,
                    fig_root=fig_root,
                    cfg=cfg,
                )

    print("\n[Done]")


if __name__ == "__main__":
    main()
