"""
Controlled Apples-to-Apples v3 Ablation Suite (100% Zero-Backprop)
==================================================================
Tests Ideas #1, #3, and #4 individually and combined on identical 1,200-board
5x5-8x8 train / 400 unseen val / 600 unseen bench (incl. 150 strict zero-shot 9x9 OOD):
  1. v3_abl_base          : v2 baseline (DeltaNet b=1.0 + RunLoss + Lagrange)
  2. v3_abl_idea1_arith   : + Idea #1 (Analytical Run-Sum + Ordinal local gradient, w=0.15)
  3. v3_abl_idea3_crossrun: + Idea #3 (2-Hop O(M) Cross-Run Signed Dual Coupling)
  4. v3_abl_idea4_hardrec : + Idea #4 (Unsolved-Focused Deeper State Recycling)
  5. v3_abl_all           : Ideas #1 + #3 + #4 combined
"""

import collections
import os
import sys
import time
import numpy as np
import torch

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import load_kakuro_txt, verify_kakuro
from kakuro_graph import collate_kakuro_batch
from model import AmadeusLagrangeKakuro, load_kakuro_safetensors
from train import train_kakuro_zero_backprop


@torch.no_grad()
def audit_checkpoint(ckpt_path: str, bench_puzzles, use_cross_run: bool, device: str):
    model = AmadeusLagrangeKakuro(beta_max=1.0, use_cross_run=use_cross_run).to(device).eval()
    load_kakuro_safetensors(model, ckpt_path, strict=False)

    tot_s, h_s, h_n, ood_s, ood_n = 0, 0, 0, 0, 0
    sum_only_h, fail_h = 0, 0
    cell_ok, cell_tot = 0, 0

    for i in range(0, len(bench_puzzles), 64):
        chunk = bench_puzzles[i : i + 64]
        batch = collate_kakuro_batch(chunk, device=torch.device(device))
        preds = model.solve(batch, num_steps=48, early_exit=True).cpu().numpy()
        for j, p in enumerate(chunk):
            m = int(p["num_cells"])
            pr = preds[j, :m]
            res = verify_kakuro(pr, p)
            ok = res["is_solved"]
            cell_ok += int(np.sum(pr == p["solution"]))
            cell_tot += m
            if ok:
                tot_s += 1
            if p["grid_h"] == 9 and p["grid_w"] == 9:
                ood_n += 1
                if ok:
                    ood_s += 1
            if p["difficulty"] == "hard":
                h_n += 1
                if ok:
                    h_s += 1
                else:
                    fail_h += 1
                    if res["sum_errors"] > 0 and res["dup_errors"] == 0:
                        sum_only_h += 1

    # z_rms@48
    b_z = collate_kakuro_batch(bench_puzzles[:48], device=torch.device(device))
    _, z48 = model(b_z, num_steps=48, return_all_steps=False, return_final_z_rms=True)
    return {
        "bench_pct": 100.0 * tot_s / len(bench_puzzles),
        "cell_pct": 100.0 * cell_ok / max(1, cell_tot),
        "hard_pct": 100.0 * h_s / max(1, h_n),
        "ood9_pct": 100.0 * ood_s / max(1, ood_n),
        "sum_only_h": sum_only_h,
        "fail_h": fail_h,
        "z48": z48,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_file = os.path.join(CURR_DIR, "data", "train_8k_5to8.txt")
    val_file = os.path.join(CURR_DIR, "data", "val_400_5to8.txt")
    bench_file = os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt")
    bench_puzzles = load_kakuro_txt(bench_file)

    variants = [
        ("v3_abl_base",           0.00, False, False),
        ("v3_abl_idea1_arith",    0.15, False, False),
        ("v3_abl_idea3_crossrun", 0.00, True,  False),
        ("v3_abl_idea4_hardrec",  0.00, False, True),
    ]

    val_puzzles = load_kakuro_txt(val_file)
    results = []
    t_all = time.perf_counter()
    for tag, arith_w, use_cr, hard_rec in variants:
        print("\n" + "#" * 84)
        print(f"RUNNING V3 ABLATION: {tag} (arith_w={arith_w}, cross_run={use_cr}, hard_recycle={hard_rec})")
        print("#" * 84)
        t0 = time.perf_counter()
        train_kakuro_zero_backprop(
            train_sizes=((5, 5), (6, 6), (7, 7), (8, 8)),
            ood_sizes=(),
            train_file=train_file,
            val_file=val_file,
            ood_file="",
            num_train=2400,
            num_val=400,
            num_ood=0,
            virtual_mult=1,
            epochs=20,
            batch_size=160,
            num_steps=16,
            recycle_max=16,
            recycle_min=4,
            recycle_prob=0.5,
            label_smoothing=0.05,
            run_loss_weight=0.4,
            arith_loss_weight=arith_w,
            use_cross_run=use_cr,
            hard_recycle=hard_rec,
            beta_max=1.0,
            lr=1.8e-3,
            seed=42,
            tag=tag,
            skip_final_audit=True,
        )
        ckpt = os.path.join(CURR_DIR, "checkpoints", f"amadeus_lagrange_kakuro_{tag}.safetensors")
        rv = audit_checkpoint(ckpt, val_puzzles, use_cross_run=use_cr, device=device)
        r = audit_checkpoint(ckpt, bench_puzzles, use_cross_run=use_cr, device=device)
        r["val_pct"] = rv["bench_pct"]
        r["tag"] = tag
        r["sec"] = time.perf_counter() - t0
        results.append(r)
        so_pct = 100.0 * r["sum_only_h"] / max(1, r["fail_h"])
        print(
            f">>> {tag}: Val48-EE={r['val_pct']:.1f}% | Bench48-EE={r['bench_pct']:.1f}% ({r['cell_pct']:.1f}%c) | "
            f"Hard={r['hard_pct']:.1f}% | 9x9 OOD={r['ood9_pct']:.1f}% | "
            f"SumOnlyH={r['sum_only_h']}/{r['fail_h']} ({so_pct:.1f}%) | z@48={r['z48']:.2f} ({r['sec']:.0f}s)"
        )

    print("\n" + "=" * 106)
    print(f"V3 CONTROLLED ABLATION SUMMARY (2,400 boards, 300 ZeroBP steps, K=48-EE) [{time.perf_counter()-t_all:.0f}s]")
    print("=" * 106)
    print(f"{'Variant':<24} | {'Val400':>7} | {'Bench600':>8} | {'Cell%':>6} | {'Hard(91)':>8} | {'9x9 OOD':>8} | {'SumOnly/FailH':>13} | {'z@48':>5}")
    print("-" * 106)
    for r in results:
        so_pct = 100.0 * r["sum_only_h"] / max(1, r["fail_h"])
        print(
            f"{r['tag']:<24} | {r['val_pct']:6.1f}% | {r['bench_pct']:7.1f}% | {r['cell_pct']:5.1f}% | "
            f"{r['hard_pct']:7.1f}% | {r['ood9_pct']:7.1f}% | "
            f"{r['sum_only_h']:2d}/{r['fail_h']:2d} ({so_pct:4.1f}%) | {r['z48']:5.2f}"
        )
    print("=" * 106)


if __name__ == "__main__":
    main()
