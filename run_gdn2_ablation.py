"""
Controlled Apples-to-Apples H-KAKURO-8 Ablation Suite (100% Zero-Backprop)
==========================================================================
Tests Gated DeltaNet-2 (arXiv:2605.22791v2) decoupled channel-wise erase (b_t)
and bounded channel-wise write (w_t) against our undefeated v2 scalar-beta
DeltaNet baseline under IDENTICAL 2,400-board / 300-step Zero-Backprop training
(exact same protocol, seed=42, lr=1.8e-3, K=16, recycle=4..16 as run_v3_ablations.py):

  1. v3_abl_base  : deltanet (b_max=1.0, scalar tied beta per rank) [reused if cached]
  2. gdn2_b10     : gdn2     (b_max=1.0, channel-wise erase b_t in [0,1/R] + write w_t in [0,1/R])
  3. gdn2_b20     : gdn2     (b_max=2.0, reflection erase b_t in [0,2/R] + bounded write w_t in [0,1/R])
"""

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
def audit_checkpoint(ckpt_path: str, puzzles, cell_type: str, beta_max: float, num_steps: int, device: str):
    model = AmadeusLagrangeKakuro(cell_type=cell_type, beta_max=beta_max).to(device).eval()
    load_kakuro_safetensors(model, ckpt_path, strict=False)

    tot_s, h_s, h_n, ood_s, ood_n = 0, 0, 0, 0, 0
    sum_only_h, fail_h = 0, 0
    cell_ok, cell_tot = 0, 0

    for i in range(0, len(puzzles), 64):
        chunk = puzzles[i : i + 64]
        batch = collate_kakuro_batch(chunk, device=torch.device(device))
        preds = model.solve(batch, num_steps=num_steps, early_exit=True).cpu().numpy()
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

    b_z = collate_kakuro_batch(puzzles[:48], device=torch.device(device))
    _, z48 = model(b_z, num_steps=48, return_all_steps=False, return_final_z_rms=True)
    n_params = sum(p.numel() for n, p in model.named_parameters() if not AmadeusLagrangeKakuro.is_kp_param_name(n))
    return {
        "pct": 100.0 * tot_s / max(1, len(puzzles)),
        "solved": tot_s,
        "total": len(puzzles),
        "cell_pct": 100.0 * cell_ok / max(1, cell_tot),
        "hard_pct": 100.0 * h_s / max(1, h_n),
        "hard_s": h_s,
        "hard_n": h_n,
        "ood9_pct": 100.0 * ood_s / max(1, ood_n),
        "ood9_s": ood_s,
        "ood9_n": ood_n,
        "sum_only_h": sum_only_h,
        "fail_h": fail_h,
        "z48": z48,
        "params": n_params,
    }


def main():
    audit_only = "--audit-only" in sys.argv
    only_b20 = "--only-b20" in sys.argv
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_file = os.path.join(CURR_DIR, "data", "train_8k_5to8.txt")
    val_file = os.path.join(CURR_DIR, "data", "val_400_5to8.txt")
    bench_file = os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt")
    ood10_file = os.path.join(CURR_DIR, "data", "bench_10x10_ood.txt")

    val_puzzles = load_kakuro_txt(val_file)
    bench_puzzles = load_kakuro_txt(bench_file)
    ood10_puzzles = load_kakuro_txt(ood10_file) if os.path.exists(ood10_file) else []

    variants = [
        ("v3_abl_base", "deltanet", 1.0, True),
        ("gdn2_b10",    "gdn2",     1.0, audit_only or only_b20),
        ("gdn2_b20",    "gdn2",     2.0, audit_only),
    ]

    results = []
    t_all = time.perf_counter()

    for tag, cell_type, beta_max, allow_reuse in variants:
        ckpt = os.path.join(CURR_DIR, "checkpoints", f"amadeus_lagrange_kakuro_{tag}.safetensors")
        t0 = time.perf_counter()
        if allow_reuse and os.path.exists(ckpt):
            print(f"\n[REUSE] Using identical cached baseline checkpoint: {ckpt}")
            train_sec = 0.0
        else:
            print("\n" + "#" * 84)
            print(f"RUNNING H-KAKURO-8 ABLATION: {tag} (cell_type={cell_type}, beta_max={beta_max})")
            print("#" * 84)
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
                cell_type=cell_type,
                beta_max=beta_max,
                lr=1.8e-3,
                seed=42,
                tag=tag,
                skip_final_audit=True,
            )
            train_sec = time.perf_counter() - t0

        rv16 = audit_checkpoint(ckpt, val_puzzles, cell_type, beta_max, 16, device)
        rv48 = audit_checkpoint(ckpt, val_puzzles, cell_type, beta_max, 48, device)
        rb48 = audit_checkpoint(ckpt, bench_puzzles, cell_type, beta_max, 48, device)
        rb64 = audit_checkpoint(ckpt, bench_puzzles, cell_type, beta_max, 64, device)
        r10 = audit_checkpoint(ckpt, ood10_puzzles, cell_type, beta_max, 64, device) if ood10_puzzles else None

        row = {
            "tag": tag,
            "cell_type": cell_type,
            "beta_max": beta_max,
            "params": rb48["params"],
            "val16": rv16["pct"],
            "val48": rv48["pct"],
            "b48": rb48["pct"],
            "b48_c": rb48["cell_pct"],
            "b64": rb64["pct"],
            "b64_c": rb64["cell_pct"],
            "hard64": rb64["hard_pct"],
            "hard64_s": rb64["hard_s"],
            "ood9_64": rb64["ood9_pct"],
            "ood9_64_s": rb64["ood9_s"],
            "ood10_64": r10["pct"] if r10 else 0.0,
            "ood10_c": r10["cell_pct"] if r10 else 0.0,
            "z48": rb48["z48"],
            "sec": train_sec,
        }
        results.append(row)
        print(
            f">>> {tag} ({row['params']:,}p): Val16={row['val16']:.1f}% | Val48={row['val48']:.1f}% | "
            f"Bench48={row['b48']:.1f}% | Bench64={row['b64']:.1f}% ({row['b64_c']:.1f}%c) | "
            f"Hard={row['hard64']:.1f}% ({row['hard64_s']}/91) | 9x9={row['ood9_64']:.1f}% ({row['ood9_64_s']}/150) | "
            f"10x10={row['ood10_64']:.1f}% ({row['ood10_c']:.1f}%c) | z@48={row['z48']:.2f} ({train_sec:.0f}s)"
        )

    print("\n" + "=" * 124)
    print(f"H-KAKURO-8 (GATED DELTANET-2) CONTROLLED ABLATION SUMMARY (2,400 boards, 300 ZeroBP steps, seed=42) [{time.perf_counter()-t_all:.0f}s]")
    print("=" * 124)
    print(
        f"{'Variant':<14} | {'Params':>7} | {'Val16':>6} | {'Val48':>6} | {'Bench48':>7} | {'Bench64':>7} | "
        f"{'Cell64':>6} | {'Hard(91)':>8} | {'9x9(150)':>8} | {'10x10':>6} | {'z@48':>5}"
    )
    print("-" * 124)
    for r in results:
        print(
            f"{r['tag']:<14} | {r['params']:>7,} | {r['val16']:5.1f}% | {r['val48']:5.1f}% | {r['b48']:6.1f}% | {r['b64']:6.1f}% | "
            f"{r['b64_c']:5.1f}% | {r['hard64']:7.1f}% | {r['ood9_64']:7.1f}% | {r['ood10_64']:5.1f}% | {r['z48']:5.2f}"
        )
    print("=" * 124)


if __name__ == "__main__":
    main()
