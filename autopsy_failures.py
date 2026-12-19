"""
Step 5 Failure Autopsy for Amadeus-Lagrange-Kakuro (`bench_kakuro_2026.txt`)
============================================================================
Diagnoses the exact failure profile of a checkpoint across:
  - By size (6x6, 7x7, 8x8, zero-shot 9x9) x regime (easy, medium, hard)
  - Failure type on unsolved boards: sum_errors vs dup_errors vs both
  - First-error confidence profile during Iter-Commit (calibration check)
"""

import argparse
import collections
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import load_kakuro_txt, verify_kakuro
from kakuro_graph import collate_kakuro_batch, compute_dynamic_legal_mask
from model import AmadeusLagrangeKakuro, load_kakuro_safetensors


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--bench", default=os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt"))
    parser.add_argument("--steps", type=int, default=48)
    args = parser.parse_args()

    device = torch.device("cpu")
    model = AmadeusLagrangeKakuro(beta_max=1.0).to(device).eval()
    load_kakuro_safetensors(model, args.ckpt, strict=False)

    boards = load_kakuro_txt(args.bench)
    hard_boards = [b for b in boards if b["difficulty"] == "hard"]
    print(f"Autopsy on {len(hard_boards)} Hard (Non-AC-3) boards from {os.path.basename(args.bench)} (K={args.steps})...")

    by_sz = collections.defaultdict(lambda: [0, 0])
    sum_only, dup_only, both_err = 0, 0, 0
    avg_sum_err, avg_dup_err = [], []
    wrong_cell_counts = []
    first_err_confs = []
    first_err_steps = []

    for b in hard_boards:
        sz = (b["grid_h"], b["grid_w"])
        by_sz[sz][1] += 1
        batch = collate_kakuro_batch([b], device=device)
        preds = model.solve(batch, num_steps=args.steps, early_exit=True)[0, :b["num_cells"]].numpy()
        res = verify_kakuro(preds, b)
        if res["is_solved"]:
            by_sz[sz][0] += 1
            continue

        se, de = res["sum_errors"], res["dup_errors"]
        avg_sum_err.append(se)
        avg_dup_err.append(de)
        if se > 0 and de == 0:
            sum_only += 1
        elif de > 0 and se == 0:
            dup_only += 1
        else:
            both_err += 1
        wrong_cell_counts.append(int(np.sum(preds != b["solution"])))

        # First-error autopsy in 1-cell Iter-Commit (K=16 for speed)
        cur_batch = {k: v.clone() for k, v in batch.items()}
        cur_fixed = cur_batch["fixed_digits"]
        sol = b["solution"]
        for step_c in range(b["num_cells"]):
            blanks = (cur_fixed[0] == 0) & cur_batch["cell_mask"][0]
            if not blanks.any():
                break
            dyn_leg = compute_dynamic_legal_mask(
                cur_fixed, cur_batch["cell_mask"], cur_batch["cell_h_run"], cur_batch["cell_v_run"],
                cur_batch["run_target"], cur_batch["run_len"], cur_batch["run_mask"],
            )
            cur_batch["cell_legal"] = dyn_leg.float()
            lg, _ = model(cur_batch, num_steps=16, return_all_steps=False)
            probs = F.softmax(lg[0], dim=-1)
            conf, best_d = probs.max(dim=-1)
            mc = conf.masked_fill(~blanks, -1.0)
            top_i = int(mc.argmax().item())
            pred_d = int(best_d[top_i].item()) + 1
            if pred_d != int(sol[top_i]):
                first_err_confs.append(float(conf[top_i].item()))
                first_err_steps.append(step_c)
                break
            cur_fixed[0, top_i] = pred_d

    tot_s = sum(v[0] for v in by_sz.values())
    tot_n = sum(v[1] for v in by_sz.values())
    print(f"Hard 1-Shot K={args.steps}-EE: {tot_s}/{tot_n} ({100.0*tot_s/tot_n:.1f}%)")
    for sz in sorted(by_sz):
        s, n = by_sz[sz]
        print(f"  * {sz[0]}x{sz[1]} Hard: {s:2d}/{n:2d} ({100.0*s/n:5.1f}%)")
    n_fail = tot_n - tot_s
    if n_fail > 0:
        print(f"Failure Error Profile ({n_fail} failed Hard boards):")
        print(f"  * Sum-only violations : {sum_only} ({100.0*sum_only/n_fail:.1f}%)")
        print(f"  * Dup-only violations : {dup_only} ({100.0*dup_only/n_fail:.1f}%)")
        print(f"  * Both sum + dup      : {both_err} ({100.0*both_err/n_fail:.1f}%)")
        print(f"  * Avg sum_errs={np.mean(avg_sum_err):.2f}, avg dup_errs={np.mean(avg_dup_err):.2f}, median wrong cells={np.median(wrong_cell_counts):.1f}")
    if first_err_confs:
        print(f"Iter-Commit 1st-Error Profile ({len(first_err_confs)} failed in Iter):")
        print(f"  * Median confidence on 1st wrong commit: {np.median(first_err_confs):.3f} (p25={np.percentile(first_err_confs,25):.3f}, p75={np.percentile(first_err_confs,75):.3f})")
        print(f"  * Median commit step of 1st error      : {np.median(first_err_steps):.1f}")


if __name__ == "__main__":
    main()
