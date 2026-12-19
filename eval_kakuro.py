"""
Standalone Evaluation & Horizon / Regime Audit for Amadeus-Lagrange-Kakuro
==========================================================================
Evaluates a clean `.safetensors` checkpoint across:
  - Thinking horizons K = 16, 24, 32, 48, 64 (1-shot pure neural + affordance mask)
  - Dynamic Iter-Commit (`batch` & `1cell`, shrinking remaining (L, T) each pass)
  - Solving regimes: Combinatorial Easy / Medium vs. Hard (Non-AC-3 Box/Branch)
  - Zero-Shot OOD board sizes (e.g., 7x7, 8x8)
"""

import argparse
import os
import sys
import time
import torch

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import generate_kakuro_dataset
from model import AmadeusLagrangeKakuro, DEFAULT_KAKURO_CONFIG, load_kakuro_safetensors
from train import evaluate_puzzles, format_regime_summary, measure_z_rms, parse_grid_sizes


def main():
    parser = argparse.ArgumentParser(description="Evaluate Amadeus-Lagrange-Kakuro checkpoint")
    parser.add_argument("--ckpt", required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--sizes", default="5x5,6x6,7x7", help="Comma-separated board sizes to evaluate")
    parser.add_argument("--num-boards", type=int, default=100, help="Boards per grid size")
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_KAKURO_CONFIG["hidden_dim"])
    parser.add_argument("--run-dim", type=int, default=DEFAULT_KAKURO_CONFIG["run_dim"])
    parser.add_argument("--cell-type", choices=["deltanet", "ema"], default=DEFAULT_KAKURO_CONFIG["cell_type"])
    parser.add_argument("--beta-max", type=float, default=DEFAULT_KAKURO_CONFIG["beta_max"])
    parser.add_argument("--no-lagrange", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AmadeusLagrangeKakuro(
        hidden_dim=args.hidden_dim,
        run_dim=args.run_dim,
        cell_type=args.cell_type,
        beta_max=args.beta_max,
        use_lagrange=not args.no_lagrange,
    ).to(device)
    load_kakuro_safetensors(model, args.ckpt, strict=False)
    model.eval()

    print("=" * 84)
    print(f"EVAL: {os.path.basename(args.ckpt)} ({args.cell_type}) on {device.upper()}")
    print("=" * 84)

    for sz in parse_grid_sizes(args.sizes):
        t0 = time.perf_counter()
        ds = generate_kakuro_dataset(args.num_boards, grid_sizes=[sz], seed=args.seed + sz[0] * 31 + sz[1])
        print(f"\nGrid {sz[0]}x{sz[1]} ({len(ds)} unseen boards, gen {time.perf_counter()-t0:.2f}s):")
        for K in (16, 24, 32, 48, 64):
            sol, cell, reg = evaluate_puzzles(model, ds, device, num_steps=K)
            z_rms = measure_z_rms(model, ds, device, num_steps=K)
            print(f"  1-Shot K={K:2d} | Solved: {sol:5.1f}% | Cell: {cell:5.1f}% | z_rms: {z_rms:5.2f} | {format_regime_summary(reg)}")
        sol_m, cell_m, reg_m = evaluate_puzzles(model, ds, device, num_steps=24, use_affordance_mask=True)
        print(f"  Mask   K=24 | Solved: {sol_m:5.1f}% | Cell: {cell_m:5.1f}% | {format_regime_summary(reg_m)}")
        sol_ib, cell_ib, reg_ib = evaluate_puzzles(model, ds, device, num_steps=24, iterative_commit=True, commit_mode="batch")
        print(f"  IterB  K=24 | Solved: {sol_ib:5.1f}% | Cell: {cell_ib:5.1f}% | {format_regime_summary(reg_ib)}")
        sol_i1, cell_i1, reg_i1 = evaluate_puzzles(model, ds, device, num_steps=24, iterative_commit=True, commit_mode="1cell")
        print(f"  Iter1  K=24 | Solved: {sol_i1:5.1f}% | Cell: {cell_i1:5.1f}% | {format_regime_summary(reg_i1)}")


if __name__ == "__main__":
    main()
