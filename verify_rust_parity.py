"""
Exact PyTorch <-> Rust AVX2+FMA FP32 Parity Verifier for Amadeus-Lagrange-Kakuro
===============================================================================
Compares raw 9-digit logits on unseen boards from `bench_kakuro_2026.txt` between
PyTorch `AmadeusLagrangeKakuro` and `rust_kakuro/amadeus_kakuro.exe --parity`.
"""

import argparse
import os
import subprocess
import sys
import numpy as np
import torch

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import load_kakuro_txt
from kakuro_graph import collate_kakuro_batch
from model import AmadeusLagrangeKakuro, load_kakuro_safetensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--bench", default=os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--beta-max", type=float, default=1.0)
    args = parser.parse_args()

    exe = os.path.join(CURR_DIR, "rust_kakuro", "amadeus_kakuro.exe")
    boards = load_kakuro_txt(args.bench, max_samples=1)
    batch = collate_kakuro_batch(boards, device=torch.device("cpu"))

    model = AmadeusLagrangeKakuro(beta_max=args.beta_max).eval()
    load_kakuro_safetensors(model, args.ckpt, strict=False)
    with torch.no_grad():
        pt_logits, _ = model(batch, num_steps=args.steps, return_all_steps=False)
    pt_np = pt_logits[0].numpy()  # (M, 9)

    proc = subprocess.run(
        [exe, "--ckpt", args.ckpt, "--bench", args.bench, "--steps", str(args.steps), "--beta-max", str(args.beta_max), "--parity"],
        capture_output=True, text=True, check=True,
    )
    rs_rows = []
    for line in proc.stdout.splitlines():
        if line.startswith("LOGITS "):
            parts = line.split()
            rs_rows.append([float(x) for x in parts[2:]])
    rs_np = np.array(rs_rows, dtype=np.float32)

    assert pt_np.shape == rs_np.shape, f"Shape mismatch: {pt_np.shape} vs {rs_np.shape}"
    max_diff = float(np.max(np.abs(pt_np - rs_np)))
    mean_diff = float(np.mean(np.abs(pt_np - rs_np)))
    pred_match = bool(np.array_equal(pt_np.argmax(-1), rs_np.argmax(-1)))
    status = "EXACT PASS" if (max_diff < 1e-4 and pred_match) else "MISMATCH"
    print(f"PyTorch <-> Rust FP32 Parity (K={args.steps}, M={pt_np.shape[0]}): max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}, argmax_match={pred_match} -> [{status}]")
    assert max_diff < 1e-4 and pred_match, f"Parity check failed: max_diff={max_diff}"


if __name__ == "__main__":
    main()
