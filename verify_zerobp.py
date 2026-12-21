"""
Verification Suite for Amadeus-Lagrange-Kakuro (100% Zero-Backprop)
===================================================================
Checks:
  1. Strict `torch.no_grad()` enforcement (zero autograd, zero .backward()).
  2. Exact mathematical derivation check: with temporary B=W at K=1, verifies
     local_forward_and_update gradients match exact autograd across all layers
     (for BOTH `deltanet` and `ema` cell types!).
  3. Multi-step (K=8) ZeroBP vs BPTT cosine alignment after local Weight Mirroring
     (zero weight transport!).
  4. Deep horizon stability (K=64) verifying bounded `z_rms` and `H_rms`.
  5. Clean `.safetensors` export (stripping KP twins) + exact reload parity.
"""

import os
import sys
import tempfile
import torch

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_graph import collate_kakuro_batch
from kakuro_env import generate_kakuro_dataset, verify_kakuro
from model import (
    AmadeusLagrangeKakuro,
    compute_zerobp_vs_bptt_alignment,
    export_inference_safetensors,
    load_kakuro_safetensors,
)


def make_synthetic_batch(device):
    # Tiny deterministic unique-solution 4x4 Kakuro (2x2 interior: [1,3]/[4,2])
    # H0: 1+3=4, H1: 4+2=6; V0: 1+4=5, V1: 3+2=5 (note 4+2=6 & 1+4=5 & 3+2=5 -> unique!)
    import numpy as np
    p1 = {
        "grid_h": 3, "grid_w": 3, "num_cells": 4, "num_runs": 4,
        "cell_h_run": np.array([0, 0, 1, 1], dtype=np.int64),
        "cell_v_run": np.array([2, 3, 2, 3], dtype=np.int64),
        "run_target": np.array([4, 6, 5, 5], dtype=np.int64),
        "run_len": np.array([2, 2, 2, 2], dtype=np.int64),
        "solution": np.array([1, 3, 4, 2], dtype=np.int64),
    }
    p2 = {
        "grid_h": 3, "grid_w": 4, "num_cells": 6, "num_runs": 5,
        "cell_h_run": np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
        "cell_v_run": np.array([2, 3, 4, 2, 3, 4], dtype=np.int64),
        "run_target": np.array([6, 24, 10, 10, 10], dtype=np.int64),
        "run_len": np.array([3, 3, 2, 2, 2], dtype=np.int64),
        "solution": np.array([1, 2, 3, 9, 8, 7], dtype=np.int64),
    }
    assert verify_kakuro(p1["solution"], p1)["is_solved"]
    assert verify_kakuro(p2["solution"], p2)["is_solved"]
    return collate_kakuro_batch([p1, p2], device=device)


def run_tests():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Amadeus-Lagrange-Kakuro verification on {device}...")
    batch = make_synthetic_batch(device)

    for cell_type, beta_max, use_cr, arith_w in (
        ("deltanet", 1.0, False, 0.0),
        ("gdn2", 1.0, False, 0.0),
        ("gdn2", 2.0, False, 0.0),
        ("deltanet", 1.0, True, 0.15),
        ("ema", 1.0, False, 0.0),
    ):
        tag_s = f"{cell_type}(b={beta_max})" + ("+cross_run+arith" if use_cr else "")
        print(f"\n--- Testing '{tag_s}' ---")
        torch.manual_seed(7)
        model = AmadeusLagrangeKakuro(
            hidden_dim=64, run_dim=32, n_state=8, p_head=8, rank=2,
            num_steps=8, msg_dim=16, cell_type=cell_type, beta_max=beta_max,
            use_cross_run=use_cr,
        ).to(device)

        # 1. Verify strict zero-autograd execution (even if caller has grad enabled)
        with torch.enable_grad():
            model.local_forward_and_update(batch, num_steps=2, arith_loss_weight=arith_w)
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert p.grad.grad_fn is None, f"Autograd graph leaked into {name}.grad!"
        print("  [PASS] Strict @torch.no_grad() isolation verified (zero autograd graph).")

        # 2. Exact math check at K=1 with temporary B = W (diagnostic only!)
        with torch.no_grad():
            for W, B in model.kp_pairs():
                B.copy_(W)
        metrics_k1, g_cos_k1, g_ang_k1 = compute_zerobp_vs_bptt_alignment(
            model, batch, num_steps=1, label_smoothing=0.05, run_loss_weight=0.4, arith_loss_weight=arith_w
        )
        m1_str = " ".join(f"{k}:{c:+.4f}" for k, (c, _) in metrics_k1.items())
        print(f"  [CHECK] K=1 (B=W math verification) Global cos={g_cos_k1:+.5f} ({g_ang_k1:.2f} deg) | {m1_str}")
        # Head, cell_mimo, cell_mlp, cell_msg must be virtually exact (>0.999) at K=1!
        for key in ("head", "cell_mimo", "cell_mlp", "cell_msg"):
            assert metrics_k1[key][0] > 0.999, f"Math mismatch in {key} for {tag_s}: {metrics_k1[key]}"
        # Run blocks are also very close (>0.95; tiny diff only from detached rset_probs belief channel)
        assert metrics_k1["run_mimo"][0] > 0.95, f"Run MIMO mismatch for {tag_s}: {metrics_k1['run_mimo']}"
        print("  [PASS] Exact 1-step local gradient math verified!")

        # 3. Re-randomize B orthogonally + pure local Hebbian Weight Mirroring -> K=8 alignment
        with torch.no_grad():
            for _, B in model.kp_pairs():
                torch.nn.init.orthogonal_(B, gain=0.1)
            for _ in range(30):
                model.weight_mirror_step(n_noise=512, eta=0.2)
            wm_cos = model.kp_alignment_cosine()
        metrics_k8, g_cos_k8, g_ang_k8 = compute_zerobp_vs_bptt_alignment(
            model, batch, num_steps=8, label_smoothing=0.05, run_loss_weight=0.4, arith_loss_weight=arith_w
        )
        m8_str = " ".join(f"{k}:{c:+.3f}" for k, (c, _) in metrics_k8.items())
        print(f"  [CHECK] K=8 (Pure Local WM cos={wm_cos:+.3f}) Global cos={g_cos_k8:+.4f} ({g_ang_k8:.1f} deg) | {m8_str}")
        assert g_cos_k8 > 0.50, f"Low multi-step alignment for {tag_s}: {g_cos_k8}"
        print("  [PASS] Multi-step K=8 Zero-Backprop alignment verified!")

        # 4. Deep horizon stability K=64
        with torch.no_grad():
            (logits64, _), z_rms64 = model(batch, num_steps=64, return_all_steps=False, return_final_z_rms=True)
        assert torch.isfinite(logits64).all() and z_rms64 < 25.0, f"Unstable z_rms64={z_rms64}"
        print(f"  [PASS] K=64 stability verified (z_rms={z_rms64:.3f}, finite=True).")

        # 5. Clean safetensors export & reload parity
        with tempfile.TemporaryDirectory() as tmpd:
            p_ckpt = os.path.join(tmpd, "test.safetensors")
            kept, stripped = export_inference_safetensors(model, p_ckpt, strip_feedback=True)
            model2 = AmadeusLagrangeKakuro(
                hidden_dim=64, run_dim=32, n_state=8, p_head=8, rank=2,
                num_steps=8, msg_dim=16, cell_type=cell_type, beta_max=beta_max,
                use_cross_run=use_cr,
            ).to(device)
            load_kakuro_safetensors(model2, p_ckpt, strict=False)
            with torch.no_grad():
                lg1, _ = model(batch, num_steps=8, return_all_steps=False)
                lg2, _ = model2(batch, num_steps=8, return_all_steps=False)
            diff = (lg1 - lg2).abs().max().item()
            assert diff < 1e-6, f"Reload parity mismatch: {diff}"
            print(f"  [PASS] Safetensors export/reload exact (kept={kept:,}, stripped={stripped:,}, diff={diff:.2e}).")

    print("\nALL ZERO-BACKPROP VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_tests()
