"""
Controlled Apples-to-Apples Ablation Suite for Amadeus-Lagrange-Kakuro-eprop
============================================================================
Runs 3 controlled ablations against the Baseline Run 0 checkpoint
(`deltanet + run_w=0.4 + lagrange=ON`) on the EXACT same cached dataset,
seed, LR schedule, and 100% Zero-Backprop budget:

  1. H-KAKURO-4 (EMA vs DeltaNet)        : cell_type='ema', run_w=0.4, lagrange=ON
  2. H-KAKURO-2 (Run-Set Loss OFF)       : cell_type='deltanet', run_w=0.0, lagrange=ON
  3. H-KAKURO-3 (Lagrange Dual nu_r OFF) : cell_type='deltanet', run_w=0.4, lagrange=OFF

At the end, audits ALL 4 checkpoints (Baseline + 3 Ablations) side-by-side on:
  - Unseen Val (60 boards, 5x5/6x6): K=16, K=32, K=48, Iter(batch), Iter(1cell), E/M/H breakdown
  - Zero-Shot OOD (30 boards, 7x7) : K=16, K=32, K=48, Iter(batch), Iter(1cell)
"""

import os
import sys
import time
import torch

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import generate_kakuro_dataset
from model import AmadeusLagrangeKakuro, DEFAULT_KAKURO_CONFIG, load_kakuro_safetensors
from train import (
    evaluate_puzzles,
    format_regime_summary,
    measure_z_rms,
    train_kakuro_zero_backprop,
)


def main():
    common = dict(
        train_sizes=((5, 5), (6, 6)),
        ood_sizes=((7, 7),),
        num_train=300,
        num_val=60,
        num_ood=30,
        virtual_mult=4,
        epochs=10,
        batch_size=64,
        num_steps=16,
        recycle_max=8,
        recycle_min=4,
        recycle_prob=0.5,
        label_smoothing=0.05,
        kp_wd=0.01,
        wm_init_steps=30,
        wm_every=5,
        wm_eta=0.1,
        probe_align=True,
        lr=1.5e-3,
        seed=42,
        use_cache=True,
    )

    ablations = [
        ("H-KAKURO-4: EMA (vs DeltaNet)", dict(cell_type="ema", run_loss_weight=0.4, use_lagrange=True, tag="ablation_ema")),
        ("H-KAKURO-2: No Run-Set Loss", dict(cell_type="deltanet", run_loss_weight=0.0, use_lagrange=True, tag="ablation_norunloss")),
        ("H-KAKURO-3: No Lagrange nu_r", dict(cell_type="deltanet", run_loss_weight=0.4, use_lagrange=False, tag="ablation_nolagrange")),
    ]

    t_all = time.perf_counter()
    for title, overrides in ablations:
        print("\n" + "#" * 84)
        print(f"RUNNING ABLATION -> {title}")
        print("#" * 84)
        cfg = dict(common)
        cfg.update(overrides)
        train_kakuro_zero_backprop(**cfg)

    # Final unified apples-to-apples audit of Baseline + all 3 Ablations
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.path.join(CURR_DIR, "data")
    ckpt_dir = os.path.join(CURR_DIR, "checkpoints")
    val_puzzles = generate_kakuro_dataset(60, grid_sizes=((5, 5), (6, 6)), seed=143, cache_path=os.path.join(data_dir, "val_5x5_6x6_n60_s143.pkl"))
    ood_puzzles = generate_kakuro_dataset(30, grid_sizes=((7, 7),), seed=244, cache_path=os.path.join(data_dir, "ood_7x7_n30_s244.pkl"))

    variants = [
        ("Baseline (DeltaNet+Run+Lag)", "amadeus_lagrange_kakuro_deltanet.safetensors", "deltanet", True),
        ("Abl-1: EMA (H-KAKURO-4)",     "amadeus_lagrange_kakuro_ablation_ema.safetensors", "ema", True),
        ("Abl-2: NoRunLoss (H-KAK-2)",  "amadeus_lagrange_kakuro_ablation_norunloss.safetensors", "deltanet", True),
        ("Abl-3: NoLagrange (H-KAK-3)", "amadeus_lagrange_kakuro_ablation_nolagrange.safetensors", "deltanet", False),
    ]

    print("\n" + "=" * 108)
    print(f"UNIFIED ABLATION COMPARISON (Total time: {(time.perf_counter()-t_all)/60:.1f} min) — 100% ZERO-BACKPROP")
    print("=" * 108)
    for label, fname, ctype, use_lag in variants:
        ckpt_path = os.path.join(ckpt_dir, fname)
        if not os.path.exists(ckpt_path):
            print(f"  [MISSING] {label}: {ckpt_path}")
            continue
        model = AmadeusLagrangeKakuro(
            hidden_dim=DEFAULT_KAKURO_CONFIG["hidden_dim"],
            run_dim=DEFAULT_KAKURO_CONFIG["run_dim"],
            cell_type=ctype,
            use_lagrange=use_lag,
        ).to(device)
        load_kakuro_safetensors(model, ckpt_path, strict=False)
        model.eval()

        v16, vc16, _ = evaluate_puzzles(model, val_puzzles, device, num_steps=16)
        v32, vc32, _ = evaluate_puzzles(model, val_puzzles, device, num_steps=32)
        v48, vc48, _ = evaluate_puzzles(model, val_puzzles, device, num_steps=48)
        vib, vcib, vrib = evaluate_puzzles(model, val_puzzles, device, num_steps=16, iterative_commit=True, commit_mode="batch")
        vi1, vci1, vri1 = evaluate_puzzles(model, val_puzzles, device, num_steps=16, iterative_commit=True, commit_mode="1cell")
        z48 = measure_z_rms(model, val_puzzles, device, num_steps=48)

        o32, oc32, _ = evaluate_puzzles(model, ood_puzzles, device, num_steps=32)
        oib, ocib, orib = evaluate_puzzles(model, ood_puzzles, device, num_steps=16, iterative_commit=True, commit_mode="batch")
        oi1, oci1, _ = evaluate_puzzles(model, ood_puzzles, device, num_steps=16, iterative_commit=True, commit_mode="1cell")

        print(f"\n[{label}]  z@48={z48:.2f}")
        print(f"  Val (60) | 1-Shot K=16:{v16:5.1f}%({vc16:4.1f}%) K=32:{v32:5.1f}%({vc32:4.1f}%) K=48:{v48:5.1f}%({vc48:4.1f}%)")
        print(f"           | IterB:{vib:5.1f}%({vcib:4.1f}%) [{format_regime_summary(vrib)}] | Iter1:{vi1:5.1f}%({vci1:4.1f}%) [{format_regime_summary(vri1)}]")
        print(f"  OOD (30) | 1-Shot K=32:{o32:5.1f}%({oc32:4.1f}%) | IterB:{oib:5.1f}%({ocib:4.1f}%) [{format_regime_summary(orib)}] | Iter1:{oi1:5.1f}%({oci1:4.1f}%)")
    print("=" * 108)


if __name__ == "__main__":
    main()
