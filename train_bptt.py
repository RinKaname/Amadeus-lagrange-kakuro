"""
Exact BPTT Reference Training Pipeline for Amadeus-Lagrange-Kakuro
==================================================================
Trains the EXACT same 279,334-param `AmadeusLagrangeKakuro` architecture
(`DeltaNet(beta_max=1.0) + RunLoss(0.4) + Lagrange nu_r`) using standard PyTorch
BPTT + detached state recycling, on the exact same dataset & benchmark splits as
100% Zero-Backprop (`train.py`), to establish a strict apples-to-apples ceiling.
"""

import argparse
import collections
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import generate_kakuro_dataset, load_kakuro_txt
from model import (
    AmadeusLagrangeKakuro,
    DEFAULT_KAKURO_CONFIG,
    export_inference_safetensors,
    load_kakuro_safetensors,
)
from train import (
    KakuroDataset,
    _collate_fn,
    evaluate_puzzles,
    format_regime_summary,
    measure_z_rms,
    parse_grid_sizes,
)


def forward_bptt_with_recycle(
    model: AmadeusLagrangeKakuro,
    batch: dict,
    num_steps: int = 16,
    recycle_steps: int = 0,
):
    """Runs `recycle_steps` detached warm-up iterations, then `num_steps` exact BPTT steps."""
    cell_mask = batch["cell_mask"]
    run_mask = batch["run_mask"]
    h_idx = batch["cell_h_run"]
    v_idx = batch["cell_v_run"]
    inc = batch["inc"].float()
    run_legal = batch["run_legal"].float()

    B, M = cell_mask.shape
    R = run_mask.shape[1]
    device = cell_mask.device

    (
        x_run, x_cell, _rs_in, _cs_in,
        fixed_mask, fixed_onehot, probs, rset_probs,
        cell_mask_f, run_mask_f, rt_f, rl_f, th_f, tv_f,
    ) = model._embed_static(batch)

    z_r = x_run
    z_c = x_cell
    H_r = torch.zeros((B, R, model.N, model.P), dtype=torch.float32, device=device)
    H_c = torch.zeros((B, M, model.N, model.P), dtype=torch.float32, device=device)
    nu_r = torch.zeros((B, R, 1), dtype=torch.float32, device=device)
    inc_mean = inc / rl_f.unsqueeze(-1)

    def _one_step(xr_in, xc_in, zr_in, zc_in, Hr_in, Hc_in, p_in, rs_in, nu_in):
        (
            run_occ, run_dup, run_err, run_err_pc, nu_next, run_sat,
            occ_h, occ_v, aff_h, aff_v, req_h, req_v,
            nu_h, nu_v, err_h, err_v, sat_h, sat_v,
        ) = model._compute_dual_signals(
            p_in, inc, rt_f, rl_f, h_idx, v_idx, th_f, tv_f, nu_in, cell_mask_f, run_mask_f
        )

        z_c_norm = model.norm_c_msg(zc_in) * cell_mask_f.unsqueeze(-1)
        z_r_norm = model.norm_r_msg(zr_in) * run_mask_f.unsqueeze(-1)
        m_c2r = torch.matmul(inc_mean, model.W_c2r(z_c_norm))

        run_feat = torch.cat(
            [
                xr_in, z_r_norm, m_c2r,
                run_occ / 3.0, run_legal, rs_in,
                run_err, run_err_pc, run_dup, nu_next, run_sat,
            ],
            dim=-1,
        )
        u_r = (z_r_norm + model.run_msg_mlp(run_feat)) * run_mask_f.unsqueeze(-1)
        zr_next, Hr_next = model.run_mimo.step_inference(u_r, Hr_in, run_mask)

        z_r_out_norm = model.norm_r_out(zr_next) * run_mask_f.unsqueeze(-1)
        run_logits = model.run_head(z_r_out_norm)
        rs_next = torch.sigmoid(run_logits) * run_mask_f.unsqueeze(-1)

        r_msg = model.W_r2c(z_r_out_norm)
        m_h = model._gather_run_to_cell(r_msg, h_idx) * cell_mask_f.unsqueeze(-1)
        m_v = model._gather_run_to_cell(r_msg, v_idx) * cell_mask_f.unsqueeze(-1)
        rset_h = model._gather_run_to_cell(rs_next, h_idx) * cell_mask_f.unsqueeze(-1)
        rset_v = model._gather_run_to_cell(rs_next, v_idx) * cell_mask_f.unsqueeze(-1)

        cell_feat = torch.cat(
            [
                xc_in, z_c_norm, m_h, m_v,
                occ_h, occ_v, aff_h, aff_v, rset_h, rset_v, p_in,
                req_h / 9.0, req_v / 9.0, nu_h, nu_v, err_h, err_v, sat_h, sat_v,
            ],
            dim=-1,
        )
        u_c = (z_c_norm + model.cell_msg_mlp(cell_feat)) * cell_mask_f.unsqueeze(-1)
        zc_next, Hc_next = model.cell_mimo.step_inference(u_c, Hc_in, cell_mask)

        cell_logits = model.head(model.norm_c_out(zc_next))
        pred_probs = F.softmax(cell_logits, dim=-1)
        p_next = torch.where(fixed_mask.unsqueeze(-1), fixed_onehot, pred_probs) * cell_mask_f.unsqueeze(-1)
        return zr_next, zc_next, Hr_next, Hc_next, p_next, rs_next, nu_next, cell_logits, run_logits

    if recycle_steps > 0:
        with torch.no_grad():
            xr_d, xc_d = x_run.detach(), x_cell.detach()
            zr_d, zc_d = z_r.detach(), z_c.detach()
            Hr_d, Hc_d = H_r.detach(), H_c.detach()
            p_d, rs_d, nu_d = probs.detach(), rset_probs.detach(), nu_r.detach()
            for _ in range(recycle_steps):
                zr_d, zc_d, Hr_d, Hc_d, p_d, rs_d, nu_d, _, _ = _one_step(
                    xr_d, xc_d, zr_d, zc_d, Hr_d, Hc_d, p_d, rs_d, nu_d
                )
        z_r, z_c = zr_d.detach(), zc_d.detach()
        H_r, H_c = Hr_d.detach(), Hc_d.detach()
        probs, rset_probs, nu_r = p_d.detach(), rs_d.detach(), nu_d.detach()

    step_c, step_r = [], []
    for _ in range(num_steps):
        z_r, z_c, H_r, H_c, probs, rset_probs, nu_r, clg, rlg = _one_step(
            x_run, x_cell, z_r, z_c, H_r, H_c, probs, rset_probs, nu_r
        )
        step_c.append(clg)
        step_r.append(rlg)
    return step_c, step_r


def train_kakuro_bptt(
    train_file: str,
    val_file: str,
    ood_file: str = "",
    num_train: int = 0,
    num_val: int = 0,
    num_ood: int = 0,
    virtual_mult: int = 2,
    epochs: int = 25,
    batch_size: int = 128,
    num_steps: int = 16,
    recycle_max: int = 16,
    recycle_min: int = 4,
    recycle_prob: float = 0.5,
    label_smoothing: float = 0.05,
    run_loss_weight: float = 0.4,
    wd: float = 0.01,
    hidden_dim: int = DEFAULT_KAKURO_CONFIG["hidden_dim"],
    run_dim: int = DEFAULT_KAKURO_CONFIG["run_dim"],
    cell_type: str = DEFAULT_KAKURO_CONFIG["cell_type"],
    beta_max: float = DEFAULT_KAKURO_CONFIG["beta_max"],
    tag: str = "bptt_ref",
    lr: float = 2.0e-3,
    seed: int = 42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 84)
    print(f"AMADEUS-LAGRANGE-KAKURO ({cell_type.upper()}) — EXACT BPTT REFERENCE BASELINE")
    print("=" * 84)

    t0 = time.perf_counter()
    train_puzzles = load_kakuro_txt(train_file, max_samples=num_train if num_train > 0 else None)
    val_puzzles = load_kakuro_txt(val_file, max_samples=num_val if num_val > 0 else None)
    ood_puzzles = load_kakuro_txt(ood_file, max_samples=num_ood if num_ood > 0 else None) if ood_file else []

    print(
        f"Loaded in {time.perf_counter()-t0:.2f}s | Train={len(train_puzzles)} {dict(collections.Counter(p['difficulty'] for p in train_puzzles))} "
        f"| Val={len(val_puzzles)} | OOD/Bench={len(ood_puzzles)}"
    )

    train_ds = KakuroDataset(train_puzzles, augment=True, virtual_mult=virtual_mult)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) >= batch_size),
        collate_fn=_collate_fn,
    )

    model = AmadeusLagrangeKakuro(
        hidden_dim=hidden_dim,
        run_dim=run_dim,
        cell_type=cell_type,
        beta_max=beta_max,
        num_steps=num_steps,
    ).to(device)

    # Optimize ONLY clean inference parameters (exclude unused KP feedback twins!)
    decay_params, no_decay_params = [], []
    clean_p = 0
    for name, p in model.named_parameters():
        if AmadeusLagrangeKakuro.is_kp_param_name(name):
            p.requires_grad_(False)
            continue
        clean_p += p.numel()
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    print(f"Clean BPTT Parameters: {clean_p:,} ({clean_p * 4 / 1024:.1f} KB FP32)")

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": wd, "lr": lr},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": lr},
    ])

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, total_steps // 15)
    decay_steps = max(1, total_steps - warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.05 + 0.95 * (step / float(warmup_steps))
        progress = min(1.0, (step - warmup_steps) / float(decay_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ckpt_dir = os.path.join(CURR_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    out_path = os.path.join(ckpt_dir, f"amadeus_lagrange_kakuro_{tag}.safetensors")

    wsum = sum((k + 1) / float(num_steps) for k in range(num_steps))
    best_score = -1.0

    print(f"\nTraining Exact BPTT for {epochs} epochs ({total_steps:,} steps, {len(train_ds):,} boards/epoch)...\n")

    for epoch in range(1, epochs + 1):
        model.train()
        ep_c, ep_r = 0.0, 0.0
        t_ep = time.perf_counter()

        pbar = tqdm(train_loader, desc=f"BPTT {epoch:2d}/{epochs}", leave=False, mininterval=0.5)
        for step_idx, batch in enumerate(pbar, start=1):
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            rec_k = 0
            if recycle_max > 0 and random.random() < recycle_prob:
                rec_k = random.randint(min(recycle_min, recycle_max), recycle_max)

            optimizer.zero_grad(set_to_none=True)
            step_c, step_r = forward_bptt_with_recycle(model, bdev, num_steps=num_steps, recycle_steps=rec_k)

            cell_mask_f = bdev["cell_mask"].float()
            run_mask_f = bdev["run_mask"].float()
            targets = (bdev["solution"] - 1).clamp(0, 8)
            y_oh = F.one_hot(targets, num_classes=9).float()
            r_sol = bdev["run_solution_set"].float()
            if label_smoothing > 0.0:
                y_tgt = (1.0 - label_smoothing) * y_oh + (label_smoothing / 9.0)
                r_tgt = r_sol * (1.0 - label_smoothing) + 0.5 * label_smoothing
            else:
                y_tgt = y_oh
                r_tgt = r_sol

            c_den = cell_mask_f.sum().clamp(min=1.0)
            r_den = (run_mask_f.sum() * 9.0).clamp(min=1.0)

            loss_c_tot = 0.0
            loss_r_tot = 0.0
            for k in range(num_steps):
                wk = ((k + 1) / float(num_steps)) / wsum
                log_p = F.log_softmax(step_c[k], dim=-1)
                ce = (-(y_tgt * log_p).sum(dim=-1) * cell_mask_f).sum() / c_den
                bce = (F.binary_cross_entropy_with_logits(step_r[k], r_tgt, reduction="none") * run_mask_f.unsqueeze(-1)).sum() / r_den
                loss_c_tot = loss_c_tot + wk * ce
                loss_r_tot = loss_r_tot + wk * bce

            loss = loss_c_tot + run_loss_weight * loss_r_tot
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decay_params + no_decay_params, 1.0)
            optimizer.step()
            scheduler.step()

            ep_c += float(loss_c_tot.item())
            ep_r += float(loss_r_tot.item())
            pbar.set_postfix(c=f"{ep_c/step_idx:.3f}", r=f"{ep_r/step_idx:.3f}")
        pbar.close()

        avg_c = ep_c / max(1, len(train_loader))
        avg_r = ep_r / max(1, len(train_loader))
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            v_sol, v_cell, v_reg = evaluate_puzzles(model, val_puzzles, device, num_steps=num_steps)
            z_rms_48 = measure_z_rms(model, val_puzzles, device, num_steps=48)
            msg = (
                f"Ep {epoch:2d}/{epochs} ({time.perf_counter()-t_ep:4.1f}s) | "
                f"C:{avg_c:.4f} R:{avg_r:.4f} | LR:{cur_lr:.2e} | z@48:{z_rms_48:.2f} | "
                f"Val@{num_steps}: {v_sol:5.1f}% ({v_cell:5.1f}% cell) [{format_regime_summary(v_reg)}]"
            )
            if ood_puzzles:
                o_sol, o_cell, _ = evaluate_puzzles(model, ood_puzzles, device, num_steps=max(24, num_steps))
                msg += f" | Bench: {o_sol:5.1f}% ({o_cell:5.1f}%)"
            print(msg)
            if v_sol >= best_score:
                best_score = v_sol
                export_inference_safetensors(model, out_path, strip_feedback=True)
        else:
            print(f"   Ep {epoch:2d}/{epochs} ({time.perf_counter()-t_ep:4.1f}s) | C:{avg_c:.4f} R:{avg_r:.4f} | LR:{cur_lr:.2e}")

    load_kakuro_safetensors(model, out_path, strict=False)
    print("\n" + "=" * 84)
    print(f"BPTT Complete! Saved: {out_path}")
    for name, ds in [("Val", val_puzzles)] + ([("Bench", ood_puzzles)] if ood_puzzles else []):
        s16, c16, _ = evaluate_puzzles(model, ds, device, num_steps=16)
        s32, c32, _ = evaluate_puzzles(model, ds, device, num_steps=32)
        s48, c48, _ = evaluate_puzzles(model, ds, device, num_steps=48)
        s64e, c64e, _ = evaluate_puzzles(model, ds, device, num_steps=64, early_exit=True)
        sb, cb, rb = evaluate_puzzles(model, ds, device, num_steps=num_steps, iterative_commit=True, commit_mode="batch")
        s1, c1, r1 = evaluate_puzzles(model, ds, device, num_steps=num_steps, iterative_commit=True, commit_mode="1cell")
        z48 = measure_z_rms(model, ds, device, num_steps=48)
        print(
            f"  * {name:<5} ({len(ds):3d}) | K=16: {s16:5.1f}% ({c16:5.1f}%) | "
            f"K=32: {s32:5.1f}% ({c32:5.1f}%) | K=48: {s48:5.1f}% ({c48:5.1f}%) | "
            f"K=64-EE: {s64e:5.1f}% ({c64e:5.1f}%) [z={z48:.2f}]\n"
            f"            IterB: {sb:5.1f}% ({cb:5.1f}%) [{format_regime_summary(rb)}] | "
            f"Iter1: {s1:5.1f}% ({c1:5.1f}%) [{format_regime_summary(r1)}]"
        )
    print("=" * 84)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Exact BPTT Reference for Amadeus-Lagrange-Kakuro")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--ood-file", default="")
    parser.add_argument("--num-train", type=int, default=0)
    parser.add_argument("--num-val", type=int, default=0)
    parser.add_argument("--num-ood", type=int, default=0)
    parser.add_argument("--virtual-mult", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--recycle-max", type=int, default=16)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--run-loss-weight", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--tag", default="bptt_ref")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_kakuro_bptt(
        train_file=args.train_file,
        val_file=args.val_file,
        ood_file=args.ood_file,
        num_train=args.num_train,
        num_val=args.num_val,
        num_ood=args.num_ood,
        virtual_mult=args.virtual_mult,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_steps=args.steps,
        recycle_max=args.recycle_max,
        label_smoothing=args.label_smoothing,
        run_loss_weight=args.run_loss_weight,
        lr=args.lr,
        tag=args.tag,
        seed=args.seed,
    )
