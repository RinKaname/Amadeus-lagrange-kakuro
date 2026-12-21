"""
Training Pipeline for Amadeus-Lagrange-Kakuro (100% ZERO-BACKPROP)
==================================================================
NO `loss.backward()` anywhere in training!
Runs the entire training loop under `torch.no_grad()` using:
  - Bipartite Variable-Factor Graph (Cells <-> Runs)
  - Gated DeltaNet MIMO working memory (or EMA ablation via `--cell-type ema`)
  - Explicit Lagrange dual accumulator `nu_r` + direct Run digit-set supervision
  - True Kolen-Pollack feedback twins + local Hebbian Weight Mirroring
  - Exact O(N * R * H) forward-mode `e-prop` eligibility traces

Usage:
    python train.py --sizes 5x5,6x6 --ood-sizes 7x7 --num-train 2000 --epochs 25 --steps 16
"""

import argparse
import collections
import math
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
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

from kakuro_graph import collate_kakuro_batch
from kakuro_env import (
    augment_kakuro_puzzle,
    generate_kakuro_dataset,
    load_kakuro_txt,
    verify_kakuro,
)
from model import (
    AmadeusLagrangeKakuro,
    DEFAULT_KAKURO_CONFIG,
    compute_zerobp_vs_bptt_alignment,
    export_inference_safetensors,
    load_kakuro_safetensors,
)


def parse_grid_sizes(spec: str) -> List[Tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        h_s, w_s = tok.split("x")
        out.append((int(h_s), int(w_s)))
    return out


class KakuroDataset(Dataset):
    def __init__(self, puzzles: List[Dict], augment: bool = True, virtual_mult: int = 1):
        self.puzzles = puzzles
        self.augment = augment
        self.virtual_mult = max(1, virtual_mult)

    def __len__(self):
        return len(self.puzzles) * self.virtual_mult

    def __getitem__(self, idx):
        orig_idx = idx % len(self.puzzles)
        p = self.puzzles[orig_idx]
        if self.augment:
            p = augment_kakuro_puzzle(p, permute_ids=True)
        return p, orig_idx


def _collate_fn(batch_list):
    puzzles = [x[0] for x in batch_list]
    idxs = [x[1] for x in batch_list]
    batch = collate_kakuro_batch(puzzles)
    batch["orig_idx"] = torch.tensor(idxs, dtype=torch.long)
    return batch


@torch.no_grad()
def evaluate_puzzles(
    model: AmadeusLagrangeKakuro,
    puzzles: List[Dict],
    device: str,
    num_steps: int = 16,
    batch_size: int = 64,
    use_affordance_mask: bool = False,
    iterative_commit: bool = False,
    commit_mode: str = "batch",
    early_exit: bool = False,
):
    model.eval()
    total = len(puzzles)
    solved_cnt = 0
    cell_correct = 0
    cell_total = 0

    regime_stats = collections.defaultdict(lambda: [0, 0])  # diff -> [solved, total]

    for i in range(0, total, batch_size):
        chunk = puzzles[i : i + batch_size]
        batch = collate_kakuro_batch(chunk, device=torch.device(device))
        preds = model.solve(
            batch,
            num_steps=num_steps,
            use_affordance_mask=use_affordance_mask,
            iterative_commit=iterative_commit,
            commit_mode=commit_mode,
            early_exit=early_exit,
        ).cpu().numpy()

        for j, p in enumerate(chunk):
            m = int(p["num_cells"])
            sol = p["solution"]
            pred_j = preds[j, :m]
            cell_correct += int(np.sum(pred_j == sol))
            cell_total += m
            ok = verify_kakuro(pred_j, p)["is_solved"]
            diff = p.get("difficulty", "unknown")
            regime_stats[diff][1] += 1
            if ok:
                solved_cnt += 1
                regime_stats[diff][0] += 1

    model.train()
    solved_pct = (solved_cnt / max(1, total)) * 100.0
    cell_pct = (cell_correct / max(1, cell_total)) * 100.0
    return solved_pct, cell_pct, dict(regime_stats)


@torch.no_grad()
def measure_z_rms(model: AmadeusLagrangeKakuro, puzzles: List[Dict], device: str, num_steps: int = 48, sample_n: int = 48):
    model.eval()
    batch = collate_kakuro_batch(puzzles[:sample_n], device=torch.device(device))
    _, z_rms = model(batch, num_steps=num_steps, return_all_steps=False, return_final_z_rms=True)
    model.train()
    return z_rms


def format_regime_summary(regime_stats: Dict[str, List[int]]) -> str:
    parts = []
    for k in ("easy", "medium", "hard"):
        if k in regime_stats and regime_stats[k][1] > 0:
            s, t = regime_stats[k]
            parts.append(f"{k[0].upper()}:{s}/{t}({100.0*s/t:.0f}%)")
    return " ".join(parts)


def train_kakuro_zero_backprop(
    train_sizes: Sequence[Tuple[int, int]] = ((5, 5), (6, 6)),
    ood_sizes: Sequence[Tuple[int, int]] = ((7, 7),),
    train_file: str = "",
    val_file: str = "",
    ood_file: str = "",
    num_train: int = 1200,
    num_val: int = 150,
    num_ood: int = 80,
    virtual_mult: int = 4,
    epochs: int = 25,
    batch_size: int = 64,
    num_steps: int = 16,
    recycle_max: int = 16,
    recycle_min: int = 4,
    recycle_prob: float = 0.5,
    label_smoothing: float = 0.05,
    run_loss_weight: float = 0.4,
    arith_loss_weight: float = 0.0,
    use_cross_run: bool = False,
    hard_recycle: bool = False,
    kp_wd: float = 0.01,
    wm_init_steps: int = 30,
    wm_every: int = 5,
    wm_eta: float = 0.1,
    probe_align: bool = False,
    hidden_dim: int = DEFAULT_KAKURO_CONFIG["hidden_dim"],
    run_dim: int = DEFAULT_KAKURO_CONFIG["run_dim"],
    cell_type: str = DEFAULT_KAKURO_CONFIG["cell_type"],
    beta_max: float = DEFAULT_KAKURO_CONFIG["beta_max"],
    use_lagrange: bool = True,
    tag: str = "",
    lr: float = 1.5e-3,
    seed: int = 42,
    use_cache: bool = True,
    skip_final_audit: bool = False,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sz_tag = "_".join(f"{h}x{w}" for h, w in train_sizes)
    ood_tag = "_".join(f"{h}x{w}" for h, w in ood_sizes) if ood_sizes else "none"
    rec_tag = f"0..{recycle_max} (p={recycle_prob:.2f})" if recycle_max > 0 else "OFF"

    print("=" * 84)
    print(f"AMADEUS-LAGRANGE-KAKURO ({cell_type.upper()}) — 100% ZERO-BACKPROP (NO AUTOGRAD)")
    print("=" * 84)
    print(
        f"Device: {device.upper()} | Sizes: {sz_tag} | OOD: {ood_tag} | K={num_steps} | "
        f"Recycle={rec_tag}{'[HARD]' if hard_recycle else ''} | Hc={hidden_dim}, Hr={run_dim} | beta_max={beta_max} | "
        f"run_w={run_loss_weight} | arith_w={arith_loss_weight} | "
        f"lagrange={'ON' if use_lagrange else 'OFF'} | cross_run={'ON' if use_cross_run else 'OFF'}"
    )

    # 1. Generate or Load Cached Unique-Solution Datasets
    data_dir = os.path.join(CURR_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)
    t0 = time.perf_counter()

    train_cache = os.path.join(data_dir, f"train_{sz_tag}_n{num_train}_s{seed}.pkl") if use_cache else None
    val_cache = os.path.join(data_dir, f"val_{sz_tag}_n{num_val}_s{seed+101}.pkl") if use_cache else None
    ood_cache = os.path.join(data_dir, f"ood_{ood_tag}_n{num_ood}_s{seed+202}.pkl") if (use_cache and ood_sizes) else None

    if train_file and os.path.exists(train_file):
        print(f"Loading Rust-generated train file: {train_file}...")
        train_puzzles = load_kakuro_txt(train_file, max_samples=num_train if num_train > 0 else None)
    else:
        print(f"Preparing {num_train} train unique-solution Kakuro boards...")
        train_puzzles = generate_kakuro_dataset(num_train, grid_sizes=train_sizes, seed=seed, cache_path=train_cache)

    if val_file and os.path.exists(val_file):
        print(f"Loading Rust-generated val file: {val_file}...")
        val_puzzles = load_kakuro_txt(val_file, max_samples=num_val if num_val > 0 else None)
    else:
        val_puzzles = generate_kakuro_dataset(num_val, grid_sizes=train_sizes, seed=seed + 101, cache_path=val_cache)

    if ood_file and os.path.exists(ood_file):
        print(f"Loading Rust-generated OOD/bench file: {ood_file}...")
        ood_puzzles = load_kakuro_txt(ood_file, max_samples=num_ood if num_ood > 0 else None)
    else:
        ood_puzzles = (
            generate_kakuro_dataset(num_ood, grid_sizes=ood_sizes, seed=seed + 202, cache_path=ood_cache)
            if ood_sizes and num_ood > 0 else []
        )

    tr_reg = collections.Counter(p["difficulty"] for p in train_puzzles)
    va_reg = collections.Counter(p["difficulty"] for p in val_puzzles)
    print(f"Dataset ready in {time.perf_counter()-t0:.2f}s | Train regimes: {dict(tr_reg)} | Val regimes: {dict(va_reg)}")
    if ood_puzzles:
        oo_reg = collections.Counter(p["difficulty"] for p in ood_puzzles)
        print(f"OOD ({ood_tag}, {len(ood_puzzles)} boards) regimes: {dict(oo_reg)}")

    train_ds = KakuroDataset(train_puzzles, augment=True, virtual_mult=virtual_mult)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) >= batch_size),
        collate_fn=_collate_fn,
    )

    # 2. Model Setup
    model = AmadeusLagrangeKakuro(
        hidden_dim=hidden_dim,
        run_dim=run_dim,
        n_state=DEFAULT_KAKURO_CONFIG["n_state"],
        p_head=DEFAULT_KAKURO_CONFIG["p_head"],
        rank=DEFAULT_KAKURO_CONFIG["rank"],
        num_steps=num_steps,
        msg_dim=DEFAULT_KAKURO_CONFIG["msg_dim"],
        cell_type=cell_type,
        beta_max=beta_max,
        use_lagrange=use_lagrange,
        use_cross_run=use_cross_run,
    ).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    kp_p = sum(p.numel() for p in model.kp_feedback_parameters())
    clean_p = total_p - kp_p
    print(
        f"Parameters: {clean_p:,} clean inference ({clean_p * 4 / 1024:.1f} KB FP32) "
        f"| +{kp_p:,} KP feedback (stripped on export)"
    )

    # Local Hebbian Weight-Mirroring init (zero weight transport!)
    if wm_init_steps > 0:
        with torch.no_grad():
            for _ in range(wm_init_steps):
                model.weight_mirror_step(n_noise=512, eta=0.2)
        print(f"Weight-Mirror Init ({wm_init_steps} local pulses): cos(B,W) = {model.kp_alignment_cosine():+.4f}")

    # 3. Matched AdamW for W and KP twins B
    decay_params, no_decay_params = [], []
    for _name, p in model.named_parameters():
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": kp_wd, "lr": lr},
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

    probe_batch = collate_kakuro_batch(train_puzzles[:16], device=torch.device(device))

    ckpt_dir = os.path.join(CURR_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    suffix = tag.strip() if tag.strip() else cell_type
    out_path = os.path.join(ckpt_dir, f"amadeus_lagrange_kakuro_{suffix}.safetensors")

    best_score = -1.0
    kept_p, stripped_p = 0, 0
    unsolved_pool = collections.deque(maxlen=max(1200, batch_size * 8))
    print(f"\nTraining for {epochs} epochs ({total_steps:,} steps, {len(train_ds):,} augmented boards/epoch) — ZERO BACKPROP!\n")

    for epoch in range(1, epochs + 1):
        model.train()
        ep_closs = 0.0
        ep_rloss = 0.0
        t_ep = time.perf_counter()

        pbar = tqdm(train_loader, desc=f"Ep {epoch:2d}/{epochs}", leave=False, mininterval=0.5)
        with torch.no_grad():
            for step_idx, batch in enumerate(pbar, start=1):
                orig_idxs = batch.pop("orig_idx")
                rec_k = 0
                use_hard_batch = False
                if recycle_max > 0 and random.random() < recycle_prob:
                    if hard_recycle and len(unsolved_pool) >= batch_size:
                        use_hard_batch = True
                        rec_lo = min(max(8, recycle_min), max(recycle_max, 24))
                        rec_hi = max(recycle_max, 24)
                        rec_k = random.randint(rec_lo, rec_hi)
                    else:
                        rec_k = random.randint(min(recycle_min, recycle_max), recycle_max)

                if use_hard_batch:
                    pool_list = list(unsolved_pool)
                    sampled = random.sample(pool_list, batch_size)
                    hard_puzzles = [augment_kakuro_puzzle(train_puzzles[idx], permute_ids=True) for idx in sampled]
                    batch_dev = collate_kakuro_batch(hard_puzzles, device=torch.device(device))
                    closs, rloss = model.local_forward_and_update(
                        batch_dev,
                        num_steps=num_steps,
                        recycle_steps=rec_k,
                        label_smoothing=label_smoothing,
                        run_loss_weight=run_loss_weight,
                        arith_loss_weight=arith_loss_weight,
                    )
                else:
                    batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    res = model.local_forward_and_update(
                        batch_dev,
                        num_steps=num_steps,
                        recycle_steps=rec_k,
                        label_smoothing=label_smoothing,
                        run_loss_weight=run_loss_weight,
                        arith_loss_weight=arith_loss_weight,
                        return_solved_mask=hard_recycle,
                    )
                    if hard_recycle:
                        closs, rloss, solved_m = res
                        unsolved_mask = (~solved_m).cpu().numpy()
                        oid_np = orig_idxs.numpy()
                        for bi, is_unsolved in enumerate(unsolved_mask):
                            if is_unsolved:
                                unsolved_pool.append(int(oid_np[bi]))
                    else:
                        closs, rloss = res
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if wm_every > 0 and (step_idx % wm_every == 0):
                    model.weight_mirror_step(n_noise=256, eta=wm_eta)
                scheduler.step()

                ep_closs += closs
                ep_rloss += rloss
                pbar.set_postfix(
                    c_loss=f"{ep_closs / step_idx:.3f}",
                    r_loss=f"{ep_rloss / step_idx:.3f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )
        pbar.close()

        avg_c = ep_closs / max(1, len(train_loader))
        avg_r = ep_rloss / max(1, len(train_loader))
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            v_sol, v_cell, v_reg = evaluate_puzzles(model, val_puzzles, device, num_steps=num_steps)
            z_rms_48 = measure_z_rms(model, val_puzzles, device, num_steps=48)
            kp_cos = model.kp_alignment_cosine()

            msg = (
                f"Ep {epoch:2d}/{epochs} ({time.perf_counter()-t_ep:4.1f}s) | "
                f"C:{avg_c:.4f} R:{avg_r:.4f} | LR:{cur_lr:.2e} | z@48:{z_rms_48:.2f} | "
                f"cos(B,W):{kp_cos:+.3f} | Val@{num_steps}: {v_sol:5.1f}% ({v_cell:5.1f}% cell) [{format_regime_summary(v_reg)}]"
            )
            if ood_puzzles:
                o_sol, o_cell, _ = evaluate_puzzles(model, ood_puzzles, device, num_steps=max(24, num_steps))
                msg += f" | OOD: {o_sol:5.1f}% ({o_cell:5.1f}%)"
            print(msg)

            if probe_align:
                metrics, g_cos, g_ang = compute_zerobp_vs_bptt_alignment(
                    model, probe_batch, num_steps=num_steps,
                    label_smoothing=label_smoothing, run_loss_weight=run_loss_weight,
                    arith_loss_weight=arith_loss_weight,
                )
                m_str = " ".join(f"{k}:{c:+.3f}({a:.0f}d)" for k, (c, a) in metrics.items())
                print(f"   ZeroBP vs BPTT | Global: {g_cos:+.4f} ({g_ang:.1f} deg) | {m_str}")

            if v_sol >= best_score:
                best_score = v_sol
                kept_p, stripped_p = export_inference_safetensors(model, out_path, strip_feedback=True)
        else:
            print(
                f"   Ep {epoch:2d}/{epochs} ({time.perf_counter()-t_ep:4.1f}s) | "
                f"C:{avg_c:.4f} R:{avg_r:.4f} | LR:{cur_lr:.2e}"
            )

    if best_score < 0.0:
        kept_p, stripped_p = export_inference_safetensors(model, out_path, strip_feedback=True)
    else:
        load_kakuro_safetensors(model, out_path, strict=False)

    print("\n" + "=" * 84)
    print(f"Training Complete! Saved: {out_path} ({kept_p:,} params | {stripped_p:,} KP stripped)")
    if not skip_final_audit:
        print("Final Horizon & Iter-Commit Audit:")
        for name, ds in [("Val", val_puzzles)] + ([("OOD", ood_puzzles)] if ood_puzzles else []):
            s16, c16, r16 = evaluate_puzzles(model, ds, device, num_steps=16)
            s32, c32, r32 = evaluate_puzzles(model, ds, device, num_steps=32)
            s48, c48, r48 = evaluate_puzzles(model, ds, device, num_steps=48)
            s64e, c64e, r64e = evaluate_puzzles(model, ds, device, num_steps=64, early_exit=True)
            sb, cb, rb = evaluate_puzzles(model, ds, device, num_steps=num_steps, iterative_commit=True, commit_mode="batch")
            s1, c1, r1 = evaluate_puzzles(model, ds, device, num_steps=num_steps, iterative_commit=True, commit_mode="1cell")
            z48 = measure_z_rms(model, ds, device, num_steps=48)
            print(
                f"  * {name:<4} ({len(ds):3d}) | K=16: {s16:5.1f}% ({c16:5.1f}%) | "
                f"K=32: {s32:5.1f}% ({c32:5.1f}%) | K=48: {s48:5.1f}% ({c48:5.1f}%) | "
                f"K=64-EE: {s64e:5.1f}% ({c64e:5.1f}%) [z={z48:.2f}]\n"
                f"           IterB: {sb:5.1f}% ({cb:5.1f}%) [{format_regime_summary(rb)}] | "
                f"Iter1: {s1:5.1f}% ({c1:5.1f}%) [{format_regime_summary(r1)}]"
            )
    print("=" * 84)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Amadeus-Lagrange-Kakuro (100% ZERO-BACKPROP)")
    parser.add_argument("--sizes", default="5x5,6x6", help="Comma-separated training grid sizes (e.g. 5x5,6x6)")
    parser.add_argument("--ood-sizes", default="7x7", help="Comma-separated zero-shot OOD larger grid sizes")
    parser.add_argument("--train-file", default="", help="Optional Rust-generated .txt train dataset")
    parser.add_argument("--val-file", default="", help="Optional Rust-generated .txt val dataset")
    parser.add_argument("--ood-file", default="", help="Optional Rust-generated .txt OOD/bench dataset")
    parser.add_argument("--num-train", type=int, default=1200)
    parser.add_argument("--num-val", type=int, default=150)
    parser.add_argument("--num-ood", type=int, default=80)
    parser.add_argument("--virtual-mult", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--recycle-max", type=int, default=16)
    parser.add_argument("--recycle-min", type=int, default=4)
    parser.add_argument("--recycle-prob", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--run-loss-weight", type=float, default=0.4)
    parser.add_argument("--arith-loss-weight", type=float, default=0.0, help="Idea #1: analytical run-sum + ordinal local gradient weight")
    parser.add_argument("--cross-run", action="store_true", help="Idea #3: 2-hop O(M) Cross-Run Signed Dual Coupling (Run Laplacian)")
    parser.add_argument("--hard-recycle", action="store_true", help="Idea #4: Unsolved-focused deeper state recycling")
    parser.add_argument("--kp-wd", type=float, default=0.01)
    parser.add_argument("--wm-init-steps", type=int, default=30)
    parser.add_argument("--wm-every", type=int, default=5)
    parser.add_argument("--wm-eta", type=float, default=0.1)
    parser.add_argument("--probe-align", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_KAKURO_CONFIG["hidden_dim"])
    parser.add_argument("--run-dim", type=int, default=DEFAULT_KAKURO_CONFIG["run_dim"])
    parser.add_argument("--cell-type", choices=["deltanet", "gdn2", "ema"], default=DEFAULT_KAKURO_CONFIG["cell_type"])
    parser.add_argument("--beta-max", type=float, default=DEFAULT_KAKURO_CONFIG["beta_max"])
    parser.add_argument("--no-lagrange", action="store_true", help="Ablation: disable explicit Lagrange dual accumulator nu_r")
    parser.add_argument("--tag", default="", help="Optional checkpoint suffix tag for ablations")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    train_kakuro_zero_backprop(
        train_sizes=parse_grid_sizes(args.sizes),
        ood_sizes=parse_grid_sizes(args.ood_sizes) if args.ood_sizes else (),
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
        recycle_min=args.recycle_min,
        recycle_prob=args.recycle_prob,
        label_smoothing=args.label_smoothing,
        run_loss_weight=args.run_loss_weight,
        arith_loss_weight=args.arith_loss_weight,
        use_cross_run=args.cross_run,
        hard_recycle=args.hard_recycle,
        kp_wd=args.kp_wd,
        wm_init_steps=args.wm_init_steps,
        wm_every=args.wm_every,
        wm_eta=args.wm_eta,
        probe_align=args.probe_align,
        hidden_dim=args.hidden_dim,
        run_dim=args.run_dim,
        cell_type=args.cell_type,
        beta_max=args.beta_max,
        use_lagrange=not args.no_lagrange,
        tag=args.tag,
        lr=args.lr,
        seed=args.seed,
        use_cache=not args.no_cache,
    )
