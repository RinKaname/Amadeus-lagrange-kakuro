"""
Online Zero-Backprop RLVR v2: Fixing Cold-Start Shock + Complementary Learning Systems
======================================================================================
Follow-up to `online_rlvr.py` after diagnosing that cold-start AdamW (lr=2.5e-4, 7x final
training LR) crashed Q1 from 37.2% -> 18.1% before recovering to 41.2% on Q3.

Tests two clean 100% label-free, 100% Zero-Backprop (`torch.no_grad()`) online learners
streaming 600 disjoint unlabeled 9x9 boards (`data/online_9x9_stream.txt`):
  * Exp C1 (Online S2->S1, Warmup lr=4e-5 + L2 Anchor, NO 6-8 replay):
      Pure 9x9-only online consolidation without cold-start AdamW shock.
  * Exp C2 (Online S2->S1 + Label-Free Hippocampal Replay):
      Adds 50% self-verified unlabeled 5x5-8x8 boards (solved by System 1, zero ground-truth
      labels!) alongside self-discovered 9x9 boards — testing the neuroscience Complementary
      Learning Systems hypothesis (preventing catastrophic forgetting during online learning).
"""

import collections
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import load_kakuro_txt, verify_kakuro
from kakuro_graph import collate_kakuro_batch, compute_dynamic_legal_mask
from model import (
    AmadeusLagrangeKakuro,
    export_inference_safetensors,
    load_kakuro_safetensors,
)
from online_rlvr import (
    apply_synaptic_anchor,
    evaluate_bench_gpu,
    init_online_model,
    make_4x_verified_views,
    puzzle_signature,
    strip_labels,
)


@torch.no_grad()
def fast_system2_solve(model: AmadeusLagrangeKakuro, puzzles, device: str, max_commits: int = 20):
    """Fast GPU-batched System 2 (Iter(batch, 0.88) K=16-EE) — 100% verifier-only!"""
    model.eval()
    batch = collate_kakuro_batch(puzzles, device=torch.device(device))
    preds = model.solve(
        batch,
        num_steps=16,
        iterative_commit=True,
        commit_mode="batch",
        conf_threshold=0.88,
        early_exit=True,
    ).cpu().numpy()
    solved_items = []
    for j, p in enumerate(puzzles):
        m = int(p["num_cells"])
        pr = preds[j, :m]
        if verify_kakuro(pr, p)["is_solved"]:
            solved_items.append((p, pr))
    return solved_items


@torch.no_grad()
def run_online_consolidation(
    name: str,
    base_ckpt: str,
    stream_9x9,
    replay_pool_unlabeled,
    bench_puzzles,
    device: str,
    out_path: str,
    peak_lr: float = 4.0e-5,
    anchor_lambda: float = 0.02,
    use_replay: bool = False,
):
    print("\n" + "=" * 92)
    print(f"{name} (peak_lr={peak_lr:.1e}, anchor={anchor_lambda}, replay={'ON' if use_replay else 'OFF'})")
    print("=" * 92)

    model, w0_snap, opt = init_online_model(base_ckpt, device, lr=peak_lr)
    print(f"Init KP cos(B,W) = {model.kp_alignment_cosine():+.4f} | Stream = {len(stream_9x9)} unlabeled 9x9 boards")

    t0 = time.perf_counter()
    ep_size = 16
    upd_cnt = 0
    warmup_upds = 6
    tot_s1, tot_s2 = 0, 0
    q_s1 = [0, 0, 0, 0]
    q_n = [0, 0, 0, 0]

    # Rolling buffer of self-verified 9x9 discoveries for smooth online consolidation
    verified_9x9_buf = collections.deque(maxlen=64)

    for start in range(0, len(stream_9x9), ep_size):
        chunk = stream_9x9[start : start + ep_size]
        if not chunk:
            continue
        qi = min(3, (start * 4) // len(stream_9x9))
        q_n[qi] += len(chunk)

        # 1. Pre-update System 1 evaluation (zero leakage!)
        model.eval()
        batch_s1 = collate_kakuro_batch(chunk, device=torch.device(device))
        preds_s1 = model.solve(batch_s1, num_steps=48, early_exit=True).cpu().numpy()

        stalled = []
        s1_ok = []
        for j, p in enumerate(chunk):
            m = int(p["num_cells"])
            pr = preds_s1[j, :m]
            if verify_kakuro(pr, p)["is_solved"]:
                tot_s1 += 1
                q_s1[qi] += 1
                s1_ok.append((p, pr))
            else:
                stalled.append(p)

        # 2. Fast System 2 discovery on stalled 9x9 boards (verifier-only!)
        discovered = fast_system2_solve(model, stalled, device) if stalled else []
        tot_s2 += len(discovered)
        for item in discovered:
            verified_9x9_buf.append(item)
        # Also include a couple self-verified S1 9x9 boards so S1 attractor stays sharp
        for item in s1_ok[:2]:
            verified_9x9_buf.append(item)

        if len(verified_9x9_buf) < 4:
            continue

        # 3. Gentle Zero-Backprop e-prop Consolidation (with linear LR warmup!)
        upd_cnt += 1
        cur_lr = peak_lr * min(1.0, upd_cnt / float(warmup_upds))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Build consolidation mini-batch (all 100% self-verified, zero teacher labels!)
        buf_list = list(verified_9x9_buf)
        chosen_9 = list(discovered)
        need_more = max(0, 8 - len(chosen_9))
        if need_more > 0:
            chosen_9.extend(random.sample(buf_list, min(need_more, len(buf_list))))

        replay_views = []
        for p_u, pr_ver in chosen_9:
            replay_views.extend(make_4x_verified_views(p_u, pr_ver))

        # Optional Label-Free Hippocampal Replay (self-verified 5x5-8x8 boards, zero labels!)
        if use_replay and replay_pool_unlabeled:
            r_chunk = random.sample(replay_pool_unlabeled, 16)
            model.eval()
            b_r = collate_kakuro_batch(r_chunk, device=torch.device(device))
            pr_r = model.solve(b_r, num_steps=32, early_exit=True).cpu().numpy()
            for j, p_r in enumerate(r_chunk):
                m = int(p_r["num_cells"])
                pr = pr_r[j, :m]
                if verify_kakuro(pr, p_r)["is_solved"]:
                    replay_views.extend(make_4x_verified_views(p_r, pr)[:2])

        random.shuffle(replay_views)
        model.train()
        b_con = collate_kakuro_batch(replay_views[:64], device=torch.device(device))
        rec_k = random.randint(4, 16)
        model.local_forward_and_update(
            b_con,
            num_steps=16,
            recycle_steps=rec_k,
            label_smoothing=0.05,
            run_loss_weight=0.4,
        )
        apply_synaptic_anchor(model, w0_snap, anchor_lambda=anchor_lambda)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        if upd_cnt % 5 == 0:
            model.weight_mirror_step(n_noise=256, eta=0.1)

        if (start // ep_size + 1) % 8 == 0 or start + ep_size >= len(stream_9x9):
            seen = min(start + ep_size, len(stream_9x9))
            print(
                f"  Stream {seen:3d}/{len(stream_9x9)} | S1={tot_s1:3d} | S2_new={tot_s2:3d} | "
                f"upd={upd_cnt:2d} | lr={cur_lr:.1e} | cos(B,W)={model.kp_alignment_cosine():+.3f} ({time.perf_counter()-t0:.1f}s)"
            )

    q_str = " -> ".join(f"Q{i+1}:{100*q_s1[i]/max(1,q_n[i]):.1f}%" for i in range(4))
    print(f"  Online Pre-Update Stream 9x9 System-1@48: {q_str} (Total S1={tot_s1}/600 = {100*tot_s1/600:.1f}%)")
    export_inference_safetensors(model, out_path, strip_feedback=True)
    res = evaluate_bench_gpu(model, bench_puzzles, device, num_steps=64)
    print(
        f"  POST-ONLINE Bench600 K=64-EE: {res['tot']:.1f}% ({res['tot_s']}/600) | "
        f"InDist(6-8): {res['ind']:.1f}% ({res['ind_s']}/450) | "
        f"9x9 OOD: {res['ood9']:.1f}% ({res['ood9_s']}/150) | "
        f"9x9 Hard: {res['hard9']:.1f}% ({res['hard9_s']}/38) | z@48={res['z48']:.2f} [{time.perf_counter()-t0:.1f}s]"
    )
    return res


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_ckpt = os.path.join(CURR_DIR, "checkpoints", "amadeus_lagrange_kakuro_v2_eprop_8k.safetensors")
    stream_9x9 = strip_labels(load_kakuro_txt(os.path.join(CURR_DIR, "data", "online_9x9_stream.txt")))
    replay_pool = strip_labels(load_kakuro_txt(os.path.join(CURR_DIR, "data", "train_8k_5to8.txt"), max_samples=1000))
    bench_puzzles = load_kakuro_txt(os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt"))

    base_model = AmadeusLagrangeKakuro(beta_max=1.0).to(device).eval()
    load_kakuro_safetensors(base_model, base_ckpt, strict=False)
    r_base = evaluate_bench_gpu(base_model, bench_puzzles, device, num_steps=64)

    out_c1 = os.path.join(CURR_DIR, "checkpoints", "amadeus_lagrange_kakuro_online_c1_warmup.safetensors")
    out_c2 = os.path.join(CURR_DIR, "checkpoints", "amadeus_lagrange_kakuro_online_c2_cls.safetensors")

    r_c1 = run_online_consolidation(
        "EXP C1: ONLINE S2->S1 (WARMUP lr=4e-5 + L2 ANCHOR, NO REPLAY)",
        base_ckpt, stream_9x9, None, bench_puzzles, device, out_c1,
        peak_lr=4.0e-5, anchor_lambda=0.02, use_replay=False,
    )
    r_c2 = run_online_consolidation(
        "EXP C2: ONLINE S2->S1 + LABEL-FREE HIPPOCAMPAL REPLAY (CLS)",
        base_ckpt, stream_9x9, replay_pool, bench_puzzles, device, out_c2,
        peak_lr=5.0e-5, anchor_lambda=0.01, use_replay=True,
    )

    print("\n" + "=" * 96)
    print("ONLINE ZERO-BACKPROP RLVR v2 SUMMARY (Bench600 K=64-EE — ZERO GROUND-TRUTH LABELS)")
    print("=" * 96)
    print(f"{'Model':<36} | {'Total(600)':>10} | {'InDist(6-8)':>11} | {'9x9 OOD(150)':>12} | {'9x9 Hard(38)':>12} | {'z@48':>5}")
    print("-" * 96)
    for name, r in [
        ("v2_eprop_8k (BEFORE online)", r_base),
        ("Exp C1: Online Warmup (9x9 only)", r_c1),
        ("Exp C2: Online CLS (+Unlab Replay)", r_c2),
    ]:
        print(
            f"{name:<36} | {r['tot']:5.1f}% ({r['tot_s']:3d}) | {r['ind']:5.1f}% ({r['ind_s']:3d}) | "
            f"{r['ood9']:5.1f}% ({r['ood9_s']:3d})  | {r['hard9']:5.1f}% ({r['hard9_s']:2d})   | {r['z48']:5.2f}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
