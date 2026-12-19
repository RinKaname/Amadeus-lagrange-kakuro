"""
Online Zero-Backprop RLVR Experiment (100% Label-Free, 100% torch.no_grad())
============================================================================
Tests true online learning ability of `v2_eprop_8k` on a fresh disjoint stream
of 600 UNLABELED 9x9 Kakuro boards (`data/online_9x9_stream.txt`):
  * Ground-truth `solution` is PHYSICALLY STRIPPED on load (replaced with zeros).
  * Zero `.backward()`, zero `torch.autograd`, zero weight transport (`W^T`).
  * Evaluates BEFORE and AFTER on the completely untouched `bench_kakuro_2026.txt`
    (450 in-dist 6x6-8x8 boards to check catastrophic forgetting + 150 held-out 9x9 OOD).

Compares two pure Zero-Backprop RLVR mechanisms side-by-side:
  1. `online_grpo`: Pure on-policy GRPO (G=8 stochastic rollouts, verifier-only
     run-satisfaction + full-solve reward, dopamine-like advantage A_g x e-prop trace).
  2. `online_s2s1`: Online System 2 -> System 1 consolidation (System 1 attempts 1-shot;
     stalled boards invoke System 2 Iter-Commit + exact rules verifier; self-verified
     discoveries are immediately consolidated via 4x mental symmetry replay + e-prop).
"""

import collections
import os
import random
import sys
import time
import numpy as np
import torch

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

from kakuro_env import (
    augment_kakuro_puzzle,
    load_kakuro_txt,
    verify_kakuro,
)
from kakuro_graph import collate_kakuro_batch
from model import (
    AmadeusLagrangeKakuro,
    export_inference_safetensors,
    load_kakuro_safetensors,
)


def puzzle_signature(p):
    return (
        int(p["grid_h"]),
        int(p["grid_w"]),
        tuple(int(x) for x in p["cell_h_run"]),
        tuple(int(x) for x in p["cell_v_run"]),
        tuple(int(x) for x in p["run_target"]),
        tuple(int(x) for x in p["run_len"]),
    )


def strip_labels(puzzles):
    """Physically deletes ground-truth solution labels so leakage is impossible."""
    out = []
    for p in puzzles:
        q = {
            "grid_h": int(p["grid_h"]),
            "grid_w": int(p["grid_w"]),
            "num_cells": int(p["num_cells"]),
            "num_runs": int(p["num_runs"]),
            "cell_h_run": p["cell_h_run"].copy(),
            "cell_v_run": p["cell_v_run"].copy(),
            "run_target": p["run_target"].copy(),
            "run_len": p["run_len"].copy(),
            "difficulty": p.get("difficulty", "unknown"),
            # Zeroed dummy array (never valid digits 1..9!)
            "solution": np.zeros(int(p["num_cells"]), dtype=np.int64),
        }
        out.append(q)
    return out


def make_4x_verified_views(p_unlabeled, verified_preds: np.ndarray):
    """Creates all 4 exact mathematical symmetries of a self-verified board."""
    base = dict(p_unlabeled)
    base["solution"] = verified_preds.astype(np.int64).copy()
    views = []
    for do_trans in (False, True):
        for do_comp in (False, True):
            m = int(base["num_cells"])
            r = int(base["num_runs"])
            h_run = base["cell_h_run"].copy()
            v_run = base["cell_v_run"].copy()
            rt = base["run_target"].copy()
            rl = base["run_len"].copy()
            sol = base["solution"].copy()
            gh, gw = base["grid_h"], base["grid_w"]
            if do_trans:
                h_run, v_run = v_run, h_run
                gh, gw = gw, gh
            if do_comp:
                sol = 10 - sol
                rt = 10 * rl - rt
            views.append({
                "grid_h": gh, "grid_w": gw, "num_cells": m, "num_runs": r,
                "cell_h_run": h_run, "cell_v_run": v_run,
                "run_target": rt, "run_len": rl, "solution": sol,
                "difficulty": base["difficulty"],
            })
    return views


@torch.no_grad()
def evaluate_bench_gpu(model: AmadeusLagrangeKakuro, bench_puzzles, device: str, num_steps: int = 64):
    model.eval()
    by_sz = collections.defaultdict(lambda: [0, 0])
    hard9 = [0, 0]
    hard_all = [0, 0]
    for i in range(0, len(bench_puzzles), 64):
        chunk = bench_puzzles[i : i + 64]
        batch = collate_kakuro_batch(chunk, device=torch.device(device))
        preds = model.solve(batch, num_steps=num_steps, early_exit=True).cpu().numpy()
        for j, p in enumerate(chunk):
            m = int(p["num_cells"])
            ok = verify_kakuro(preds[j, :m], p)["is_solved"]
            sz = (int(p["grid_h"]), int(p["grid_w"]))
            by_sz[sz][1] += 1
            if ok:
                by_sz[sz][0] += 1
            if p["difficulty"] == "hard":
                hard_all[1] += 1
                if ok:
                    hard_all[0] += 1
                if sz == (9, 9):
                    hard9[1] += 1
                    if ok:
                        hard9[0] += 1

    b_z = collate_kakuro_batch(bench_puzzles[:48], device=torch.device(device))
    _, z48 = model(b_z, num_steps=48, return_all_steps=False, return_final_z_rms=True)
    model.train()

    ind_s = sum(v[0] for k, v in by_sz.items() if k != (9, 9))
    ind_n = sum(v[1] for k, v in by_sz.items() if k != (9, 9))
    ood_s, ood_n = by_sz[(9, 9)]
    tot_s = ind_s + ood_s
    tot_n = ind_n + ood_n
    return {
        "tot": 100.0 * tot_s / max(1, tot_n),
        "tot_s": tot_s,
        "ind": 100.0 * ind_s / max(1, ind_n),
        "ind_s": ind_s,
        "ood9": 100.0 * ood_s / max(1, ood_n),
        "ood9_s": ood_s,
        "hard": 100.0 * hard_all[0] / max(1, hard_all[1]),
        "hard9": 100.0 * hard9[0] / max(1, hard9[1]),
        "hard9_s": hard9[0],
        "z48": z48,
        "by_sz": dict(by_sz),
    }


def init_online_model(base_ckpt: str, device: str, lr: float):
    model = AmadeusLagrangeKakuro(beta_max=1.0).to(device)
    load_kakuro_safetensors(model, base_ckpt, strict=False)
    # Re-align KP feedback twins purely via local Hebbian Weight Mirroring (zero W^T!)
    with torch.no_grad():
        for _ in range(35):
            model.weight_mirror_step(n_noise=512, eta=0.2)
    # Save W_0 snapshot for synaptic homeostasis (L2 anchor preventing catastrophic forgetting)
    w0_snap = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not AmadeusLagrangeKakuro.is_kp_param_name(name)
    }
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    return model, w0_snap, opt


@torch.no_grad()
def apply_synaptic_anchor(model: AmadeusLagrangeKakuro, w0_snap: dict, anchor_lambda: float):
    """Gentle synaptic homeostasis pulling weights toward initial W_0 to prevent forgetting."""
    if anchor_lambda <= 0.0:
        return
    for name, p in model.named_parameters():
        if name in w0_snap and p.grad is not None:
            p.grad.add_(p.data - w0_snap[name], alpha=anchor_lambda)


@torch.no_grad()
def run_online_grpo(base_ckpt: str, stream_unlabeled, bench_puzzles, device: str, out_path: str):
    print("\n" + "=" * 92)
    print("EXPERIMENT A: PURE ON-POLICY ZERO-BACKPROP ONLINE RLVR (GRPO + e-prop, ZERO LABELS)")
    print("=" * 92)
    model, w0_snap, opt = init_online_model(base_ckpt, device, lr=1.5e-4)
    print(f"Init KP cos(B,W) = {model.kp_alignment_cosine():+.4f} | Stream = {len(stream_unlabeled)} unlabeled 9x9 boards")

    t0 = time.perf_counter()
    ep_size = 16
    upd_cnt = 0
    q_greedy = [0, 0, 0, 0]
    q_any = [0, 0, 0, 0]
    q_n = [0, 0, 0, 0]

    for start in range(0, len(stream_unlabeled), ep_size):
        chunk = stream_unlabeled[start : start + ep_size]
        if not chunk:
            continue
        batch = collate_kakuro_batch(chunk, device=torch.device(device))
        mean_r, g_sol, any_sol = model.local_rlvr_grpo_update(
            batch, num_steps=24, group_size=8, temperature=0.7, init_noise=0.08, run_bonus_weight=0.2,
        )
        apply_synaptic_anchor(model, w0_snap, anchor_lambda=0.05)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        upd_cnt += 1
        if upd_cnt % 5 == 0:
            model.weight_mirror_step(n_noise=256, eta=0.1)

        qi = min(3, (start * 4) // len(stream_unlabeled))
        q_greedy[qi] += g_sol * len(chunk)
        q_any[qi] += any_sol * len(chunk)
        q_n[qi] += len(chunk)

        if upd_cnt % 10 == 0 or start + ep_size >= len(stream_unlabeled):
            print(
                f"  Stream {min(start+ep_size, len(stream_unlabeled)):3d}/{len(stream_unlabeled)} "
                f"| R={mean_r:.3f} | greedy@24={100*g_sol:5.1f}% | anyG@24={100*any_sol:5.1f}% "
                f"| cos(B,W)={model.kp_alignment_cosine():+.3f} ({time.perf_counter()-t0:.1f}s)"
            )

    q_str = " -> ".join(f"Q{i+1}:{100*q_greedy[i]/max(1,q_n[i]):.1f}%" for i in range(4))
    print(f"  Online Pre-Update Stream 9x9 Greedy@24: {q_str}")
    export_inference_safetensors(model, out_path, strip_feedback=True)
    res = evaluate_bench_gpu(model, bench_puzzles, device, num_steps=64)
    print(
        f"  POST-ONLINE Bench600 K=64-EE: {res['tot']:.1f}% ({res['tot_s']}/600) | "
        f"InDist(6-8): {res['ind']:.1f}% ({res['ind_s']}/450) | "
        f"9x9 OOD: {res['ood9']:.1f}% ({res['ood9_s']}/150) | "
        f"9x9 Hard: {res['hard9']:.1f}% ({res['hard9_s']}/38) | z@48={res['z48']:.2f} [{time.perf_counter()-t0:.1f}s]"
    )
    return res


@torch.no_grad()
def run_online_s2_to_s1(base_ckpt: str, stream_unlabeled, bench_puzzles, device: str, out_path: str):
    print("\n" + "=" * 92)
    print("EXPERIMENT B: ONLINE SYSTEM 2 -> SYSTEM 1 ZERO-BACKPROP RLVR (VERIFIER-ONLY, ZERO LABELS)")
    print("=" * 92)
    model, w0_snap, opt = init_online_model(base_ckpt, device, lr=2.5e-4)
    print(f"Init KP cos(B,W) = {model.kp_alignment_cosine():+.4f} | Stream = {len(stream_unlabeled)} unlabeled 9x9 boards")

    t0 = time.perf_counter()
    ep_size = 16
    upd_cnt = 0
    tot_s1_solved = 0
    tot_s2_discovered = 0
    q_s1 = [0, 0, 0, 0]
    q_s2 = [0, 0, 0, 0]
    q_n = [0, 0, 0, 0]

    for start in range(0, len(stream_unlabeled), ep_size):
        chunk = stream_unlabeled[start : start + ep_size]
        if not chunk:
            continue
        qi = min(3, (start * 4) // len(stream_unlabeled))
        q_n[qi] += len(chunk)

        # 1. Pre-update System 1 attempt (1-shot K=48-EE, zero leakage!)
        model.eval()
        batch_s1 = collate_kakuro_batch(chunk, device=torch.device(device))
        preds_s1 = model.solve(batch_s1, num_steps=48, early_exit=True).cpu().numpy()

        stalled_puzzles = []
        s1_solved_here = []
        for j, p in enumerate(chunk):
            m = int(p["num_cells"])
            pr = preds_s1[j, :m]
            if verify_kakuro(pr, p)["is_solved"]:
                tot_s1_solved += 1
                q_s1[qi] += 1
                s1_solved_here.append((p, pr))
            else:
                stalled_puzzles.append(p)

        # 2. System 2 exploration ONLY on stalled boards (1-cell Iter-Commit K=16-EE, verifier-only!)
        discovered = []
        if stalled_puzzles:
            batch_s2 = collate_kakuro_batch(stalled_puzzles, device=torch.device(device))
            preds_s2 = model.solve(
                batch_s2, num_steps=16, iterative_commit=True, commit_mode="1cell", early_exit=True,
            ).cpu().numpy()
            for j, p in enumerate(stalled_puzzles):
                m = int(p["num_cells"])
                pr = preds_s2[j, :m]
                if verify_kakuro(pr, p)["is_solved"]:
                    tot_s2_discovered += 1
                    q_s2[qi] += 1
                    discovered.append((p, pr))

        # 3. Immediate Online Zero-Backprop e-prop Consolidation (System 2 -> System 1!)
        # Consolidate newly self-discovered verified solutions (+ 1-2 S1 boards as stabilizer)
        # via exact 4x mental symmetry replay — 100% label-free!
        consolidate_items = list(discovered)
        if discovered and s1_solved_here:
            consolidate_items.extend(s1_solved_here[: min(2, len(s1_solved_here))])

        if consolidate_items:
            model.train()
            replay_views = []
            for p_u, pr_ver in consolidate_items:
                replay_views.extend(make_4x_verified_views(p_u, pr_ver))
            random.shuffle(replay_views)
            b_con = collate_kakuro_batch(replay_views, device=torch.device(device))
            rec_k = random.randint(4, 12)
            model.local_forward_and_update(
                b_con,
                num_steps=16,
                recycle_steps=rec_k,
                label_smoothing=0.05,
                run_loss_weight=0.4,
            )
            apply_synaptic_anchor(model, w0_snap, anchor_lambda=0.05)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            upd_cnt += 1
            if upd_cnt % 5 == 0:
                model.weight_mirror_step(n_noise=256, eta=0.1)

        if (start // ep_size + 1) % 8 == 0 or start + ep_size >= len(stream_unlabeled):
            seen = min(start + ep_size, len(stream_unlabeled))
            print(
                f"  Stream {seen:3d}/{len(stream_unlabeled)} | S1 solved={tot_s1_solved} | "
                f"S2 self-discovered={tot_s2_discovered} | updates={upd_cnt} | "
                f"cos(B,W)={model.kp_alignment_cosine():+.3f} ({time.perf_counter()-t0:.1f}s)"
            )

    q_str = " -> ".join(f"Q{i+1}:{100*q_s1[i]/max(1,q_n[i]):.1f}%" for i in range(4))
    print(f"  Online Pre-Update Stream 9x9 System-1@48: {q_str}")
    print(f"  Total self-verified System-2 discoveries consolidated: {tot_s2_discovered}/{len(stream_unlabeled)} ({upd_cnt} ZeroBP updates)")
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
    stream_file = os.path.join(CURR_DIR, "data", "online_9x9_stream.txt")
    bench_file = os.path.join(CURR_DIR, "data", "bench_kakuro_2026.txt")

    raw_stream = load_kakuro_txt(stream_file)
    bench_puzzles = load_kakuro_txt(bench_file)

    # Strict zero-overlap check between online stream and benchmark!
    bench_sigs = {puzzle_signature(p) for p in bench_puzzles}
    stream_sigs = {puzzle_signature(p) for p in raw_stream}
    overlap = len(bench_sigs & stream_sigs)
    assert overlap == 0, f"Data leakage detected! {overlap} overlapping boards!"
    print(f"Zero-leakage check PASSED: 0 overlap between {len(raw_stream)} online 9x9 boards and {len(bench_puzzles)} bench boards.")

    # Physically strip all ground-truth labels from the online stream
    stream_unlabeled = strip_labels(raw_stream)
    assert all(int(p["solution"].sum()) == 0 for p in stream_unlabeled)
    print("Label-free check PASSED: all ground-truth solutions physically stripped from online 9x9 stream.")

    # Baseline BEFORE online learning
    base_model = AmadeusLagrangeKakuro(beta_max=1.0).to(device).eval()
    load_kakuro_safetensors(base_model, base_ckpt, strict=False)
    r_base = evaluate_bench_gpu(base_model, bench_puzzles, device, num_steps=64)
    print(
        f"\nBASELINE (v2_eprop_8k BEFORE online learning) Bench600 K=64-EE:\n"
        f"  Total: {r_base['tot']:.1f}% ({r_base['tot_s']}/600) | InDist(6-8): {r_base['ind']:.1f}% ({r_base['ind_s']}/450) | "
        f"9x9 OOD: {r_base['ood9']:.1f}% ({r_base['ood9_s']}/150) | 9x9 Hard: {r_base['hard9']:.1f}% ({r_base['hard9_s']}/38) | z@48={r_base['z48']:.2f}"
    )

    out_grpo = os.path.join(CURR_DIR, "checkpoints", "amadeus_lagrange_kakuro_online_grpo_9x9.safetensors")
    out_s2s1 = os.path.join(CURR_DIR, "checkpoints", "amadeus_lagrange_kakuro_online_s2s1_9x9.safetensors")

    r_grpo = run_online_grpo(base_ckpt, stream_unlabeled, bench_puzzles, device, out_grpo)
    r_s2s1 = run_online_s2_to_s1(base_ckpt, stream_unlabeled, bench_puzzles, device, out_s2s1)

    print("\n" + "=" * 96)
    print("ONLINE ZERO-BACKPROP RLVR SUMMARY (Bench600 K=64-EE — ZERO GROUND-TRUTH 9x9 LABELS)")
    print("=" * 96)
    print(f"{'Model':<32} | {'Total(600)':>10} | {'InDist(6-8)':>11} | {'9x9 OOD(150)':>12} | {'9x9 Hard(38)':>12} | {'z@48':>5}")
    print("-" * 96)
    for name, r in [
        ("v2_eprop_8k (BEFORE online)", r_base),
        ("Exp A: Online GRPO-eprop", r_grpo),
        ("Exp B: Online S2->S1 RLVR", r_s2s1),
    ]:
        print(
            f"{name:<32} | {r['tot']:5.1f}% ({r['tot_s']:3d}) | {r['ind']:5.1f}% ({r['ind_s']:3d}) | "
            f"{r['ood9']:5.1f}% ({r['ood9_s']:3d})  | {r['hard9']:5.1f}% ({r['hard9_s']:2d})   | {r['z48']:5.2f}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
