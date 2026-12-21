# Amadeus-Lagrange-Kakuro (`100% Zero-Backprop e-prop`)

A **`279,334`-parameter (`1.09 MB` FP32)** neural Kakuro solver trained **100% inside `@torch.no_grad()`** — **zero `.backward()`, zero `torch.autograd`, zero weight transport ($W^\top$)** — combining a **topology-invariant Bipartite Variable–Factor Graph**, **non-diagonal Gated DeltaNet MIMO working memory**, explicit **Lagrange dual multipliers ($\nu_r$)**, a **zero-crate native Rust AVX2+FMA inference engine (`2.62e-6` FP32 parity)**, and a proof of **label-free online continual learning (Complementary Learning Systems)** with **`0.0%` catastrophic forgetting**.

---

## Core Highlights

1. **Exact $O(NRH)$ Forward-Mode `e-prop` on Non-Diagonal Gated DeltaNet**:
   * Propagates exact forward-in-time eligibility traces `e_X` through the rank-$R$ Householder erase-then-write contraction $(I - B_t \operatorname{diag}(\tilde{\beta}_t) B_t^\top)(\lambda_t \odot H_{t-1})$ with L2-normalized keys and $\beta_{\max} = 1.0$ ($\rho(T_t) < 1$ — provably contractive, zero fixed-point drift to fixed `K=64`).
   * Verified against exact autograd at `K=1` (`B = W`): **`Global cos = +0.99998 (0.33°)`** (`verify_zerobp.py`).
   * **Zero weight transport**: Every trainable matrix `W` has an independently initialized **Kolen-Pollack (1994)** feedback twin `B` aligned purely via local Hebbian **Weight Mirroring** (`cos(B, W) = +0.988` throughout training), stripped cleanly on `.safetensors` export.
2. **Bipartite Variable–Factor Graph for Both Kakuro Regimes**:
   * **Combinatorial regime (Discrete)**: Peer-excluded `AllDifferent` occupancy (`run_occ - probs`), exact 512-subset `(L, T)` partition affordance masks, and direct 9-bit **Run digit-set supervision** ($S_r^* \subseteq \{1..9\}$).
   * **Box regime (Linear Conservation $\sum T_h - \sum T_v$)**: Expected digit values $\mu_i = \sum_{d=1}^9 d\,p_i(d)$, implied targets `req_h / req_v`, soft arithmetic affinity, and explicit damped **Lagrange dual accumulators** $\nu_r^{(k+1)} = \operatorname{clip}(0.85 \nu_r^{(k)} + 0.30 \cdot \text{err}_r^{(k)} / L_r, -4, 4)$ on recurrent Run nodes.
   * **Zero grid-coordinate embeddings**: Generalizes zero-shot from `5×5–8×8` training grids to unseen **`9×9`** Kakuro boards.
3. **True Label-Free Online Learning (System 2 → System 1 + Hippocampal Replay)**:
   * Streaming `600` disjoint **unlabeled `9×9` boards** (ground-truth solutions physically stripped) using only the exact Kakuro rules verifier (`verify_board`) + **38 online Zero-Backprop `e-prop` updates** + label-free hippocampal replay (CLS):
     * Held-out `9×9` OOD 1-shot jumped **`37.3% → 41.3%` (`+4.0%`)**
     * Held-out `9×9` Hard (Non-AC-3) 1-shot **nearly doubled (`13.2% → 23.7%`, `+10.5%`)**
     * In-distribution `6×6–8×8` retention stayed **`81.8% → 81.8%` (`368/450` — literally `0.0%` catastrophic forgetting!)**
4. **Zero-Crate Native Rust AVX2+FMA Engine + Interactive Kakuro Game & Brain Inspector**:
   * Single-file `rust_kakuro/main.rs` + `rust_kakuro/game_server.rs` compiles with **zero external crates** (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`), 4-row unrolled AVX2+FMA GEMV, precomputed static projections, exact FP32 parity (`max_abs_diff = 2.62e-6`, `argmax_match = True`), plus an interactive web UI (`game/index.html`) with **Steins;Gate Nixie Tube** digit mode, live `k = 1 → 48` attractor & Lagrange $\nu_r$ pressure playback, Pure AC-3 & Exact MRV symbolic solvers, and parallel 5-solver live comparison.

---

## Architecture Overview

```text
  White Cells (Variables, Hc=128)              H & V Runs (Factors, Hr=64, H/V shared)
  ┌─────────────────────────────┐              ┌─────────────────────────────────────┐
  │  x_cell (legal mask, T, L)  │   Inc / L    │  x_run (T, L, partition union)      │
  │  probs p_i, expected mu_i   │ ───────────► │  run_occ, run_sum, raw_err, dup     │
  │  peer occ_h/v, req_h/v      │   W_c2r      │  Lagrange dual: nu_r = clip(...)    │
  │                             │              │                                     │
  │  cell_msg_mlp ──► Gated     │   gather     │  run_msg_mlp ──► Gated DeltaNet     │
  │  DeltaNet MIMO (H_c, e_X_c) │ ◄─────────── │  MIMO (H_r, e_X_r)                  │
  │  RMSNorm ──► head (9-way)   │   W_r2c      │  RMSNorm ──► run_head (9-bit set)   │
  └─────────────────────────────┘              └─────────────────────────────────────┘
           ▲                                                  ▲
           │ Local CE + KP feedback twins (B)                 │ Local 9-bit BCE + 1-hop KP (B_r2c)
           └────────── 100% @torch.no_grad() forward e-prop traces (no .backward(), no W^T) ──────────┘
```

---

## Headline Results (`data/bench_kakuro_2026.txt` — 600 Unseen Boards)

All checkpoints share the **exact same `279,334`-parameter architecture** (`1.09 MB` FP32) and identical `8,000`-board `5×5–8×8` training set. `bench_kakuro_2026.txt` contains `150` each of `6×6`, `7×7`, `8×8`, plus **`150` strict zero-shot `9×9` OOD** (`93 Easy / 416 Medium / 91 Non-AC-3 Hard`), measured uncontended in **native Rust AVX2+FMA (8 threads)**:

### 1. Apples-to-Apples: 100% Zero-Backprop vs. Exact 16-Step BPTT

| Mode (`bench_kakuro_2026.txt`, 600 Boards) | **100% ZeroBP (`v2_eprop_8k`)** | **ZeroBP + Online CLS (`online_c2_cls`, 38 unlabeled updates)** | **Exact 16-Step BPTT (`v2_bptt_8k`)** | ZeroBP / BPTT |
| :--- | :---: | :---: | :---: | :---: |
| Uses `.backward()` / `autograd`? | **No (`torch.no_grad()`)** | **No (`torch.no_grad()`)** | Yes (16-step BPTT) | — |
| Fixed-point stability `z_rms@48` | **`2.33`** *(zero drift to `K=64`)* | **`2.34`** | `3.10` *(dips `-0.3%` at fixed `K=64`)* | Tighter |
| **`1-Shot K=64 --early-exit`** | `70.7%` (`424/600`) [`9×9: 37.3%`] | **`71.5%` (`429/600`)** [`9×9: 40.7%`, `56.5 ms/b`] | **`78.0%`** (`468/600`) [`9×9: 49.3%`] | **`91.7%`** |
| **`Bifurcate(r=2, K=48+32)`** *(2-ply `B=2`)* | `78.0%` (`468/600`) [`9×9: 46.0%`] | **`78.8%` (`473/600`)** [`9×9: 51.3%`, `E_true: 77.9%`] | **`84.3%`** (`506/600`) [`9×9: 63.3%`] | **`93.5%`** |
| **`Iter(1cell, g=nu:0.10) K=16-EE`** | `81.0%` (`486/600`) [`9×9: 58.7%`] | **`81.3%` (`488/600`)** [`9×9: 60.7%`] | **`84.7%`** (`508/600`) [`9×9: 62.0%`] | **`96.0%`** |
| **`RevIter(g=nu, maxR=8, spk=0.0)`** | **`83.2%` (`499/600`)** [`6×6: 100%`] | `83.0%` (`498/600`) [`Hard: 58.2%`, `9×9: 63.3%`] | **`87.2%`** (`523/600`) [`9×9: 66.7%`] | **`95.4%`** |

*Note: Exact BPTT still wins raw offline accuracy (it is a time-traveling oracle with exact $W^\top$ across 16 spatial+temporal steps). Zero-Backprop retains **91.7%–96.0%** of BPTT while running `~1.3×` faster per training step, using $O(1)$ activation memory in `K`, keeping a tighter fixed point, and supporting true forward-only online learning.*

### 2. Label-Free Online Zero-Backprop RLVR (`600` Disjoint Unlabeled `9×9` Boards → `Bench600 K=64-EE`)

| Experiment (Zero Ground-Truth Labels, `@torch.no_grad()`) | Total (`600`) | In-Dist `6×6–8×8` (`450`) | Held-Out `9×9` (`150`) | Held-Out `9×9` Hard (`38`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v2_eprop_8k` *(BEFORE online)* | `70.7%` (`424`) | `81.8%` (`368`) | `37.3%` (`56`) | `13.2%` (`5`) | Baseline |
| Exp A: Pure On-Policy GRPO *(no KL)* | `54.5%` (`327`) | `66.7%` (`300`) | `18.0%` (`27`) | `7.9%` (`3`) | **Falsified** *(reward hacking)* |
| Exp B: Online S2→S1 *(cold-start AdamW `2.5e-4`)* | `65.7%` (`394`) | `77.8%` (`350`) | `29.3%` (`44`) | `13.2%` (`5`) | **Falsified** *(Step-1 shock)* |
| Exp C1: Warmup `4e-5` + L2 Anchor *(no replay)* | `68.5%` (`411`) | `79.6%` (`358`) | `35.3%` (`53`) | `18.4%` (`7`) | **Partial** *(`-2.2%` forgetting)* |
| **Exp C2: Online CLS (`S2→S1` + Label-Free Replay)** | **`71.7%` (`430`)** | **`81.8%` (`368`, `0.0%` loss)** | **`41.3%` (`62`, `+4.0%`)** | **`23.7%` (`9`, `+10.5%`)** | **PROVEN** *(`38` updates)* |

### 3. Extreme Zero-Shot OOD Stress Test (`data/bench_10x10_ood.txt` — 100 Unseen `10×10` Boards, `0 Easy / 60 Medium / 40 Hard`)

Two full grid sizes beyond `5×5–8×8` training (native Rust AVX2+FMA, 8 threads):

| Mode (`100` `10×10` OOD Boards: `60 M / 40 H`) | **100% ZeroBP (`v2_eprop_8k`)** | **ZeroBP + Online CLS (`online_c2_cls`, 38 unlabeled `9×9` updates)** | **Exact BPTT (`v2_bptt_8k`)** | ZeroBP / BPTT |
| :--- | :---: | :---: | :---: | :---: |
| Fixed `K=64 → K=96` *(no EE, 6× train depth)* | `20.0% → 21.0%` *(zero drift)* | `22.0% → 21.0%` (`79.9%c`) | `35.0% → 35.0%` | `62.9%` |
| **`1-Shot K=96 --early-exit`** | `25.0%` (`78.9%c`) | **`25.0%`** (`79.8%c`) | **`38.0%`** (`83.6%c`) | `65.8%` |
| **`Bifurcate(r=2, K=64+32)`** | **`41.0%`** (`E_true: 71.4%`) | `38.0%` (`82.0%c`) | **`54.0%`** (`M: 71.7%`) | `75.9%` |
| **`Iter(1cell, g=nu:0.10) K=16-EE`** | `43.0%` (`H: 20.0%`) | **`44.0%`** (**`H: 25.0%`** *beats BPTT!*) | `46.0%` (`H: 22.5%`) | **`95.7%`** |
| **`RevIter(g=nu, maxR=8, spk=0.0)`** | `48.0%` (`H: 25.0%`) | **`49.0%`** (`H: 27.5%`) | **`51.0%`** (`H: 30.0%`) | **`96.1%`** |

### 4. Honest Negative Results (What We Tested & Cleanly Falsified)

In the spirit of transparent science, we also ship every controlled ablation that **failed**:
* **Gated DeltaNet-2 (`arXiv:2605.22791v2`, `cell_type="gdn2"`, `run_gdn2_ablation.py`)**: Verified exact `K=1` ZeroBP math (`cos = +1.00000, 0.17°`), and confirmed within GDN-2 that decoupling reflection erase $b_t \in [0, 2]$ from bounded write $w_t \in [0, 1]$ stayed rock-stable (`z@48 = 1.46`) and beat `b_t ∈ [0, 1]` on every deep/hard metric (`Bench64: 36.0% vs 34.5%`, `Hard: 5.5% vs 2.2% [2.5×]`, `10×10: 2.0% vs 0.0%`). However, against our scalar-$\beta$ ZeroBP baseline (`38.0%` `Bench64`, `6.6%` `Hard`, `5.0%` `10×10`), expanding `2` scalar gates to `96` instantaneous-only channel gates lowered `K=8` `cell_mimo` alignment (`+0.906 → +0.696`), leaving clean `deltanet(beta_max=1.0)` undefeated for Zero-Backprop Kakuro.
* **Ordinal / Run-Sum Auxiliary Gradient (`arith_w=0.15`)**: Cut Sum-only Hard failures (`17.6% → 12.8%`), but continuous averaging softened discrete `AllDifferent` mass (`Bench48 -5.0%`, `9×9` collapsed `7.3% → 1.3%`).
* **2-Hop Cross-Run Laplacian (`cross_run=ON`)**: Beat baseline at training horizon `K=16` (`39.0%` vs `36.8%`), but stiffer 2-hop feedback hurt deep `K=48` extrapolation (`-4.7%`).
* **Hard-Only Recycling from Scratch (`hard_recycle=ON`)**: Starved early AC-3 convergence (`-7.4%`).
* **Soft-Energy Spike Uncommit (`spk=2.0`) & Multiplicative `sat` Commit Gating**: Triggered false uncommits (`-2.2%`) and failed causal `1cell` tests (`-0.9% / -2.0%`), whereas explicit Lagrange dual gating (`g=nu:0.10`) and algebraic contradiction uncommit (`spk=0.0`) held up cleanly.

Full logs, ablations, and failure autopsies are in [result_eprop.md](result_eprop.md) and [hypothesis.md](hypothesis.md).

---

## Quickstart

### 1. Verify 100% Zero-Backprop Math (`K=1` Exactness & `K=8` Local Weight Mirroring)
```bash
python verify_zerobp.py
```

### 2. Compile & Run the Zero-Crate Native Rust AVX2+FMA Engine
```bash
rustc -C opt-level=3 -C target-cpu=native -C lto=fat rust_kakuro/main.rs -o rust_kakuro/amadeus_kakuro

# 1-Shot K=64 --early-exit on 600 unseen boards (incl. 150 zero-shot 9x9 OOD)
./rust_kakuro/amadeus_kakuro --ckpt checkpoints/amadeus_lagrange_kakuro_online_c2_cls.safetensors \
    --bench data/bench_kakuro_2026.txt --steps 64 --early-exit --threads 8

# Contradiction-triggered B=2 neural bifurcation (r=2)
./rust_kakuro/amadeus_kakuro --ckpt checkpoints/amadeus_lagrange_kakuro_online_c2_cls.safetensors \
    --bench data/bench_kakuro_2026.txt --steps 48 --branch-steps 32 --bifurcate --bifurcate-rounds 2 --threads 8

# Launch the interactive Kakuro Game & Neural Brain Inspector (Steins;Gate Nixie Tube UI!)
./rust_kakuro/amadeus_kakuro --serve 8080 --ckpt-dir checkpoints --html game/index.html
# Then open http://127.0.0.1:8080 in your browser!

# Verify exact PyTorch <-> Rust FP32 parity (< 1e-5)
python verify_rust_parity.py --ckpt checkpoints/amadeus_lagrange_kakuro_v2_eprop_8k.safetensors --steps 48
```

### 3. Reproduce Training, BPTT Baseline, or Online CLS Learning
```bash
# Train 100% Zero-Backprop flagship from scratch (~1.8h on RTX 3060)
python train.py --train-file data/train_8k_5to8.txt --val-file data/val_400_5to8.txt \
    --ood-file data/bench_kakuro_2026.txt --virtual-mult 1 --batch-size 160 \
    --epochs 25 --steps 16 --recycle-max 16 --beta-max 1.0 --run-loss-weight 0.4 \
    --lr 1.8e-3 --tag v2_eprop_8k --probe-align

# Apples-to-apples Exact 16-Step BPTT baseline (~2.4h on RTX 3060)
python train_bptt.py --train-file data/train_8k_5to8.txt --val-file data/val_400_5to8.txt \
    --ood-file data/bench_kakuro_2026.txt --virtual-mult 1 --batch-size 160 \
    --epochs 25 --steps 16 --recycle-max 16 --lr 2.0e-3 --tag v2_bptt_8k

# Label-Free Online Zero-Backprop RLVR + Hippocampal Replay (CLS)
python online_rlvr_v2.py
```

---

## Repository Structure

* `model.py` — `AmadeusLagrangeKakuro` (`GatedDeltaNetMIMOCell`, Bipartite Variable–Factor Graph, explicit Lagrange dual `nu_r`, `@torch.no_grad()` Kolen-Pollack + Weight Mirroring + forward `e-prop` + `local_rlvr_grpo_update`).
* `kakuro_graph.py` & `kakuro_env.py` — Exact 512-subset `(L, T)` partition tables, dynamic remaining-partition masks, AC-3 difficulty tagging, exact $4\times$ Transpose + Digit-Complement symmetry augmentation, and board verifier.
* `train.py` & `train_bptt.py` — 100% Zero-Backprop trainer and apples-to-apples Exact BPTT reference trainer.
* `online_rlvr.py` & `online_rlvr_v2.py` — Label-free online Zero-Backprop RLVR experiments (GRPO, System 2 → System 1, and Complementary Learning Systems hippocampal replay).
* `verify_zerobp.py` & `verify_rust_parity.py` — Automated zero-autograd math checks and PyTorch ↔ Rust FP32 parity suite.
* `run_ablations.py`, `run_v3_ablations.py`, `run_gdn2_ablation.py`, `autopsy_failures.py`, `eval_kakuro.py` — Controlled ablation runners (incl. Gated DeltaNet-2 `H-KAKURO-8`) and failure diagnostics.
* `rust_kakuro/gen_kakuro.rs`, `rust_kakuro/main.rs`, & `rust_kakuro/game_server.rs` — Zero-crate multi-threaded unique Kakuro generator (`555 b/s`), AVX2+FMA inference engine (`--early-exit`, `--iter`, `--gate-mode`, `--reversible`, `--bifurcate`, `--autopsy`, `--parity`), and local HTTP game server (`--serve`, with Pure AC-3 & Exact MRV symbolic solvers).
* `game/index.html` — Interactive Kakuro Game & Neural Brain Inspector UI with **Steins;Gate Nixie Tube** SVG display mode, live `k = 1 → 48` attractor & Lagrange $\nu_r$ pressure scrubber, cell belief inspector, AC-3 purple-core visualizer, and parallel 5-solver comparison.
* `data/bench_10x10_ood.txt` — 100 unseen unique `10×10` Kakuro boards (`0 E / 60 M / 40 H`) for extreme zero-shot OOD evaluation.
* `checkpoints/` — Clean `1.09 MB` FP32 inference `.safetensors` (`v2_eprop_8k`, `v2_bptt_8k`, `online_c2_cls` — all KP feedback twins stripped).
* `result_eprop.md` & `hypothesis.md` — Complete experimental tables, epoch trajectories, ablations, and hypothesis log.
