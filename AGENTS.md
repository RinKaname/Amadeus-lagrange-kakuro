# AGENTS.md — Amadeus-Lagrange-Kakuro-eprop

> **Agent Memory & Living Context File**
> Maintain and update this file whenever architectural decisions are locked, experiments are run, hypotheses are tested/falsified, or new milestones/files are added.

---

## 1. Project Identity & Current Status

* **Project**: `Amadeus-Lagrange-Kakuro-eprop`
* **Phase**: **v2 Complete & Verified (100% Zero-Backprop vs. Exact BPTT + Native Rust AVX2+FMA)**
* **Goal**: Build, verify, and benchmark **Amadeus-Lagrange-Kakuro-eprop**: a 100% zero-backprop (`torch.no_grad()`), Bipartite Factor-Graph + Gated DeltaNet MIMO neural solver for Kakuro against exact BPTT and native Rust AVX2+FMA inference.
* **Key Docs**: See `result_eprop.md` (final v2 benchmark report) and `hypothesis.md` (formal hypotheses `H-KAKURO-1`..`H-KAKURO-5` and full experiment log).
* **Sibling Reference Lineage** (read-only inspiration, NOT copy-paste):
  * `../amadeus_sudoku_eprop/` — 100% Zero-Backprop v2 (`226,321` clean inference params, `82.2%` 1-shot zero-drift @ `K=64`, `90.0%` Iter-Commit on 600 unseen OOD Sudoku boards; `cos(B, W) = +0.983`).
  * `../amadeus_sudoku_bptt/` — Exact BPTT v2 reference (`96.0%` 1-shot w/ early-exit, `98.0%` Iter-Commit).
  * `../amadeus_sudoku/exp_hypothesis.md` — Established diagnostic findings (step-boundary `RMSNorm` eliminates exponential `z_rms` blowup; label smoothing fixes `e-prop` overconfidence; multi-hop graph credit is the main gap between 1-hop `e-prop` and BPTT on hard boards).

---

## 2. Non-Negotiable Lineage Invariants (`e-prop` Philosophy)

Unless explicitly overridden by the user, preserve the core principles established in `amadeus_sudoku_eprop`:
1. **100% Zero-Backprop training**: Strictly inside `@torch.no_grad()` — zero `loss.backward()`, zero `torch.autograd`, zero weight transport (`W^T` never read in feedback paths).
2. **True Kolen-Pollack (1994) feedback twins + Local Hebbian Weight Mirroring**: Every trainable linear weight `W` has an independently initialized feedback twin `B` updated with identical local outer-product rules (and periodic isotropic-noise weight mirroring), stripped cleanly on inference export.
3. **Forward-mode `e-prop` eligibility traces**: Temporal memory credit flows strictly forward in time through recurrent matrix/gate traces (no backward-in-time unrolling).
4. **Fixed-point stability at arbitrary test depth `K`**: Step-boundary `RMSNorm` (preventing exponential state norm explosion) + detached state recycling during training so inference scales monotonically to large `K` without drift.
5. **Clean inference export**: Strip all training-only feedback twins into lightweight FP32 `.safetensors` (suitable for future Rust AVX2+FMA parity engine if desired).

---

## 3. Domain Theory: Kakuro's Two Solving Regimes

Per the mathematical structure of Kakuro (ref: Wikipedia Kakuro solving techniques), solving decomposes into **two distinct computational mechanisms**:

1. **Combinatorial Technique (Discrete / Local Set Intersection)**
   * Each run of length $L \in [2..9]$ with target sum $T \in [3..45]$ allows only specific duplicate-free digit partitions from $\{1..9\}$ (e.g., $(L=2, T=3) \Rightarrow \{1, 2\}$, $(L=2, T=17) \Rightarrow \{8, 9\}$).
   * Intersecting horizontal and vertical candidate sets + enforcing `AllDifferent` resolves most cells locally.
   * **Computational form**: Discrete 9-way belief/occupancy propagation on a bipartite Variable ↔ Factor graph.

2. **Box Technique (Continuous / Regional Linear Conservation)**
   * Because addition is associative and commutative, summing clues of overlapping horizontal runs $\mathcal{H}$ and subtracting overlapping vertical runs $\mathcal{V}$ cancels interior cells and isolates protruding cell(s):
     $$\sum_{h \in \mathcal{H}} T_h - \sum_{v \in \mathcal{V}} T_v = \text{sum}(\mathcal{H} \setminus \mathcal{V}) - \text{sum}(\mathcal{V} \setminus \mathcal{H})$$
   * **Why naive 1-hop GNNs stall here**: Locally, every individual run inside a box still has multiple valid combinations, so purely local discrete set-intersection sees zero contradictions.
   * **Computational form**: Linear conservation / Gaussian elimination over cycles in the bipartite graph.

---

## 4. Core Architectural Concept ("Lagrange")

Why Kakuro cannot just be a flat cell-to-cell GNN like Sudoku:
* Sudoku's `AllDifferent` decomposes into pairwise binary edges ($x_i \neq x_j$) with fixed graph diameter 2.
* Kakuro's sum constraint ($\sum_{i \in r} x_i = T_r$) is a **true $L$-ary hyperedge**, breaks digit-permutation symmetry ($1 \not\leftrightarrow 9$), has dynamic per-board topology, and creates long corridors (diameter 6–12+).

**Proposed Architectural Direction (Bipartite Factor-Graph Amadeus-Lagrange):**
* **Two node types**:
  * **Variable nodes (White Cells)**: Carry digit belief probabilities $p_i \in \Delta^8$ + recurrent state / MIMO 2D working memory $H_{\text{cell}}$.
  * **Factor nodes (Horizontal & Vertical Runs)**: Carry clue $(T_r, L_r)$ + recurrent state / MIMO memory $H_{\text{run}}$ acting as **learned Lagrange multipliers / dual pressure accumulators**.
* **Dual-stream representation**:
  * **Discrete belief stream** (Combinatorial): 9-way probabilities, per-run digit occupancy (`AllDifferent`), sharpness.
  * **Continuous linear/dual stream** (Box): Expected digit values $\mu_i = \sum_{d=1}^9 d \cdot p_i(d)$, signed sum residuals, and persistent run-node dual pressures so overlapping H-runs and V-runs cancel interior forces and drain net mismatch ($\sum T_h - \sum T_v$) into protruding cells over recurrent steps $K$ (distributed ADMM / Kaczmarz-style relaxation).
* **Size & topology invariance**: Operating on Variable ↔ Run bipartite indices (scatter/gather, $O(M)$) removes dependence on fixed grid coordinates and enables zero-shot board-size generalization by scaling thinking steps $K$.

---

## 5. Key Research Risks & Hypotheses to Watch

1. **Multi-hop credit under 100% Zero-Backprop (`e-prop`)**:
   * In Sudoku, 1-hop local graph feedback lagged BPTT on Hard boards (`53.0%` vs `89.0%` 1-shot). Kakuro's higher graph diameter (6–12+) could amplify this.
   * *Key question*: Do recurrent **Factor/Run nodes** with forward `e-prop` eligibility traces (carrying persistent dual/Lagrange pressure across steps) bridge the multi-hop credit gap better than stateless message edges?
2. **Soft arithmetic vs. sharp combinatorial cliffs**:
   * Example: $(L=2, T=16)$ allows $\{7, 9\}$ and forbids $\{8, 8\}$ despite identical sum. Uniqueness and sum pressure must be tightly coupled without causing limit-cycle oscillation.
3. **Symmetry breaking**:
   * Symmetric cells (e.g., two cells in a $\{7, 9\}$ run before external disambiguation) can stall at `0.5 / 0.5`; MIMO Chrono multi-scale memory (fast local conflict slots + slow hypothesis slots) should help break and track branches.
4. **Benchmark design**:
   * Evaluating separately on **Combinatorial-solvable** vs. **Box-technique-required** Kakuro boards (and unseen larger board sizes) will directly test whether the "Lagrange" mechanism actually solves the Box regime!

---

## 6. Locked v1 Design Decisions & Remaining Open Items

- [x] **Inductive bias level**: Hybrid mathematical primitives + neural factor reasoning — explicit expected-sum residual $\mu_i$, exact peer `AllDifferent` occupancy (`run_occ - probs`), soft arithmetic digit affinity `aff_h/aff_v`, exact `(L, T)` partition affordance mask, and explicit damped Lagrange dual potential $\nu_r$.
- [x] **Box technique mechanism (v1)**: Emergent via recurrent Run-node dual states (`nu_r` + Run Gated-DeltaNet MIMO memory $H_r$) with direct Run digit-set supervision ($S_r^* \subseteq \{1..9\}$). Explicit 2D regional / Run-to-Run shortcut kept as fallback if `H-KAKURO-3` is falsified.
- [x] **Recurrent memory placement & SSM type**: **Gated DeltaNet MIMO** (`beta_max = 1.0`, L2-normalized keys, Chrono decay $\lambda_t$, exact $O(NRH)$ forward `e-prop` trace `e_X`) on **both Cells and Runs**, with `--cell-type ema` ablation switch (`H-KAKURO-4` / `H-KAKURO-4b`).
- [x] **Board sizes & batching**: Compact padded Bipartite Variable–Factor Graph (`M_max` cells, `R_max` runs, masked `Inc` incidence) — zero grid-coordinate embeddings, enabling arbitrary board sizes & zero-shot OOD size testing (`H-KAKURO-5`).
- [x] **Training & baselines**: 100% Zero-Backprop (`torch.no_grad()`, Kolen-Pollack + Weight Mirroring + forward `e-prop`) primary (`train.py`), plus read-only `--probe-align` diagnostic (`H-KAKURO-1`) and apples-to-apples Exact BPTT reference baseline (`train_bptt.py`).
- [x] **Data pipeline**: Fast multi-threaded Rust unique-solution Kakuro generator (`rust_kakuro/gen_kakuro.rs` → `555 b/s`) + Python exact verifier + AC-3 vs. Non-AC-3 difficulty tagging + exact 4× symmetry augmentation (Transpose H↔V + Digit Complement `d -> 10-d`).
- [x] **Rust AVX2+FMA Inference Engine**: Zero-crate native Rust engine (`rust_kakuro/main.rs` → `amadeus_kakuro.exe`) with exact PyTorch ↔ Rust FP32 parity (`max_abs_diff = 7.15e-6`), precomputed static `x_run`/`x_cell` projection, fused DeltaNet projection, 4-row unrolled AVX2 GEMV, bitmask `--early-exit`, and `--iter`.

---

## 7. Changelog (Agent Log)

* **2026-12-18 (Ideation)**: Created initial `AGENTS.md`. Captured `amadeus_sudoku_eprop` invariants, Combinatorial vs. Box analysis, and Bipartite Factor-Graph + Lagrange concept.
* **2026-12-18 (Implementation Start)**: User approved heterodox Gated-DeltaNet Bipartite Lagrange `e-prop` architecture. Created `hypothesis.md` (`H-KAKURO-1`..`H-KAKURO-5`) and locked v1 design decisions.
* **2026-12-18 (v1 Complete & Verified)**: Implemented `kakuro_graph.py`, `kakuro_env.py` (with fast uniqueness check + ambiguity-breaking mutation + 4x Transpose/Complement symmetry), `model.py` (`279,334` clean inference params, Bipartite Cell<->Run + Gated DeltaNet MIMO + explicit Lagrange dual `nu_r` + 100% Zero-Backprop KP + cuBLAS forward `e-prop` traces), `train.py`, `eval_kakuro.py`, and `verify_zerobp.py`.
  * `verify_zerobp.py` PASSED for both `deltanet` & `ema` (`K=1` `B=W` `cos=+0.99998`, `K=8` WM `cell_mimo=+0.906` vs EMA `+0.796`, `K=64` `z_rms=1.183`, export parity `diff=0.00e+00`).
  * 10-epoch smoke test (300 boards, 180 ZeroBP steps on RTX 3060) reached **81.7% Iter-Commit Val solved** (`90%` Easy, `81%` Medium, `25%` Non-AC-3 Hard), `41.7%` 1-shot @ `K=32`, and **33.3% Zero-Shot 7x7 OOD Iter-Commit solved** (`z@48 = 1.42`, `cos(B,W) = +0.988`). Saved `checkpoints/amadeus_lagrange_kakuro_deltanet.safetensors`.
* **2026-12-18 (Run 1 Controlled Ablations — `run_ablations.py`)**: Tested `EMA` (`H-KAKURO-4`), `NoRunLoss` (`H-KAKURO-2`), and `NoLagrange` (`H-KAKURO-3`) apples-to-apples against Baseline on identical cached dataset (`seed=42`, 180 ZeroBP steps).
  * **Lagrange `nu_r` CONFIRMED**: Removing `nu_r` dropped 1-shot `K=32` by `-15.0%` (`41.7% -> 26.7%`) and `K=48` cell by `-6.6%`.
  * **Run-Set Loss CONFIRMED**: Removing Run BCE dropped Medium Iter-Commit `-11%` (`81% -> 70%`) and `K=48` cell `-3.5%`.
  * **DeltaNet vs EMA SPLIT**: DeltaNet scaled monotonically with depth (`K=16->32`: `+13.4%` -> `41.7%`, `K=48` `81.3%` cell vs EMA `36.7%`/`78.6%`), while **EMA crushed Zero-Shot `7x7` OOD Iter-Commit at `60.0%` (`81.2%` cell, including 1/3 Hard `7x7`!)** vs DeltaNet's `33.3%`.
* **2026-12-19 (Run 1b — `H-KAKURO-4b`: `DeltaNet(beta_max=1.0)`)**: **CLEAR WINNER on in-distribution & depth scaling!** Capping `beta_max=1.0` strictly beat `DeltaNet(1.5)` on every metric and beat `EMA` on both `K=48` 1-shot (**`45.0%`** vs `35.0%`, `+10.0%`!) and `Iter-Commit` (**`85.0%`** vs `80.0%`, `93%` E / `85%` M / `25%` H). Promoted `beta_max=1.0` and `conf_threshold=0.90` as new defaults; proceeding to Option 2 scaled training (`5x5,6x6,7x7` -> unseen `8x8` OOD).
* **2026-12-19 (Run 2 — Scaled 100% Zero-Backprop Benchmark `scale_v1_deltanet_b10`)**: Trained `279,334`-param `DeltaNet(beta_max=1.0)` for 25 epochs (700 ZeroBP steps, `1,200` train boards `5x5-7x7` x3 live 4x symmetry).
  * **Val (150 unseen `5x5-7x7` boards)**: Strictly monotonic 1-shot `K=16: 64.0% -> K=32: 70.7% -> K=48: 72.7%` (`86.8%` cell, `z@48=1.77`); `Iter1: 80.0%` (`98%` Easy, `70%` Medium, `40%` Non-AC-3 Hard).
  * **Zero-Shot OOD `8x8` (45 unseen boards — 35 M, 10 H, 0 E)**: Strictly monotonic 1-shot `K=16: 17.8% -> K=32: 22.2% -> K=48: 24.4%` (`77.8%` cell, `z@48=1.72`); **`Iter1: 53.3%` (`84.0%` cell — `51%` Medium, `60%` [6/10] Non-AC-3 Hard!)**.
  * All 5 hypotheses (`H-KAKURO-1`..`H-KAKURO-5`) CONFIRMED. Saved `checkpoints/amadeus_lagrange_kakuro_scale_v1_deltanet_b10.safetensors`. Loss still descending at 700 steps (plenty of headroom for longer training / `rust_kakuro` engine).
* **2026-12-19 (Steps 1–3 & 6 — Rust Generator, `8k` Dataset, Run 3 `v2_eprop_8k`, & Rust AVX2 Parity Engine)**:
  * Built zero-crate multi-threaded `rust_kakuro/gen_kakuro.rs` (`555.6 b/s`) and generated 100% unique-solution datasets: `data/train_8k_5to8.txt` (`8,000` boards `5x5-8x8`), `data/val_400_5to8.txt` (`400` unseen `5x5-8x8`), and fixed unseen benchmark `data/bench_kakuro_2026.txt` (`600` boards: `150` each of `6x6, 7x7, 8x8` + `150` strict zero-shot `9x9` OOD; `93 E / 416 M / 91 H`).
  * Built zero-crate `rust_kakuro/main.rs` (`amadeus_kakuro.exe`, AVX2+FMA) and verified exact PyTorch ↔ Rust FP32 parity (`K=16: max_diff=4.89e-6`, `K=48: max_diff=7.15e-6`, `argmax_match=True`). Optimized with 4-row unrolled AVX2 GEMV, precomputed static `x_run`/`x_cell` projections, and fused DeltaNet projections.
  * Completed **Run 3 (`v2_eprop_8k`)**: 100% Zero-Backprop on `8,000` boards (`25` epochs, `1,250` steps, `B=160`, `K=16`, `recycle=16`, `~4.5s/step` on RTX 3060). Saved `checkpoints/amadeus_lagrange_kakuro_v2_eprop_8k.safetensors` (`279,334` clean params, `1.09 MB` FP32).
    * `cos(B,W) = +0.988`; `ZeroBP vs 16-step BPTT` peaked at **`+0.588 (54.0°)`** (`run_mimo: +0.726`).
    * **Val (`400` unseen `5x5-8x8`)**: `K=16: 74.8%` → `K=48: 83.0%` → **`K=64-EE: 85.0% (94.2%c)`** | **`Iter1: 89.2%`** (`E: 100% | M: 86% | H: 70%`).
    * **`bench_kakuro_2026.txt` (`600` unseen boards)**: `K=64 --early-exit`: **`424/600 (70.7%, 88.2%c, avgK=28.2)`** (`6x6: 94.0% | 7x7: 78.0% | 8x8: 73.3% | 9x9 OOD: 37.3%`); `Iter(batch, 0.90)`: **`456/600 (76.0%)`**; **`Iter(1cell)`**: **`485/600 (80.8%, 90.5%c)`** (`6x6: 99.3% | 7x7: 90.7% | 8x8: 80.7% | 9x9 OOD: 52.7%` | `E: 100.0% | M: 82.7% | H: 52.7%`).
  * **Step 5 Failure Autopsy (`v2_eprop_8k` on all 91 Hard Non-AC-3 boards in `bench_kakuro_2026.txt`)**:
    * Hard 1-Shot `K=48-EE`: **`35/91 (38.5%)`** — In-dist `6x6-8x8`: **`30/53 (56.6%)`** (`6x6: 8/9 = 88.9% | 7x7: 6/18 = 33.3% | 8x8: 16/26 = 61.5%`); Zero-Shot `9x9` OOD Hard: `5/38 (13.2%)` (`58.9%` of all Hard failures are unseen `9x9` OOD).
    * Hard `Iter1 K=16`: **`51/91 (56.0%)`** (beats `Iter1 K=24` `52.7%` because `K=16` matches the training horizon for sharper commit calibration).
    * Failure error profile (`56` failed Hard boards): **Sum-only (Box/Linear) `15 (26.8%)`**, **Dup-only (`AllDiff`) `6 (10.7%)`**, **Both `35 (62.5%)`**; avg `sum_errs=2.86`, `dup_errs=1.59`, median wrong cells = `8`.
    * Iter-Commit 1st-error calibration (`40` failed): median confidence **`0.921`** (`p25=0.895, p75=0.948`) at median step `8` (overconfident branch commitment on coupled Box/symmetric pockets).
  * **Step 4–7 Completed (`v2_bptt_8k` Exact BPTT Reference, Side-by-Side Hard/Box Autopsy, Uncontended Rust AVX2+FMA Benchmarks, & `result_eprop.md`)**:
    * Trained apples-to-apples Exact 16-step BPTT (`checkpoints/amadeus_lagrange_kakuro_v2_bptt_8k.safetensors`, `2h25m`, identical `279,334` params & `8k` dataset). Rust FP32 parity passed on both checkpoints (`ZeroBP: 2.62e-6`, `BPTT: 2.86e-6`, `argmax_match=True`).
    * **Uncontended 8T Rust AVX2+FMA (`bench_kakuro_2026.txt`, 600 unseen boards incl. 150 zero-shot `9x9`)**:
      * `1-Shot K=64` (fixed, no EE): ZeroBP **`68.8%`** (strictly monotonic, `z@48=2.33`) vs BPTT `76.7%` (dipped `-0.3%` from `K=48`'s `77.0%`, `z@48=3.10`).
      * **`1-Shot K=64 --early-exit`**: ZeroBP **`70.7% (424/600)` @ `84.84 ms/b`** vs BPTT **`78.0% (468/600)` @ `91.08 ms/b`** (**`90.6%` retention** — beating `amadeus_sudoku_eprop`'s `85.6%`!).
      * `Iter(batch, 0.90) K=24-EE`: ZeroBP **`76.0% (456/600)`** vs BPTT **`79.5% (477/600)`** (**`95.6%` retention**).
      * **`Iter(1cell) K=24-EE`**: ZeroBP **`80.8% (485/600)`** (`In-Dist 6x6-8x8: 90.2%`, `6x6: 99.3%`, `9x9 OOD: 52.7%`) vs BPTT **`85.5% (513/600)`** (`In-Dist: 93.1%`, `6x6: 99.3%`, `9x9 OOD: 62.7%`) (**`94.5%` overall / `96.9%` in-distribution retention!**).
    * **Step 5 Autopsy Verdict**: ZeroBP ties BPTT on `6x6` Hard (`88.9%`) and tracks within 1 board on `8x8` Hard (`61.5%` vs `65.4%`). Both share the exact same Box failure profile (`26.8%` vs `31.6%` pure sum-only errors, `0.921` vs `0.951` median confidence on 1st wrong commit). Main gap is long-diameter zero-shot `9x9` Hard (`13.2%` vs `39.5%`).
    * **Future v3 Direction** (if pursuing further gains): Train on `5x5-9x9` (`24k` boards) + add a lightweight 2-hop Run-to-Run overlap message for direct Box-cycle cancellation $\sum T_h - \sum T_v$.
    * Finalized `result_eprop.md`, `hypothesis.md`, and `AGENTS.md`. All 5 hypotheses (`H-KAKURO-1`..`H-KAKURO-5`) CONFIRMED.
* **2026-12-19 (Zero-Retrain Inference Proof/Falsification Audit on `v2_eprop_8k` & `v2_bptt_8k` via `rust_kakuro/main.rs`)**:
  * **Idea #5 (`--bifurcate`, `K=48+32`, 1-ply & 2-ply `B=2`) — STRONGLY PROVEN**: ZeroBP `70.7% -> 76.2% (r=1) -> 78.0% (r=2, Hard +12.0%, matches BPTT 1-Shot!)`, `truth_in_top2=69.9%`, **`energy_picks_true=73.4%`**; BPTT `78.0% -> 82.5% (r=1, 62.1 ms/b) -> 84.3% (r=2, 83.4 ms/b, 9x9 OOD 63.3%)`, **`energy_picks_true=78.7%`**.
  * **Idea #2a (`--gate-mode nu|err|sat`) — SPLIT VERDICT**: `g=nu:0.10` (`|nu_h|+|nu_v|`) **PROVEN causally** on BOTH `batch` (`ZeroBP +2.3% -> 78.3%`, `BPTT +2.8% -> 82.3%`) AND `1cell` (`ZeroBP 80.7% -> 81.0%` with **`9x9` OOD `52.0% -> 58.7% (+6.7%)`**; `BPTT 84.0% -> 84.7%`, both using fewer steps!). Multiplicative `g=sat:0.25` **FALSIFIED on `1cell`** (`-0.9%` / `-2.0%`, proving its `batch` gain was a batch-size shrink artifact).
  * **Idea #2b (`--reversible --max-uncommits 8`) — SPLIT VERDICT**: Algebraic contradiction uncommit (`spk=0.0`) **PROVEN** (`ZeroBP 80.7% -> 83.2% [499/600], 6x6: 100.0%, 9x9 OOD: 61.3%, 1.42 rev/b, 228 ms/b`; `BPTT 84.0% -> 87.2% [523/600], 9x9 OOD: 66.7%, 1.11 rev/b, 168 ms/b`). Soft-energy spike uncommit (`spk=2.0`) **FALSIFIED** (`-2.2%` / `-2.4%` vs `spk=0.0` due to false uncommits from transient tension after valid commits).
* **2026-12-19 (v3 Controlled Training Ablations — `run_v3_ablations.py`, Ideas #1, #3, #4 on `2,400` boards, `300` ZeroBP steps)**:
  * `verify_zerobp.py` PASSED for `deltanet+cross_run+arith` (`K=1` exact `cos=+0.99998`, `K=8` pure WM jumped `+0.734 -> +0.775`, `run_mimo +0.601 -> +0.720`).
  * **Empirical Ablation Verdict (all 3 beaten by clean `v2` base at `Bench600 K=48-EE = 37.7%`, `Val400 = 52.2%`, `Hard = 6.6%`)**:
    * **Idea #1 (`arith_w=0.15`) — FALSIFIED**: Cut `SumOnly/FailH` (`17.6% -> 12.8%`), but continuous-average hedging hurt `Bench48-EE` (`32.7%`, `-5.0%`) and collapsed `9x9 OOD` (`7.3% -> 1.3%`).
    * **Idea #3 (`cross_run=ON`) — SPLIT / FALSIFIED AT DEPTH**: Strictly beat baseline at training horizon `K=16` (`Val@16: 39.0%` vs `36.8%`, lowest loss `0.7415`), but stiffer 2-hop coupling degraded `K=48` extrapolation (`Bench48-EE: 33.0%`, `-4.7%`).
    * **Idea #4 (`hard_recycle=ON` from Ep 1) — FALSIFIED from scratch**: Starved early AC-3 convergence (`C: 0.812` vs `0.749`, `Val@16: 33.5%`, `Bench48-EE: 30.3%`, `-7.4%`).
  * **Decision**: Kept clean `v2_eprop_8k` as the undefeated 100% Zero-Backprop architecture (skipped wasted 8k retrain on regressed variants). Updated `result_eprop.md` and `hypothesis.md`.
* **2026-12-20 (Online Zero-Backprop RLVR + Complementary Learning Systems Proof — `online_rlvr.py` & `online_rlvr_v2.py`)**:
  * Generated `600` fresh disjoint `9x9` boards (`data/online_9x9_stream.txt`, `0` overlap with `bench_kakuro_2026.txt`), physically stripped all ground-truth solutions to zeros, and tested 4 pure `@torch.no_grad()` verifier-only online learners starting from `v2_eprop_8k`:
    * *Exp A (Pure GRPO-eprop, `local_rlvr_grpo_update`)*: Falsified (`70.7% -> 54.5%` via partial-reward hacking without KL anchor).
    * *Exp B (Online S2->S1, cold-start AdamW `lr=2.5e-4`)*: Falsified (`70.7% -> 65.7%`, Step-1 cold-start shock crashed Q1 `37.2% -> 18.1%` before recovering to `41.2%` on Q3).
    * *Exp C1 (Warmup `4e-5` + L2 anchor, no replay)*: Partial (`9x9` Hard `13.2% -> 18.4%`, but `InDist 6-8` still forgot `-2.2%` -> `79.6%`).
    * **Exp C2 (`online_c2_cls` — Online S2->S1 + Label-Free Hippocampal Replay / CLS)**: **STRONGLY PROVEN!** After only `38` ZeroBP online updates (`cos(B,W)=+0.988`, `z@48=2.34`, ZERO ground-truth labels):
      * GPU `Bench600 K=64-EE`: **`70.7% -> 71.7% (430/600)`**, **`InDist 6-8: 81.8% -> 81.8% (368/450 = 0.0% forgetting!)`**, **`9x9 OOD: 37.3% -> 41.3% (+4.0%)`**, **`9x9 Hard: 13.2% -> 23.7% (+10.5%, nearly 2x!)`**.
      * Rust AVX2+FMA 8T: `K=64-EE` **`71.5% (429/600, 9x9 40.7%, 7x7 81.3%) @ 56.5 ms/b`**, `Bifurcate(r=2)` **`78.8% (473/600, 9x9 51.3%, energy_picks_true 77.9%)`** (beating BPTT 1-Shot `78.0%`!), `Iter(1cell, g=nu)` **`81.3% (9x9 60.7%)`**, `RevIter` **`83.0% (Hard 58.2%, 9x9 63.3%)`**.
      * Saved `checkpoints/amadeus_lagrange_kakuro_online_c2_cls.safetensors`. Updated `result_eprop.md` and `hypothesis.md`.
* **2026-12-20 (Open-Source Release + Extreme Zero-Shot `10x10` OOD Stress Test)**:
  * Published repo (`27` clean files, SHA-256 git object format) to `https://github.com/RinKaname/Amadeus-lagrange-kakuro.git` (`297ad94`).
  * Generated `100` unique `10x10` OOD boards (`data/bench_10x10_ood.txt`: `0 Easy / 60 Medium / 40 Hard`, 2 full grid sizes beyond `5x5-8x8` training) and ran 3-way native Rust AVX2+FMA benchmark (8T):
    * `v2_eprop_8k`: `K=64/96` `20%->21%` (zero drift at 6x train depth), `K=96-EE` `25.0%`, `Bifurcate(r=2)` **`41.0%` (`E_true=71.4%`)**, `Iter(1cell, g=nu)` `43.0%`, `RevIter` `48.0%`.
    * `online_c2_cls` (ZeroBP + 38 unlabeled `9x9` CLS updates): **Confirmed forward transfer to unseen `10x10`!** `K=64` `22.0%` (`+2%`), `K=64-EE` `25.0%` (`80.0%c`), `Iter(1cell, g=nu)` **`44.0%` (`82.7%c`, `Hard 25.0%` — beating BPTT's `22.5%`!)**, `RevIter` **`49.0%` (`96.1%` of BPTT's `51.0%`!)**.
    * `v2_bptt_8k`: `K=96-EE` `38.0%`, **`Bifurcate(r=2)` `54.0%` (`71.7%` M, `27.5%` H — beats both `Iter1` `46%` and `RevIter` `51%`!)**, `RevIter` `51.0%`.
  * Built zero-crate pure-Rust HTTP game server (`rust_kakuro/game_server.rs`, invoked via `amadeus_kakuro.exe --serve 8080`) + dark-mode interactive Kakuro & Neural Brain Inspector UI (`game/index.html`) with live 2D diagonal clue generation (`5x5-10x10`), resident 3-model switching (`online_c2_cls`, `v2_eprop_8k`, `v2_bptt_8k`), Lagrange-gated hints, `k=1..48` live attractor & `nu_r` pressure overlay, and 1-click solver comparison.
* **2026-12-21 (Interactive Game Upgrades + H-KAKURO-8 Gated DeltaNet-2 Ablation)**:
  * Added zero-dependency symbolic Kakuro solvers to `rust_kakuro/game_server.rs` (`POST /api/algo`: Pure Combinatorial GAC `ac3` + Exact MRV Oracle `mrv`, compiled to `rust_kakuro/amadeus_kakuro_game.exe`), parallel live-streaming 5-row `Compare All` table, and a Steins;Gate Divergence Meter **Nixie Tube** SVG theme (`Nixie Tube: ON / OFF` toggle in `game/index.html`).
  * Implemented exact Zero-Backprop **Gated DeltaNet-2** (`arXiv:2605.22791v2`, `cell_type="gdn2"` with decoupled channel-wise erase `b_t in [0, beta_max/R]` and bounded write `w_t in [0, 1/R]`) in `model.py`, verified exact `K=1` gradient math (`cos=+1.00000, 0.17 deg`) in `verify_zerobp.py`, and ran controlled 300-step ZeroBP ablation (`run_gdn2_ablation.py`, `2,400` boards, `seed=42`):
    * `v3_abl_base (deltanet b=1.0, 279k)`: `Val16=37.2% | Val48=52.2% | Bench64=38.0% | Hard=6.6% | 9x9=8.0% | 10x10=5.0% | z@48=1.50 | K=8 cell_mimo=+0.906`
    * `gdn2_b10 (285k)`: `Val16=37.2% | Val48=50.2% | Bench64=34.5% | Hard=2.2% | 9x9=8.0% | 10x10=0.0% | z@48=1.46 | K=8 cell_mimo=+0.701`
    * `gdn2_b20 (285k, full Ep20)`: `Val16=36.5% | Val48=51.2% | Bench64=36.0% | Hard=5.5% | 9x9=8.0% | 10x10=2.0% | z@48=1.46 | K=8 cell_mimo=+0.696`
  * **Verdict**: Confirmed exact ZeroBP math (**H8a**) and confirmed within GDN-2 that bounding `w_t in [0,1]` makes `b_t in [0,2]` both rock-stable (`z@48=1.46`) and superior to `gdn2_b10` (`Bench64 +1.5%`, `Hard 5.5% vs 2.2%`, `10x10 2.0% vs 0.0%`), while falsifying **H8b/H8c** vs. `v3_abl_base` on Kakuro ZeroBP (96 instantaneous-only channel gates diluted `K=8 cell_mimo` alignment from `+0.906 -> +0.696`). Clean `v2` `deltanet(beta_max=1.0)` remains our undefeated Zero-Backprop Kakuro backbone.
* **2026-12-22 (Pure-Rust AVX2 GDN-2 Inference + Pure-Rust Zero-Backprop Live Web Learning)**:
  * Added native 4-row AVX2+FMA `88xH` fused GDN-2 support to `rust_kakuro/main.rs` (`gdn2_b20` `K=48` Rust<->PyTorch FP32 parity: `max_abs_diff = 2.921e-6, argmax_match = True`).
  * Built `rust_kakuro/eprop_train.rs` — a 100% zero-crate pure-Rust Zero-Backprop (`e-prop` + Kolen-Pollack + local Hebbian Weight Mirroring + 4x symmetry + Hippocampal Replay CLS + L2-anchored AdamW + FP32 `.safetensors` writer) live online learner. Verified exact `K=1` (`B=W`) gradient parity across all `279,334` params against PyTorch (`Global cos = +1.000000`, **`max_abs_diff = 1.565e-7`**!).
  * Wired live learning endpoints (`/api/learn`, `/api/live_status`, `/api/save_live`, `/api/reset_live`) + `amadeus_live` (`RwLock`-hot-swappable model slot alongside `online_c2_cls`, `v2_eprop_8k`, `v2_bptt_8k`, `gdn2_b10`, `gdn2_b20`) into `rust_kakuro/game_server.rs` and `game/index.html`, compiled to `rust_kakuro/amadeus_kakuro_live.exe`, and passed live end-to-end tests.
  * **Validation Catch & Discipline Rule**: Validating `amadeus_live` v1 (14 boards / 140 steps) on untouched `Bench600` (`71.5% -> 54.8%`) and `10x10` (`25% -> 10%`) caught single-board overfitting from 4 spec violations (`10` steps/board, weak `1e-4` L2 anchor, noisy `0.952` startup WM, shallow `0..4` recycle). Created authoritative spec `model.md` documenting all 9 model/solver variants, exact tensor schemas, ZeroBP equations, proven Online CLS (`Exp C2`) invariants, and the mandatory `amadeus_live` v2 contract (ALWAYS consult & update `model.md` before coding any model/training changes!).
  * **Verified `amadeus_live` v2 (`rust_kakuro/amadeus_kakuro_live_v2.exe`)**: Verified exact multi-step `K=8, recycle=4` Rust<->PyTorch gradient parity (`cos=+1.000000, max_diff=2.89e-8` across all 53 tensors), implemented batch-scaled `model.md` Sec 6.2 (`B=10` with `80%` replay, `peak_lr=1.2e-5`, `anchor_lambda=0.05`, `clip=0.5`, `recycle in [4..12]`, startup `n_noise=512 -> cos=0.9870`, frozen 30-board Canary auto-rollback), and passed a 15-board live `10x10` stress test: `Bench600 InDist 6-8 = 368/450 (81.8% -> 81.8%, 0.0% forgetting!)`, `Bench600 Bifurcate = 473/600 (78.8%, exact tie!)`, `10x10 Bifurcate = 37/100 (H: 20.0%)`.
  * **H-KAKURO-9 (`TT-eprop` — True Learning During Inference, ZERO Labels, ZERO MRV, `0.0%` Forgetting) — STRONGLY PROVEN**:
    * Specified in `model.md` Sec. 9, verified exact analytical unsupervised Kakuro constraint energy `K=1 (B=W)` parity in `test_tt_eprop.py` (`head/cell_mimo/cell_msg = +1.00000`, `Pure E_run = +1.000000 [9.31e-10]`), and implemented in native zero-crate AVX2+FMA Rust (`rust_kakuro/eprop_train.rs::solve_tt_eprop` + `--bench-tt-eprop`).
    * **Full 700-Board Compute-Matched Audit (`online_c2_cls`, pure local WM `cos(B,W)=+0.9871`, `K_total=48+10x8=128`, 12T)**:
      * `Bench600` (`600` boards): `Control Frozen K=128 = 437/600 (72.8%, 17/180)` vs **`TT-eprop MIMO+Head (lr=3e-3, cont) = 446/600 (74.3%, 26/180 rescued = +53% more rescues!, E: 0.1748 -> 0.0198)`**.
      * `10x10 OOD` (`100` boards): `Control Frozen K=128 = 26/100 (26.0%, 3/77)` vs **`TT-eprop MIMO+Head (lr=3e-3, cont) = 35/100 (35.0%, 12/77 rescued = 4.0x control!, +9.0% absolute!, E: 0.1683 -> 0.0206)`** — matching Exact BPTT's fixed `K=64/96` `35.0%` on `10x10` with zero backprop, zero labels, and `0.0%` forgetting!
    * Wired `TT-eprop (Learn@Infer)` directly into `rust_kakuro/game_server.rs` (`POST /api/solve` `mode="tt_eprop"`) and the Nixie Tube UI (`game/index.html`, button + `Compare All` column).
  * **H-KAKURO-10 (User-Proposed Neuro-Symbolic Verify-and-Repair: `1-Shot -> Rule-Check Erase -> Retry`) — STRONGLY PROVEN**:
    * Specified in `model.md` Sec. 10 & `hypothesis.md`, implemented in `rust_kakuro/main.rs::solve_board_repair` (`--repair --repair-rounds R --repair-conf C --repair-widen`, 100% pure rule checker — NEVER reads `b.sol` and NEVER writes digits algorithmically!).
    * **Full 700-Board Audit (`12T` Native Rust AVX2+FMA)**:
      * `R=4 (widen)`: `online_c2_cls` `75.8% (455/600)` / `10x10 34%`; `v2_bptt_8k` `81.8% (491/600)` / `10x10 45%`.
      * **`Tabu Repair R=10` (fixed ping-pong bug via persistent `(fixed, forbidden)` Tabu memory + rotating low-trust drop — NEW RECORDS!)**:
        * `online_c2_cls` (ZeroBP): **`82.2% (493/600, +10.7% over 1-Shot, Hard 61.5% [56/91], 9x9 60.0%, 37.6 ms/b — beats Iter(1cell) 81.3% & B=2 78.8%!)`** and **`45.0% (45/100, +20 boards!, Hard 27.5%)`** on `10x10 OOD`!
        * `v2_bptt_8k` (BPTT): **`85.0% (510/600, Hard 67.0% [61/91], 9x9 61.3%, 28.4 ms/b)`** and **`50.0% (50/100, M 60.0%, H 35.0%)`** on `10x10 OOD`!
      * Wired `Erase & Retry (10 Tries)` into `rust_kakuro/game_server.rs` + `game/index.html` (`rust_kakuro/amadeus_kakuro_repair_v2.exe`), plus 1-click `Remove Wrong Cells` (with batch `Ctrl+Z` undo) inside Algorithmic Solvers & Debugger.
  * **Pure-Rust WebAssembly SIMD128 Static Demo (`vercel_demo/`)**:
    * Added `#[cfg(target_arch = "wasm32")]` WASM SIMD128 (`f32x4`) support + `rust_kakuro/wasm_api.rs` and compiled `vercel_demo/amadeus_kakuro.wasm` (`771 KB`, zero external crates). Verified in Node.js v24 (`online_c2_cls` loads in `4.7 ms`, solves `7x7` in `15.5 ms`, all modes incl. `Erase & Retry` & `TT-eprop` working).
    * Bundled `vercel_demo/` (`index.html`, `worker.js`, `vercel.json`, `amadeus_kakuro.wasm`, 4 flagship `.safetensors` models = ~5.2 MB total) and created public Vercel project `amadeus-lagrange-kakuro` (`prj_mTwsjKtTGywlCjMT88D2zhdlJRBq`, `rootDirectory: "vercel_demo"`, `ssoProtection: off`).
* **Hardware Note**: User's GPU is **NVIDIA GeForce RTX 3060 Laptop GPU (`RTX 3060M`, 6 GB VRAM)** — always refer to it accurately as RTX 3060M (6 GB).
