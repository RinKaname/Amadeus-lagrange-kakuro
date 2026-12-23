# `model.md` — Authoritative Model & Learning Specification (`Amadeus-Lagrange-Kakuro`)

> **Rule of Discipline**: No code changes to training, online learning, or Rust kernels should diverge from this specification. Any new model variant, gate change, or online learning rule must be specified here **first**, verified against its parity gate, and validated on untouched benchmarks (`bench_kakuro_2026.txt` + `bench_10x10_ood.txt`).

---

## 1. Model Family Registry

| Model ID | Backbone Cell | Clean Params (FP32) | `beta_max` | Learning Algorithm | Status & Role |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`v2_eprop_8k`** | `deltanet` | `279,334` (`1.09 MB`) | `1.0` | Offline 100% ZeroBP `e-prop` (`8k` boards `5×5–8×8`, `1,250` steps) | **Flagship Offline Zero-Backprop** (`Bench600`: `70.7%` 1-shot / `83.2%` RevIter) |
| **`online_c2_cls`** | `deltanet` | `279,334` (`1.09 MB`) | `1.0` | `v2_eprop_8k` + **38 label-free Online ZeroBP CLS updates** (`600` unlabeled `9×9`) | **Flagship Online ZeroBP** (`Bench600`: `71.5%` / `78.8%` B=2; **`0.0%` forgetting**; `9×9 Hard +10.5%`; `10×10` positive transfer) |
| **`v2_bptt_8k`** | `deltanet` | `279,334` (`1.09 MB`) | `1.0` | Offline Exact 16-Step BPTT (`8k` boards `5×5–8×8`, `1,250` steps) | **Exact BPTT Upper-Bound Reference** (`Bench600`: `78.0%` 1-shot / `87.2%` RevIter; `10×10` B=2: `54.0%`) |
| **`gdn2_b10`** | `gdn2` | `285,154` (`1.12 MB`) | `1.0` | Offline 100% ZeroBP `e-prop` (`2.4k` abl, `300` steps) | **GDN-2 Contractive Ablation** (`arXiv:2605.22791v2`, `b∈[0,1/R], w∈[0,1/R]`) |
| **`gdn2_b20`** | `gdn2` | `285,154` (`1.12 MB`) | `2.0` | Offline 100% ZeroBP `e-prop` (`2.4k` abl, `300` steps) | **GDN-2 Reflection Ablation** (`b∈[0,2/R], w∈[0,1/R]`; rock-stable `z@48=1.46`, `2.5×` Hard vs `gdn2_b10`) |
| **`ema`** *(abl)* | `ema` | `278,860` (`1.09 MB`) | — | Offline 100% ZeroBP `e-prop` (`300`-board abl) | **Convex EMA Baseline** (no delta erase rule) |
| **`amadeus_live`** | `deltanet` | `279,334` (`1.09 MB`) | `1.0` | Pure-Rust ZeroBP Online CLS (`eprop_train.rs`, initialized from `online_c2_cls`) | **Interactive Live Web Learner** *(v1 regressed `-16.7%` due to spec violations; v2 spec defined in Section 6 below)* |
| **`Algo: Pure AC-3`** | Symbolic | `0` | — | Pure Combinatorial Generalized Arc Consistency (zero backtracking) | **Non-Neural Combinatorial Baseline** (exposes exact Non-AC-3 / Box cores) |
| **`Algo: Exact MRV`** | Symbolic | `0` | — | Exact Minimum-Remaining-Values backtracking + `(L, T)` bitmask GAC | **Non-Neural Symbolic Oracle** (`100%` exact solver & move checker) |

---

## 2. Core Architecture (`AmadeusLagrangeKakuro`)

### 2.1 Graph Topology (Grid-Size & Coordinate Invariant)
A Kakuro board of arbitrary size ($5\times 5$ through $13\times 13+$) is represented strictly as a **bipartite variable–factor graph** with **zero grid-coordinate embeddings**:
* **Variable Nodes (White Cells)**: $i \in \{0 \dots M-1\}$, each belonging to exactly one horizontal run $h(i) \in \{0 \dots R-1\}$ and one vertical run $v(i) \in \{0 \dots R-1\}$.
* **Factor Nodes (H & V Runs, weight-shared)**: $r \in \{0 \dots R-1\}$, each with target sum $T_r \in [3..45]$ and length $L_r \in [2..9]$.
* **Incidence Matrix**: $\text{Inc} \in \{0, 1\}^{R \times M}$ where $\text{Inc}_{r, i} = 1 \iff h(i) = r \lor v(i) = r$, with row-normalized mean aggregator $\text{Inc}_{\text{mean}}[r, i] = \text{Inc}_{r, i} / L_r$. All message passing is strictly $O(M)$.

### 2.2 Global Dimensions & Constants
```text
Hc (hidden_dim) = 128      Hr (run_dim)  = 64       msg_dim = 32
N  (n_state)    = 8        P  (p_head)   = 8        Rank R  = 2
NR = N * R      = 16       PR = P * R    = 16       NP      = 64
RMS_EPS = 1.1920929e-7 (f32::EPSILON)     KEY_EPS = 1e-6
```

### 2.3 Static Node Encodings (Precomputed Once per Board)
Using exact 512-subset `(L, T)` partition tables (`union_legal(L, T) ∈ {0, 1}^9`):

1. **Factor (Run) Static Input** ($r \in \{0..R-1\}$):
   * `run_sc_in[r]` $\in \mathbb{R}^{12}$: $\bigl[T_r/45,\; L_r/9,\; T_r/(9 L_r),\; \text{run\_legal}_r(1..9)\bigr]$
   * $x_{\text{run}}[r] = E_{\text{target}}[T_r] + E_{\text{len}}[L_r] + \text{Linear}_{12 \to 64}(\text{run\_sc\_in}[r]) \in \mathbb{R}^{64}$
   * Initial run digit-set belief: $\text{rset}_r^{(0)} = \text{run\_legal}_r \cdot \min\bigl(1,\; L_r / \max(1, \sum \text{run\_legal}_r)\bigr) \in [0, 1]^9$.
2. **Variable (Cell) Static Input** ($i \in \{0..M-1\}$, given optional fixed digit $f_i \in \{0..9\}$):
   * Dynamic legal mask `cell_legal[i]` $\in \{0, 1\}^9$ = intersection of remaining-partition allowed digits for $h(i)$ and $v(i)$ (or one-hot $f_i$ if fixed).
   * `cell_sc_in[i]` $\in \mathbb{R}^{15}$: $\bigl[\text{cell\_legal}_i(1..9),\; T_{h(i)}/45,\; L_{h(i)}/9,\; T_{v(i)}/45,\; L_{v(i)}/9,\; \text{cnt}_i/9,\; \mathbb{I}[\text{cnt}_i = 1]\bigr]$
   * $x_{\text{cell}}[i] = E_{\text{digit}}[f_i] + \text{Linear}_{15 \to 128}(\text{cell\_sc\_in}[i]) \in \mathbb{R}^{128}$
   * Initial cell belief $p_i^{(0)}$: one-hot $f_i$ if fixed, else uniform over `cell_legal[i]`.

### 2.4 Dual-Stream Combinatorial + Lagrange Signals (Step $k$)
Given current cell beliefs $p_i \in \Delta^8$:
* **Expected Value**: $\mu_i = \sum_{d=1}^9 d \cdot p_i(d) \in [1, 9]$.
* **Run Aggregations** ($O(M)$ via $\text{Inc}$):
  * $\text{occ}_r = \sum_{i \in r} p_i \in \mathbb{R}^9$ (AllDifferent occupancy), $\quad \text{dup}_r = \sum_{d=1}^9 \max(0, \text{occ}_{r,d} - 1)$
  * $S_r = \sum_{i \in r} \mu_i$, $\quad \text{raw\_err}_r = S_r - T_r$, $\quad \text{err}_r = \text{raw\_err}_r / 9$, $\quad \text{err\_pc}_r = \text{raw\_err}_r / L_r$
  * **Explicit Damped Lagrange Dual Multiplier** (Box linear conservation):
    $$\nu_r^{(k)} = \operatorname{clip}\bigl(0.85\,\nu_r^{(k-1)} + 0.30\,\text{err\_pc}_r,\; -4.0,\; 4.0\bigr)$$
  * **Run Satisfaction**: $\text{sat}_r = \exp\bigl(-(|\text{raw\_err}_r| + 2\,\text{dup}_r)\bigr) \in (0, 1]$
* **Peer-Excluded Cell Signals** (for both $r \in \{h(i), v(i)\}$):
  * $\text{occ}_{i,r}^{\text{peer}} = (\text{occ}_r - p_i) / 3 \in \mathbb{R}^9$
  * $\text{req}_{i,r} = T_r - (S_r - \mu_i)$, $\quad \text{aff}_{i,r}(d) = \exp\bigl(-\tfrac{1}{2}((d - \text{req}_{i,r})/1.5)^2\bigr)$ for $d = 1..9$

### 2.5 Recurrent Step Loop ($k = 1 \dots K$)
State initialization: $z_r^{(0)} = x_{\text{run}}$, $z_c^{(0)} = x_{\text{cell}}$, $H_r^{(0)} = 0 \in \mathbb{R}^{R \times 8 \times 8}$, $H_c^{(0)} = 0 \in \mathbb{R}^{M \times 8 \times 8}$, $\nu_r^{(0)} = 0$.

1. **Step-Boundary RMSNorms**:
   $$\hat{z}_c = \text{RMSNorm}_{\text{c\_msg}}(z_c), \qquad \hat{z}_r = \text{RMSNorm}_{\text{r\_msg}}(z_r)$$
2. **Factor (Run) Update** (`run_msg_in_dim = 192`):
   * $m_{c \to r} = \text{Inc}_{\text{mean}} (W_{c2r} \hat{z}_c) \in \mathbb{R}^{R \times 32}$
   * `run_feat` (`192` dims):
     * `[0..64]`: $x_{\text{run}}$, `[64..128]`: $\hat{z}_r$, `[128..160]`: $m_{c \to r}$, `[160..169]`: $\text{occ}_r/3$, `[169..178]`: $\text{run\_legal}_r$, `[178..187]`: $\text{rset}_r$, `[187]`: $\text{err}_r$, `[188]`: $\text{err\_pc}_r$, `[189]`: $\text{dup}_r$, `[190]`: $\nu_r$, `[191]`: $\text{sat}_r$.
   * $u_r = \hat{z}_r + \text{MLP}_{192 \to 128 \to 64}^{\text{SiLU}}(\text{run\_feat})$
   * $(z_r, H_r) = \text{RunMIMO}(u_r, H_r)$
   * $\tilde{z}_r = \text{RMSNorm}_{\text{r\_out}}(z_r)$, $\quad \ell_{\text{run}} = \text{Linear}_{64 \to 9}(\tilde{z}_r)$, $\quad \text{rset}_r = \sigma(\ell_{\text{run}})$
3. **Variable (Cell) Update** (`cell_msg_in_dim = 391`):
   * $r_{\text{msg}} = W_{r2c} \tilde{z}_r \in \mathbb{R}^{R \times 32}$; gather $m_h = r_{\text{msg}}[h(i)],\; m_v = r_{\text{msg}}[v(i)]$.
   * `cell_feat` (`391` dims):
     * `[0..128]`: $x_{\text{cell}}$, `[128..256]`: $\hat{z}_c$, `[256..288]`: $m_h$, `[288..320]`: $m_v$, `[320..329]`: $\text{occ}_{h}^{\text{peer}}$, `[329..338]`: $\text{occ}_{v}^{\text{peer}}$, `[338..347]`: $\text{aff}_h$, `[347..356]`: $\text{aff}_v$, `[356..365]`: $\text{rset}_h$, `[365..374]`: $\text{rset}_v$, `[374..383]`: $p_i$, `[383..391]`: $[\text{req}_h/9, \text{req}_v/9, \nu_h, \nu_v, \text{err}_h, \text{err}_v, \text{sat}_h, \text{sat}_v]$.
   * $u_c = \hat{z}_c + \text{MLP}_{391 \to 256 \to 128}^{\text{SiLU}}(\text{cell\_feat})$
   * $(z_c, H_c) = \text{CellMIMO}(u_c, H_c)$
   * $\ell_{\text{cell}} = \text{Linear}_{128 \to 9}(\text{RMSNorm}_{\text{c\_out}}(z_c))$, $\quad p_i = \text{fixed\_onehot}_i$ if $f_i > 0$ else $\operatorname{softmax}(\ell_{\text{cell}})$.

---

## 3. Recurrent MIMO Memory Cell Variants (`GatedDeltaNetMIMOCell`)

Common pre/post shell for hidden dim $H \in \{64, 128\}$, matrix state $H_{\text{mem}} \in \mathbb{R}^{N \times P}$ ($8 \times 8$):
1. $x_n = \text{RMSNorm}_1(u_{\text{in}})$
2. Projections: $B_{\text{raw}} \in \mathbb{R}^{N \times R}$, $C_t \in \mathbb{R}^{N \times R}$, $X_t \in \mathbb{R}^{P \times R}$, $\lambda_n = \sigma(W_\lambda x_n + b_\lambda) \in (0, 1)^N$ (Chrono-initialized $\tau \in [1.5, 16]$).
3. **Memory Update** (3 variants):
   * **Variant A — `deltanet` (Flagship)**:
     $$B_t = \text{L2Norm}_N(B_{\text{raw}}), \quad \tilde\beta_t = \frac{\beta_{\max}}{R}\sigma(W_\beta x_n + b_\beta) \in \bigl(0, \tfrac{\beta_{\max}}{R}\bigr)^R$$
     $$\tilde{H} = \operatorname{diag}(\lambda_n) H_{\text{prev}}, \qquad H_{\text{new}} = \tilde{H} + (B_t \operatorname{diag}(\tilde\beta_t))(X_t - \tilde{H}^\top B_t)^\top$$
     * Production setting: **`beta_max = 1.0`** (strictly contractive $\rho(T_t) < 1$, zero drift to $K=96$).
   * **Variant B — `gdn2` (Gated DeltaNet-2, `arXiv:2605.22791v2`)**:
     $$b_t = \frac{\beta_{\max}}{R}\sigma(W_b x_n + b_b) \in \bigl(0, \tfrac{\beta_{\max}}{R}\bigr)^{N \times R}, \qquad w_t = \frac{1}{R}\sigma(W_w x_n + b_w) \in \bigl(0, \tfrac{1}{R}\bigr)^{P \times R}$$
     $$E_t = b_t \odot B_t, \quad Z_t = w_t \odot X_t, \qquad H_{\text{new}} = \tilde{H} + B_t(Z_t - \tilde{H}^\top E_t)^\top$$
     * Decouples erase (`beta_max = 1.0` or `2.0` for reflection eigenvalues) from bounded write (`w_max = 1.0`).
     * Rust inference packs `[W_B(16), W_C(16), W_X(16), W_lam(8), W_b(16), W_w(16)]` into an `88 × H` 4-row AVX2 GEMV.
   * **Variant C — `ema` (Ablation Baseline)**:
     $$H_{\text{new}} = \operatorname{diag}(\lambda_n) H_{\text{prev}} + \operatorname{diag}(1 - \lambda_n)(B_{\text{raw}} X_t^\top)$$
4. **Readout + Residual FFN**:
   $$Y_t = H_{\text{new}}^\top C_t \in \mathbb{R}^{P \times R}, \quad y = u_{\text{in}} + W_{\text{out}}\operatorname{vec}(Y_t), \quad z_{\text{out}} = y + \text{MLP}_{H \to 2H \to H}^{\text{SiLU}}(\text{RMSNorm}_2(y))$$
   Residual output matrices (`W_out`, `mlp.2`) are initialized scaled by $1/\sqrt{4} = 0.5$.

---

## 4. Exact 100% Zero-Backprop Learning Law (`e-prop` + Kolen-Pollack)

**Hard Invariants**:
1. **Zero Autograd**: Entire forward + update executes strictly without `.backward()` or computation graphs (`@torch.no_grad()` in Python; native Rust loops in `eprop_train.rs`).
2. **Zero Weight Transport**: Feedback paths NEVER read $W^\top$. Every matrix $W$ in the feedback chain has an independently initialized twin $B$ (`23` twins total, stripped on `.safetensors` export).
3. **Local Weight Mirroring (Akrout et al., 2019)**: Before training (30 pulses, `n_noise = 512`, `eta = 0.2`) and every 5 steps (`n_noise = 256`, `eta = 0.1`):
   $$\xi \sim \mathcal{N}(0, I), \quad y = W\xi, \quad B \leftarrow (1 - \eta)B + \eta\,\frac{y\xi^\top}{n_{\text{noise}}}$$
   maintaining $\cos(B, W) \ge +0.985$. Both $W$ and $B$ receive the identical local Hebbian update $\Delta W$, with KP decay `kp_wd = 0.01` on $B$.
4. **Exact Forward-Mode `e-prop` Eligibility Traces ($O(NRH)$)**:
   * For `deltanet`: $B_{\text{sc}} = B_t \operatorname{diag}(\tilde\beta_t)$, transition $T_t(Z) = (I - B_{\text{sc}} B_t^\top)\operatorname{diag}(\lambda_n) Z$:
     $$e_{X, t} = T_t(e_{X, t-1}) + B_{\text{sc}} \otimes x_n \in \mathbb{R}^{N \times R \times H}$$
     $$\bar{\beta}_t = \operatorname{diag}(\lambda_n)\bar{\beta}_{t-1} + \operatorname{diag}(\lambda_n(1 - \lambda_n)) H_{\text{prev}} \in \mathbb{R}^{N \times P}$$
     $$\Delta W_X = \sum_{\text{nodes}} L_H^\top e_{X, t}, \qquad L_\lambda = \sum_p L_{\tilde{H}, :, p} \odot \bar{\beta}_{t, :, p}$$
   * For `gdn2`: $e_{X, \text{carried}} = (I - B_t E_t^\top)\operatorname{diag}(\lambda_n) e_{X, t-1}$, $e_{X, t} = e_{X, \text{carried}} + B_t \otimes x_n$, with exact step-$t$ write sensitivity + retention-weighted $\bar{w}$ historical trace (exact at $K=1, 2$).
5. **Local Supervision & Step Weighting** ($k = 0 \dots K-1$, linear ramp $w_k = \frac{(k+1)/K}{\sum_j (j+1)/K}$):
   * **Cell 9-way CE** (`label_smoothing = 0.05`, normalized by active cell count $M$): $e_{\text{cell}} = \frac{w_k}{M}(p - y_{\text{target}})$.
   * **Run 9-bit Digit-Set BCE** (`run_loss_weight = 0.4`, normalized by $9R$): $e_{\text{run}} = \frac{0.4\,w_k}{9R}(\text{rset} - r_{\text{target}})$.
   * **1-Hop Cell $\to$ Run KP Feedback**: $L_{\text{rmsg}}[r] = \sum_{i: h(i)=r} L_{m_h}[i] + \sum_{i: v(i)=r} L_{m_v}[i]$, projected via $B_{r2c}$ (zero $W_{r2c}^\top$).
   * **State Recycling**: Before the $K=16$ supervised steps, run $K_{\text{rec}}$ warmup steps without gradient updates to enforce deep fixed-point attraction.

---

## 5. Offline Training Contracts (`v2_eprop_8k` & `v2_bptt_8k`)

* **Dataset**: `data/train_8k_5to8.txt` (`8,000` unique `5×5–8×8` boards; `2,694 E / 4,605 M / 701 H`), live exact `4×` symmetry augmentation (Transpose $h \leftrightarrow v$ + Digit Complement $d \mapsto 10-d, T_r \mapsto 10 L_r - T_r$) + random node ID permutation.
* **Schedule**: `25` epochs (`1,250` steps), `batch_size = 160`, `K = 16`, `recycle ∈ [4..16]` (`p = 0.5`), AdamW (`lr = 1.8e-3` ZeroBP / `2.0e-3` BPTT, cosine decay to `2%`, 1-epoch warmup, `wd = 1e-4`, `kp_wd = 0.01`, `clip_grad_norm = 1.0`).

---

## 6. Online Zero-Backprop CLS Contract (`online_c2_cls` & Target Spec for `amadeus_live` v2)

### 6.1 Proven Reference Spec (`online_rlvr_v2.py` — `online_c2_cls`, `0.0%` Forgetting)
| Parameter | Proven `online_c2_cls` Value | Why Mandatory |
| :--- | :---: | :--- |
| **Startup Weight Mirroring** | `30` pulses, `n_noise = 512`, `eta = 0.2` → **`cos(B, W) ≥ 0.985`** | `n_noise = 128` (`0.952`, `17.9°` error) injects directional bias on early online steps |
| **Steps per Single Board** | **`1` update per multi-board batch** (never `10×` on 1 board!) | Repeating 1 board `10×` carves narrow memorization basins and destroys global attractors (`-16.7%` in v1!) |
| **Mini-Batch Composition** | **≥ 50% diverse `5×5–8×8` Hippocampal Replay** + multiple distinct new boards (`≤ 2` symmetries of the newest board per step) | Prevents single-board gradient domination & preserves `6×6–8×8` fixed points |
| **Learning Rate + Warmup** | **`peak_lr = 4e-5`**, linear warmup over **`6` updates** | Eliminates cold-start AdamW shock |
| **Synaptic L2 Anchor** | **Gradient-level**: `g += anchor_lambda * (w - w_0)` with **`anchor_lambda = 0.01`** BEFORE clipping | Multiplying `anchor_lam = 1e-4` by `lr` gave `8e-9` (zero anchoring!) in v1 |
| **Gradient Clip** | **`max_norm = 0.5`** | Caps noisy small-batch online spikes |
| **State Recycling** | **Random `recycle ∈ [4..16]`** on every online update | Preserves deep `K = 48–96` fixed-point stability (v1's `0..4` collapsed `K=64→96` scaling!) |
| **Maintenance Mirroring** | Every `5` updates: `n_noise = 256, eta = 0.1` | Keeps `cos(B, W) ≥ 0.985` indefinitely |

### 6.2 Mandatory Live Web Spec for `amadeus_live` v2 (Batch-Size-Scaled Online CLS)
Because live web CPU updates use a smaller batch (`B = 10` vs. `B = 64` in GPU `online_c2_cls`) and may receive high-loss MRV-distilled `10×10` targets outside System-1's current basin, `amadeus_live` v2 enforces strict batch-scaled stability parameters:
1. **Batch Composition (`B = 10`, `80%` Hippocampal Replay)**:
   * `1` symmetry view of the newly learned board (`10%`) + up to `1` prior user board (`10%`) + **`8` diverse `5×5–8×8` Hippocampal Replay boards (`80%`)** — ensuring high-surprise `10×10` MRV targets never exceed `20%` of the gradient.
   * Default `1` step per board (hard cap `3` steps).
2. **Batch-Scaled Optimizer & Strong Homeostasis**:
   * **`peak_lr = 1.2e-5`** (scaled down `~3.3×` from GPU `B=64`'s `4e-5` to match `B=10` variance), 6-step linear warmup.
   * **Gradient-level Synaptic L2 Anchor**: **`anchor_lambda = 0.05`** before `clip_grad_norm = 0.5`.
   * **Deep State Recycling**: random `recycle ∈ [4..12]` every step.
   * **Exact Multi-Step Parity Gate**: Verified `K = 8, recycle = 4` Rust ↔ PyTorch gradient parity **`cos = +1.000000`, `max_diff = 2.89e-8`** across all `53` tensors (`279,334` params).
3. **Built-In Held-Out Canary Validation Gate (`30` Unseen Boards) + Auto-Rollback**:
   * Frozen, never-trained-on Canary set: **`20` unseen `6×6–8×8`** (`5%` granularity) + **`10` unseen `9×9` OOD**.
   * **Auto-Rollback Guardrail**: automatically rolls back the step if `canary_in < canary_in_base` (any drop on `6–8`!) OR `canary_ood + 1 < canary_ood_base`.
4. **Explicit Teacher Provenance**:
   * UI tags every update as **`[User/S2 solved]`** vs. **`[MRV teacher]`**.

---

## 7. Inference Modes & Symbolic Baselines

1. **`1-Shot K=64 --early-exit`**: Run up to `K=64` recurrent steps from blank board; stop immediately at the first step `k` passing exact `verify_board` bitmask check (zero sum & duplicate errors).
2. **`Bifurcate(r=2, K=48+32)`**: Run `K=48` 1-shot; if stalled, select the highest-entropy cell inside the most-violated run, fork into `B=2` parallel neural branches on its top-1 and top-2 digits, roll out `32` steps, and select the branch with lower continuous violation energy (`sum_err + 2*dup`). Repeat up to `r=2` rounds.
3. **`Iter(1cell, g=nu:0.10) K=16-EE`**: Iterative dynamic commit (`(L, T) → (L-1, T-d)` recomputing exact remaining partitions). Commit score penalizes local Lagrange pressure:
   $$\text{score}_i = p_i^{\max} - 0.10\,(|\nu_{h(i)}| + |\nu_{v(i)}|)$$
4. **`RevIter(g=nu, maxR=8, spk=0.0)`**: Same as `Iter(1cell, g=nu:0.10)`, plus exact algebraic contradiction detection (empty remaining partition mask) that uncommits the last locked cell and bans its failed digit (up to `8` reversals).
5. **`Algo: Pure AC-3`**: Iterative exact `(L, T)` subset Generalized Arc Consistency across runs until fixed point (0 search, ~0.2 ms). Stalled cells are the exact Non-AC-3 / Box core.
6. **`Algo: Exact MRV`**: Minimum-Remaining-Values backtracking over `(L, T)` bitmask domains (~0.2–1 ms, `100%` exact).

---

## 8. `.safetensors` Schema & Mandatory Verification Parity Gates

### 8.1 Export Contract
* **Format**: Standard `.safetensors` (`u64_le` header byte length + 8-byte-aligned UTF-8 JSON header + raw `F32` little-endian tensor payloads).
* **KP Stripping**: All `23` training-only Kolen-Pollack feedback twins (`B_*`) MUST be stripped on export.
* **Exact Tensor Keys (`53` tensors for `deltanet`, `279,334` floats = `1,121,800` bytes; `55` tensors for `gdn2`, `285,154` floats = `1,145,560` bytes)**:
  * Embeddings & static projections: `run_target_emb.weight [46,64]`, `run_len_emb.weight [10,64]`, `run_scalar_proj.{weight [64,12], bias [64]}`, `digit_emb.weight [10,128]`, `cell_feat_proj.{weight [128,15], bias [128]}`
  * Boundary norms & bipartite projections: `norm_{c_msg,c_out}.weight [128]`, `norm_{r_msg,r_out}.weight [64]`, `W_c2r.weight [32,128]`, `W_r2c.weight [32,64]`
  * Message MLPs & heads: `run_msg_mlp.{0 [128,192], 2 [64,128]}`, `cell_msg_mlp.{0 [256,391], 2 [128,256]}`, `run_head [9,64]`, `head [9,128]`
  * MIMO blocks (`{run_mimo, cell_mimo}`, $H \in \{64, 128\}$): `{norm, norm_ly2} [H]`, `W_B [16,H]`, `W_C [16,H]`, `W_X [16,H]`, `W_lambda.{weight [8,H], bias [8]}`, (`deltanet`: `W_beta.{weight [2,H], bias [2]}` | `gdn2`: `W_b.{weight [16,H], bias [16]}`, `W_w.{weight [16,H], bias [16]}`), `W_out [H,16]`, `mlp.{0 [2H,H], 2 [H,2H]}`.

### 8.2 Mandatory Verification Gates (Must Pass Before Any Release or Benchmark)
1. **Zero-Autograd Isolation (`verify_zerobp.py`)**: All `.grad` tensors must have `grad_fn is None` even when called inside `torch.enable_grad()`.
2. **Python `K=1` Exact Gradient Parity (`B=W`)**: `Global cos > 0.9999` (`deltanet`: `+0.99998`, `gdn2`: `+1.00000`).
3. **PyTorch ↔ Rust Inference Parity (`--parity`, `K=48`)**: `max_abs_diff < 1e-5`, `argmax_match == True` (`v2_eprop_8k`: `2.62e-6`, `v2_bptt_8k`: `2.86e-6`, `gdn2_b20`: `2.92e-6`).
4. **Rust ↔ PyTorch `K=1` Training Gradient Parity (`--verify-train`, `B=W`)**: `Global cos > 0.9999`, `max_abs_diff < 1e-5` (verified: `+1.000000`, `1.565e-7`).
5. **Untouched Benchmark Gate (Online Learning)**: Any online learner MUST hold `InDist 6×6–8×8` forgetting $\le 0.5\%$ on `data/bench_kakuro_2026.txt` while improving or maintaining `9×9` / `10×10` OOD.

---

## 9. Learning During Inference: Zero-Backprop Test-Time Synaptic Plasticity (`TT-eprop` / `H-KAKURO-9`)

> **Core Distinction**: Unlike `POST /api/learn` (which is offline supervised fine-tuning requiring a known answer), **`TT-eprop`** adapts synaptic weights **during inference itself** on a single unseen puzzle with **ZERO ground-truth labels, ZERO MRV, ZERO `.backward()`, and ZERO catastrophic forgetting**.

### 9.1 Label-Free Unsupervised Kakuro Constraint Energy $\mathcal{E}(q, \text{rset})$
At inference step $k$, let $q_i = \operatorname{softmax}(\ell_i / \tau) \in \Delta^8$ (temperature $\tau \ge 1.0$ prevents vanishing softmax Jacobians on stalled overconfident wrong cells) and $\mu_i = \sum_{d=1}^9 d \cdot q_{i, d}$:
1. **Sum-Conservation Energy (Box)**:
   $$\mathcal{E}_{\text{sum}} = \frac{1}{2}\sum_{r=1}^R \left(\frac{\sum_{i \in r}\mu_i - T_r}{L_r}\right)^2, \qquad g_{\mu, i} = \frac{\text{err}_{h(i)}}{L_{h(i)}^2} + \frac{\text{err}_{v(i)}}{L_{v(i)}^2}$$
2. **AllDifferent Collision Energy (Combinatorial)**:
   $$\mathcal{E}_{\text{dup}} = \frac{1}{2}\sum_{r=1}^R \sum_{d=1}^9 \max(0, \text{occ}_{r, d} - 1)^2, \qquad g^{\text{dup}}_{i, d} = \max(0, \text{occ}_{h(i), d} - 1) + \max(0, \text{occ}_{v(i), d} - 1)$$
3. **Illegal `(L, T)` Partition Mask Energy** (derived purely from puzzle clues, zero labels):
   $$\mathcal{E}_{\text{illeg}} = \sum_{i=1}^M \sum_{d=1}^9 (1 - m_{i, d})\, q_{i, d}, \qquad g^{\text{illeg}}_{i, d} = 1 - m_{i, d}$$
4. **Analytical Local Cell-Logit Learning Signal** ($\tau$-scaled exact softmax Jacobian):
   $$g^{\text{prob}}_{i, d} = \alpha_{\text{dup}} g^{\text{dup}}_{i, d} + \alpha_{\text{illeg}} g^{\text{illeg}}_{i, d}$$
   $$e^{\text{cell}}_{i, d} = \frac{1}{\tau M}\left[\alpha_{\text{sum}} g_{\mu, i} q_{i, d}(d - \mu_i) + q_{i, d}\Bigl(g^{\text{prob}}_{i, d} - \sum_{d'} q_{i, d'} g^{\text{prob}}_{i, d'}\Bigr)\right]$$
5. **Analytical Local Run-Logit Consistency Signal** (run digit-set matches cell occupancy & run length $L_r$):
   $$e^{\text{run}}_{r, d} = \frac{\alpha_{\text{run}}}{9 R}\left[(\text{rset}_{r, d} - \min(1, \text{occ}_{r, d})) + \frac{\sum_{d'} \text{rset}_{r, d'} - L_r}{L_r^2}\right] \text{rset}_{r, d}(1 - \text{rset}_{r, d})$$

### 9.2 Fast-Weight Inference Loop (Zero Forgetting by Construction)
1. **Base Pass (`K_base = 48`)**: Run frozen $W_{\text{slow}}$ with exact `verify_board` early-exit. If solved, stop immediately (zero overhead on easy/medium boards).
2. **Test-Time Plasticity (`R_tta` bursts × `K_burst` steps, stalled boards only)**:
   * Initialize per-puzzle temporary fast weights $W_{\text{fast}} \leftarrow W_{\text{slow}}$ (never mutates $W_{\text{slow}}$!).
   * Keep KP twins $B$ aligned locally via Weight Mirroring ($\cos(B, W_{\text{slow}}) \ge 0.985$).
   * Each burst: roll forward `K_burst` steps with live forward `e-prop` traces (`e_X`, `beta_bar`) under $W_{\text{fast}}$ (checking `verify_board` on sharp $\arg\max(\ell_i)$ at every step `k`!), compute exact unsupervised $(e^{\text{cell}}, e^{\text{run}})$, accumulate local ZeroBP gradients via `local_kp_update`, and apply a tethered fast-weight step:
     $$W_{\text{fast}} \leftarrow W_{\text{fast}} - \eta_{\text{fast}}\,\text{Opt}\bigl(\nabla_{\text{eprop}}\mathcal{E} + \lambda_{\text{el}}(W_{\text{fast}} - W_{\text{slow}})\bigr)$$
3. **Mandatory Scientific Control**: `TT-eprop` (`K_base + R_tta * K_burst` total steps) MUST beat the **compute-matched frozen baseline** (`1-Shot K = K_base + R_tta * K_burst`, $\eta_{\text{fast}} = 0$) on untouched `bench_kakuro_2026.txt` and `bench_10x10_ood.txt`!

### 9.3 Verified Production Configuration (`H-KAKURO-9` Winner — `TT-eprop MIMO+Head`)
* **Fast-Weight Plasticity Scope**: Adapt ONLY the recurrent memory & readout synapses (`cell_mimo`, `run_mimo`, `head`, `run_head`) while freezing static input/graph encoders (`run_target_emb`, `run_len_emb`, `run_scalar_proj`, `digit_emb`, `cell_feat_proj`, `cell_msg_mlp`, `run_msg_mlp`, `W_c2r`, `W_r2c`). This preserves the learned Kakuro geometry while letting temporary fast weights reshape the attractor basin directly on the stalled puzzle.
* **Hyperparameters**: `K_base = 48`, `R_tta = 10`, `K_burst = 8` (`K_total = 128`), `eta_fast = 3e-3` (per-puzzle Adam), `tau = 1.5`, `alpha_sum = 1.0`, `alpha_dup = 2.0`, `alpha_illeg = 1.0`, `alpha_run = 0.25`, `elastic_lam = 0.05`, `reset_between_bursts = false` (continuous recurrent state & live `e-prop` traces).
* **Verified 700-Board Audit (`online_c2_cls`, pure local WM `cos(B,W) = +0.9871`, 12T Native Rust AVX2+FMA, ZERO labels, ZERO MRV, `0.0%` forgetting)**:
  * **Untouched `bench_kakuro_2026.txt` (`600` boards)**: `Control Frozen K=128 = 437/600 (72.8%, 17/180 rescued)` → **`TT-eprop MIMO+Head = 446/600 (74.3%, 26/180 rescued — +53% more rescues!, E: 0.1748 → 0.0198)`**.
  * **Untouched `bench_10x10_ood.txt` (`100` `10×10` OOD boards)**: `Control Frozen K=128 = 26/100 (26.0%, 3/77 rescued)` → **`TT-eprop MIMO+Head = 35/100 (35.0%, 12/77 rescued — 4.0× control!, +9.0% absolute!, E: 0.1683 → 0.0206)`** — matching Exact BPTT's `35.0%` fixed `K=64/96` on `10×10` with zero backprop, zero labels, and zero forgetting!

---

## 10. Neuro-Symbolic Verify-and-Repair (`H-KAKURO-10`)

> **Core Principle**: Pure **Rule-Checker Eraser + Neural Re-Solve** — the symbolic verifier NEVER writes a single digit and NEVER accesses ground-truth labels (`b.sol`). It only checks Kakuro rules after a complete neural 1-shot pass, erases invalid moves, and lets the neural model re-solve from the remaining valid digits.

### 10.1 Algorithm (`solve_board_repair`, Max Rounds $R_{\max} \in \{2, 3, 4\}$)
Initialize `fixed = [0; M]`. For round $t = 1 \dots R_{\max}$:
1. **Neural 1-Shot Proposal**: Compute dynamic `(L, T)` legal masks from `fixed` and run `forward_board_ext(w, b, fixed, cleg, K_round, early_exit=true)` → full candidate board $\hat y \in \{1..9\}^M$ and cell confidences $p_i = \max_d \operatorname{softmax}(\ell_i)_d$.
2. **Exact Symbolic Verification**: If `verify_board(y_hat, b)` is `true` → **SOLVED!** Return immediately.
3. **Rule-Based Erasure (Zero Labels, Zero Symbolic Solving)**:
   * Mark each run $r \in \{1..R\}$ as `run_ok[r] = true` iff $\sum_{i \in r} \hat y_i = T_r$ **AND** all digits $\{\hat y_i : i \in r\}$ are distinct.
   * For every cell $i$:
     * **Keep** `next_fixed[i] = y_hat[i]` iff `run_ok[h(i)] && run_ok[v(i)]` (and optionally $p_i \ge c_{\text{keep}}$).
     * **Erase** `next_fixed[i] = 0` for every cell touching ANY violated run.
   * **Tabu Repeat-Loop Digit-Ban + Rotating Widen (Pure Rules Only, `R_max = 10`)**: Track every visited `(fixed, forbidden)` state pair (`seen_pairs`) and a persistent per-cell `forbidden` digit bitmask (fed through `compute_dynamic_legal_forbid`). Never wipe `forbidden` on widen unless a hard contradiction (`contra == true`) forces erasing a false kept loop. When `(next_fixed, forbidden)` repeats a seen pair, first add a persistent ban on the lowest-confidence erased cell's failed digit (`last_preds[i]`); if still seen or contradicted, rotate a progressive Tabu drop over the lowest-confidence / highest-Lagrange-pressure kept cells so no two tries ever ping-pong between the same pair of states.
4. Set `fixed = next_fixed` and repeat.

### 10.2 Scientific Evaluation Contract & Verified 700-Board Results (`12T` Native Rust AVX2+FMA)
* **Strict Zero-Leakage**: `b.sol` is NEVER read inside `solve_board_repair`; the rule checker ONLY erases violated runs (never writes a single digit).
* **Verified Winner**: `Tabu Repair(R=10, K=48, c=0.00, widen, ban)` (10 tries, pure rule-valid keep + persistent Tabu repeat-loop digit-ban + rotating low-trust drop):
  * **`online_c2_cls` (ZeroBP)**: `Bench600`: **`71.5% → 82.2% (493/600, +10.7%!, Hard 61.5% [56/91], 9×9 60.0%, 37.6 ms/b — beats Iter(1cell) 81.3% & B=2 78.8% at 5.7× lower latency than RevIter!)`**; **`10×10 OOD`**: **`25.0% → 45.0% (+20 boards!, Medium 56.7%, Hard 27.5%)`**.
  * **`v2_bptt_8k` (BPTT)**: `Bench600`: **`78.0% → 85.0% (510/600, Hard 67.0% [61/91], 9×9 61.3%, 28.4 ms/b)`**; **`10×10 OOD`**: **`37.0% → 50.0% (Medium 60.0%, Hard 35.0%)`**.
