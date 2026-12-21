"""
Amadeus-Lagrange-Kakuro (100% ZERO-BACKPROP: Bipartite Factor-Graph + Gated DeltaNet MIMO + e-prop)
====================================================================================================
NO `loss.backward()`. NO `torch.autograd`. NO `.detach()`. NO weight transport!
Every training step runs strictly inside `@torch.no_grad()` (`assert not torch.is_grad_enabled()`):
  1. Bipartite Variable-Factor Graph (Topology- & Size-Invariant):
       - Variable nodes (White Cells, M): predict 9-way digit logits (1..9).
       - Factor nodes (H/V Runs, R, weight-shared): predict 9-bit run digit-set S_r*
         and accumulate explicit Lagrange dual pressure nu_r + persistent MIMO memory H_r.
  2. Dual-Stream Kakuro Reasoning:
       - Combinatorial stream: exact peer AllDifferent occupancy (`run_occ - probs`),
         exact (L, T) partition legal mask, learned Run digit-set beliefs `run_set_probs`.
       - Lagrange / Box stream: expected digit values mu_i, signed run sum error,
         implied target digit `req_h/req_v`, soft arithmetic affinity `aff_h/aff_v`,
         and damped Lagrange dual multipliers `nu_r` for linear Box cancellation.
  3. Gated DeltaNet MIMO Recurrent Cell (both Cells & Runs, with `--cell-type ema` ablation):
       - Rank-R error-correcting write with L2-normalized keys B_t and beta_max = 1.5 < 2.0:
           H_tilde = lam_t * H_prev
           H_new   = H_tilde + B_t * diag(beta_t / R) @ (X_t - H_tilde^T @ B_t)^T
       - Provably contractive spectral radius (< 1) at arbitrary K while supporting
         negative eigenvalues (surgical backtracking & pair flipping) when beta_t > 1.
  4. True Kolen-Pollack (1994) Feedback Twins + Local Hebbian Weight Mirroring +
     Exact Forward-Mode e-prop Eligibility Traces (`e_X` propagated through the
     rank-R Householder contraction in O(N * R * H), plus Chrono gate trace `beta_bar`).
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from kakuro_graph import compute_dynamic_legal_mask

DEFAULT_KAKURO_CONFIG = {
    "hidden_dim": 128,
    "run_dim": 64,
    "n_state": 8,
    "p_head": 8,
    "rank": 2,
    "num_steps": 16,
    "msg_dim": 32,
    "cell_type": "deltanet",  # "deltanet" or "ema"
    "beta_max": 1.0,
}

RMS_EPS = torch.finfo(torch.float32).eps
KEY_EPS = 1e-6


def _silu_deriv(pre: torch.Tensor) -> torch.Tensor:
    """Local neuron derivative of SiLU(x) = x * sigmoid(x)."""
    sig = torch.sigmoid(pre)
    return sig * (1.0 + pre * (1.0 - sig))


def _rmsnorm_forward_parts(x: torch.Tensor, weight: torch.Tensor):
    """Returns (out, x_unit, inv_rms) matching nn.RMSNorm(H) in FP32."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
    x_unit = xf * inv_rms
    out = (x_unit * weight.float()).to(x.dtype)
    return out, x_unit, inv_rms


def _rmsnorm_local_signal(L_out: torch.Tensor, x_unit: torch.Tensor, inv_rms: torch.Tensor, weight: torch.Tensor):
    """Purely local per-node RMSNorm input & gain signals (zero matrix transpose / zero autograd)."""
    g_w = (L_out * x_unit).sum(dim=(0, 1))
    L_u = L_out * weight.float()
    dot_mean = (L_u * x_unit).mean(dim=-1, keepdim=True)
    L_in = (L_u - x_unit * dot_mean) * inv_rms
    return L_in, g_w


def _l2norm_n_forward(B_raw: torch.Tensor):
    """L2-normalizes B_raw (B, M, N, R) along slot axis N (-2). Returns (B_unit, inv_norm)."""
    bf = B_raw.float()
    inv_norm = torch.rsqrt(bf.pow(2).sum(dim=-2, keepdim=True) + KEY_EPS)
    return bf * inv_norm, inv_norm


def _l2norm_n_local_signal(L_B: torch.Tensor, B_unit: torch.Tensor, inv_norm: torch.Tensor):
    """Exact local Jacobian through L2 normalization along axis N (-2)."""
    dot = (L_B * B_unit).sum(dim=-2, keepdim=True)
    return (L_B - B_unit * dot) * inv_norm


def _accum_grad(param: torch.Tensor, update: torch.Tensor):
    """Accumulates a local manual update directly into param.grad (no autograd)."""
    u = update.to(param.dtype)
    if param.grad is None:
        param.grad = u.clone()
    else:
        param.grad.add_(u)


# =====================================================================
# GATED DELTANET (OR EMA) MIMO RECURRENT CELL — 100% ZERO-BACKPROP READY
# =====================================================================
class GatedDeltaNetMIMOCell(nn.Module):
    """
    2D Matrix Working Memory MIMO cell supporting:
      - `cell_type="deltanet"`: Rank-R Gated DeltaNet error-correcting write
          H_tilde = lam_t * H_prev
          H_new   = H_tilde + (B_t * beta_tilde) @ (X_t - H_tilde^T @ B_t)^T
        with L2-normalized keys ||B_{t,:,r}||_2 = 1 and beta_tilde = (beta_max / R) * sig(beta_raw).
      - `cell_type="ema"`: Convex EMA baseline (H-KAKURO-4 ablation)
          H_new   = lam_t * H_prev + (1 - lam_t) * (B_t @ X_t^T)

    All Kolen-Pollack feedback twins `B_*` are training-only and stripped on export.
    """
    KP_NAMES = frozenset({
        "B_mlp0", "B_mlp2", "B_out", "B_C", "B_B", "B_X", "B_lam", "B_beta",
    })

    def __init__(
        self,
        hidden_dim: int = 128,
        n_state: int = 8,
        p_head: int = 8,
        rank: int = 2,
        num_steps: int = 16,
        cell_type: str = "deltanet",
        beta_max: float = 1.5,
    ):
        super().__init__()
        assert cell_type in ("deltanet", "gdn2", "ema"), f"Unknown cell_type: {cell_type}"
        self.H = hidden_dim
        self.N = n_state
        self.P = p_head
        self.R = rank
        self.cell_type = cell_type
        self.beta_max = float(beta_max)

        self.norm = nn.RMSNorm(hidden_dim)
        self.norm_ly2 = nn.RMSNorm(hidden_dim)

        # MIMO inference projections
        self.W_B = nn.Linear(hidden_dim, self.N * self.R, bias=False)
        self.W_C = nn.Linear(hidden_dim, self.N * self.R, bias=False)
        self.W_X = nn.Linear(hidden_dim, self.P * self.R, bias=False)
        self.W_lambda = nn.Linear(hidden_dim, self.N, bias=True)
        self.W_out = nn.Linear(self.P * self.R, hidden_dim, bias=False)

        if self.cell_type == "deltanet":
            self.W_beta = nn.Linear(hidden_dim, self.R, bias=True)
            self.W_b = None
            self.W_w = None
        elif self.cell_type == "gdn2":
            self.W_beta = None
            self.W_b = nn.Linear(hidden_dim, self.N * self.R, bias=True)
            self.W_w = nn.Linear(hidden_dim, self.P * self.R, bias=True)
        else:
            self.W_beta = None
            self.W_b = None
            self.W_w = None

        # Feed-forward SiLU MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Training-only Kolen-Pollack feedback twins (independently initialized, stripped on export!)
        self.B_mlp0 = nn.Parameter(torch.empty_like(self.mlp[0].weight))
        self.B_mlp2 = nn.Parameter(torch.empty_like(self.mlp[2].weight))
        self.B_out = nn.Parameter(torch.empty_like(self.W_out.weight))
        self.B_C = nn.Parameter(torch.empty_like(self.W_C.weight))
        self.B_B = nn.Parameter(torch.empty_like(self.W_B.weight))
        self.B_X = nn.Parameter(torch.empty_like(self.W_X.weight))
        self.B_lam = nn.Parameter(torch.empty_like(self.W_lambda.weight))
        if self.cell_type == "deltanet":
            self.B_beta = nn.Parameter(torch.empty_like(self.W_beta.weight))
            self.B_b = None
            self.B_w = None
        elif self.cell_type == "gdn2":
            self.B_beta = None
            self.B_b = nn.Parameter(torch.empty_like(self.W_b.weight))
            self.B_w = nn.Parameter(torch.empty_like(self.W_w.weight))
        else:
            self.B_beta = None
            self.B_b = None
            self.B_w = None

        with torch.no_grad():
            res_scale = 1.0 / math.sqrt(4.0)
            self.W_out.weight.mul_(res_scale)
            self.mlp[2].weight.mul_(res_scale)
            self.mlp[2].bias.zero_()

            # Chrono decay bias spanning tau in [1.5, num_steps]
            taus = torch.logspace(math.log10(1.5), math.log10(float(max(4, num_steps))), steps=self.N)
            self.W_lambda.bias.copy_(torch.log(taus - 1.0))

            if self.cell_type == "deltanet":
                # Start beta around ~0.5 (safely contractive; can learn >1.0 for sign flips)
                init_p = min(0.8, 0.5 / max(0.1, self.beta_max))
                self.W_beta.bias.fill_(math.log(init_p / (1.0 - init_p)))
            elif self.cell_type == "gdn2":
                # Start both erase b_t and write w_t around ~0.5/R (matched to v2 operating point)
                init_pb = min(0.8, 0.5 / max(0.1, self.beta_max))
                self.W_b.bias.fill_(math.log(init_pb / (1.0 - init_pb)))
                self.W_w.bias.zero_()

            # Independent random orthogonal KP feedback twins (ZERO weight copy from W!)
            for b_param in self.kp_parameters():
                nn.init.orthogonal_(b_param, gain=0.1)

    def kp_pairs(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        pairs = [
            (self.mlp[2].weight, self.B_mlp2),
            (self.mlp[0].weight, self.B_mlp0),
            (self.W_out.weight, self.B_out),
            (self.W_C.weight, self.B_C),
            (self.W_B.weight, self.B_B),
            (self.W_X.weight, self.B_X),
            (self.W_lambda.weight, self.B_lam),
        ]
        if self.cell_type == "deltanet":
            pairs.append((self.W_beta.weight, self.B_beta))
        elif self.cell_type == "gdn2":
            pairs.append((self.W_b.weight, self.B_b))
            pairs.append((self.W_w.weight, self.B_w))
        return pairs

    def kp_parameters(self) -> List[torch.Tensor]:
        return [b for _, b in self.kp_pairs()]

    def step_inference(self, u_in: torch.Tensor, H_prev: torch.Tensor, node_mask: torch.Tensor):
        """Clean differentiable / inference forward step."""
        B, M, _ = u_in.shape
        x_norm = self.norm(u_in)
        B_raw = self.W_B(x_norm).view(B, M, self.N, self.R)
        C_t = self.W_C(x_norm).view(B, M, self.N, self.R)
        X_t = self.W_X(x_norm).view(B, M, self.P, self.R)
        lam_n = torch.sigmoid(self.W_lambda(x_norm))  # (B, M, N)

        if self.cell_type == "deltanet":
            B_t, _ = _l2norm_n_forward(B_raw)
            B_t = B_t.to(u_in.dtype)
            beta_tilde = (self.beta_max / float(self.R)) * torch.sigmoid(self.W_beta(x_norm))  # (B, M, R)
            H_tilde = lam_n.unsqueeze(-1) * H_prev
            X_hat = torch.matmul(H_tilde.transpose(-1, -2), B_t)  # (B, M, P, R)
            dX = X_t - X_hat
            B_sc = B_t * beta_tilde.unsqueeze(-2)  # (B, M, N, R)
            H_new = H_tilde + torch.matmul(B_sc, dX.transpose(-1, -2))
        elif self.cell_type == "gdn2":
            B_t, _ = _l2norm_n_forward(B_raw)
            B_t = B_t.to(u_in.dtype)
            b_gate = (self.beta_max / float(self.R)) * torch.sigmoid(self.W_b(x_norm)).view(B, M, self.N, self.R)
            w_gate = (1.0 / float(self.R)) * torch.sigmoid(self.W_w(x_norm)).view(B, M, self.P, self.R)
            E_t = b_gate * B_t                                    # (B, M, N, R)
            Z_t = w_gate * X_t                                    # (B, M, P, R)
            H_tilde = lam_n.unsqueeze(-1) * H_prev
            R_t = torch.matmul(H_tilde.transpose(-1, -2), E_t)    # (B, M, P, R)
            dZ = Z_t - R_t
            H_new = H_tilde + torch.matmul(B_t, dZ.transpose(-1, -2))
        else:
            U_t = torch.matmul(B_raw, X_t.transpose(-1, -2))
            H_new = lam_n.unsqueeze(-1) * H_prev + (1.0 - lam_n).unsqueeze(-1) * U_t

        mask_f = node_mask.to(u_in.dtype)
        H_new = H_new * mask_f[:, :, None, None]

        Y_t = torch.matmul(H_new.transpose(-1, -2), C_t)  # (B, M, P, R)
        y = u_in + self.W_out(Y_t.flatten(2))
        z_out = (y + self.mlp(self.norm_ly2(y))) * mask_f.unsqueeze(-1)
        return z_out, H_new

    @torch.no_grad()
    def forward_with_traces(
        self,
        u_in: torch.Tensor,
        H_prev: torch.Tensor,
        e_X: torch.Tensor,
        beta_bar: torch.Tensor,
        node_mask_f: torch.Tensor,
        w_state: Optional[Dict] = None,
    ):
        """
        Pure `@torch.no_grad()` forward pass that also advances exact forward-mode
        `e-prop` eligibility traces (`e_X`, `beta_bar`) and returns local step cache.
        """
        B, M, _ = u_in.shape
        N, P, R = self.N, self.P, self.R

        x_norm, u_unit, u_inv = _rmsnorm_forward_parts(u_in, self.norm.weight)
        B_raw = F.linear(x_norm, self.W_B.weight.float()).view(B, M, N, R)
        C_t = F.linear(x_norm, self.W_C.weight.float()).view(B, M, N, R)
        X_t = F.linear(x_norm, self.W_X.weight.float()).view(B, M, P, R)
        lam_raw = F.linear(x_norm, self.W_lambda.weight.float(), self.W_lambda.bias.float())
        lam_n = torch.sigmoid(lam_raw)
        mask4 = node_mask_f[:, :, None, None]
        mask5 = node_mask_f[:, :, None, None, None]

        if self.cell_type == "deltanet":
            B_t, B_inv = _l2norm_n_forward(B_raw)
            beta_raw = F.linear(x_norm, self.W_beta.weight.float(), self.W_beta.bias.float())
            sig_beta = torch.sigmoid(beta_raw)
            beta_tilde = (self.beta_max / float(R)) * sig_beta  # (B, M, R)
            B_sc = B_t * beta_tilde.unsqueeze(-2)               # (B, M, N, R)

            H_tilde = lam_n.unsqueeze(-1) * H_prev
            X_hat = torch.matmul(H_tilde.transpose(-1, -2), B_t)
            dX = X_t - X_hat
            H_new = (H_tilde + torch.matmul(B_sc, dX.transpose(-1, -2))) * mask4

            # Exact forward e-prop eligibility trace through rank-R Householder transition T_t
            # (pure cuBLAS batched matmul instead of slow einsum!)
            e_dec = lam_n[:, :, :, None, None] * e_X                          # (B, M, N, R, H)
            e_dec_2d = e_dec.reshape(B, M, N, R * self.H)                     # (B, M, N, R*H)
            proj = torch.matmul(B_t.transpose(-1, -2), e_dec_2d)              # (B, M, R, R*H)
            corr = torch.matmul(B_sc, proj).view(B, M, N, R, self.H)          # (B, M, N, R, H)
            e_X_new = (
                e_dec - corr + B_sc[:, :, :, :, None] * x_norm[:, :, None, None, :]
            ) * mask5

            # Chrono decay forward trace
            beta_bar_new = (
                lam_n.unsqueeze(-1) * beta_bar
                + (lam_n * (1.0 - lam_n)).unsqueeze(-1) * H_prev
            ) * mask4

            mem_cache = (B_t, B_inv, sig_beta, beta_tilde, B_sc, H_tilde, dX)
        elif self.cell_type == "gdn2":
            B_t, B_inv = _l2norm_n_forward(B_raw)
            b_raw = F.linear(x_norm, self.W_b.weight.float(), self.W_b.bias.float()).view(B, M, N, R)
            w_raw = F.linear(x_norm, self.W_w.weight.float(), self.W_w.bias.float()).view(B, M, P, R)
            sig_b = torch.sigmoid(b_raw)
            sig_w = torch.sigmoid(w_raw)
            b_gate = (self.beta_max / float(R)) * sig_b        # (B, M, N, R)
            w_gate = (1.0 / float(R)) * sig_w                  # (B, M, P, R)
            E_t = b_gate * B_t                                 # (B, M, N, R)
            Z_t = w_gate * X_t                                 # (B, M, P, R)

            H_tilde = lam_n.unsqueeze(-1) * H_prev
            R_t = torch.matmul(H_tilde.transpose(-1, -2), E_t) # (B, M, P, R)
            dZ = Z_t - R_t
            H_new = (H_tilde + torch.matmul(B_t, dZ.transpose(-1, -2))) * mask4

            # Exact forward e-prop trace through asymmetric GDN-2 transition A_t = (I - B_t E_t^T) D_t
            e_dec = lam_n[:, :, :, None, None] * e_X                     # (B, M, N, R, H)
            e_dec_2d = e_dec.reshape(B, M, N, R * self.H)                # (B, M, N, R*H)
            proj = torch.matmul(E_t.transpose(-1, -2), e_dec_2d)         # (B, M, R, R*H)
            corr = torch.matmul(B_t, proj).view(B, M, N, R, self.H)      # (B, M, N, R, H)
            e_X_carried = (e_dec - corr) * mask5
            e_X_new = (
                e_X_carried + B_t[:, :, :, :, None] * x_norm[:, :, None, None, :]
            ) * mask5

            # Retention-weighted write-gate summary for historical e_X (exact at K=1 and K=2!)
            if w_state is not None and "w_num" in w_state:
                w_bar_prev = w_state["w_num"] / w_state["w_den"].clamp(min=1e-6)
                lam_m = lam_n.mean(dim=-1, keepdim=True).unsqueeze(-1)
                w_state["w_num"] = (lam_m * w_state["w_num"] + w_gate) * mask4
                w_state["w_den"] = (lam_m * w_state["w_den"] + 1.0) * mask4
            else:
                w_bar_prev = None
                if w_state is not None:
                    w_state["w_num"] = w_gate * mask4
                    w_state["w_den"] = torch.ones_like(w_gate) * mask4

            beta_bar_new = (
                lam_n.unsqueeze(-1) * beta_bar
                + (lam_n * (1.0 - lam_n)).unsqueeze(-1) * H_prev
            ) * mask4

            mem_cache = (B_t, B_inv, sig_b, sig_w, b_gate, w_gate, E_t, H_tilde, dZ, e_X_carried, w_bar_prev)
        else:
            alpha_n = 1.0 - lam_n
            U_t = torch.matmul(B_raw, X_t.transpose(-1, -2))
            H_new = (lam_n.unsqueeze(-1) * H_prev + alpha_n.unsqueeze(-1) * U_t) * mask4

            e_X_new = (
                lam_n[:, :, :, None, None] * e_X
                + (alpha_n[:, :, :, None] * B_raw)[:, :, :, :, None] * x_norm[:, :, None, None, :]
            ) * mask5
            beta_bar_new = (
                lam_n.unsqueeze(-1) * beta_bar
                + (lam_n * alpha_n).unsqueeze(-1) * (H_prev - U_t)
            ) * mask4

            mem_cache = (B_raw, alpha_n, U_t)

        Y_t = torch.matmul(H_new.transpose(-1, -2), C_t)
        Y_flat = Y_t.flatten(2)
        y = u_in + F.linear(Y_flat, self.W_out.weight.float())

        y_norm, y_unit, y_inv = _rmsnorm_forward_parts(y, self.norm_ly2.weight)
        pre_mlp_h = F.linear(y_norm, self.mlp[0].weight.float(), self.mlp[0].bias.float())
        mlp_h = F.silu(pre_mlp_h)
        z_out = (y + F.linear(mlp_h, self.mlp[2].weight.float(), self.mlp[2].bias.float())) * node_mask_f.unsqueeze(-1)

        cache = {
            "x_norm": x_norm, "u_unit": u_unit, "u_inv": u_inv,
            "C_t": C_t, "X_t": X_t, "H_new": H_new, "Y_flat": Y_flat,
            "y_norm": y_norm, "y_unit": y_unit, "y_inv": y_inv,
            "pre_mlp_h": pre_mlp_h, "mlp_h": mlp_h,
            "mem_cache": mem_cache,
        }
        return z_out, H_new, e_X_new, beta_bar_new, cache

    @torch.no_grad()
    def local_kp_update(
        self,
        L_z: torch.Tensor,
        e_X: torch.Tensor,
        beta_bar: torch.Tensor,
        cache: Dict,
        node_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        """
        Purely local Kolen-Pollack + forward e-prop parameter update for this cell.
        Returns `L_u` (local sensitivity w.r.t. `u_in`, masked by `node_mask_f`).
        ZERO weight transport: feedback path reads ONLY `self.B_*`!
        """
        B, M, _ = L_z.shape
        Hdim, N, P, R = self.H, self.N, self.P, self.R

        L_z = L_z * node_mask_f.unsqueeze(-1)

        # 1. FFN MLP: exact KP twins B_mlp2 & B_mlp0 + local norm_ly2
        L_z_2d = L_z.reshape(-1, Hdim)
        d_mlp2 = torch.matmul(L_z_2d.t(), cache["mlp_h"].reshape(-1, Hdim * 2))
        _accum_grad(self.mlp[2].weight, d_mlp2)
        _accum_grad(self.mlp[2].bias, L_z_2d.sum(dim=0))
        _accum_grad(self.B_mlp2, d_mlp2)

        L_mlp_h = torch.matmul(L_z, self.B_mlp2.float()) * _silu_deriv(cache["pre_mlp_h"])
        L_mlp_h_2d = L_mlp_h.reshape(-1, Hdim * 2)
        d_mlp0 = torch.matmul(L_mlp_h_2d.t(), cache["y_norm"].reshape(-1, Hdim))
        _accum_grad(self.mlp[0].weight, d_mlp0)
        _accum_grad(self.mlp[0].bias, L_mlp_h_2d.sum(dim=0))
        _accum_grad(self.B_mlp0, d_mlp0)

        L_y_norm = torch.matmul(L_mlp_h, self.B_mlp0.float())
        L_y_branch, g_norm_ly2 = _rmsnorm_local_signal(
            L_y_norm, cache["y_unit"], cache["y_inv"], self.norm_ly2.weight
        )
        _accum_grad(self.norm_ly2.weight, g_norm_ly2)
        L_y = (L_z + L_y_branch) * node_mask_f.unsqueeze(-1)

        # 2. MIMO Readout & 2D Matrix Memory
        L_y_2d = L_y.reshape(-1, Hdim)
        d_out = torch.matmul(L_y_2d.t(), cache["Y_flat"].reshape(-1, P * R))
        _accum_grad(self.W_out.weight, d_out)
        _accum_grad(self.B_out, d_out)

        L_Y = torch.matmul(L_y, self.B_out.float()).view(B, M, P, R)
        L_C = torch.matmul(cache["H_new"], L_Y).flatten(2)          # (B, M, N*R)
        L_H = torch.matmul(cache["C_t"], L_Y.transpose(-1, -2))     # (B, M, N, P)

        x_norm = cache["x_norm"]
        xn_2d = x_norm.reshape(-1, Hdim)

        d_C = torch.matmul(L_C.reshape(-1, N * R).t(), xn_2d)
        _accum_grad(self.W_C.weight, d_C)
        _accum_grad(self.B_C, d_C)

        # W_X: exact forward e-prop eligibility trace e_X (pure cuBLAS bmm!)
        BM = B * M
        if self.cell_type != "gdn2":
            d_X = torch.bmm(
                L_H.reshape(BM, N, P).transpose(1, 2),
                e_X.reshape(BM, N, R * Hdim),
            ).sum(dim=0).reshape(P * R, Hdim)
            _accum_grad(self.W_X.weight, d_X)
            _accum_grad(self.B_X, d_X)

        if self.cell_type == "deltanet":
            B_t, B_inv, sig_beta, beta_tilde, B_sc, H_tilde, dX = cache["mem_cache"]

            # Exact local sensitivities through DeltaNet write
            L_dX = torch.matmul(L_H.transpose(-1, -2), B_sc)             # (B, M, P, R)
            L_X_inst = L_dX.flatten(2)                                   # (B, M, P*R)
            L_H_tilde = L_H - torch.matmul(B_t, L_dX.transpose(-1, -2))  # (B, M, N, P)

            L_B_sc = torch.matmul(L_H, dX)                               # (B, M, N, R)
            L_beta_tilde = (L_B_sc * B_t).sum(dim=-2)                    # (B, M, R)
            L_beta = L_beta_tilde * ((self.beta_max / float(R)) * sig_beta * (1.0 - sig_beta))

            L_B_unit = L_B_sc * beta_tilde.unsqueeze(-2) - torch.matmul(H_tilde, L_dX)
            L_B_raw = _l2norm_n_local_signal(L_B_unit, B_t, B_inv).flatten(2)  # (B, M, N*R)

            L_lam = (L_H_tilde * beta_bar).sum(dim=-1)                   # (B, M, N)

            d_B = torch.matmul(L_B_raw.reshape(-1, N * R).t(), xn_2d)
            _accum_grad(self.W_B.weight, d_B)
            _accum_grad(self.B_B, d_B)

            d_beta = torch.matmul(L_beta.reshape(-1, R).t(), xn_2d)
            _accum_grad(self.W_beta.weight, d_beta)
            _accum_grad(self.W_beta.bias, L_beta.sum(dim=(0, 1)))
            _accum_grad(self.B_beta, d_beta)

            d_lam = torch.matmul(L_lam.reshape(-1, N).t(), xn_2d)
            _accum_grad(self.W_lambda.weight, d_lam)
            _accum_grad(self.W_lambda.bias, L_lam.sum(dim=(0, 1)))
            _accum_grad(self.B_lam, d_lam)

            L_xn = (
                torch.matmul(L_C, self.B_C.float())
                + torch.matmul(L_B_raw, self.B_B.float())
                + torch.matmul(L_X_inst, self.B_X.float())
                + torch.matmul(L_lam, self.B_lam.float())
                + torch.matmul(L_beta, self.B_beta.float())
            )
        elif self.cell_type == "gdn2":
            (
                B_t, B_inv, sig_b, sig_w, b_gate, w_gate,
                E_t, H_tilde, dZ, e_X_carried, w_bar_prev,
            ) = cache["mem_cache"]

            # Exact local sensitivities through Gated Delta Rule-2:
            #   H_new = H_tilde + B_t @ (w_gate*X_t - H_tilde^T @ (b_gate*B_t))^T
            L_dZ = torch.matmul(L_H.transpose(-1, -2), B_t)              # (B, M, P, R)
            L_X_inst_pr = L_dZ * w_gate                                  # (B, M, P, R)
            L_X_inst = L_X_inst_pr.flatten(2)                            # (B, M, P*R)

            # W_X: exact instantaneous step + carried asymmetric GDN-2 e-prop trace!
            d_X = torch.matmul(L_X_inst.reshape(-1, P * R).t(), xn_2d)
            if w_bar_prev is not None:
                G = torch.bmm(
                    L_H.reshape(BM, N, P).transpose(1, 2),
                    e_X_carried.reshape(BM, N, R * Hdim),
                ).view(BM, P, R, Hdim)
                d_X = d_X + (G * w_bar_prev.reshape(BM, P, R, 1)).sum(dim=0).reshape(P * R, Hdim)
            _accum_grad(self.W_X.weight, d_X)
            _accum_grad(self.B_X, d_X)

            # Write gate w_t (channel-wise over P x R)
            L_w_raw = (
                (L_dZ * cache["X_t"]) * ((1.0 / float(R)) * sig_w * (1.0 - sig_w))
            ).flatten(2)                                                 # (B, M, P*R)

            # Erase path through R_t = H_tilde^T @ E_t (L_R = -L_dZ)
            L_H_tilde = L_H - torch.matmul(E_t, L_dZ.transpose(-1, -2))  # (B, M, N, P)
            L_E = -torch.matmul(H_tilde, L_dZ)                           # (B, M, N, R)
            L_b_raw = (
                (L_E * B_t) * ((self.beta_max / float(R)) * sig_b * (1.0 - sig_b))
            ).flatten(2)                                                 # (B, M, N*R)

            # Key B_t receives both write-direction and erase-direction sensitivities
            L_B_unit = torch.matmul(L_H, dZ) + L_E * b_gate              # (B, M, N, R)
            L_B_raw = _l2norm_n_local_signal(L_B_unit, B_t, B_inv).flatten(2)

            L_lam = (L_H_tilde * beta_bar).sum(dim=-1)                   # (B, M, N)

            d_B = torch.matmul(L_B_raw.reshape(-1, N * R).t(), xn_2d)
            _accum_grad(self.W_B.weight, d_B)
            _accum_grad(self.B_B, d_B)

            d_b = torch.matmul(L_b_raw.reshape(-1, N * R).t(), xn_2d)
            _accum_grad(self.W_b.weight, d_b)
            _accum_grad(self.W_b.bias, L_b_raw.sum(dim=(0, 1)))
            _accum_grad(self.B_b, d_b)

            d_w = torch.matmul(L_w_raw.reshape(-1, P * R).t(), xn_2d)
            _accum_grad(self.W_w.weight, d_w)
            _accum_grad(self.W_w.bias, L_w_raw.sum(dim=(0, 1)))
            _accum_grad(self.B_w, d_w)

            d_lam = torch.matmul(L_lam.reshape(-1, N).t(), xn_2d)
            _accum_grad(self.W_lambda.weight, d_lam)
            _accum_grad(self.W_lambda.bias, L_lam.sum(dim=(0, 1)))
            _accum_grad(self.B_lam, d_lam)

            L_xn = (
                torch.matmul(L_C, self.B_C.float())
                + torch.matmul(L_B_raw, self.B_B.float())
                + torch.matmul(L_X_inst, self.B_X.float())
                + torch.matmul(L_lam, self.B_lam.float())
                + torch.matmul(L_b_raw, self.B_b.float())
                + torch.matmul(L_w_raw, self.B_w.float())
            )
        else:
            B_raw, alpha_n, _U_t = cache["mem_cache"]
            L_U = L_H * alpha_n.unsqueeze(-1)
            L_B = torch.matmul(L_U, cache["X_t"]).flatten(2)
            L_X_inst = torch.matmul(L_U.transpose(-1, -2), B_raw).flatten(2)
            L_lam = (L_H * beta_bar).sum(dim=-1)

            d_B = torch.matmul(L_B.reshape(-1, N * R).t(), xn_2d)
            _accum_grad(self.W_B.weight, d_B)
            _accum_grad(self.B_B, d_B)

            d_lam = torch.matmul(L_lam.reshape(-1, N).t(), xn_2d)
            _accum_grad(self.W_lambda.weight, d_lam)
            _accum_grad(self.W_lambda.bias, L_lam.sum(dim=(0, 1)))
            _accum_grad(self.B_lam, d_lam)

            L_xn = (
                torch.matmul(L_C, self.B_C.float())
                + torch.matmul(L_B, self.B_B.float())
                + torch.matmul(L_X_inst, self.B_X.float())
                + torch.matmul(L_lam, self.B_lam.float())
            )

        L_u_branch, g_norm_mimo = _rmsnorm_local_signal(
            L_xn, cache["u_unit"], cache["u_inv"], self.norm.weight
        )
        _accum_grad(self.norm.weight, g_norm_mimo)
        return (L_y + L_u_branch) * node_mask_f.unsqueeze(-1)


# =====================================================================
# AMADEUS-LAGRANGE-KAKURO MODEL (100% ZERO-BACKPROP BIPARTITE SOLVER)
# =====================================================================
class AmadeusLagrangeKakuro(nn.Module):
    """
    Bipartite Factor-Graph + Gated DeltaNet MIMO + Explicit Lagrange Dual Accumulator
    trained with 100% Zero-Backprop (Kolen-Pollack + Weight Mirroring + forward e-prop).
    """
    KP_LEAF_NAMES = frozenset({
        "B_head", "B_run_head",
        "B_c_msg0", "B_c_msg2", "B_r_msg0", "B_r_msg2",
        "B_r2c",
        "B_mlp0", "B_mlp2", "B_out", "B_C", "B_B", "B_X", "B_lam", "B_beta", "B_b", "B_w",
    })

    def __init__(
        self,
        hidden_dim: int = DEFAULT_KAKURO_CONFIG["hidden_dim"],
        run_dim: int = DEFAULT_KAKURO_CONFIG["run_dim"],
        n_state: int = DEFAULT_KAKURO_CONFIG["n_state"],
        p_head: int = DEFAULT_KAKURO_CONFIG["p_head"],
        rank: int = DEFAULT_KAKURO_CONFIG["rank"],
        num_steps: int = DEFAULT_KAKURO_CONFIG["num_steps"],
        msg_dim: int = DEFAULT_KAKURO_CONFIG["msg_dim"],
        cell_type: str = DEFAULT_KAKURO_CONFIG["cell_type"],
        beta_max: float = DEFAULT_KAKURO_CONFIG["beta_max"],
        use_lagrange: bool = True,
        use_cross_run: bool = False,
    ):
        super().__init__()
        self.Hc = hidden_dim
        self.Hr = run_dim
        self.N = n_state
        self.P = p_head
        self.R = rank
        self.num_steps = num_steps
        self.msg_dim = msg_dim
        self.cell_type = cell_type
        self.beta_max = float(beta_max)
        self.use_lagrange = bool(use_lagrange)
        self.use_cross_run = bool(use_cross_run)

        # Digit vector [1..9] for expected sum mu_i and arithmetic affinity
        self.register_buffer("digits_vec", torch.arange(1, 10, dtype=torch.float32), persistent=False)

        # 1. Static Factor (Run) Embeddings
        self.run_target_emb = nn.Embedding(46, run_dim)
        self.run_len_emb = nn.Embedding(10, run_dim)
        # Continuous + legal partition features: [T/45, L/9, T/(9*L), run_legal(9)] = 12
        self.run_scalar_proj = nn.Linear(12, run_dim)

        # 2. Static Variable (Cell) Embeddings
        self.digit_emb = nn.Embedding(10, hidden_dim)  # 0 = blank, 1..9 = committed digit
        # Static cell features: [cell_legal(9), T_h/45, L_h/9, T_v/45, L_v/9, legal_cnt/9, is_singleton] = 15
        self.cell_feat_proj = nn.Linear(15, hidden_dim)

        # 3. Step-Boundary RMSNorms (keeps z_c and z_r O(1) across arbitrary K)
        self.norm_c_msg = nn.RMSNorm(hidden_dim)
        self.norm_r_msg = nn.RMSNorm(run_dim)
        self.norm_r_out = nn.RMSNorm(run_dim)
        self.norm_c_out = nn.RMSNorm(hidden_dim)

        # 4. Bipartite Message Projections (Cell <-> Run)
        self.W_c2r = nn.Linear(hidden_dim, msg_dim, bias=False)
        self.W_r2c = nn.Linear(run_dim, msg_dim, bias=False)

        # 5. Factor (Run) Message Fusion MLP
        # Base: [x_run(Hr), z_r_norm(Hr), m_c2r(msg_dim), run_occ/3(9), run_legal(9),
        #        run_set_probs(9), run_err(1), run_err_per_cell(1), run_dup(1), nu_r(1), run_sat(1)]
        # + optional Cross-Run Dual Coupling (Idea #3): [opp_nu, lap_nu, opp_err, lap_err] (+4)
        self.run_msg_in_dim = run_dim * 2 + msg_dim + (36 if self.use_cross_run else 32)
        self.run_msg_mlp = nn.Sequential(
            nn.Linear(self.run_msg_in_dim, run_dim * 2),
            nn.SiLU(),
            nn.Linear(run_dim * 2, run_dim),
        )

        # 6. Factor (Run) Gated DeltaNet MIMO Cell + 9-bit Digit-Set Head
        self.run_mimo = GatedDeltaNetMIMOCell(
            hidden_dim=run_dim,
            n_state=n_state,
            p_head=p_head,
            rank=rank,
            num_steps=num_steps,
            cell_type=cell_type,
            beta_max=beta_max,
        )
        self.run_head = nn.Linear(run_dim, 9)

        # 7. Variable (Cell) Message Fusion MLP
        # Base: [x_cell(Hc), z_c_norm(Hc), m_h(msg), m_v(msg),
        #        occ_h(9), occ_v(9), aff_h(9), aff_v(9), rset_h(9), rset_v(9), probs(9),
        #        req_h/9(1), req_v/9(1), nu_h(1), nu_v(1), err_h(1), err_v(1), sat_h(1), sat_v(1)]
        # + optional Cross-Run Dual Coupling (Idea #3): [nu_h - nu_v, err_h - err_v] (+2)
        self.cell_msg_in_dim = hidden_dim * 2 + msg_dim * 2 + (73 if self.use_cross_run else 71)
        self.cell_msg_mlp = nn.Sequential(
            nn.Linear(self.cell_msg_in_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # 8. Variable (Cell) Gated DeltaNet MIMO Cell + 9-way Digit Classifier Head
        self.cell_mimo = GatedDeltaNetMIMOCell(
            hidden_dim=hidden_dim,
            n_state=n_state,
            p_head=p_head,
            rank=rank,
            num_steps=num_steps,
            cell_type=cell_type,
            beta_max=beta_max,
        )
        self.head = nn.Linear(hidden_dim, 9)

        # 9. Training-only Kolen-Pollack Feedback Twins (stripped on export!)
        self.B_head = nn.Parameter(torch.empty_like(self.head.weight))
        self.B_run_head = nn.Parameter(torch.empty_like(self.run_head.weight))
        self.B_c_msg2 = nn.Parameter(torch.empty_like(self.cell_msg_mlp[2].weight))
        self.B_c_msg0 = nn.Parameter(torch.empty_like(self.cell_msg_mlp[0].weight))
        self.B_r_msg2 = nn.Parameter(torch.empty_like(self.run_msg_mlp[2].weight))
        self.B_r_msg0 = nn.Parameter(torch.empty_like(self.run_msg_mlp[0].weight))
        self.B_r2c = nn.Parameter(torch.empty_like(self.W_r2c.weight))

        with torch.no_grad():
            for b_p in (
                self.B_head, self.B_run_head,
                self.B_c_msg2, self.B_c_msg0,
                self.B_r_msg2, self.B_r_msg0,
                self.B_r2c,
            ):
                nn.init.orthogonal_(b_p, gain=0.1)

    @classmethod
    def is_kp_param_name(cls, name: str) -> bool:
        return name.split(".")[-1] in cls.KP_LEAF_NAMES

    def kp_pairs(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        pairs = [
            (self.head.weight, self.B_head),
            (self.run_head.weight, self.B_run_head),
            (self.cell_msg_mlp[2].weight, self.B_c_msg2),
            (self.cell_msg_mlp[0].weight, self.B_c_msg0),
            (self.run_msg_mlp[2].weight, self.B_r_msg2),
            (self.run_msg_mlp[0].weight, self.B_r_msg0),
            (self.W_r2c.weight, self.B_r2c),
        ]
        pairs.extend(self.cell_mimo.kp_pairs())
        pairs.extend(self.run_mimo.kp_pairs())
        return pairs

    def kp_feedback_parameters(self) -> List[torch.Tensor]:
        return [b for _, b in self.kp_pairs()]

    @torch.no_grad()
    def weight_mirror_step(self, n_noise: int = 256, eta: float = 0.1):
        """Purely local Hebbian Weight Mirroring (Akrout et al., 2019) — zero weight transport!"""
        assert not torch.is_grad_enabled()
        for W, B in self.kp_pairs():
            xi = torch.randn((n_noise, W.shape[1]), device=W.device, dtype=torch.float32)
            y = F.linear(xi, W.float())
            est = torch.matmul(y.t(), xi) / float(n_noise)
            B.mul_(1.0 - eta).add_(est.to(B.dtype), alpha=eta)

    @torch.no_grad()
    def kp_alignment_cosine(self) -> float:
        cos_sum = 0.0
        pairs = self.kp_pairs()
        for W, B in pairs:
            cos_sum += F.cosine_similarity(
                B.float().flatten().unsqueeze(0), W.float().flatten().unsqueeze(0)
            ).item()
        return cos_sum / len(pairs)

    @staticmethod
    def _gather_run_to_cell(run_tensor: torch.Tensor, run_idx: torch.Tensor) -> torch.Tensor:
        """Gathers run features (B, R, D) onto cells using run_idx (B, M) -> (B, M, D)."""
        D = run_tensor.size(-1)
        idx = run_idx.unsqueeze(-1).expand(-1, -1, D)
        return torch.gather(run_tensor, 1, idx)

    def _embed_static(self, batch: Dict[str, torch.Tensor]):
        """Computes static initial embeddings for Runs & Cells + initial belief tensors."""
        cell_mask = batch["cell_mask"]
        run_mask = batch["run_mask"]
        h_idx = batch["cell_h_run"]
        v_idx = batch["cell_v_run"]
        rt = batch["run_target"]
        rl = batch["run_len"]
        run_legal = batch["run_legal"]
        cell_legal = batch["cell_legal"]
        fixed_digits = batch["fixed_digits"]

        cell_mask_f = cell_mask.float()
        run_mask_f = run_mask.float()
        rt_f = rt.float()
        rl_f = rl.float().clamp(min=1.0)

        # Static Run features (B, R, 12)
        run_sc_in = torch.cat(
            [
                (rt_f / 45.0).unsqueeze(-1),
                (rl_f / 9.0).unsqueeze(-1),
                (rt_f / (9.0 * rl_f)).unsqueeze(-1),
                run_legal.float(),
            ],
            dim=-1,
        )
        x_run = (
            self.run_target_emb(rt.clamp(0, 45))
            + self.run_len_emb(rl.clamp(0, 9))
            + self.run_scalar_proj(run_sc_in)
        ) * run_mask_f.unsqueeze(-1)

        # Static Cell features (B, M, 15)
        th_f = torch.gather(rt_f, 1, h_idx)
        lh_f = torch.gather(rl_f, 1, h_idx)
        tv_f = torch.gather(rt_f, 1, v_idx)
        lv_f = torch.gather(rl_f, 1, v_idx)
        leg_cnt = cell_legal.float().sum(dim=-1)
        is_sing = (leg_cnt <= 1.5).float() * cell_mask_f
        cell_sc_in = torch.cat(
            [
                cell_legal.float(),
                (th_f / 45.0).unsqueeze(-1),
                (lh_f / 9.0).unsqueeze(-1),
                (tv_f / 45.0).unsqueeze(-1),
                (lv_f / 9.0).unsqueeze(-1),
                (leg_cnt / 9.0).unsqueeze(-1),
                is_sing.unsqueeze(-1),
            ],
            dim=-1,
        )
        x_cell = (self.digit_emb(fixed_digits.clamp(0, 9)) + self.cell_feat_proj(cell_sc_in)) * cell_mask_f.unsqueeze(-1)

        # Fixed-digit clamp mask (empty at Kakuro start; populated during Iter-Commit)
        fixed_mask = (fixed_digits > 0) & cell_mask
        fixed_onehot = torch.zeros((cell_mask.size(0), cell_mask.size(1), 9), dtype=torch.float32, device=cell_mask.device)
        if fixed_mask.any():
            fixed_onehot[fixed_mask] = F.one_hot(
                (fixed_digits[fixed_mask] - 1).clamp(0, 8), num_classes=9
            ).float()

        # Initial belief prior: uniform over exact legal intersection cell_legal!
        legal_sum = cell_legal.float().sum(dim=-1, keepdim=True)
        init_blank_probs = torch.where(
            legal_sum > 0.5,
            cell_legal.float() / legal_sum.clamp(min=1.0),
            torch.full_like(fixed_onehot, 1.0 / 9.0),
        )
        init_probs = torch.where(fixed_mask.unsqueeze(-1), fixed_onehot, init_blank_probs) * cell_mask_f.unsqueeze(-1)

        # Initial run digit-set prior: run_legal * (L / |run_legal|)
        rleg_sum = run_legal.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        init_rset = (run_legal.float() * (rl_f.unsqueeze(-1) / rleg_sum).clamp(max=1.0)) * run_mask_f.unsqueeze(-1)

        return (
            x_run, x_cell, run_sc_in, cell_sc_in,
            fixed_mask, fixed_onehot, init_probs, init_rset,
            cell_mask_f, run_mask_f, rt_f, rl_f, th_f, tv_f,
        )

    def _compute_dual_signals(
        self,
        probs: torch.Tensor,
        inc: torch.Tensor,
        rt_f: torch.Tensor,
        rl_f: torch.Tensor,
        h_idx: torch.Tensor,
        v_idx: torch.Tensor,
        th_f: torch.Tensor,
        tv_f: torch.Tensor,
        nu_r: torch.Tensor,
        cell_mask_f: torch.Tensor,
        run_mask_f: torch.Tensor,
    ):
        """
        Computes exact Combinatorial (AllDifferent occupancy) & Lagrange/Box
        (expected sum, signed error, implied target, arithmetic affinity, dual pressure)
        signals in O(M) without any M x M matrix.
        """
        # Expected digit value mu_i in [1..9] (0 for padded cells)
        mu = (probs * self.digits_vec.view(1, 1, 9)).sum(dim=-1, keepdim=True) * cell_mask_f.unsqueeze(-1)

        # Run-level exact aggregations
        run_occ = torch.matmul(inc, probs)                          # (B, R, 9)
        run_dup = F.relu(run_occ - 1.0).sum(dim=-1, keepdim=True)   # (B, R, 1)
        run_sum = torch.matmul(inc, mu)                             # (B, R, 1)
        raw_err = (run_sum - rt_f.unsqueeze(-1)) * run_mask_f.unsqueeze(-1)
        run_err = raw_err / 9.0
        run_err_pc = raw_err / rl_f.unsqueeze(-1)

        # Explicit damped Lagrange dual multiplier update (Box linear conservation!)
        if self.use_lagrange:
            nu_next = torch.clamp(0.85 * nu_r + 0.30 * run_err_pc, -4.0, 4.0) * run_mask_f.unsqueeze(-1)
        else:
            nu_next = torch.zeros_like(nu_r)

        # Run satisfaction indicator in (0, 1] (1.0 when exact sum & zero duplicates)
        run_sat = torch.exp(-(raw_err.abs() + 2.0 * run_dup)) * run_mask_f.unsqueeze(-1)

        # Cell-level peer-excluded Combinatorial & Arithmetic signals
        occ_h = (self._gather_run_to_cell(run_occ, h_idx) - probs) / 3.0
        occ_v = (self._gather_run_to_cell(run_occ, v_idx) - probs) / 3.0

        peer_sum_h = self._gather_run_to_cell(run_sum, h_idx) - mu
        peer_sum_v = self._gather_run_to_cell(run_sum, v_idx) - mu
        req_h = (th_f.unsqueeze(-1) - peer_sum_h) * cell_mask_f.unsqueeze(-1)
        req_v = (tv_f.unsqueeze(-1) - peer_sum_v) * cell_mask_f.unsqueeze(-1)

        # Smooth 9-dim arithmetic affinity over digits 1..9 centered at req_h / req_v
        d_grid = self.digits_vec.view(1, 1, 9)
        aff_h = torch.exp(-0.5 * ((d_grid - req_h) / 1.5).pow(2)) * cell_mask_f.unsqueeze(-1)
        aff_v = torch.exp(-0.5 * ((d_grid - req_v) / 1.5).pow(2)) * cell_mask_f.unsqueeze(-1)

        nu_h = self._gather_run_to_cell(nu_next, h_idx)
        nu_v = self._gather_run_to_cell(nu_next, v_idx)
        err_h = self._gather_run_to_cell(run_err, h_idx)
        err_v = self._gather_run_to_cell(run_err, v_idx)
        sat_h = self._gather_run_to_cell(run_sat, h_idx)
        sat_v = self._gather_run_to_cell(run_sat, v_idx)

        # Optional O(M) 2-Hop Cross-Run Signed Dual Coupling (Run-graph Laplacian, Idea #3)
        if self.use_cross_run:
            inc_mean = inc / rl_f.unsqueeze(-1)
            nu_both = (nu_h + nu_v) * cell_mask_f.unsqueeze(-1)
            opp_nu = (torch.matmul(inc_mean, nu_both) - nu_next) * run_mask_f.unsqueeze(-1)
            lap_nu = (nu_next - opp_nu) * run_mask_f.unsqueeze(-1)

            err_pc_h = self._gather_run_to_cell(run_err_pc, h_idx)
            err_pc_v = self._gather_run_to_cell(run_err_pc, v_idx)
            err_both = (err_pc_h + err_pc_v) * cell_mask_f.unsqueeze(-1)
            opp_err = (torch.matmul(inc_mean, err_both) - run_err_pc) * run_mask_f.unsqueeze(-1)
            lap_err = (run_err_pc - opp_err) * run_mask_f.unsqueeze(-1)
            cross_run_feats = (opp_nu, lap_nu, opp_err, lap_err)
        else:
            cross_run_feats = None

        return (
            run_occ, run_dup, run_err, run_err_pc, nu_next, run_sat,
            occ_h, occ_v, aff_h, aff_v, req_h, req_v,
            nu_h, nu_v, err_h, err_v, sat_h, sat_v,
            cross_run_feats,
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
        return_all_steps: bool = True,
        return_final_z_rms: bool = False,
    ):
        """Clean forward inference pass (also usable by the read-only BPTT diagnostic probe)."""
        K = num_steps or self.num_steps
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
        ) = self._embed_static(batch)

        z_r = x_run
        z_c = x_cell
        H_r = torch.zeros((B, R, self.N, self.P), dtype=torch.float32, device=device)
        H_c = torch.zeros((B, M, self.N, self.P), dtype=torch.float32, device=device)
        nu_r = torch.zeros((B, R, 1), dtype=torch.float32, device=device)

        inc_mean = inc / rl_f.unsqueeze(-1)  # (B, R, M)

        step_cell_logits = []
        step_run_logits = []

        for _ in range(K):
            (
                run_occ, run_dup, run_err, run_err_pc, nu_r, run_sat,
                occ_h, occ_v, aff_h, aff_v, req_h, req_v,
                nu_h, nu_v, err_h, err_v, sat_h, sat_v,
                cross_run_feats,
            ) = self._compute_dual_signals(
                probs, inc, rt_f, rl_f, h_idx, v_idx, th_f, tv_f, nu_r, cell_mask_f, run_mask_f
            )

            # A. Cell -> Run Factor Update (Lagrange Step)
            z_c_norm = self.norm_c_msg(z_c) * cell_mask_f.unsqueeze(-1)
            z_r_norm = self.norm_r_msg(z_r) * run_mask_f.unsqueeze(-1)
            m_c2r = torch.matmul(inc_mean, self.W_c2r(z_c_norm))

            run_feat_parts = [
                x_run, z_r_norm, m_c2r,
                run_occ / 3.0, run_legal, rset_probs,
                run_err, run_err_pc, run_dup, nu_r, run_sat,
            ]
            if cross_run_feats is not None:
                run_feat_parts.extend(cross_run_feats)
            run_feat = torch.cat(run_feat_parts, dim=-1)
            u_r = (z_r_norm + self.run_msg_mlp(run_feat)) * run_mask_f.unsqueeze(-1)
            z_r, H_r = self.run_mimo.step_inference(u_r, H_r, run_mask)

            z_r_out_norm = self.norm_r_out(z_r) * run_mask_f.unsqueeze(-1)
            run_logits = self.run_head(z_r_out_norm)
            rset_probs = torch.sigmoid(run_logits) * run_mask_f.unsqueeze(-1)

            # B. Run -> Cell Variable Update (Combinatorial + Lagrange Response)
            r_msg = self.W_r2c(z_r_out_norm)
            m_h = self._gather_run_to_cell(r_msg, h_idx) * cell_mask_f.unsqueeze(-1)
            m_v = self._gather_run_to_cell(r_msg, v_idx) * cell_mask_f.unsqueeze(-1)
            rset_h = self._gather_run_to_cell(rset_probs, h_idx) * cell_mask_f.unsqueeze(-1)
            rset_v = self._gather_run_to_cell(rset_probs, v_idx) * cell_mask_f.unsqueeze(-1)

            cell_feat_parts = [
                x_cell, z_c_norm, m_h, m_v,
                occ_h, occ_v, aff_h, aff_v, rset_h, rset_v, probs,
                req_h / 9.0, req_v / 9.0, nu_h, nu_v, err_h, err_v, sat_h, sat_v,
            ]
            if cross_run_feats is not None:
                cell_feat_parts.extend([
                    (nu_h - nu_v) * cell_mask_f.unsqueeze(-1),
                    (err_h - err_v) * cell_mask_f.unsqueeze(-1),
                ])
            cell_feat = torch.cat(cell_feat_parts, dim=-1)
            u_c = (z_c_norm + self.cell_msg_mlp(cell_feat)) * cell_mask_f.unsqueeze(-1)
            z_c, H_c = self.cell_mimo.step_inference(u_c, H_c, cell_mask)

            cell_logits = self.head(self.norm_c_out(z_c))
            pred_probs = F.softmax(cell_logits, dim=-1)
            probs = torch.where(fixed_mask.unsqueeze(-1), fixed_onehot, pred_probs) * cell_mask_f.unsqueeze(-1)

            step_cell_logits.append(cell_logits)
            step_run_logits.append(run_logits)

        out = (step_cell_logits, step_run_logits) if return_all_steps else (step_cell_logits[-1], step_run_logits[-1])
        if return_final_z_rms:
            active_z = z_c[cell_mask].detach().float()
            z_rms = active_z.pow(2).mean().sqrt().item() if active_z.numel() > 0 else 0.0
            return out, z_rms
        return out

    @torch.no_grad()
    def local_forward_and_update(
        self,
        batch: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
        recycle_steps: int = 0,
        label_smoothing: float = 0.05,
        run_loss_weight: float = 0.4,
        arith_loss_weight: float = 0.0,
        return_solved_mask: bool = False,
    ):
        """
        100% ZERO-BACKPROP training pass (strictly inside `@torch.no_grad()`):
          - ZERO `loss.backward()`, ZERO autograd graph, ZERO weight transport!
          - Direct local supervision on BOTH Cells (9-way CE) AND Runs (9-bit BCE),
            plus 1-hop KP message feedback from Cells -> Runs via `B_r2c`.
          - Exact forward-mode `e-prop` eligibility traces (`e_X`, `beta_bar`) on BOTH
            Cell and Run Gated-DeltaNet MIMO cells!
        Returns: (cell_loss_avg, run_loss_avg)
        """
        assert not torch.is_grad_enabled(), "local_forward_and_update must run with grad disabled (ZERO backprop)!"

        K = num_steps or self.num_steps
        cell_mask = batch["cell_mask"]
        run_mask = batch["run_mask"]
        h_idx = batch["cell_h_run"]
        v_idx = batch["cell_v_run"]
        inc = batch["inc"].float()
        rt = batch["run_target"]
        rl = batch["run_len"]
        run_legal = batch["run_legal"].float()
        fixed_digits = batch["fixed_digits"]
        solution = batch["solution"]
        run_sol_set = batch["run_solution_set"].float()

        B, M = cell_mask.shape
        R = run_mask.shape[1]
        device = cell_mask.device
        Hc, Hr, N, P, Rk, Mdim = self.Hc, self.Hr, self.N, self.P, self.R, self.msg_dim

        for p in self.parameters():
            p.grad = None

        (
            x_run, x_cell, run_sc_in, cell_sc_in,
            fixed_mask, fixed_onehot, probs, rset_probs,
            cell_mask_f, run_mask_f, rt_f, rl_f, th_f, tv_f,
        ) = self._embed_static(batch)

        x_run_f = x_run.float()
        x_cell_f = x_cell.float()
        z_r = x_run_f
        z_c = x_cell_f
        H_r = torch.zeros((B, R, N, P), dtype=torch.float32, device=device)
        H_c = torch.zeros((B, M, N, P), dtype=torch.float32, device=device)
        e_X_r = torch.zeros((B, R, N, Rk, Hr), dtype=torch.float32, device=device)
        e_X_c = torch.zeros((B, M, N, Rk, Hc), dtype=torch.float32, device=device)
        bbar_r = torch.zeros((B, R, N, P), dtype=torch.float32, device=device)
        bbar_c = torch.zeros((B, M, N, P), dtype=torch.float32, device=device)
        w_state_r = {} if self.cell_type == "gdn2" else None
        w_state_c = {} if self.cell_type == "gdn2" else None
        nu_r = torch.zeros((B, R, 1), dtype=torch.float32, device=device)

        inc_mean = inc / rl_f.unsqueeze(-1)  # (B, R, M)

        # Targets & normalizers
        targets = (solution - 1).clamp(0, 8)
        y_oh = F.one_hot(targets, num_classes=9).float()
        if label_smoothing > 0.0:
            y_target = (1.0 - label_smoothing) * y_oh + (label_smoothing / 9.0)
            r_target = run_sol_set * (1.0 - label_smoothing) + 0.5 * label_smoothing
        else:
            y_target = y_oh
            r_target = run_sol_set

        cell_denom = cell_mask_f.sum().clamp(min=1.0)
        run_denom = (run_mask_f.sum() * 9.0).clamp(min=1.0)
        weight_sum = sum((k + 1) / float(K) for k in range(K))

        # Forward weights (used ONLY in forward pass!)
        w_c2r = self.W_c2r.weight.float()
        w_r2c = self.W_r2c.weight.float()
        w_rmsg0, b_rmsg0 = self.run_msg_mlp[0].weight.float(), self.run_msg_mlp[0].bias.float()
        w_rmsg2, b_rmsg2 = self.run_msg_mlp[2].weight.float(), self.run_msg_mlp[2].bias.float()
        w_cmsg0, b_cmsg0 = self.cell_msg_mlp[0].weight.float(), self.cell_msg_mlp[0].bias.float()
        w_cmsg2, b_cmsg2 = self.cell_msg_mlp[2].weight.float(), self.cell_msg_mlp[2].bias.float()
        w_rhead, b_rhead = self.run_head.weight.float(), self.run_head.bias.float()
        w_head, b_head = self.head.weight.float(), self.head.bias.float()

        # KP feedback twins (used ONLY in feedback pass — ZERO weight transport!)
        B_head = self.B_head.float()
        B_run_head = self.B_run_head.float()
        B_c_msg2 = self.B_c_msg2.float()
        B_c_msg0 = self.B_c_msg0.float()
        B_r_msg2 = self.B_r_msg2.float()
        B_r_msg0 = self.B_r_msg0.float()
        B_r2c = self.B_r2c.float()

        total_cell_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_run_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_iters = recycle_steps + K
        d_grid = self.digits_vec.view(1, 1, 9)
        y_val = solution.float().unsqueeze(-1) * cell_mask_f.unsqueeze(-1)
        last_preds = None

        for step_idx in range(total_iters):
            is_warmup = step_idx < recycle_steps

            # ---------------------------------------------------------
            # A. FORWARD PASS + FORWARD E-PROP ELIGIBILITY TRACES
            # ---------------------------------------------------------
            (
                run_occ, run_dup, run_err, run_err_pc, nu_r, run_sat,
                occ_h, occ_v, aff_h, aff_v, req_h, req_v,
                nu_h, nu_v, err_h, err_v, sat_h, sat_v,
                cross_run_feats,
            ) = self._compute_dual_signals(
                probs, inc, rt_f, rl_f, h_idx, v_idx, th_f, tv_f, nu_r, cell_mask_f, run_mask_f
            )

            z_c_norm, zc_unit_msg, zc_inv_msg = _rmsnorm_forward_parts(z_c, self.norm_c_msg.weight)
            z_c_norm = z_c_norm * cell_mask_f.unsqueeze(-1)
            z_r_norm, zr_unit_msg, zr_inv_msg = _rmsnorm_forward_parts(z_r, self.norm_r_msg.weight)
            z_r_norm = z_r_norm * run_mask_f.unsqueeze(-1)

            m_c2r = torch.matmul(inc_mean, F.linear(z_c_norm, w_c2r))
            run_feat_parts = [
                x_run_f, z_r_norm, m_c2r,
                run_occ / 3.0, run_legal, rset_probs,
                run_err, run_err_pc, run_dup, nu_r, run_sat,
            ]
            if cross_run_feats is not None:
                run_feat_parts.extend(cross_run_feats)
            run_feat = torch.cat(run_feat_parts, dim=-1)
            pre_rmsg_h = F.linear(run_feat, w_rmsg0, b_rmsg0)
            rmsg_h = F.silu(pre_rmsg_h)
            u_r = (z_r_norm + F.linear(rmsg_h, w_rmsg2, b_rmsg2)) * run_mask_f.unsqueeze(-1)

            z_r, H_r, e_X_r, bbar_r, r_cache = self.run_mimo.forward_with_traces(
                u_r, H_r, e_X_r, bbar_r, run_mask_f, w_state=w_state_r
            )

            z_r_out_norm, zr_unit_out, zr_inv_out = _rmsnorm_forward_parts(z_r, self.norm_r_out.weight)
            z_r_out_norm = z_r_out_norm * run_mask_f.unsqueeze(-1)
            run_logits = F.linear(z_r_out_norm, w_rhead, b_rhead)
            rset_probs = torch.sigmoid(run_logits) * run_mask_f.unsqueeze(-1)

            r_msg = F.linear(z_r_out_norm, w_r2c)
            m_h = self._gather_run_to_cell(r_msg, h_idx) * cell_mask_f.unsqueeze(-1)
            m_v = self._gather_run_to_cell(r_msg, v_idx) * cell_mask_f.unsqueeze(-1)
            rset_h = self._gather_run_to_cell(rset_probs, h_idx) * cell_mask_f.unsqueeze(-1)
            rset_v = self._gather_run_to_cell(rset_probs, v_idx) * cell_mask_f.unsqueeze(-1)

            cell_feat_parts = [
                x_cell_f, z_c_norm, m_h, m_v,
                occ_h, occ_v, aff_h, aff_v, rset_h, rset_v, probs,
                req_h / 9.0, req_v / 9.0, nu_h, nu_v, err_h, err_v, sat_h, sat_v,
            ]
            if cross_run_feats is not None:
                cell_feat_parts.extend([
                    (nu_h - nu_v) * cell_mask_f.unsqueeze(-1),
                    (err_h - err_v) * cell_mask_f.unsqueeze(-1),
                ])
            cell_feat = torch.cat(cell_feat_parts, dim=-1)
            pre_cmsg_h = F.linear(cell_feat, w_cmsg0, b_cmsg0)
            cmsg_h = F.silu(pre_cmsg_h)
            u_c = (z_c_norm + F.linear(cmsg_h, w_cmsg2, b_cmsg2)) * cell_mask_f.unsqueeze(-1)

            z_c, H_c, e_X_c, bbar_c, c_cache = self.cell_mimo.forward_with_traces(
                u_c, H_c, e_X_c, bbar_c, cell_mask_f, w_state=w_state_c
            )

            z_c_out_norm, zc_unit_out, zc_inv_out = _rmsnorm_forward_parts(z_c, self.norm_c_out.weight)
            z_c_out_norm = z_c_out_norm * cell_mask_f.unsqueeze(-1)
            cell_logits = F.linear(z_c_out_norm, w_head, b_head)
            pred_probs = F.softmax(cell_logits, dim=-1)
            probs = torch.where(fixed_mask.unsqueeze(-1), fixed_onehot, pred_probs) * cell_mask_f.unsqueeze(-1)
            if return_solved_mask and step_idx == total_iters - 1:
                last_preds = torch.where(fixed_mask, fixed_digits, cell_logits.argmax(dim=-1) + 1)

            if is_warmup:
                continue

            # ---------------------------------------------------------
            # B. 100% LOCAL ZERO-BACKPROP UPDATE (KOLEN-POLLACK + E-PROP)
            # ---------------------------------------------------------
            k = step_idx - recycle_steps
            w_k = ((k + 1) / float(K)) / weight_sum

            # Losses (accumulated on GPU to avoid per-step CUDA sync)
            log_p = F.log_softmax(cell_logits, dim=-1)
            ce = -(y_target * log_p).sum(dim=-1) * cell_mask_f
            total_cell_loss = total_cell_loss + w_k * (ce.sum() / cell_denom)

            bce = F.binary_cross_entropy_with_logits(run_logits, r_target, reduction="none") * run_mask_f.unsqueeze(-1)
            total_run_loss = total_run_loss + w_k * (bce.sum() / run_denom)

            # 1. Cell Head (exact softmax-CE delta rule + optional analytical Arithmetic/Ordinal signal + KP twin B_head)
            e_cell_logits = (w_k * cell_mask_f / cell_denom).unsqueeze(-1) * (pred_probs - y_target)
            if arith_loss_weight > 0.0:
                mu_p = (pred_probs * d_grid).sum(dim=-1, keepdim=True) * cell_mask_f.unsqueeze(-1)
                rsum_p = torch.matmul(inc, mu_p)
                rerr_p = (rsum_p - rt_f.unsqueeze(-1)) * run_mask_f.unsqueeze(-1)
                err_hp = self._gather_run_to_cell(rerr_p, h_idx)
                err_vp = self._gather_run_to_cell(rerr_p, v_idx)
                # Exact analytical gradient of (1/(2*N)) * [sum_r (err_r/4)^2 + sum_i ((mu_i - y_i)/4)^2]
                d_mu = (err_hp + err_vp + (mu_p - y_val)) * (1.0 / 16.0)
                d_arith = (w_k * arith_loss_weight * cell_mask_f / cell_denom).unsqueeze(-1) * d_mu * pred_probs * (d_grid - mu_p)
                e_cell_logits = e_cell_logits + d_arith
            ec_2d = e_cell_logits.reshape(-1, 9)
            d_head = torch.matmul(ec_2d.t(), z_c_out_norm.reshape(-1, Hc))
            _accum_grad(self.head.weight, d_head)
            _accum_grad(self.head.bias, ec_2d.sum(dim=0))
            _accum_grad(self.B_head, d_head)

            L_zc_out = torch.matmul(e_cell_logits, B_head)
            L_zc, g_norm_cout = _rmsnorm_local_signal(L_zc_out, zc_unit_out, zc_inv_out, self.norm_c_out.weight)
            _accum_grad(self.norm_c_out.weight, g_norm_cout)

            # 2. Cell Gated-DeltaNet MIMO Cell (exact KP + forward e-prop trace e_X_c)
            L_uc = self.cell_mimo.local_kp_update(L_zc, e_X_c, bbar_c, c_cache, cell_mask_f)

            # 3. Cell Message MLP (exact KP twins B_c_msg2 & B_c_msg0)
            L_uc_2d = L_uc.reshape(-1, Hc)
            d_cmsg2 = torch.matmul(L_uc_2d.t(), cmsg_h.reshape(-1, Hc * 2))
            _accum_grad(self.cell_msg_mlp[2].weight, d_cmsg2)
            _accum_grad(self.cell_msg_mlp[2].bias, L_uc_2d.sum(dim=0))
            _accum_grad(self.B_c_msg2, d_cmsg2)

            L_cmsg_h = torch.matmul(L_uc, B_c_msg2) * _silu_deriv(pre_cmsg_h)
            L_cmsg_h_2d = L_cmsg_h.reshape(-1, Hc * 2)
            d_cmsg0 = torch.matmul(L_cmsg_h_2d.t(), cell_feat.reshape(-1, self.cell_msg_in_dim))
            _accum_grad(self.cell_msg_mlp[0].weight, d_cmsg0)
            _accum_grad(self.cell_msg_mlp[0].bias, L_cmsg_h_2d.sum(dim=0))
            _accum_grad(self.B_c_msg0, d_cmsg0)

            L_cfeat = torch.matmul(L_cmsg_h, B_c_msg0)
            L_xcell = L_cfeat[:, :, 0:Hc] * cell_mask_f.unsqueeze(-1)
            L_zcnorm = L_cfeat[:, :, Hc : 2 * Hc] * cell_mask_f.unsqueeze(-1)
            L_mh = L_cfeat[:, :, 2 * Hc : 2 * Hc + Mdim] * cell_mask_f.unsqueeze(-1)
            L_mv = L_cfeat[:, :, 2 * Hc + Mdim : 2 * Hc + 2 * Mdim] * cell_mask_f.unsqueeze(-1)

            # Update Cell static embeddings & norm_c_msg
            _, g_norm_cmsg = _rmsnorm_local_signal(
                (L_uc + L_zcnorm) * cell_mask_f.unsqueeze(-1), zc_unit_msg, zc_inv_msg, self.norm_c_msg.weight
            )
            _accum_grad(self.norm_c_msg.weight, g_norm_cmsg)

            Lx_c_2d = L_xcell.reshape(-1, Hc)
            _accum_grad(self.cell_feat_proj.weight, torch.matmul(Lx_c_2d.t(), cell_sc_in.reshape(-1, 15)))
            _accum_grad(self.cell_feat_proj.bias, Lx_c_2d.sum(dim=0))

            g_dig = torch.zeros_like(self.digit_emb.weight, dtype=torch.float32)
            g_dig.index_add_(0, fixed_digits.clamp(0, 9).reshape(-1), Lx_c_2d)
            _accum_grad(self.digit_emb.weight, g_dig)

            # 4. 1-Hop Cell -> Run KP Feedback + Direct Local Run-Set BCE Supervision!
            # Scatter L_mh (to h_idx) and L_mv (to v_idx) onto Run nodes (B, R, Mdim)
            L_rmsg = torch.zeros((B, R, Mdim), dtype=torch.float32, device=device)
            L_rmsg.scatter_add_(1, h_idx.unsqueeze(-1).expand(-1, -1, Mdim), L_mh)
            L_rmsg.scatter_add_(1, v_idx.unsqueeze(-1).expand(-1, -1, Mdim), L_mv)
            L_rmsg = L_rmsg * run_mask_f.unsqueeze(-1)

            d_r2c = torch.matmul(L_rmsg.reshape(-1, Mdim).t(), z_r_out_norm.reshape(-1, Hr))
            _accum_grad(self.W_r2c.weight, d_r2c)
            _accum_grad(self.B_r2c, d_r2c)

            # Direct local Run-Set Head BCE signal (exact sigmoid-BCE delta rule + KP twin B_run_head)
            if run_loss_weight > 0.0:
                e_run_logits = (w_k * run_loss_weight * run_mask_f / run_denom).unsqueeze(-1) * (rset_probs - r_target)
                er_2d = e_run_logits.reshape(-1, 9)
                d_rhead = torch.matmul(er_2d.t(), z_r_out_norm.reshape(-1, Hr))
                _accum_grad(self.run_head.weight, d_rhead)
                _accum_grad(self.run_head.bias, er_2d.sum(dim=0))
                _accum_grad(self.B_run_head, d_rhead)
                L_zr_from_head = torch.matmul(e_run_logits, B_run_head)
            else:
                L_zr_from_head = 0.0

            # Total Run output learning signal (from Cells via B_r2c + direct Run-set supervision)
            L_zr_out_norm = (torch.matmul(L_rmsg, B_r2c) + L_zr_from_head) * run_mask_f.unsqueeze(-1)
            L_zr, g_norm_rout = _rmsnorm_local_signal(L_zr_out_norm, zr_unit_out, zr_inv_out, self.norm_r_out.weight)
            _accum_grad(self.norm_r_out.weight, g_norm_rout)

            # 5. Run Gated-DeltaNet MIMO Cell (exact KP + forward e-prop trace e_X_r)
            L_ur = self.run_mimo.local_kp_update(L_zr, e_X_r, bbar_r, r_cache, run_mask_f)

            # 6. Run Message MLP (exact KP twins B_r_msg2 & B_r_msg0) + W_c2r
            L_ur_2d = L_ur.reshape(-1, Hr)
            d_rmsg2 = torch.matmul(L_ur_2d.t(), rmsg_h.reshape(-1, Hr * 2))
            _accum_grad(self.run_msg_mlp[2].weight, d_rmsg2)
            _accum_grad(self.run_msg_mlp[2].bias, L_ur_2d.sum(dim=0))
            _accum_grad(self.B_r_msg2, d_rmsg2)

            L_rmsg_h = torch.matmul(L_ur, B_r_msg2) * _silu_deriv(pre_rmsg_h)
            L_rmsg_h_2d = L_rmsg_h.reshape(-1, Hr * 2)
            d_rmsg0 = torch.matmul(L_rmsg_h_2d.t(), run_feat.reshape(-1, self.run_msg_in_dim))
            _accum_grad(self.run_msg_mlp[0].weight, d_rmsg0)
            _accum_grad(self.run_msg_mlp[0].bias, L_rmsg_h_2d.sum(dim=0))
            _accum_grad(self.B_r_msg0, d_rmsg0)

            L_rfeat = torch.matmul(L_rmsg_h, B_r_msg0)
            L_xrun = L_rfeat[:, :, 0:Hr] * run_mask_f.unsqueeze(-1)
            L_zrnorm = L_rfeat[:, :, Hr : 2 * Hr] * run_mask_f.unsqueeze(-1)
            L_mc2r = L_rfeat[:, :, 2 * Hr : 2 * Hr + Mdim] * run_mask_f.unsqueeze(-1)

            # Update W_c2r via transpose incidence: inc_mean^T @ L_mc2r -> (B, M, Mdim)
            L_c2r_cell = torch.matmul(inc_mean.transpose(1, 2), L_mc2r) * cell_mask_f.unsqueeze(-1)
            _accum_grad(self.W_c2r.weight, torch.matmul(L_c2r_cell.reshape(-1, Mdim).t(), z_c_norm.reshape(-1, Hc)))

            _, g_norm_rmsg = _rmsnorm_local_signal(
                (L_ur + L_zrnorm) * run_mask_f.unsqueeze(-1), zr_unit_msg, zr_inv_msg, self.norm_r_msg.weight
            )
            _accum_grad(self.norm_r_msg.weight, g_norm_rmsg)

            Lx_r_2d = L_xrun.reshape(-1, Hr)
            _accum_grad(self.run_scalar_proj.weight, torch.matmul(Lx_r_2d.t(), run_sc_in.reshape(-1, 12)))
            _accum_grad(self.run_scalar_proj.bias, Lx_r_2d.sum(dim=0))

            g_rt = torch.zeros_like(self.run_target_emb.weight, dtype=torch.float32)
            g_rt.index_add_(0, rt.clamp(0, 45).reshape(-1), Lx_r_2d)
            _accum_grad(self.run_target_emb.weight, g_rt)

            g_rl = torch.zeros_like(self.run_len_emb.weight, dtype=torch.float32)
            g_rl.index_add_(0, rl.clamp(0, 9).reshape(-1), Lx_r_2d)
            _accum_grad(self.run_len_emb.weight, g_rl)

        if return_solved_mask:
            solved_mask = self._verify_batch_preds(last_preds, cell_mask, run_mask, inc, rt)
            return float(total_cell_loss.item()), float(total_run_loss.item()), solved_mask
        return float(total_cell_loss.item()), float(total_run_loss.item())

    @torch.no_grad()
    def local_rlvr_grpo_update(
        self,
        batch: Dict[str, torch.Tensor],
        num_steps: int = 24,
        group_size: int = 8,
        temperature: float = 0.7,
        init_noise: float = 0.08,
        run_bonus_weight: float = 0.2,
    ) -> Tuple[float, float, float]:
        """
        100% ZERO-BACKPROP, 100% LABEL-FREE Online RLVR (GRPO + e-prop):
          - NEVER reads `solution` or `run_solution_set`!
          - Replicates each unlabeled board `G = group_size` times (g=0 greedy, g=1..G-1
            explored via legal-masked initial belief jitter + temperature sampling).
          - Scores each rollout purely with the exact Kakuro rules verifier:
                R_g = (valid_runs / total_runs) + 1.0 * I[full_board_solved]
          - Modulates Kolen-Pollack + forward `e-prop` traces `e_X` by the scalar
            group-relative advantage A_g = (R_g - mean(R)) / (std(R) + eps)
            (three-factor dopamine-like RPE x eligibility trace!).
        Returns: (mean_reward, greedy_solved_frac, any_group_solved_frac)
        """
        assert not torch.is_grad_enabled(), "local_rlvr_grpo_update must run with grad disabled!"

        B0, M = batch["cell_mask"].shape
        G = max(2, int(group_size))
        B = B0 * G
        device = batch["cell_mask"].device
        Hc, Hr, N, P, Rk, Mdim = self.Hc, self.Hr, self.N, self.P, self.R, self.msg_dim

        # Expand unlabeled board tensors by G (NEVER touching `solution` or `run_solution_set`!)
        rep_keys = (
            "cell_mask", "run_mask", "cell_h_run", "cell_v_run", "inc",
            "run_target", "run_len", "run_legal", "cell_legal", "fixed_digits",
        )
        g_batch = {
            k: batch[k].repeat_interleave(G, dim=0)
            for k in rep_keys
        }

        cell_mask = g_batch["cell_mask"]
        run_mask = g_batch["run_mask"]
        h_idx = g_batch["cell_h_run"]
        v_idx = g_batch["cell_v_run"]
        inc = g_batch["inc"].float()
        rt = g_batch["run_target"]
        rl = g_batch["run_len"]
        run_legal = g_batch["run_legal"].float()
        fixed_digits = g_batch["fixed_digits"]
        R = run_mask.shape[1]

        for p in self.parameters():
            p.grad = None

        (
            x_run, x_cell, run_sc_in, cell_sc_in,
            fixed_mask, fixed_onehot, probs, rset_probs,
            cell_mask_f, run_mask_f, rt_f, rl_f, th_f, tv_f,
        ) = self._embed_static(g_batch)

        # Stochastic basin exploration on g=1..G-1 (keep g=0 deterministic greedy!)
        if init_noise > 0.0:
            is_explore = (torch.arange(B, device=device) % G) != 0
            noise = torch.randn_like(probs) * init_noise
            legal_f = g_batch["cell_legal"].float()
            noisy_p = (probs + noise * legal_f).clamp(min=1e-4) * legal_f
            noisy_p = noisy_p / noisy_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            probs = torch.where(
                (is_explore.view(B, 1, 1) & (~fixed_mask.unsqueeze(-1)) & cell_mask.unsqueeze(-1)),
                noisy_p,
                probs,
            ) * cell_mask_f.unsqueeze(-1)

        x_run_f = x_run.float()
        x_cell_f = x_cell.float()
        z_r = x_run_f
        z_c = x_cell_f
        H_r = torch.zeros((B, R, N, P), dtype=torch.float32, device=device)
        H_c = torch.zeros((B, M, N, P), dtype=torch.float32, device=device)
        e_X_r = torch.zeros((B, R, N, Rk, Hr), dtype=torch.float32, device=device)
        e_X_c = torch.zeros((B, M, N, Rk, Hc), dtype=torch.float32, device=device)
        bbar_r = torch.zeros((B, R, N, P), dtype=torch.float32, device=device)
        bbar_c = torch.zeros((B, M, N, P), dtype=torch.float32, device=device)
        w_state_r = {} if self.cell_type == "gdn2" else None
        w_state_c = {} if self.cell_type == "gdn2" else None
        nu_r = torch.zeros((B, R, 1), dtype=torch.float32, device=device)
        inc_mean = inc / rl_f.unsqueeze(-1)

        w_c2r = self.W_c2r.weight.float()
        w_r2c = self.W_r2c.weight.float()
        w_rmsg0, b_rmsg0 = self.run_msg_mlp[0].weight.float(), self.run_msg_mlp[0].bias.float()
        w_rmsg2, b_rmsg2 = self.run_msg_mlp[2].weight.float(), self.run_msg_mlp[2].bias.float()
        w_cmsg0, b_cmsg0 = self.cell_msg_mlp[0].weight.float(), self.cell_msg_mlp[0].bias.float()
        w_cmsg2, b_cmsg2 = self.cell_msg_mlp[2].weight.float(), self.cell_msg_mlp[2].bias.float()
        w_rhead, b_rhead = self.run_head.weight.float(), self.run_head.bias.float()
        w_head, b_head = self.head.weight.float(), self.head.bias.float()

        B_head = self.B_head.float()
        B_run_head = self.B_run_head.float()
        B_c_msg2 = self.B_c_msg2.float()
        B_c_msg0 = self.B_c_msg0.float()
        B_r_msg2 = self.B_r_msg2.float()
        B_r_msg0 = self.B_r_msg0.float()
        B_r2c = self.B_r2c.float()

        # Run K steps forward with live e-prop traces
        for step_idx in range(num_steps):
            (
                run_occ, run_dup, run_err, run_err_pc, nu_r, run_sat,
                occ_h, occ_v, aff_h, aff_v, req_h, req_v,
                nu_h, nu_v, err_h, err_v, sat_h, sat_v,
                cross_run_feats,
            ) = self._compute_dual_signals(
                probs, inc, rt_f, rl_f, h_idx, v_idx, th_f, tv_f, nu_r, cell_mask_f, run_mask_f
            )

            z_c_norm, zc_unit_msg, zc_inv_msg = _rmsnorm_forward_parts(z_c, self.norm_c_msg.weight)
            z_c_norm = z_c_norm * cell_mask_f.unsqueeze(-1)
            z_r_norm, zr_unit_msg, zr_inv_msg = _rmsnorm_forward_parts(z_r, self.norm_r_msg.weight)
            z_r_norm = z_r_norm * run_mask_f.unsqueeze(-1)

            m_c2r = torch.matmul(inc_mean, F.linear(z_c_norm, w_c2r))
            run_feat_parts = [
                x_run_f, z_r_norm, m_c2r,
                run_occ / 3.0, run_legal, rset_probs,
                run_err, run_err_pc, run_dup, nu_r, run_sat,
            ]
            if cross_run_feats is not None:
                run_feat_parts.extend(cross_run_feats)
            run_feat = torch.cat(run_feat_parts, dim=-1)
            pre_rmsg_h = F.linear(run_feat, w_rmsg0, b_rmsg0)
            rmsg_h = F.silu(pre_rmsg_h)
            u_r = (z_r_norm + F.linear(rmsg_h, w_rmsg2, b_rmsg2)) * run_mask_f.unsqueeze(-1)

            z_r, H_r, e_X_r, bbar_r, r_cache = self.run_mimo.forward_with_traces(
                u_r, H_r, e_X_r, bbar_r, run_mask_f, w_state=w_state_r
            )

            z_r_out_norm, zr_unit_out, zr_inv_out = _rmsnorm_forward_parts(z_r, self.norm_r_out.weight)
            z_r_out_norm = z_r_out_norm * run_mask_f.unsqueeze(-1)
            run_logits = F.linear(z_r_out_norm, w_rhead, b_rhead)
            rset_probs = torch.sigmoid(run_logits) * run_mask_f.unsqueeze(-1)

            r_msg = F.linear(z_r_out_norm, w_r2c)
            m_h = self._gather_run_to_cell(r_msg, h_idx) * cell_mask_f.unsqueeze(-1)
            m_v = self._gather_run_to_cell(r_msg, v_idx) * cell_mask_f.unsqueeze(-1)
            rset_h = self._gather_run_to_cell(rset_probs, h_idx) * cell_mask_f.unsqueeze(-1)
            rset_v = self._gather_run_to_cell(rset_probs, v_idx) * cell_mask_f.unsqueeze(-1)

            cell_feat_parts = [
                x_cell_f, z_c_norm, m_h, m_v,
                occ_h, occ_v, aff_h, aff_v, rset_h, rset_v, probs,
                req_h / 9.0, req_v / 9.0, nu_h, nu_v, err_h, err_v, sat_h, sat_v,
            ]
            if cross_run_feats is not None:
                cell_feat_parts.extend([
                    (nu_h - nu_v) * cell_mask_f.unsqueeze(-1),
                    (err_h - err_v) * cell_mask_f.unsqueeze(-1),
                ])
            cell_feat = torch.cat(cell_feat_parts, dim=-1)
            pre_cmsg_h = F.linear(cell_feat, w_cmsg0, b_cmsg0)
            cmsg_h = F.silu(pre_cmsg_h)
            u_c = (z_c_norm + F.linear(cmsg_h, w_cmsg2, b_cmsg2)) * cell_mask_f.unsqueeze(-1)

            z_c, H_c, e_X_c, bbar_c, c_cache = self.cell_mimo.forward_with_traces(
                u_c, H_c, e_X_c, bbar_c, cell_mask_f, w_state=w_state_c
            )

            z_c_out_norm, zc_unit_out, zc_inv_out = _rmsnorm_forward_parts(z_c, self.norm_c_out.weight)
            z_c_out_norm = z_c_out_norm * cell_mask_f.unsqueeze(-1)
            cell_logits = F.linear(z_c_out_norm, w_head, b_head)
            pred_probs = F.softmax(cell_logits, dim=-1)
            probs = torch.where(fixed_mask.unsqueeze(-1), fixed_onehot, pred_probs) * cell_mask_f.unsqueeze(-1)

        # Sample discrete actions at final step (g=0 greedy, g=1..G-1 temperature sampled)
        greedy_act = cell_logits.argmax(dim=-1)  # (B, M) in 0..8
        if temperature > 0.0:
            samp_p = F.softmax(cell_logits / max(1e-3, temperature), dim=-1)
            samp_act = torch.multinomial(samp_p.reshape(-1, 9), 1).view(B, M)
            is_greedy = (torch.arange(B, device=device) % G) == 0
            act_idx = torch.where(is_greedy.unsqueeze(1), greedy_act, samp_act)
        else:
            act_idx = greedy_act
        act_digits = torch.where(fixed_mask, fixed_digits, act_idx + 1)
        act_onehot = F.one_hot((act_digits - 1).clamp(0, 8), num_classes=9).float() * cell_mask_f.unsqueeze(-1)

        # Exact Verifiable Reward (100% label-free!)
        act_f = (act_digits.float() * cell_mask_f).unsqueeze(-1)
        run_sum = torch.matmul(inc, act_f).squeeze(-1).round().long()
        run_occ_d = torch.matmul(inc, act_onehot)  # (B, R, 9)
        run_sum_ok = (run_sum == rt) & run_mask
        run_dup_ok = (run_occ_d.amax(dim=-1) <= 1.0 + 1e-4) & run_mask
        run_valid = run_sum_ok & run_dup_ok
        all_valid = (run_valid | (~run_mask)).all(dim=-1)  # (B,)

        frac_valid = run_valid.float().sum(dim=-1) / run_mask_f.sum(dim=-1).clamp(min=1.0)
        reward = frac_valid + 1.0 * all_valid.float()  # [0..1) partial, 2.0 exact solve

        r_grp = reward.view(B0, G)
        r_mean = r_grp.mean(dim=1, keepdim=True)
        r_std = r_grp.std(dim=1, keepdim=True)
        adv = torch.where(r_std > 1e-4, (r_grp - r_mean) / (r_std + 1e-5), torch.zeros_like(r_grp))
        adv = adv.clamp(-2.5, 2.5).reshape(B)

        greedy_solved = all_valid.view(B0, G)[:, 0].float().mean().item()
        any_solved = all_valid.view(B0, G).any(dim=1).float().mean().item()
        mean_r = reward.mean().item()

        if adv.abs().max().item() < 1e-6:
            return mean_r, greedy_solved, any_solved

        # Zero-Backprop RLVR local update: d(-A * log pi(a))/dz = A * (p - one_hot(a))
        cell_denom = cell_mask_f.sum().clamp(min=1.0)
        e_cell_logits = (adv.unsqueeze(1) * cell_mask_f / cell_denom).unsqueeze(-1) * (pred_probs - act_onehot)

        ec_2d = e_cell_logits.reshape(-1, 9)
        d_head = torch.matmul(ec_2d.t(), z_c_out_norm.reshape(-1, Hc))
        _accum_grad(self.head.weight, d_head)
        _accum_grad(self.head.bias, ec_2d.sum(dim=0))
        _accum_grad(self.B_head, d_head)

        L_zc_out = torch.matmul(e_cell_logits, B_head)
        L_zc, g_norm_cout = _rmsnorm_local_signal(L_zc_out, zc_unit_out, zc_inv_out, self.norm_c_out.weight)
        _accum_grad(self.norm_c_out.weight, g_norm_cout)

        L_uc = self.cell_mimo.local_kp_update(L_zc, e_X_c, bbar_c, c_cache, cell_mask_f)

        L_uc_2d = L_uc.reshape(-1, Hc)
        d_cmsg2 = torch.matmul(L_uc_2d.t(), cmsg_h.reshape(-1, Hc * 2))
        _accum_grad(self.cell_msg_mlp[2].weight, d_cmsg2)
        _accum_grad(self.cell_msg_mlp[2].bias, L_uc_2d.sum(dim=0))
        _accum_grad(self.B_c_msg2, d_cmsg2)

        L_cmsg_h = torch.matmul(L_uc, B_c_msg2) * _silu_deriv(pre_cmsg_h)
        L_cmsg_h_2d = L_cmsg_h.reshape(-1, Hc * 2)
        d_cmsg0 = torch.matmul(L_cmsg_h_2d.t(), cell_feat.reshape(-1, self.cell_msg_in_dim))
        _accum_grad(self.cell_msg_mlp[0].weight, d_cmsg0)
        _accum_grad(self.cell_msg_mlp[0].bias, L_cmsg_h_2d.sum(dim=0))
        _accum_grad(self.B_c_msg0, d_cmsg0)

        L_cfeat = torch.matmul(L_cmsg_h, B_c_msg0)
        L_xcell = L_cfeat[:, :, 0:Hc] * cell_mask_f.unsqueeze(-1)
        L_zcnorm = L_cfeat[:, :, Hc : 2 * Hc] * cell_mask_f.unsqueeze(-1)
        L_mh = L_cfeat[:, :, 2 * Hc : 2 * Hc + Mdim] * cell_mask_f.unsqueeze(-1)
        L_mv = L_cfeat[:, :, 2 * Hc + Mdim : 2 * Hc + 2 * Mdim] * cell_mask_f.unsqueeze(-1)

        _, g_norm_cmsg = _rmsnorm_local_signal(
            (L_uc + L_zcnorm) * cell_mask_f.unsqueeze(-1), zc_unit_msg, zc_inv_msg, self.norm_c_msg.weight
        )
        _accum_grad(self.norm_c_msg.weight, g_norm_cmsg)

        Lx_c_2d = L_xcell.reshape(-1, Hc)
        _accum_grad(self.cell_feat_proj.weight, torch.matmul(Lx_c_2d.t(), cell_sc_in.reshape(-1, 15)))
        _accum_grad(self.cell_feat_proj.bias, Lx_c_2d.sum(dim=0))

        L_rmsg = torch.zeros((B, R, Mdim), dtype=torch.float32, device=device)
        L_rmsg.scatter_add_(1, h_idx.unsqueeze(-1).expand(-1, -1, Mdim), L_mh)
        L_rmsg.scatter_add_(1, v_idx.unsqueeze(-1).expand(-1, -1, Mdim), L_mv)
        L_rmsg = L_rmsg * run_mask_f.unsqueeze(-1)

        d_r2c = torch.matmul(L_rmsg.reshape(-1, Mdim).t(), z_r_out_norm.reshape(-1, Hr))
        _accum_grad(self.W_r2c.weight, d_r2c)
        _accum_grad(self.B_r2c, d_r2c)

        # Label-free verified valid-run reinforcement (only for positive-advantage valid runs!)
        if run_bonus_weight > 0.0:
            emp_rset = (run_occ_d > 0.5).float()
            pos_valid_mask = (adv.clamp(min=0.0).unsqueeze(1) * run_valid.float())
            run_denom = (run_mask_f.sum() * 9.0).clamp(min=1.0)
            e_run_logits = (run_bonus_weight * pos_valid_mask / run_denom).unsqueeze(-1) * (rset_probs - emp_rset)
            er_2d = e_run_logits.reshape(-1, 9)
            d_rhead = torch.matmul(er_2d.t(), z_r_out_norm.reshape(-1, Hr))
            _accum_grad(self.run_head.weight, d_rhead)
            _accum_grad(self.run_head.bias, er_2d.sum(dim=0))
            _accum_grad(self.B_run_head, d_rhead)
            L_zr_from_head = torch.matmul(e_run_logits, B_run_head)
        else:
            L_zr_from_head = 0.0

        L_zr_out_norm = (torch.matmul(L_rmsg, B_r2c) + L_zr_from_head) * run_mask_f.unsqueeze(-1)
        L_zr, g_norm_rout = _rmsnorm_local_signal(L_zr_out_norm, zr_unit_out, zr_inv_out, self.norm_r_out.weight)
        _accum_grad(self.norm_r_out.weight, g_norm_rout)

        L_ur = self.run_mimo.local_kp_update(L_zr, e_X_r, bbar_r, r_cache, run_mask_f)

        L_ur_2d = L_ur.reshape(-1, Hr)
        d_rmsg2 = torch.matmul(L_ur_2d.t(), rmsg_h.reshape(-1, Hr * 2))
        _accum_grad(self.run_msg_mlp[2].weight, d_rmsg2)
        _accum_grad(self.run_msg_mlp[2].bias, L_ur_2d.sum(dim=0))
        _accum_grad(self.B_r_msg2, d_rmsg2)

        L_rmsg_h = torch.matmul(L_ur, B_r_msg2) * _silu_deriv(pre_rmsg_h)
        L_rmsg_h_2d = L_rmsg_h.reshape(-1, Hr * 2)
        d_rmsg0 = torch.matmul(L_rmsg_h_2d.t(), run_feat.reshape(-1, self.run_msg_in_dim))
        _accum_grad(self.run_msg_mlp[0].weight, d_rmsg0)
        _accum_grad(self.run_msg_mlp[0].bias, L_rmsg_h_2d.sum(dim=0))
        _accum_grad(self.B_r_msg0, d_rmsg0)

        L_rfeat = torch.matmul(L_rmsg_h, B_r_msg0)
        L_xrun = L_rfeat[:, :, 0:Hr] * run_mask_f.unsqueeze(-1)
        L_zrnorm = L_rfeat[:, :, Hr : 2 * Hr] * run_mask_f.unsqueeze(-1)
        L_mc2r = L_rfeat[:, :, 2 * Hr : 2 * Hr + Mdim] * run_mask_f.unsqueeze(-1)

        L_c2r_cell = torch.matmul(inc_mean.transpose(1, 2), L_mc2r) * cell_mask_f.unsqueeze(-1)
        _accum_grad(self.W_c2r.weight, torch.matmul(L_c2r_cell.reshape(-1, Mdim).t(), z_c_norm.reshape(-1, Hc)))

        _, g_norm_rmsg = _rmsnorm_local_signal(
            (L_ur + L_zrnorm) * run_mask_f.unsqueeze(-1), zr_unit_msg, zr_inv_msg, self.norm_r_msg.weight
        )
        _accum_grad(self.norm_r_msg.weight, g_norm_rmsg)

        Lx_r_2d = L_xrun.reshape(-1, Hr)
        _accum_grad(self.run_scalar_proj.weight, torch.matmul(Lx_r_2d.t(), run_sc_in.reshape(-1, 12)))
        _accum_grad(self.run_scalar_proj.bias, Lx_r_2d.sum(dim=0))

        g_rt = torch.zeros_like(self.run_target_emb.weight, dtype=torch.float32)
        g_rt.index_add_(0, rt.clamp(0, 45).reshape(-1), Lx_r_2d)
        _accum_grad(self.run_target_emb.weight, g_rt)

        g_rl = torch.zeros_like(self.run_len_emb.weight, dtype=torch.float32)
        g_rl.index_add_(0, rl.clamp(0, 9).reshape(-1), Lx_r_2d)
        _accum_grad(self.run_len_emb.weight, g_rl)

        return mean_r, greedy_solved, any_solved

    @staticmethod
    def _verify_batch_preds(
        preds: torch.Tensor,
        cell_mask: torch.Tensor,
        run_mask: torch.Tensor,
        inc: torch.Tensor,
        run_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact O(M) GPU-vectorized Kakuro verifier for early-exit:
        Checks every active run has exact sum == run_target AND zero duplicate digits.
        Returns boolean tensor (B,) — True where the board is 100% solved!
        """
        cell_mask_f = cell_mask.float()
        # 1. Exact sum check per run
        pred_f = (preds.float() * cell_mask_f).unsqueeze(-1)              # (B, M, 1)
        run_sum = torch.matmul(inc, pred_f).squeeze(-1).round().long()    # (B, R)
        sum_ok = ((run_sum == run_target) | (~run_mask)).all(dim=-1)      # (B,)

        # 2. Exact AllDifferent duplicate check per run via 9-way one-hot sum <= 1
        oh = F.one_hot((preds - 1).clamp(0, 8), num_classes=9).float() * cell_mask_f.unsqueeze(-1)
        run_cnt = torch.matmul(inc, oh)                                   # (B, R, 9)
        dup_ok = ((run_cnt <= 1.5) | (~run_mask.unsqueeze(-1))).all(dim=-1).all(dim=-1)
        return sum_ok & dup_ok

    @torch.no_grad()
    def solve(
        self,
        batch: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
        use_affordance_mask: bool = False,
        iterative_commit: bool = False,
        commit_mode: str = "batch",
        conf_threshold: float = 0.90,
        early_exit: bool = False,
        early_exit_start: int = 8,
        early_exit_every: int = 4,
        return_steps_used: bool = False,
    ):
        """
        Solves a batch of Kakuro puzzles -> predicted digits (B, M) in 1..9 (0 for padded).
        - Supports exact GPU-vectorized `--early-exit` (locks each solved board as soon as
          all run sums & AllDifferent constraints hold, zero false positives!).
        - During `iterative_commit`, committing digits updates `fixed_digits` AND dynamically
          tightens `cell_legal` via exact remaining-partition affordance!
        """
        was_training = self.training
        self.eval()
        K = num_steps or self.num_steps
        cell_mask = batch["cell_mask"]
        run_mask = batch["run_mask"]
        inc = batch["inc"].float()
        rt = batch["run_target"]
        B, M = cell_mask.shape

        cur_batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        cur_fixed = cur_batch["fixed_digits"]
        steps_used = torch.full((B,), K, dtype=torch.long, device=cell_mask.device)

        if not iterative_commit:
            if early_exit:
                step_logits, _ = self.forward(cur_batch, num_steps=K, return_all_steps=True)
                solved_mask = torch.zeros(B, dtype=torch.bool, device=cell_mask.device)
                best_preds = torch.zeros((B, M), dtype=torch.long, device=cell_mask.device)
                legal = None
                if use_affordance_mask:
                    legal = compute_dynamic_legal_mask(
                        cur_fixed, cell_mask, batch["cell_h_run"], batch["cell_v_run"],
                        rt, batch["run_len"], run_mask,
                    )
                for step_i in range(K):
                    k_num = step_i + 1
                    is_check = (k_num >= early_exit_start and ((k_num - early_exit_start) % early_exit_every == 0)) or (k_num == K)
                    if not is_check:
                        continue
                    lg = step_logits[step_i]
                    if legal is not None:
                        lg = lg.masked_fill(~legal, -1e9)
                    preds = (lg.argmax(dim=-1) + 1) * cell_mask.long()
                    preds = torch.where(cur_fixed > 0, cur_fixed, preds)
                    ok = self._verify_batch_preds(preds, cell_mask, run_mask, inc, rt)
                    newly = ok & (~solved_mask)
                    if newly.any():
                        best_preds[newly] = preds[newly]
                        steps_used[newly] = k_num
                        solved_mask |= newly
                    if k_num == K:
                        rem = ~solved_mask
                        if rem.any():
                            best_preds[rem] = preds[rem]
                solved = best_preds
            else:
                logits, _ = self.forward(cur_batch, num_steps=K, return_all_steps=False)
                if use_affordance_mask:
                    legal = compute_dynamic_legal_mask(
                        cur_fixed, cell_mask, batch["cell_h_run"], batch["cell_v_run"],
                        rt, batch["run_len"], run_mask,
                    )
                    logits = logits.masked_fill(~legal, -1e9)
                preds = (logits.argmax(dim=-1) + 1) * cell_mask.long()
                solved = torch.where(cur_fixed > 0, cur_fixed, preds)
        else:
            for _ in range(M):
                blank_mask = (cur_fixed == 0) & cell_mask
                if not blank_mask.any():
                    break
                dyn_legal = compute_dynamic_legal_mask(
                    cur_fixed, cell_mask, batch["cell_h_run"], batch["cell_v_run"],
                    rt, batch["run_len"], run_mask,
                )
                cur_batch["cell_legal"] = dyn_legal.float()
                logits, _ = self.forward(cur_batch, num_steps=K, return_all_steps=False)
                if use_affordance_mask:
                    logits = logits.masked_fill(~dyn_legal, -1e9)
                probs = F.softmax(logits, dim=-1)
                conf, best_digit = probs.max(dim=-1)

                for b in range(B):
                    blanks = blank_mask[b]
                    if not blanks.any():
                        continue
                    if commit_mode == "1cell":
                        mc = conf[b].masked_fill(~blanks, -1.0)
                        top_i = int(mc.argmax().item())
                        cur_fixed[b, top_i] = best_digit[b, top_i] + 1
                    else:
                        high = blanks & (conf[b] >= conf_threshold)
                        if high.any():
                            cur_fixed[b, high] = best_digit[b, high] + 1
                        else:
                            mc = conf[b].masked_fill(~blanks, -1.0)
                            top_i = int(mc.argmax().item())
                            cur_fixed[b, top_i] = best_digit[b, top_i] + 1
            solved = cur_fixed * cell_mask.long()

        if was_training:
            self.train()
        if return_steps_used:
            return solved, steps_used
        return solved


# =====================================================================
# SAFETENSORS EXPORT & READ-ONLY ZEROBP VS BPTT ALIGNMENT PROBE
# =====================================================================
@torch.no_grad()
def export_inference_safetensors(model: AmadeusLagrangeKakuro, export_path: str, strip_feedback: bool = True):
    """Saves clean FP32 safetensors checkpoint (strips all training-only KP feedback twins)."""
    from safetensors.torch import save_file

    clean = {}
    kept = 0
    stripped = 0
    for k, v in model.state_dict().items():
        if strip_feedback and AmadeusLagrangeKakuro.is_kp_param_name(k):
            stripped += v.numel()
            continue
        t = v.detach().contiguous().cpu()
        clean[k] = t
        kept += t.numel()
    meta = {
        "format": "pt",
        "arch": f"amadeus_lagrange_kakuro_{model.cell_type}_eprop",
        "hidden_dim": str(model.Hc),
        "run_dim": str(model.Hr),
        "cell_type": model.cell_type,
        "use_cross_run": str(model.use_cross_run),
    }
    save_file(clean, export_path, metadata=meta)
    return kept, stripped


def load_kakuro_safetensors(model: AmadeusLagrangeKakuro, ckpt_path: str, strict: bool = False):
    from safetensors.torch import load_file
    sd = load_file(ckpt_path)
    return model.load_state_dict(sd, strict=strict)


def compute_zerobp_vs_bptt_alignment(
    model: AmadeusLagrangeKakuro,
    probe_batch: Dict[str, torch.Tensor],
    num_steps: Optional[int] = None,
    label_smoothing: float = 0.05,
    run_loss_weight: float = 0.4,
    arith_loss_weight: float = 0.0,
):
    """
    Read-only diagnostic probe (NEVER used in training!): compares 100% Zero-Backprop
    local updates against exact BPTT gradients across parameter groups.
    """
    was_training = model.training
    model.train()
    K = num_steps or model.num_steps

    model.local_forward_and_update(
        probe_batch,
        num_steps=K,
        recycle_steps=0,
        label_smoothing=label_smoothing,
        run_loss_weight=run_loss_weight,
        arith_loss_weight=arith_loss_weight,
    )

    cell_rec_params = [
        model.cell_mimo.W_B.weight, model.cell_mimo.W_C.weight,
        model.cell_mimo.W_X.weight, model.cell_mimo.W_lambda.weight,
        model.cell_mimo.W_out.weight,
    ]
    run_rec_params = [
        model.run_mimo.W_B.weight, model.run_mimo.W_C.weight,
        model.run_mimo.W_X.weight, model.run_mimo.W_lambda.weight,
        model.run_mimo.W_out.weight,
    ]
    if model.cell_type == "deltanet":
        cell_rec_params.append(model.cell_mimo.W_beta.weight)
        run_rec_params.append(model.run_mimo.W_beta.weight)

    param_groups = [
        ("head", [model.head.weight, model.run_head.weight]),
        ("cell_mimo", cell_rec_params),
        ("cell_mlp", [model.cell_mimo.mlp[0].weight, model.cell_mimo.mlp[2].weight]),
        ("cell_msg", [model.cell_msg_mlp[0].weight, model.cell_msg_mlp[2].weight]),
        ("run_mimo", run_rec_params),
        ("run_msg", [model.W_r2c.weight, model.W_c2r.weight, model.run_msg_mlp[0].weight, model.run_msg_mlp[2].weight]),
    ]

    zbp_grads = {}
    for grp, plist in param_groups:
        zbp_grads[grp] = torch.cat([
            (p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p).flatten())
            for p in plist
        ]).clone()

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        c_logits_list, r_logits_list = model(probe_batch, num_steps=K, return_all_steps=True)
        cell_mask_f = probe_batch["cell_mask"].float()
        run_mask_f = probe_batch["run_mask"].float()
        targets = (probe_batch["solution"] - 1).clamp(0, 8)
        y_oh = F.one_hot(targets, num_classes=9).float()
        run_sol_set = probe_batch["run_solution_set"].float()
        if label_smoothing > 0.0:
            y_target = (1.0 - label_smoothing) * y_oh + (label_smoothing / 9.0)
            r_target = run_sol_set * (1.0 - label_smoothing) + 0.5 * label_smoothing
        else:
            y_target = y_oh
            r_target = run_sol_set

        cell_denom = cell_mask_f.sum().clamp(min=1.0)
        run_denom = (run_mask_f.sum() * 9.0).clamp(min=1.0)
        wsum = sum((i + 1) / float(K) for i in range(K))
        inc_f = probe_batch["inc"].float()
        rt_f = probe_batch["run_target"].float()
        d_grid = model.digits_vec.view(1, 1, 9)
        y_val = probe_batch["solution"].float().unsqueeze(-1) * cell_mask_f.unsqueeze(-1)
        loss_bp = 0.0
        for i in range(K):
            w_k = ((i + 1) / float(K)) / wsum
            log_p = F.log_softmax(c_logits_list[i], dim=-1)
            ce = (-(y_target * log_p).sum(dim=-1) * cell_mask_f).sum() / cell_denom
            bce = (F.binary_cross_entropy_with_logits(r_logits_list[i], r_target, reduction="none") * run_mask_f.unsqueeze(-1)).sum() / run_denom
            step_l = ce + run_loss_weight * bce
            if arith_loss_weight > 0.0:
                p_i = F.softmax(c_logits_list[i], dim=-1)
                mu_i = (p_i * d_grid).sum(dim=-1, keepdim=True) * cell_mask_f.unsqueeze(-1)
                rerr_i = (torch.matmul(inc_f, mu_i) - rt_f.unsqueeze(-1)) * run_mask_f.unsqueeze(-1)
                l_arith = 0.5 * ((rerr_i / 4.0).pow(2).sum() + ((mu_i - y_val) / 4.0).pow(2).sum()) / cell_denom
                step_l = step_l + arith_loss_weight * l_arith
            loss_bp = loss_bp + w_k * step_l
        loss_bp.backward()

    metrics = {}
    all_pb, all_bp = [], []
    with torch.no_grad():
        for grp, plist in param_groups:
            g_bp = torch.cat([
                (p.grad.detach().float().flatten() if p.grad is not None else torch.zeros_like(p).flatten())
                for p in plist
            ])
            g_pb = zbp_grads[grp]
            cos = F.cosine_similarity(g_pb.unsqueeze(0), g_bp.unsqueeze(0)).item()
            ang = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
            metrics[grp] = (cos, ang)
            all_pb.append(g_pb)
            all_bp.append(g_bp)
        g_cos = F.cosine_similarity(torch.cat(all_pb).unsqueeze(0), torch.cat(all_bp).unsqueeze(0)).item()
        g_ang = math.degrees(math.acos(max(-1.0, min(1.0, g_cos))))

    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return metrics, g_cos, g_ang
