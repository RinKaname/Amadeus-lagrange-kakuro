"""
Bipartite Factor-Graph & Exact Combinatorial Partition Tables for Kakuro
========================================================================
Represents any Kakuro puzzle (arbitrary grid size and black-cell layout) as a
topology-invariant Bipartite Variable-Factor Graph:
  - Variable nodes: M active white cells (digits 1..9)
  - Factor nodes  : R active runs (both horizontal and vertical, weight-shared)
  - Incidence     : Inc (B, R, M) binary matrix + per-cell (h_run, v_run) indices
  - Exact (L, T) partition lookup tables over all 512 subsets of {1..9}
"""

from typing import Dict, List, Sequence
import numpy as np
import torch


# =====================================================================
# PRECOMPUTED EXACT KAKURO PARTITION TABLES OVER ALL 2^9 = 512 SUBSETS
# =====================================================================
def _build_partition_tables():
    """
    Precomputes exact duplicate-free digit partition tables for all (L, T):
      - subsets_by_lt[L][T] : list of 9-bit masks (bit d-1 == digit d in 1..9)
      - union_bitmask[L][T] : bitwise OR of all valid subsets for (L, T)
      - union_float         : (10, 46, 9) float32 tensor (1.0 if digit d legal)
      - count_table         : (10, 46) int64 number of distinct valid subsets
    """
    subsets_by_lt: List[List[List[int]]] = [[[] for _ in range(46)] for _ in range(10)]
    union_bitmask = np.zeros((10, 46), dtype=np.int32)
    count_table = np.zeros((10, 46), dtype=np.int64)
    union_float = np.zeros((10, 46, 9), dtype=np.float32)

    for mask in range(1, 1 << 9):
        length = mask.bit_count()
        total = 0
        for d in range(1, 10):
            if mask & (1 << (d - 1)):
                total += d
        subsets_by_lt[length][total].append(mask)
        union_bitmask[length, total] |= mask
        count_table[length, total] += 1

    # Also handle L=0, T=0 cleanly (empty remaining run)
    subsets_by_lt[0][0].append(0)
    count_table[0, 0] = 1

    for length in range(1, 10):
        for total in range(1, 46):
            bm = int(union_bitmask[length, total])
            for d in range(9):
                if bm & (1 << d):
                    union_float[length, total, d] = 1.0

    return subsets_by_lt, union_bitmask, count_table, torch.from_numpy(union_float)


SUBSETS_BY_LT, UNION_BITMASK_NP, PARTITION_COUNT_NP, PARTITION_LEGAL_FLOAT = _build_partition_tables()


def allowed_bitmask_given_used(length_rem: int, target_rem: int, used_mask: int) -> int:
    """
    Exact 9-bit mask of digits 1..9 that can appear in a remaining run of length
    `length_rem` summing to `target_rem`, disjoint from `used_mask`.
    """
    if length_rem <= 0 or length_rem > 9 or target_rem <= 0 or target_rem > 45:
        return 0
    allowed = 0
    for s in SUBSETS_BY_LT[length_rem][target_rem]:
        if (s & used_mask) == 0:
            allowed |= s
    return allowed


def compute_dynamic_legal_mask(
    fixed_digits: torch.Tensor,
    cell_mask: torch.Tensor,
    cell_h_run: torch.Tensor,
    cell_v_run: torch.Tensor,
    run_target: torch.Tensor,
    run_len: torch.Tensor,
    run_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Computes exact physical Kakuro affordance mask of shape (B, M, 9) (True = legally allowed):
      - For committed cells (`fixed_digits > 0`): ONLY the committed digit is allowed.
      - For blank white cells (`fixed_digits == 0` and `cell_mask`):
        intersection of exact remaining-partition masks for its H-run and V-run,
        accounting for all already-committed digits in those runs!
    """
    device = fixed_digits.device
    B, M = fixed_digits.shape
    R = run_target.shape[1]

    fd_np = fixed_digits.detach().cpu().numpy()
    cm_np = cell_mask.detach().cpu().numpy()
    hr_np = cell_h_run.detach().cpu().numpy()
    vr_np = cell_v_run.detach().cpu().numpy()
    rt_np = run_target.detach().cpu().numpy()
    rl_np = run_len.detach().cpu().numpy()
    rm_np = run_mask.detach().cpu().numpy()

    legal_np = np.zeros((B, M, 9), dtype=np.bool_)

    for b in range(B):
        # Accumulate committed digits per run
        run_used = np.zeros(R, dtype=np.int32)
        run_fixed_sum = np.zeros(R, dtype=np.int32)
        run_fixed_cnt = np.zeros(R, dtype=np.int32)

        for i in range(M):
            if not cm_np[b, i]:
                continue
            d = int(fd_np[b, i])
            if d > 0:
                bit = 1 << (d - 1)
                h = int(hr_np[b, i])
                v = int(vr_np[b, i])
                run_used[h] |= bit
                run_fixed_sum[h] += d
                run_fixed_cnt[h] += 1
                run_used[v] |= bit
                run_fixed_sum[v] += d
                run_fixed_cnt[v] += 1

        # Exact allowed bitmask per run given remaining (L_rem, T_rem, used)
        run_allowed = np.zeros(R, dtype=np.int32)
        for r in range(R):
            if not rm_np[b, r]:
                continue
            l_rem = int(rl_np[b, r]) - int(run_fixed_cnt[r])
            t_rem = int(rt_np[b, r]) - int(run_fixed_sum[r])
            if l_rem > 0:
                run_allowed[r] = allowed_bitmask_given_used(l_rem, t_rem, int(run_used[r]))

        for i in range(M):
            if not cm_np[b, i]:
                legal_np[b, i, :] = True
                continue
            d = int(fd_np[b, i])
            if d > 0:
                legal_np[b, i, d - 1] = True
            else:
                h = int(hr_np[b, i])
                v = int(vr_np[b, i])
                bm = int(run_allowed[h] & run_allowed[v])
                if bm == 0:
                    # Fallback guard in case a wrong earlier commit created an empty domain
                    bm = (~(int(run_used[h] | run_used[v]))) & 0x1FF
                    if bm == 0:
                        bm = 0x1FF
                for dig in range(9):
                    if bm & (1 << dig):
                        legal_np[b, i, dig] = True

    return torch.from_numpy(legal_np).to(device)


def collate_kakuro_batch(puzzles: Sequence[Dict], device: torch.device = None) -> Dict[str, torch.Tensor]:
    """
    Pads a list of variable-size Kakuro puzzle dicts into a unified batched
    bipartite Variable-Factor Graph dictionary of tensors.

    Each puzzle dict must have:
      - num_cells  : int M
      - num_runs   : int R
      - cell_h_run : np.ndarray (M,) int64
      - cell_v_run : np.ndarray (M,) int64
      - run_target : np.ndarray (R,) int64 in 3..45
      - run_len    : np.ndarray (R,) int64 in 2..9
      - solution   : np.ndarray (M,) int64 in 1..9
    Optional:
      - fixed_digits : np.ndarray (M,) int64 in 0..9 (defaults to all 0)
    """
    B = len(puzzles)
    M_max = max(int(p["num_cells"]) for p in puzzles)
    R_max = max(int(p["num_runs"]) for p in puzzles)

    cell_mask = np.zeros((B, M_max), dtype=np.bool_)
    run_mask = np.zeros((B, R_max), dtype=np.bool_)
    cell_h_run = np.zeros((B, M_max), dtype=np.int64)
    cell_v_run = np.zeros((B, M_max), dtype=np.int64)
    inc = np.zeros((B, R_max, M_max), dtype=np.float32)
    run_target = np.zeros((B, R_max), dtype=np.int64)
    run_len = np.ones((B, R_max), dtype=np.int64)  # 1 for padded runs to avoid div-by-0
    run_legal = np.zeros((B, R_max, 9), dtype=np.float32)
    cell_legal = np.zeros((B, M_max, 9), dtype=np.float32)
    fixed_digits = np.zeros((B, M_max), dtype=np.int64)
    solution = np.zeros((B, M_max), dtype=np.int64)
    run_solution_set = np.zeros((B, R_max, 9), dtype=np.float32)

    table_np = PARTITION_LEGAL_FLOAT.numpy()

    for b, p in enumerate(puzzles):
        m = int(p["num_cells"])
        r = int(p["num_runs"])
        hr = np.asarray(p["cell_h_run"], dtype=np.int64)
        vr = np.asarray(p["cell_v_run"], dtype=np.int64)
        rt = np.asarray(p["run_target"], dtype=np.int64)
        rl = np.asarray(p["run_len"], dtype=np.int64)
        sol = np.asarray(p["solution"], dtype=np.int64)

        cell_mask[b, :m] = True
        run_mask[b, :r] = True
        cell_h_run[b, :m] = hr
        cell_v_run[b, :m] = vr
        run_target[b, :r] = rt
        run_len[b, :r] = rl
        solution[b, :m] = sol

        if "fixed_digits" in p and p["fixed_digits"] is not None:
            fixed_digits[b, :m] = np.asarray(p["fixed_digits"], dtype=np.int64)

        # Exact static (L, T) partition legal masks
        rl_clamped = np.clip(rl, 0, 9)
        rt_clamped = np.clip(rt, 0, 45)
        r_leg = table_np[rl_clamped, rt_clamped]  # (r, 9)
        run_legal[b, :r] = r_leg
        cell_legal[b, :m] = r_leg[hr] * r_leg[vr]

        # Incidence & exact ground-truth run digit-set S_r*
        idx_m = np.arange(m, dtype=np.int64)
        inc[b, hr, idx_m] = 1.0
        inc[b, vr, idx_m] = 1.0

        for i in range(m):
            d_idx = int(sol[i]) - 1
            if 0 <= d_idx < 9:
                run_solution_set[b, hr[i], d_idx] = 1.0
                run_solution_set[b, vr[i], d_idx] = 1.0

    batch = {
        "cell_mask": torch.from_numpy(cell_mask),
        "run_mask": torch.from_numpy(run_mask),
        "cell_h_run": torch.from_numpy(cell_h_run),
        "cell_v_run": torch.from_numpy(cell_v_run),
        "inc": torch.from_numpy(inc),
        "run_target": torch.from_numpy(run_target),
        "run_len": torch.from_numpy(run_len),
        "run_legal": torch.from_numpy(run_legal),
        "cell_legal": torch.from_numpy(cell_legal),
        "fixed_digits": torch.from_numpy(fixed_digits),
        "solution": torch.from_numpy(solution),
        "run_solution_set": torch.from_numpy(run_solution_set),
    }
    if device is not None:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    return batch
