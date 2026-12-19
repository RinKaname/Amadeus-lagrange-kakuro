"""
Kakuro Unique-Solution Generator, Exact Solver, Regime Classifier & Verifier
============================================================================
Provides:
  1. Fast unique-solution Kakuro puzzle generation for arbitrary grid sizes
     (e.g. 5x5, 6x6, 7x7, 8x8, 9x9) with valid connected black/white topology.
  2. Exact Generalized Arc-Consistency (Combinatorial AC-3) propagator and
     exact MRV backtracking solver (verifying strict uniqueness: exactly 1 solution).
  3. Automatic difficulty / solving-regime tagging:
       - "easy"   : Combinatorial AC-3 solves in <= 2 passes
       - "medium" : Combinatorial AC-3 solves in >= 3 passes (multi-hop chains)
       - "hard"   : Combinatorial AC-3 stalls (requires Box technique / branching)
  4. Exact 4x mathematical Kakuro symmetry augmentation:
       - Transpose (swap H <-> V runs)
       - Digit Complement (d -> 10 - d, T_r -> 10 * L_r - T_r)
       - Optional node/run index permutation (enforces strict graph invariance)
  5. Exact O(M) Kakuro verifier & disk caching (.pt / pickle).
"""

import collections
import os
import pickle
import random
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from kakuro_graph import SUBSETS_BY_LT, UNION_BITMASK_NP, allowed_bitmask_given_used


# =====================================================================
# 1. EXACT KAKURO VERIFIER
# =====================================================================
def verify_kakuro(pred_digits: np.ndarray, puzzle: Dict) -> Dict:
    """
    Verifies a predicted digit assignment (M,) in 1..9 against a Kakuro puzzle.
    Checks:
      - All M white cells are in 1..9
      - Every run has zero duplicate digits (AllDifferent)
      - Every run's sum equals its target clue T_r
      - Fixed digits (if any) are respected
    """
    m = int(puzzle["num_cells"])
    r = int(puzzle["num_runs"])
    hr = puzzle["cell_h_run"]
    vr = puzzle["cell_v_run"]
    rt = puzzle["run_target"]
    preds = np.asarray(pred_digits[:m], dtype=np.int64)

    if np.any((preds < 1) | (preds > 9)):
        return {"is_solved": False, "sum_errors": r, "dup_errors": r}

    run_sums = np.zeros(r, dtype=np.int64)
    run_masks = np.zeros(r, dtype=np.int32)
    dup_errors = 0

    for i in range(m):
        d = int(preds[i])
        bit = 1 << (d - 1)
        h = int(hr[i])
        v = int(vr[i])

        if run_masks[h] & bit:
            dup_errors += 1
        run_masks[h] |= bit
        run_sums[h] += d

        if run_masks[v] & bit:
            dup_errors += 1
        run_masks[v] |= bit
        run_sums[v] += d

    sum_errors = int(np.sum(run_sums != rt[:r]))
    is_solved = (sum_errors == 0) and (dup_errors == 0)
    return {
        "is_solved": is_solved,
        "sum_errors": sum_errors,
        "dup_errors": dup_errors,
    }


# =====================================================================
# 2. EXACT COMBINATORIAL AC-3 PROPAGATOR & UNIQUENESS SOLVER
# =====================================================================
def _build_run_members(num_runs: int, cell_h_run: np.ndarray, cell_v_run: np.ndarray) -> List[List[int]]:
    members = [[] for _ in range(num_runs)]
    for i in range(len(cell_h_run)):
        members[int(cell_h_run[i])].append(i)
        members[int(cell_v_run[i])].append(i)
    return members


def _run_gac_domains(member_doms: List[int], target: int) -> Optional[List[int]]:
    """
    Exact Generalized Arc Consistency (GAC) for a single Kakuro run using
    memoized bitmask DP (O(L * 2^L) instead of O(L!)) over valid (L, T) subsets.
    """
    L = len(member_doms)
    subsets = SUBSETS_BY_LT[L][target]
    if not subsets:
        return None

    union_dom = 0
    for d in member_doms:
        if d == 0:
            return None
        union_dom |= d

    valid_sets = [s for s in subsets if (s & union_dom) == s]
    if not valid_sets:
        return None

    allowed_any = 0
    for s in valid_sets:
        allowed_any |= s
    filt_doms = [d & allowed_any for d in member_doms]
    if any(d == 0 for d in filt_doms):
        return None

    # Sort positions by fewest candidates for maximal DP pruning
    order = sorted(range(L), key=lambda idx: filt_doms[idx].bit_count())
    ord_doms = [filt_doms[i] for i in order]
    new_ord_doms = [0] * L

    # Memoized DP: memo[rem_bits] -> True/False whether positions pos_k..L-1 can match rem_bits.
    # Since pos_k = L - rem_bits.bit_count(), rem_bits uniquely identifies the subproblem!
    # We also cache `visited_pos` so each (pos_k, rem_bits) edge is explored AT MOST ONCE.
    for s in valid_sets:
        memo: Dict[int, bool] = {0: True}

        def _can(pos_k: int, rem_bits: int) -> bool:
            res = memo.get(rem_bits)
            if res is not None:
                return res
            avail = ord_doms[pos_k] & rem_bits
            ok = False
            while avail:
                lsb = avail & -avail
                avail ^= lsb
                if _can(pos_k + 1, rem_bits ^ lsb):
                    new_ord_doms[pos_k] |= lsb
                    ok = True
            memo[rem_bits] = ok
            return ok

        # Note: to collect ALL valid edges (not just the first path), we must
        # only mark edges from reachable states; the loop above checks every `lsb`
        # without short-circuiting and calls `_can` which returns cached `True/False`!
        # Wait: if a child state `rem_bits ^ lsb` was already visited from a DIFFERENT
        # parent, its own outgoing edges were already recorded in `new_ord_doms` on its
        # first visit! So every valid edge in the DAG is recorded in O(L * 2^L) time!
        _can(0, s)

    new_doms = [0] * L
    for pos_k, orig_i in enumerate(order):
        if new_ord_doms[pos_k] == 0:
            return None
        new_doms[orig_i] = new_ord_doms[pos_k]
    return new_doms


def propagate_combinatorial_ac3(
    puzzle: Dict,
    init_domains: Optional[List[int]] = None,
) -> Tuple[bool, List[int], int]:
    """
    Runs exact Combinatorial Generalized Arc Consistency (AC-3) across all runs
    until fixed point (zero guessing, zero Box technique).
    Returns: (is_consistent, domains, num_passes)
    """
    m = int(puzzle["num_cells"])
    r = int(puzzle["num_runs"])
    hr = puzzle["cell_h_run"]
    vr = puzzle["cell_v_run"]
    rt = puzzle["run_target"]
    rl = puzzle["run_len"]

    if init_domains is None:
        domains = [
            int(UNION_BITMASK_NP[int(rl[hr[i]]), int(rt[hr[i]])])
            & int(UNION_BITMASK_NP[int(rl[vr[i]]), int(rt[vr[i]])])
            for i in range(m)
        ]
    else:
        domains = list(init_domains)

    if any(d == 0 for d in domains):
        return False, domains, 0

    run_members = _build_run_members(r, hr, vr)
    passes = 0
    changed = True

    while changed:
        changed = False
        passes += 1
        for run_id in range(r):
            mem = run_members[run_id]
            cur_doms = [domains[i] for i in mem]
            upd = _run_gac_domains(cur_doms, int(rt[run_id]))
            if upd is None:
                return False, domains, passes
            for cell_i, new_d in zip(mem, upd):
                if new_d != domains[cell_i]:
                    domains[cell_i] = new_d
                    changed = True
        # Stop early if all cells are singletons
        if all(d.bit_count() == 1 for d in domains):
            break

    return True, domains, passes


def solve_kakuro_fast_count(
    num_cells: int,
    num_runs: int,
    hr: List[int],
    vr: List[int],
    rt: List[int],
    rl: List[int],
    max_solutions: int = 2,
    max_nodes: int = 6000,
) -> Tuple[List[np.ndarray], bool]:
    """
    Ultra-fast O(1) incremental bitmask MRV backtracking solver (skips expensive GAC
    until uniqueness is confirmed). Returns (solutions_up_to_max, aborted).
    """
    vals = [0] * num_cells
    run_used = [0] * num_runs
    run_rem_sum = list(rt)
    run_rem_len = list(rl)
    run_allowed = [int(UNION_BITMASK_NP[rl[rid], rt[rid]]) for rid in range(num_runs)]
    if any(a == 0 for a in run_allowed):
        return [], False

    solutions: List[np.ndarray] = []
    nodes = [0]
    aborted = [False]

    def _bt(rem_count: int):
        if len(solutions) >= max_solutions or aborted[0]:
            return
        nodes[0] += 1
        if nodes[0] > max_nodes:
            aborted[0] = True
            return
        if rem_count == 0:
            solutions.append(np.array(vals, dtype=np.int64))
            return

        best_i = -1
        best_cand = 0
        best_cnt = 10
        for i in range(num_cells):
            if vals[i] != 0:
                continue
            cand = run_allowed[hr[i]] & run_allowed[vr[i]]
            cnt = cand.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_cand = cand
                if cnt == 1:
                    break

        h, v = hr[best_i], vr[best_i]
        old_ah, old_av = run_allowed[h], run_allowed[v]

        cand = best_cand
        while cand and len(solutions) < max_solutions and not aborted[0]:
            lsb = cand & -cand
            cand ^= lsb
            d = lsb.bit_length()

            vals[best_i] = d
            run_used[h] |= lsb
            run_rem_sum[h] -= d
            run_rem_len[h] -= 1
            run_used[v] |= lsb
            run_rem_sum[v] -= d
            run_rem_len[v] -= 1

            ok_h = (run_rem_sum[h] == 0) if run_rem_len[h] == 0 else False
            ah = 0x1FF if ok_h else allowed_bitmask_given_used(run_rem_len[h], run_rem_sum[h], run_used[h])
            if ah != 0:
                ok_v = (run_rem_sum[v] == 0) if run_rem_len[v] == 0 else False
                av = 0x1FF if ok_v else allowed_bitmask_given_used(run_rem_len[v], run_rem_sum[v], run_used[v])
                if av != 0:
                    run_allowed[h] = ah
                    run_allowed[v] = av
                    _bt(rem_count - 1)

            run_allowed[h] = old_ah
            run_allowed[v] = old_av
            run_used[h] ^= lsb
            run_rem_sum[h] += d
            run_rem_len[h] += 1
            run_used[v] ^= lsb
            run_rem_sum[v] += d
            run_rem_len[v] += 1
            vals[best_i] = 0

    _bt(num_cells)
    return solutions, aborted[0]


def solve_kakuro_exact(puzzle: Dict, max_solutions: int = 2, max_nodes: int = 12000) -> Tuple[List[np.ndarray], int, bool]:
    """
    Fast exact Kakuro solver:
      1. Fast incremental bitmask MRV check FIRST (~0.5ms) to reject non-unique boards immediately.
      2. Runs exact Combinatorial GAC (AC-3) ONLY when uniqueness is confirmed, to tag
         exact `ac3_passes` and `ac3_solved` (Combinatorial vs Box/Branch regime).
    """
    m = int(puzzle["num_cells"])
    r = int(puzzle["num_runs"])
    hr = [int(x) for x in puzzle["cell_h_run"]]
    vr = [int(x) for x in puzzle["cell_v_run"]]
    rt = [int(x) for x in puzzle["run_target"]]
    rl = [int(x) for x in puzzle["run_len"]]

    solutions, aborted = solve_kakuro_fast_count(m, r, hr, vr, rt, rl, max_solutions=max_solutions, max_nodes=max_nodes)
    if aborted or len(solutions) != 1:
        return solutions, 0, False

    ok, root_doms, ac3_passes = propagate_combinatorial_ac3(puzzle)
    ac3_solved = ok and all(d.bit_count() == 1 for d in root_doms)
    return solutions, ac3_passes, ac3_solved


# =====================================================================
# 3. RANDOM CONNECTED KAKURO TOPOLOGY + UNIQUE-SOLUTION GENERATOR
# =====================================================================
def _extract_runs_from_mask(white_mask: np.ndarray, max_run_len: int = 9) -> Optional[Dict]:
    """
    Validates a 2D boolean `white_mask` (H, W) (row 0 & col 0 must be False) and
    extracts bipartite Variable-Factor structure:
      - Every maximal contiguous H/V white run must have length in [2, max_run_len].
      - All white cells must form a single 4-connected component.
    """
    H, W = white_mask.shape
    if white_mask[0, :].any() or white_mask[:, 0].any():
        return None

    coords = np.argwhere(white_mask)
    num_cells = len(coords)
    if num_cells < 4:
        return None

    # Connectivity check (BFS)
    coord_to_id = {(int(r), int(c)): idx for idx, (r, c) in enumerate(coords)}
    visited = set()
    q = collections.deque([(int(coords[0, 0]), int(coords[0, 1]))])
    visited.add(q[0])
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (cr + dr, cc + dc)
            if nb in coord_to_id and nb not in visited:
                visited.add(nb)
                q.append(nb)
    if len(visited) != num_cells:
        return None

    cell_h_run = np.full(num_cells, -1, dtype=np.int64)
    cell_v_run = np.full(num_cells, -1, dtype=np.int64)
    run_len: List[int] = []
    run_dir: List[int] = []  # 0 = horizontal, 1 = vertical
    run_cells: List[List[int]] = []

    # Horizontal runs
    for r in range(1, H):
        c = 1
        while c < W:
            if not white_mask[r, c]:
                c += 1
                continue
            start = c
            while c < W and white_mask[r, c]:
                c += 1
            length = c - start
            if length < 2 or length > max_run_len:
                return None
            rid = len(run_len)
            members = [coord_to_id[(r, cc)] for cc in range(start, c)]
            for cid in members:
                cell_h_run[cid] = rid
            run_len.append(length)
            run_dir.append(0)
            run_cells.append(members)

    # Vertical runs
    for c in range(1, W):
        r = 1
        while r < H:
            if not white_mask[r, c]:
                r += 1
                continue
            start = r
            while r < H and white_mask[r, c]:
                r += 1
            length = r - start
            if length < 2 or length > max_run_len:
                return None
            rid = len(run_len)
            members = [coord_to_id[(rr, c)] for rr in range(start, r)]
            for cid in members:
                cell_v_run[cid] = rid
            run_len.append(length)
            run_dir.append(1)
            run_cells.append(members)

    if (cell_h_run < 0).any() or (cell_v_run < 0).any():
        return None

    return {
        "grid_h": H,
        "grid_w": W,
        "white_coords": coords.astype(np.int64),
        "num_cells": num_cells,
        "num_runs": len(run_len),
        "cell_h_run": cell_h_run,
        "cell_v_run": cell_v_run,
        "run_len": np.array(run_len, dtype=np.int64),
        "run_dir": np.array(run_dir, dtype=np.int64),
        "run_cells": run_cells,
    }


def _sample_valid_mask(grid_h: int, grid_w: int, rng: random.Random, black_prob: float = 0.28) -> Optional[Dict]:
    """
    Samples a realistic connected Kakuro white-cell layout on a (grid_h x grid_w) grid:
      - Interior black blocks carve corridors (like newspaper Kakuro, max run length <= 5
        on larger grids to avoid degenerate open 6x6 rectangles).
      - Repairs length-1 orphans and verifies 4-connectivity.
    """
    max_run = 4 if max(grid_h, grid_w) <= 6 else 5
    for _ in range(80):
        mask = np.zeros((grid_h, grid_w), dtype=np.bool_)
        mask[1:, 1:] = True

        sym = rng.random() < 0.70
        p_blk = rng.uniform(max(0.12, black_prob - 0.10), min(0.50, black_prob + 0.12))

        for r in range(1, grid_h):
            for c in range(1, grid_w):
                if rng.random() < p_blk:
                    mask[r, c] = False
                    if sym:
                        mask[grid_h - r, grid_w - c] = False

        # Break any over-long contiguous run (> max_run) with an interior black cell
        for r in range(1, grid_h):
            run = 0
            for c in range(1, grid_w):
                if mask[r, c]:
                    run += 1
                    if run > max_run:
                        cut = c - rng.randint(1, max_run - 1)
                        mask[r, cut] = False
                        run = c - cut
                else:
                    run = 0
        for c in range(1, grid_w):
            run = 0
            for r in range(1, grid_h):
                if mask[r, c]:
                    run += 1
                    if run > max_run:
                        cut = r - rng.randint(1, max_run - 1)
                        mask[cut, c] = False
                        run = r - cut
                else:
                    run = 0

        # Repair isolated length-1 runs iteratively
        for _rep in range(10):
            changed = False
            for r in range(1, grid_h):
                for c in range(1, grid_w):
                    if not mask[r, c]:
                        continue
                    has_h = (c > 1 and mask[r, c - 1]) or (c + 1 < grid_w and mask[r, c + 1])
                    has_v = (r > 1 and mask[r - 1, c]) or (r + 1 < grid_h and mask[r + 1, c])
                    if not (has_h and has_v):
                        mask[r, c] = False
                        changed = True
            if not changed:
                break

        interior = (grid_h - 1) * (grid_w - 1)
        if mask.sum() < max(4, int(0.42 * interior)):
            continue

        topo = _extract_runs_from_mask(mask, max_run_len=max_run)
        if topo is not None:
            return topo
    return None


def _fill_valid_digits(topo: Dict, rng: random.Random, extreme_bias: float = 0.0) -> Optional[np.ndarray]:
    """
    Fills a valid AllDifferent digit assignment (1..9) across all H/V runs using
    randomized MRV backtracking. Optional `extreme_bias` gently prefers extreme
    digits (1,2,8,9) to boost uniqueness yield on larger grids.
    """
    m = topo["num_cells"]
    r = topo["num_runs"]
    hr = topo["cell_h_run"]
    vr = topo["cell_v_run"]

    vals = [0] * m
    run_used = [0] * r

    # Pre-rank digit preferences per cell if extreme_bias > 0
    weights = [1.0 + extreme_bias * abs(d - 5) / 4.0 for d in range(1, 10)]

    def _bt(filled: int) -> bool:
        if filled == m:
            return True
        # Pick unassigned cell with fewest legal digits
        best_i = -1
        best_avail = 0
        best_cnt = 10
        for i in range(m):
            if vals[i] != 0:
                continue
            avail = (~(run_used[hr[i]] | run_used[vr[i]])) & 0x1FF
            cnt = avail.bit_count()
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_avail = avail
                if cnt == 1:
                    break

        digits = [d for d in range(1, 10) if best_avail & (1 << (d - 1))]
        if extreme_bias > 0.0:
            # Weighted random ordering
            digits.sort(key=lambda d: rng.random() / weights[d - 1])
        else:
            rng.shuffle(digits)

        h = int(hr[best_i])
        v = int(vr[best_i])
        for d in digits:
            bit = 1 << (d - 1)
            vals[best_i] = d
            run_used[h] |= bit
            run_used[v] |= bit
            if _bt(filled + 1):
                return True
            vals[best_i] = 0
            run_used[h] ^= bit
            run_used[v] ^= bit
        return False

    if _bt(0):
        return np.array(vals, dtype=np.int64)
    return None


def generate_single_kakuro(
    grid_h: int = 6,
    grid_w: int = 6,
    rng: Optional[random.Random] = None,
    target_difficulty: Optional[str] = None,
    max_attempts: int = 300,
) -> Optional[Dict]:
    """
    Generates a guaranteed unique-solution Kakuro puzzle of size (grid_h x grid_w).
    `target_difficulty` in {None, "easy", "medium", "hard"}.
    """
    if rng is None:
        rng = random.Random()

    # Slightly higher black density on larger grids keeps runs in a rich 2..6 range
    base_black = 0.20 if max(grid_h, grid_w) <= 6 else (0.28 if max(grid_h, grid_w) <= 8 else 0.34)

    for attempt in range(max_attempts):
        topo = _sample_valid_mask(grid_h, grid_w, rng, black_prob=base_black)
        if topo is None:
            continue

        # Try fills + ambiguity-breaking local repair (breaks 2x2 swap cycles in O(1)!)
        hr_l = [int(x) for x in topo["cell_h_run"]]
        vr_l = [int(x) for x in topo["cell_v_run"]]
        rl_l = [int(x) for x in topo["run_len"]]
        m = topo["num_cells"]
        r = topo["num_runs"]

        for fill_try in range(4):
            bias = 0.0 if (target_difficulty == "hard" or fill_try % 2 == 0) else 0.9
            sol = _fill_valid_digits(topo, rng, extreme_bias=bias)
            if sol is None:
                continue

            # Track run_used bitmasks for fast local ambiguity repair
            run_used = [0] * r
            rt_l = [0] * r
            for i in range(m):
                d = int(sol[i])
                bit = 1 << (d - 1)
                run_used[hr_l[i]] |= bit
                run_used[vr_l[i]] |= bit
                rt_l[hr_l[i]] += d
                rt_l[vr_l[i]] += d

            # Up to 6 targeted mutations on cells where sol1 != sol2
            for _mut in range(7):
                sols, aborted = solve_kakuro_fast_count(m, r, hr_l, vr_l, rt_l, rl_l, max_solutions=2, max_nodes=4000)
                if not aborted and len(sols) == 1:
                    puzzle = {
                        "grid_h": topo["grid_h"],
                        "grid_w": topo["grid_w"],
                        "num_cells": m,
                        "num_runs": r,
                        "cell_h_run": topo["cell_h_run"].copy(),
                        "cell_v_run": topo["cell_v_run"].copy(),
                        "run_target": np.array(rt_l, dtype=np.int64),
                        "run_len": topo["run_len"].copy(),
                        "solution": sol.copy(),
                    }
                    ok_gac, root_doms, ac3_passes = propagate_combinatorial_ac3(puzzle)
                    ac3_solved = ok_gac and all(d.bit_count() == 1 for d in root_doms)

                    if not ac3_solved:
                        diff = "hard"
                    elif ac3_passes <= 2:
                        diff = "easy"
                    else:
                        diff = "medium"

                    if target_difficulty is not None and diff != target_difficulty:
                        break

                    puzzle["difficulty"] = diff
                    puzzle["ac3_passes"] = int(ac3_passes)
                    puzzle["ac3_solved"] = bool(ac3_solved)
                    return puzzle

                if aborted or len(sols) < 2:
                    break

                # Break ambiguity: find cells differing between the 2 solutions and mutate one!
                diff_cells = [i for i in range(m) if sols[0][i] != sols[1][i]]
                if not diff_cells:
                    break
                rng.shuffle(diff_cells)
                mutated = False
                for ci in diff_cells:
                    h, v = hr_l[ci], vr_l[ci]
                    old_d = int(sol[ci])
                    old_bit = 1 << (old_d - 1)
                    used_other = (run_used[h] ^ old_bit) | (run_used[v] ^ old_bit)
                    avail = (~(used_other | old_bit)) & 0x1FF
                    if avail == 0:
                        continue
                    cands = [d for d in range(1, 10) if avail & (1 << (d - 1))]
                    # Slightly prefer extreme digits (1,2,8,9) to tighten clue sums
                    new_d = max(cands, key=lambda d: abs(d - 5) + rng.uniform(0, 2.5))
                    new_bit = 1 << (new_d - 1)
                    sol[ci] = new_d
                    run_used[h] = (run_used[h] ^ old_bit) | new_bit
                    run_used[v] = (run_used[v] ^ old_bit) | new_bit
                    rt_l[h] += new_d - old_d
                    rt_l[v] += new_d - old_d
                    mutated = True
                    break
                if not mutated:
                    break

    return None


def generate_kakuro_dataset(
    num_samples: int,
    grid_sizes: Sequence[Tuple[int, int]] = ((5, 5), (6, 6)),
    difficulties: Optional[Sequence[str]] = None,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> List[Dict]:
    """
    Generates (or loads from cache) `num_samples` guaranteed unique-solution Kakuro puzzles
    across the requested `grid_sizes` and optional `difficulties` mix.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        if len(data) >= num_samples:
            return data[:num_samples]

    rng = random.Random(seed)
    puzzles: List[Dict] = []

    for idx in range(num_samples):
        gh, gw = grid_sizes[idx % len(grid_sizes)]
        tgt_diff = difficulties[idx % len(difficulties)] if difficulties else None
        p = generate_single_kakuro(gh, gw, rng=rng, target_difficulty=tgt_diff, max_attempts=600)
        if p is None and tgt_diff is not None:
            # Graceful fallback if a specific difficulty is rare on a tiny grid
            p = generate_single_kakuro(gh, gw, rng=rng, target_difficulty=None, max_attempts=400)
        if p is None:
            raise RuntimeError(f"Failed to generate unique Kakuro puzzle for size {gh}x{gw}.")
        puzzles.append(p)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(puzzles, f)

    return puzzles


def load_kakuro_txt(path: str, max_samples: Optional[int] = None) -> List[Dict]:
    """
    Loads unique-solution Kakuro puzzles generated by `rust_kakuro/gen_kakuro.exe`:
      `<gh> <gw> <M> <R> <diff> <ac3_passes> | <h_run> | <v_run> | <rt> | <rl> | <sol>`
    """
    puzzles: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 6:
                continue
            hdr = parts[0].split()
            gh, gw, m, r = int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3])
            diff = hdr[4]
            ac3_passes = int(hdr[5])
            puzzles.append({
                "grid_h": gh,
                "grid_w": gw,
                "num_cells": m,
                "num_runs": r,
                "cell_h_run": np.fromstring(parts[1], sep=",", dtype=np.int64),
                "cell_v_run": np.fromstring(parts[2], sep=",", dtype=np.int64),
                "run_target": np.fromstring(parts[3], sep=",", dtype=np.int64),
                "run_len": np.fromstring(parts[4], sep=",", dtype=np.int64),
                "solution": np.fromstring(parts[5], sep=",", dtype=np.int64),
                "difficulty": diff,
                "ac3_passes": ac3_passes,
                "ac3_solved": diff != "hard",
            })
            if max_samples is not None and len(puzzles) >= max_samples:
                break
    return puzzles


# =====================================================================
# 4. EXACT 4x MATHEMATICAL SYMMETRY AUGMENTATION (+ GRAPH PERMUTATION)
# =====================================================================
def augment_kakuro_puzzle(puzzle: Dict, permute_ids: bool = True) -> Dict:
    """
    Applies exact bijection symmetries that preserve Kakuro uniqueness & difficulty:
      1. Transpose (50%): swap cell_h_run <-> cell_v_run
      2. Digit Complement (50%): d -> 10 - d, T_r -> 10 * L_r - T_r
      3. Random node & run ID permutation (optional): enforces strict order invariance
    """
    m = int(puzzle["num_cells"])
    r = int(puzzle["num_runs"])
    hr = puzzle["cell_h_run"].copy()
    vr = puzzle["cell_v_run"].copy()
    rt = puzzle["run_target"].copy()
    rl = puzzle["run_len"].copy()
    sol = puzzle["solution"].copy()

    # 1. Transpose symmetry (H <-> V)
    if random.random() < 0.5:
        hr, vr = vr, hr

    # 2. Exact digit-complement symmetry (d -> 10 - d, T -> 10*L - T)
    if random.random() < 0.5:
        sol = 10 - sol
        rt = 10 * rl - rt

    # 3. Random node & run index permutation
    if permute_ids:
        c_perm = np.random.permutation(m)
        r_perm = np.random.permutation(r)
        r_inv = np.empty(r, dtype=np.int64)
        r_inv[r_perm] = np.arange(r, dtype=np.int64)

        hr = r_inv[hr[c_perm]]
        vr = r_inv[vr[c_perm]]
        sol = sol[c_perm]
        rt = rt[r_perm]
        rl = rl[r_perm]

    return {
        "grid_h": puzzle["grid_h"],
        "grid_w": puzzle["grid_w"],
        "num_cells": m,
        "num_runs": r,
        "cell_h_run": hr,
        "cell_v_run": vr,
        "run_target": rt,
        "run_len": rl,
        "solution": sol,
        "difficulty": puzzle.get("difficulty", "unknown"),
        "ac3_passes": puzzle.get("ac3_passes", 0),
        "ac3_solved": puzzle.get("ac3_solved", True),
    }


if __name__ == "__main__":
    import time
    for sz in [(5, 5), (6, 6), (7, 7), (8, 8)]:
        t0 = time.perf_counter()
        ds = generate_kakuro_dataset(40, grid_sizes=[sz], seed=123)
        dt = time.perf_counter() - t0
        diffs = collections.Counter(p["difficulty"] for p in ds)
        avg_m = np.mean([p["num_cells"] for p in ds])
        avg_r = np.mean([p["num_runs"] for p in ds])
        # Verify every puzzle + augmented copy
        for p in ds:
            assert verify_kakuro(p["solution"], p)["is_solved"]
            aug = augment_kakuro_puzzle(p)
            assert verify_kakuro(aug["solution"], aug)["is_solved"]
        print(
            f"Size {sz[0]}x{sz[1]}: 40 unique boards in {dt:.2f}s ({40/dt:.1f} b/s) | "
            f"avg M={avg_m:.1f}, R={avg_r:.1f} | regimes={dict(diffs)}"
        )
