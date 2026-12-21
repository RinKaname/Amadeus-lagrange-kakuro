//! Zero-Crate Pure-Rust HTTP Game Server & 2D Unique Kakuro Generator
//! ==================================================================
//! Serves the interactive Kakuro + Neural Brain Inspector UI (`game/index.html`)
//! directly from `amadeus_kakuro.exe --serve 8080`, keeping all flagship FP32
//! checkpoints resident in RAM for instant (~5-30 ms) AVX2+FMA inference!

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use super::{
    cell_commit_score, compute_dynamic_legal, forward_board_ext, linear_vec, rmsnorm, silu,
    softmax9, solve_board_bifurcate, solve_board_iter, solve_board_iter_reversible, verify_board,
    Board, ModelWeights, PartitionTables, CELL_MSG_DYN, HC, HC2, HR, HR2, MSG_DIM, NP,
    RUN_MSG_DYN, RUN_MSG_STATIC,
};

// =====================================================================
// Fast Deterministic PRNG for Live 2D Puzzle Generation
// =====================================================================
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let s = z ^ (z >> 31);
        Self { state: if s == 0 { 1 } else { s } }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline(always)]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    #[inline(always)]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            i -= 1;
            let j = self.range(i + 1);
            slice.swap(i, j);
        }
    }
}

// =====================================================================
// 2D Unique-Solution Kakuro Generator (Exact Cell + Clue Coordinates!)
// =====================================================================
#[derive(Clone)]
struct RunMeta {
    dir: char,    // 'H' or 'V'
    clue_r: usize,
    clue_c: usize,
    len: usize,
    cells: Vec<usize>,
}

#[derive(Clone)]
struct Topo2D {
    grid_h: usize,
    grid_w: usize,
    num_cells: usize,
    num_runs: usize,
    cell_rc: Vec<(usize, usize)>,
    cell_h_run: Vec<usize>,
    cell_v_run: Vec<usize>,
    runs: Vec<RunMeta>,
}

struct Puzzle2D {
    topo: Topo2D,
    rt: Vec<usize>,
    sol: Vec<u8>,
    diff: &'static str,
    ac3_passes: usize,
}

fn union_mask_of(tables: &PartitionTables, l: usize, t: usize) -> u16 {
    if l == 0 || l > 9 || t == 0 || t > 45 {
        return 0;
    }
    let mut m = 0u16;
    for &s in &tables.subsets[l][t] {
        m |= s;
    }
    m
}

fn extract_2d_topo(mask: &[bool], h: usize, w: usize, max_run: usize) -> Option<Topo2D> {
    let mut white_rc = Vec::new();
    let mut coord_to_id = vec![usize::MAX; h * w];
    for r in 1..h {
        for c in 1..w {
            if mask[r * w + c] {
                coord_to_id[r * w + c] = white_rc.len();
                white_rc.push((r, c));
            }
        }
    }
    let num_cells = white_rc.len();
    if num_cells < 4 {
        return None;
    }

    // BFS connectivity check
    let mut visited = vec![false; h * w];
    let mut queue = std::collections::VecDeque::new();
    let (sr, sc) = white_rc[0];
    visited[sr * w + sc] = true;
    queue.push_back((sr, sc));
    let mut vcnt = 0usize;
    while let Some((r, c)) = queue.pop_front() {
        vcnt += 1;
        for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 1 && nr < h as isize && nc >= 1 && nc < w as isize {
                let idx = (nr as usize) * w + (nc as usize);
                if mask[idx] && !visited[idx] {
                    visited[idx] = true;
                    queue.push_back((nr as usize, nc as usize));
                }
            }
        }
    }
    if vcnt != num_cells {
        return None;
    }

    let mut cell_h_run = vec![usize::MAX; num_cells];
    let mut cell_v_run = vec![usize::MAX; num_cells];
    let mut runs = Vec::new();

    // Horizontal runs (clue cell is at (r, start - 1))
    for r in 1..h {
        let mut c = 1;
        while c < w {
            if !mask[r * w + c] {
                c += 1;
                continue;
            }
            let start = c;
            while c < w && mask[r * w + c] {
                c += 1;
            }
            let len = c - start;
            if len < 2 || len > max_run {
                return None;
            }
            let rid = runs.len();
            let mut mem = Vec::with_capacity(len);
            for cc in start..c {
                let cid = coord_to_id[r * w + cc];
                cell_h_run[cid] = rid;
                mem.push(cid);
            }
            runs.push(RunMeta { dir: 'H', clue_r: r, clue_c: start - 1, len, cells: mem });
        }
    }

    // Vertical runs (clue cell is at (start - 1, c))
    for c in 1..w {
        let mut r = 1;
        while r < h {
            if !mask[r * w + c] {
                r += 1;
                continue;
            }
            let start = r;
            while r < h && mask[r * w + c] {
                r += 1;
            }
            let len = r - start;
            if len < 2 || len > max_run {
                return None;
            }
            let rid = runs.len();
            let mut mem = Vec::with_capacity(len);
            for rr in start..r {
                let cid = coord_to_id[rr * w + c];
                cell_v_run[cid] = rid;
                mem.push(cid);
            }
            runs.push(RunMeta { dir: 'V', clue_r: start - 1, clue_c: c, len, cells: mem });
        }
    }

    if cell_h_run.iter().any(|&x| x == usize::MAX) || cell_v_run.iter().any(|&x| x == usize::MAX) {
        return None;
    }

    Some(Topo2D {
        grid_h: h,
        grid_w: w,
        num_cells,
        num_runs: runs.len(),
        cell_rc: white_rc,
        cell_h_run,
        cell_v_run,
        runs,
    })
}

fn sample_2d_topo(h: usize, w: usize, rng: &mut Rng) -> Option<Topo2D> {
    let max_dim = h.max(w);
    let max_run = if max_dim <= 6 { 4 } else if max_dim <= 8 { 5 } else { 6 };
    let base_black: f64 = if max_dim <= 6 { 0.22 } else if max_dim <= 8 { 0.30 } else { 0.36 };
    let interior = (h - 1) * (w - 1);
    let min_white = 4.max((0.40 * (interior as f64)) as usize);
    let mut mask = vec![false; h * w];

    for _ in 0..100 {
        mask.fill(false);
        for r in 1..h {
            for c in 1..w {
                mask[r * w + c] = true;
            }
        }
        let sym = rng.next_f64() < 0.70;
        let p_blk = rng.uniform((base_black - 0.10).max(0.10), (base_black + 0.12).min(0.52));
        for r in 1..h {
            for c in 1..w {
                if rng.next_f64() < p_blk {
                    mask[r * w + c] = false;
                    if sym {
                        mask[(h - r) * w + (w - c)] = false;
                    }
                }
            }
        }
        for r in 1..h {
            let mut run = 0usize;
            for c in 1..w {
                if mask[r * w + c] {
                    run += 1;
                    if run > max_run {
                        let cut = c - (1 + rng.range(max_run - 1));
                        mask[r * w + cut] = false;
                        run = c - cut;
                    }
                } else {
                    run = 0;
                }
            }
        }
        for c in 1..w {
            let mut run = 0usize;
            for r in 1..h {
                if mask[r * w + c] {
                    run += 1;
                    if run > max_run {
                        let cut = r - (1 + rng.range(max_run - 1));
                        mask[cut * w + c] = false;
                        run = r - cut;
                    }
                } else {
                    run = 0;
                }
            }
        }
        for _ in 0..12 {
            let mut changed = false;
            for r in 1..h {
                for c in 1..w {
                    if !mask[r * w + c] {
                        continue;
                    }
                    let has_h = (c > 1 && mask[r * w + (c - 1)]) || (c + 1 < w && mask[r * w + (c + 1)]);
                    let has_v = (r > 1 && mask[(r - 1) * w + c]) || (r + 1 < h && mask[(r + 1) * w + c]);
                    if !(has_h && has_v) {
                        mask[r * w + c] = false;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if mask.iter().filter(|&&b| b).count() < min_white {
            continue;
        }
        if let Some(t) = extract_2d_topo(&mask, h, w, max_run) {
            return Some(t);
        }
    }
    None
}

fn fill_digits_2d(topo: &Topo2D, rng: &mut Rng, extreme_bias: f64) -> Option<Vec<u8>> {
    let mut vals = vec![0u8; topo.num_cells];
    let mut run_used = vec![0u16; topo.num_runs];
    let weights: [f64; 9] = [
        1.0 + extreme_bias, 1.0 + 0.75 * extreme_bias, 1.0 + 0.50 * extreme_bias,
        1.0 + 0.25 * extreme_bias, 1.0, 1.0 + 0.25 * extreme_bias,
        1.0 + 0.50 * extreme_bias, 1.0 + 0.75 * extreme_bias, 1.0 + extreme_bias,
    ];
    fn bt(
        filled: usize, topo: &Topo2D, vals: &mut [u8], run_used: &mut [u16],
        rng: &mut Rng, bias: f64, weights: &[f64; 9], nodes: &mut usize,
    ) -> bool {
        if filled == topo.num_cells {
            return true;
        }
        *nodes += 1;
        if *nodes > 4000 {
            return false;
        }
        let mut best_i = usize::MAX;
        let mut best_avail = 0u16;
        let mut best_cnt = 10u32;
        for i in 0..topo.num_cells {
            if vals[i] != 0 {
                continue;
            }
            let avail = (!(run_used[topo.cell_h_run[i]] | run_used[topo.cell_v_run[i]])) & 0x1FF;
            let cnt = avail.count_ones();
            if cnt == 0 {
                return false;
            }
            if cnt < best_cnt {
                best_cnt = cnt;
                best_i = i;
                best_avail = avail;
                if cnt == 1 {
                    break;
                }
            }
        }
        let mut cands = [0u8; 9];
        let mut nc = 0usize;
        for d in 1u8..=9 {
            if (best_avail & (1 << (d - 1))) != 0 {
                cands[nc] = d;
                nc += 1;
            }
        }
        if bias > 0.0 {
            let mut keys = [0.0f64; 9];
            for k in 0..nc {
                keys[k] = rng.next_f64() / weights[(cands[k] - 1) as usize];
            }
            for a in 1..nc {
                let (dk, kk) = (cands[a], keys[a]);
                let mut b = a;
                while b > 0 && keys[b - 1] > kk {
                    cands[b] = cands[b - 1];
                    keys[b] = keys[b - 1];
                    b -= 1;
                }
                cands[b] = dk;
                keys[b] = kk;
            }
        } else {
            rng.shuffle(&mut cands[..nc]);
        }
        let (h, v) = (topo.cell_h_run[best_i], topo.cell_v_run[best_i]);
        for k in 0..nc {
            let d = cands[k];
            let bit = 1u16 << (d - 1);
            vals[best_i] = d;
            run_used[h] |= bit;
            run_used[v] |= bit;
            if bt(filled + 1, topo, vals, run_used, rng, bias, weights, nodes) {
                return true;
            }
            vals[best_i] = 0;
            run_used[h] ^= bit;
            run_used[v] ^= bit;
        }
        false
    }
    let mut nodes = 0usize;
    if bt(0, topo, &mut vals, &mut run_used, rng, extreme_bias, &weights, &mut nodes) {
        Some(vals)
    } else {
        None
    }
}

fn solve_count_2d(
    topo: &Topo2D, rt: &[usize], tables: &PartitionTables, max_solutions: usize, max_nodes: usize,
) -> (Vec<Vec<u8>>, bool) {
    let m = topo.num_cells;
    let r = topo.num_runs;
    let mut vals = vec![0u8; m];
    let mut run_used = vec![0u16; r];
    let mut run_rem_sum = rt.to_vec();
    let mut run_rem_len: Vec<usize> = topo.runs.iter().map(|rm| rm.len).collect();
    let mut run_allowed = vec![0u16; r];
    for rid in 0..r {
        let a = union_mask_of(tables, topo.runs[rid].len, rt[rid]);
        if a == 0 {
            return (Vec::new(), false);
        }
        run_allowed[rid] = a;
    }
    let mut solutions = Vec::with_capacity(max_solutions);
    let mut nodes = 0usize;
    let mut aborted = false;

    fn bt(
        rem: usize, topo: &Topo2D, tables: &PartitionTables, vals: &mut [u8],
        run_used: &mut [u16], run_rem_sum: &mut [usize], run_rem_len: &mut [usize],
        run_allowed: &mut [u16], solutions: &mut Vec<Vec<u8>>, max_sols: usize,
        nodes: &mut usize, max_nodes: usize, aborted: &mut bool,
    ) {
        if solutions.len() >= max_sols || *aborted {
            return;
        }
        *nodes += 1;
        if *nodes > max_nodes {
            *aborted = true;
            return;
        }
        if rem == 0 {
            solutions.push(vals.to_vec());
            return;
        }
        let mut best_i = usize::MAX;
        let mut best_cand = 0u16;
        let mut best_cnt = 10u32;
        for i in 0..topo.num_cells {
            if vals[i] != 0 {
                continue;
            }
            let cand = run_allowed[topo.cell_h_run[i]] & run_allowed[topo.cell_v_run[i]];
            let cnt = cand.count_ones();
            if cnt == 0 {
                return;
            }
            if cnt < best_cnt {
                best_cnt = cnt;
                best_i = i;
                best_cand = cand;
                if cnt == 1 {
                    break;
                }
            }
        }
        let (h, v) = (topo.cell_h_run[best_i], topo.cell_v_run[best_i]);
        let (old_ah, old_av) = (run_allowed[h], run_allowed[v]);
        let mut cand = best_cand;
        while cand != 0 && solutions.len() < max_sols && !*aborted {
            let lsb = cand & cand.wrapping_neg();
            cand ^= lsb;
            let d = (lsb.trailing_zeros() + 1) as usize;
            if run_rem_sum[h] >= d && run_rem_sum[v] >= d {
                vals[best_i] = d as u8;
                run_used[h] |= lsb;
                run_rem_sum[h] -= d;
                run_rem_len[h] -= 1;
                run_used[v] |= lsb;
                run_rem_sum[v] -= d;
                run_rem_len[v] -= 1;
                let ah = if run_rem_len[h] == 0 {
                    if run_rem_sum[h] == 0 { 0x1FF } else { 0 }
                } else {
                    tables.allowed_given_used(run_rem_len[h], run_rem_sum[h], run_used[h])
                };
                if ah != 0 {
                    let av = if run_rem_len[v] == 0 {
                        if run_rem_sum[v] == 0 { 0x1FF } else { 0 }
                    } else {
                        tables.allowed_given_used(run_rem_len[v], run_rem_sum[v], run_used[v])
                    };
                    if av != 0 {
                        run_allowed[h] = ah;
                        run_allowed[v] = av;
                        bt(
                            rem - 1, topo, tables, vals, run_used, run_rem_sum, run_rem_len,
                            run_allowed, solutions, max_sols, nodes, max_nodes, aborted,
                        );
                    }
                }
                run_allowed[h] = old_ah;
                run_allowed[v] = old_av;
                run_used[h] ^= lsb;
                run_rem_sum[h] += d;
                run_rem_len[h] += 1;
                run_used[v] ^= lsb;
                run_rem_sum[v] += d;
                run_rem_len[v] += 1;
                vals[best_i] = 0;
            }
        }
    }

    bt(
        m, topo, tables, &mut vals, &mut run_used, &mut run_rem_sum, &mut run_rem_len,
        &mut run_allowed, &mut solutions, max_solutions, &mut nodes, max_nodes, &mut aborted,
    );
    (solutions, aborted)
}

fn run_gac_2d(member_doms: &[u16], target: usize, tables: &PartitionTables) -> Option<Vec<u16>> {
    let l = member_doms.len();
    let subsets = &tables.subsets[l][target];
    if subsets.is_empty() {
        return None;
    }
    let mut union_dom = 0u16;
    for &d in member_doms {
        if d == 0 {
            return None;
        }
        union_dom |= d;
    }
    let mut valid_sets = [0u16; 16];
    let mut nvs = 0usize;
    let mut allowed_any = 0u16;
    for &s in subsets {
        if (s & union_dom) == s {
            valid_sets[nvs] = s;
            nvs += 1;
            allowed_any |= s;
        }
    }
    if nvs == 0 {
        return None;
    }
    let mut filt = [0u16; 9];
    let mut order = [0usize; 9];
    for i in 0..l {
        filt[i] = member_doms[i] & allowed_any;
        if filt[i] == 0 {
            return None;
        }
        order[i] = i;
    }
    order[..l].sort_unstable_by_key(|&i| filt[i].count_ones());
    let mut ord_doms = [0u16; 9];
    for k in 0..l {
        ord_doms[k] = filt[order[k]];
    }
    let mut new_ord = [0u16; 9];
    let mut memo = [0u8; 512];
    fn can_match(pos_k: usize, rem_bits: u16, ord_doms: &[u16; 9], new_ord: &mut [u16; 9], memo: &mut [u8; 512]) -> bool {
        let m = memo[rem_bits as usize];
        if m != 0 {
            return m == 2;
        }
        let mut avail = ord_doms[pos_k] & rem_bits;
        let mut ok = false;
        while avail != 0 {
            let lsb = avail & avail.wrapping_neg();
            avail ^= lsb;
            if can_match(pos_k + 1, rem_bits ^ lsb, ord_doms, new_ord, memo) {
                new_ord[pos_k] |= lsb;
                ok = true;
            }
        }
        memo[rem_bits as usize] = if ok { 2 } else { 1 };
        ok
    }
    for k in 0..nvs {
        memo.fill(0);
        memo[0] = 2;
        can_match(0, valid_sets[k], &ord_doms, &mut new_ord, &mut memo);
    }
    let mut out = vec![0u16; l];
    for k in 0..l {
        if new_ord[k] == 0 {
            return None;
        }
        out[order[k]] = new_ord[k];
    }
    Some(out)
}

fn classify_2d(topo: &Topo2D, rt: &[usize], tables: &PartitionTables) -> (&'static str, usize) {
    let mut doms = vec![0u16; topo.num_cells];
    for i in 0..topo.num_cells {
        let (h, v) = (topo.cell_h_run[i], topo.cell_v_run[i]);
        doms[i] = union_mask_of(tables, topo.runs[h].len, rt[h]) & union_mask_of(tables, topo.runs[v].len, rt[v]);
    }
    let mut passes = 0usize;
    let mut cur = Vec::with_capacity(9);
    loop {
        let mut changed = false;
        passes += 1;
        for rid in 0..topo.num_runs {
            cur.clear();
            for &ci in &topo.runs[rid].cells {
                cur.push(doms[ci]);
            }
            if let Some(upd) = run_gac_2d(&cur, rt[rid], tables) {
                for (&ci, nd) in topo.runs[rid].cells.iter().zip(upd.into_iter()) {
                    if nd != doms[ci] {
                        doms[ci] = nd;
                        changed = true;
                    }
                }
            } else {
                return ("hard", passes);
            }
        }
        if doms.iter().all(|&d| d.count_ones() == 1) {
            return (if passes <= 2 { "easy" } else { "medium" }, passes);
        }
        if !changed {
            return ("hard", passes);
        }
    }
}

fn generate_2d_puzzle(size: usize, target_diff: Option<&str>, tables: &PartitionTables, seed: u64) -> Puzzle2D {
    let mut rng = Rng::new(seed);
    let sz = size.clamp(5, 10);
    let max_nodes = if sz <= 7 { 6000 } else { 15000 };
    let t_start = Instant::now();
    let mut fallback: Option<Puzzle2D> = None;

    loop {
        // Safety timeout for rare combos (e.g. Easy 10x10 almost never exists!)
        if target_diff.is_some() && t_start.elapsed().as_secs_f64() > 3.5 {
            if let Some(fb) = fallback {
                return fb;
            }
        }
        let topo = match sample_2d_topo(sz, sz, &mut rng) {
            Some(t) => t,
            None => continue,
        };
        let m = topo.num_cells;
        let r = topo.num_runs;
        for fill_try in 0..6 {
            let bias = if target_diff == Some("hard") || fill_try % 2 == 0 { 0.0 } else { 0.95 };
            let mut sol = match fill_digits_2d(&topo, &mut rng, bias) {
                Some(s) => s,
                None => continue,
            };
            let mut run_used = vec![0u16; r];
            let mut rt = vec![0usize; r];
            for i in 0..m {
                let d = sol[i] as usize;
                let bit = 1u16 << (d - 1);
                let (h, v) = (topo.cell_h_run[i], topo.cell_v_run[i]);
                run_used[h] |= bit;
                run_used[v] |= bit;
                rt[h] += d;
                rt[v] += d;
            }
            for _mut in 0..11 {
                let (sols, aborted) = solve_count_2d(&topo, &rt, tables, 2, max_nodes);
                if !aborted && sols.len() == 1 {
                    let (diff, passes) = classify_2d(&topo, &rt, tables);
                    if target_diff.is_none() || target_diff == Some(diff) {
                        return Puzzle2D { topo, rt, sol, diff, ac3_passes: passes };
                    }
                    if fallback.is_none() {
                        fallback = Some(Puzzle2D { topo: topo.clone(), rt: rt.clone(), sol: sol.clone(), diff, ac3_passes: passes });
                    }
                    break;
                }
                if aborted || sols.len() < 2 {
                    break;
                }
                let mut diff_cells: Vec<usize> = (0..m).filter(|&i| sols[0][i] != sols[1][i]).collect();
                if diff_cells.is_empty() {
                    break;
                }
                rng.shuffle(&mut diff_cells);
                let mut mutated = false;
                for ci in diff_cells {
                    let (h, v) = (topo.cell_h_run[ci], topo.cell_v_run[ci]);
                    let old_d = sol[ci] as usize;
                    let old_bit = 1u16 << (old_d - 1);
                    let used_other = (run_used[h] ^ old_bit) | (run_used[v] ^ old_bit);
                    let avail = (!(used_other | old_bit)) & 0x1FF;
                    if avail == 0 {
                        continue;
                    }
                    let mut opts = [0usize; 9];
                    let mut no = 0usize;
                    for d in 1..=9 {
                        if (avail & (1 << (d - 1))) != 0 {
                            opts[no] = d;
                            no += 1;
                        }
                    }
                    let new_d = opts[rng.range(no)];
                    let new_bit = 1u16 << (new_d - 1);
                    sol[ci] = new_d as u8;
                    run_used[h] = (run_used[h] ^ old_bit) | new_bit;
                    run_used[v] = (run_used[v] ^ old_bit) | new_bit;
                    rt[h] = rt[h] - old_d + new_d;
                    rt[v] = rt[v] - old_d + new_d;
                    mutated = true;
                    break;
                }
                if !mutated {
                    break;
                }
            }
        }
    }
}

// =====================================================================
// Step-by-Step Neural Trace Forward Pass (For Live Attractor Scrubber!)
// =====================================================================
struct TraceFrame {
    k: usize,
    preds: Vec<u8>,
    confs: Vec<f32>,
    nu_r: Vec<f32>,
    run_viol: Vec<f32>,
    energy: f32,
    solved: bool,
}

fn forward_board_trace(
    w: &ModelWeights,
    b: &Board,
    fixed: &[u8],
    cell_legal: &[[f32; 9]],
    tables: &PartitionTables,
    num_steps: usize,
) -> Vec<TraceFrame> {
    let m = b.m;
    let r = b.r;

    let mut x_run = vec![[0.0f32; HR]; r];
    let mut run_msg0_base = vec![[0.0f32; HR2]; r];
    let mut rset_probs = vec![[0.0f32; 9]; r];
    for rid in 0..r {
        let rt_i = b.rt[rid].min(45);
        let rl_i = b.rl[rid].min(9).max(1);
        let rleg = &tables.union_float[rl_i][rt_i];
        let mut sc = [0.0f32; 12];
        sc[0] = (rt_i as f32) / 45.0;
        sc[1] = (rl_i as f32) / 9.0;
        sc[2] = (rt_i as f32) / (9.0 * (rl_i as f32));
        sc[3..12].copy_from_slice(rleg);
        let mut proj = [0.0f32; HR];
        linear_vec(&sc, &w.run_scalar_w, Some(&w.run_scalar_b), &mut proj);
        let te = &w.run_target_emb[rt_i * HR..(rt_i + 1) * HR];
        let le = &w.run_len_emb[rl_i * HR..(rl_i + 1) * HR];
        for j in 0..HR {
            x_run[rid][j] = te[j] + le[j] + proj[j];
        }
        let mut r_stat = [0.0f32; RUN_MSG_STATIC];
        r_stat[0..HR].copy_from_slice(&x_run[rid]);
        r_stat[HR..HR + 9].copy_from_slice(rleg);
        linear_vec(&r_stat, &w.run_msg0_w_static, Some(&w.run_msg0_b), &mut run_msg0_base[rid]);
        let rleg_sum: f32 = rleg.iter().sum::<f32>().max(1.0);
        let scale = ((rl_i as f32) / rleg_sum).min(1.0);
        for d in 0..9 {
            rset_probs[rid][d] = rleg[d] * scale;
        }
    }

    let mut x_cell = vec![[0.0f32; HC]; m];
    let mut cell_msg0_base = vec![[0.0f32; HC2]; m];
    let mut probs = vec![[0.0f32; 9]; m];
    for i in 0..m {
        let h = b.h_run[i];
        let v = b.v_run[i];
        let cleg = &cell_legal[i];
        let leg_cnt: f32 = cleg.iter().sum();
        let mut sc = [0.0f32; 15];
        sc[0..9].copy_from_slice(cleg);
        sc[9] = (b.rt[h] as f32) / 45.0;
        sc[10] = (b.rl[h] as f32) / 9.0;
        sc[11] = (b.rt[v] as f32) / 45.0;
        sc[12] = (b.rl[v] as f32) / 9.0;
        sc[13] = leg_cnt / 9.0;
        sc[14] = if leg_cnt <= 1.5 { 1.0 } else { 0.0 };
        let mut proj = [0.0f32; HC];
        linear_vec(&sc, &w.cell_feat_w, Some(&w.cell_feat_b), &mut proj);
        let dig = (fixed[i] as usize).min(9);
        let de = &w.digit_emb[dig * HC..(dig + 1) * HC];
        for j in 0..HC {
            x_cell[i][j] = de[j] + proj[j];
        }
        linear_vec(&x_cell[i], &w.cell_msg0_w_static, Some(&w.cell_msg0_b), &mut cell_msg0_base[i]);
        if dig > 0 {
            probs[i][dig - 1] = 1.0;
        } else if leg_cnt > 0.5 {
            let inv = 1.0 / leg_cnt;
            for d in 0..9 {
                probs[i][d] = cleg[d] * inv;
            }
        } else {
            probs[i] = [1.0 / 9.0; 9];
        }
    }

    let mut z_r = x_run.clone();
    let mut z_c = x_cell.clone();
    let mut h_r = vec![[0.0f32; NP]; r];
    let mut h_c = vec![[0.0f32; NP]; m];
    let mut nu_r = vec![0.0f32; r];
    let mut z_c_norm = vec![[0.0f32; HC]; m];
    let mut z_r_norm = vec![[0.0f32; HR]; r];
    let mut m_c2r = vec![[0.0f32; MSG_DIM]; r];
    let mut r_msg = vec![[0.0f32; MSG_DIM]; r];
    let mut run_occ = vec![[0.0f32; 9]; r];
    let mut run_sum = vec![0.0f32; r];
    let mut run_err = vec![0.0f32; r];
    let mut run_sat = vec![0.0f32; r];
    let mut mu = vec![0.0f32; m];
    let mut last_logits = vec![[0.0f32; 9]; m];
    let mut preds = vec![0u8; m];
    let mut frames = Vec::with_capacity(num_steps);

    for step in 0..num_steps {
        for rid in 0..r {
            run_occ[rid] = [0.0; 9];
            run_sum[rid] = 0.0;
            m_c2r[rid] = [0.0; MSG_DIM];
        }
        for i in 0..m {
            let mut mui = 0.0f32;
            for d in 0..9 {
                mui += ((d + 1) as f32) * probs[i][d];
            }
            mu[i] = mui;
            rmsnorm(&z_c[i], &w.norm_c_msg, &mut z_c_norm[i]);
            let mut c2r_i = [0.0f32; MSG_DIM];
            linear_vec(&z_c_norm[i], &w.w_c2r, None, &mut c2r_i);
            let (h, v) = (b.h_run[i], b.v_run[i]);
            run_sum[h] += mui;
            run_sum[v] += mui;
            for d in 0..9 {
                run_occ[h][d] += probs[i][d];
                run_occ[v][d] += probs[i][d];
            }
            for j in 0..MSG_DIM {
                m_c2r[h][j] += c2r_i[j];
                m_c2r[v][j] += c2r_i[j];
            }
        }
        for rid in 0..r {
            let rl_f = (b.rl[rid] as f32).max(1.0);
            let rt_f = b.rt[rid] as f32;
            let inv_l = 1.0 / rl_f;
            for j in 0..MSG_DIM {
                m_c2r[rid][j] *= inv_l;
            }
            let mut dup = 0.0f32;
            for d in 0..9 {
                if run_occ[rid][d] > 1.0 {
                    dup += run_occ[rid][d] - 1.0;
                }
            }
            let raw_err = run_sum[rid] - rt_f;
            let r_err = raw_err / 9.0;
            let r_err_pc = raw_err * inv_l;
            nu_r[rid] = (0.85 * nu_r[rid] + 0.30 * r_err_pc).clamp(-4.0, 4.0);
            let sat = (-(raw_err.abs() + 2.0 * dup)).exp();
            run_err[rid] = r_err;
            run_sat[rid] = sat;

            rmsnorm(&z_r[rid], &w.norm_r_msg, &mut z_r_norm[rid]);
            let mut rf_dyn = [0.0f32; RUN_MSG_DYN];
            rf_dyn[0..HR].copy_from_slice(&z_r_norm[rid]);
            rf_dyn[HR..HR + MSG_DIM].copy_from_slice(&m_c2r[rid]);
            let base = HR + MSG_DIM;
            for d in 0..9 {
                rf_dyn[base + d] = run_occ[rid][d] / 3.0;
            }
            rf_dyn[base + 9..base + 18].copy_from_slice(&rset_probs[rid]);
            rf_dyn[base + 18] = r_err;
            rf_dyn[base + 19] = r_err_pc;
            rf_dyn[base + 20] = dup;
            rf_dyn[base + 21] = nu_r[rid];
            rf_dyn[base + 22] = sat;

            let mut rmsg_h = [0.0f32; HR2];
            linear_vec(&rf_dyn, &w.run_msg0_w_dyn, Some(&run_msg0_base[rid]), &mut rmsg_h);
            for j in 0..HR2 {
                rmsg_h[j] = silu(rmsg_h[j]);
            }
            let mut delta_r = [0.0f32; HR];
            linear_vec(&rmsg_h, &w.run_msg2_w, Some(&w.run_msg2_b), &mut delta_r);
            let mut u_r = [0.0f32; HR];
            for j in 0..HR {
                u_r[j] = z_r_norm[rid][j] + delta_r[j];
            }
            let mut z_r_next = [0.0f32; HR];
            w.run_mimo.step_node(&u_r, &mut h_r[rid], &mut z_r_next);
            z_r[rid] = z_r_next;
            let mut z_r_on = [0.0f32; HR];
            rmsnorm(&z_r[rid], &w.norm_r_out, &mut z_r_on);
            let mut rlg = [0.0f32; 9];
            linear_vec(&z_r_on, &w.run_head_w, Some(&w.run_head_b), &mut rlg);
            for d in 0..9 {
                rset_probs[rid][d] = 1.0 / (1.0 + (-rlg[d]).exp());
            }
            linear_vec(&z_r_on, &w.w_r2c, None, &mut r_msg[rid]);
        }

        let mut confs = vec![0.0f32; m];
        for i in 0..m {
            let (h, v) = (b.h_run[i], b.v_run[i]);
            let req_h = (b.rt[h] as f32) - (run_sum[h] - mu[i]);
            let req_v = (b.rt[v] as f32) - (run_sum[v] - mu[i]);
            let mut cf_dyn = [0.0f32; CELL_MSG_DYN];
            cf_dyn[0..HC].copy_from_slice(&z_c_norm[i]);
            cf_dyn[HC..HC + MSG_DIM].copy_from_slice(&r_msg[h]);
            cf_dyn[HC + MSG_DIM..HC + 2 * MSG_DIM].copy_from_slice(&r_msg[v]);
            let mut p = HC + 2 * MSG_DIM;
            for d in 0..9 {
                cf_dyn[p + d] = (run_occ[h][d] - probs[i][d]) / 3.0;
            }
            p += 9;
            for d in 0..9 {
                cf_dyn[p + d] = (run_occ[v][d] - probs[i][d]) / 3.0;
            }
            p += 9;
            for d in 0..9 {
                let diff = ((d + 1) as f32 - req_h) / 1.5;
                cf_dyn[p + d] = (-0.5 * diff * diff).exp();
            }
            p += 9;
            for d in 0..9 {
                let diff = ((d + 1) as f32 - req_v) / 1.5;
                cf_dyn[p + d] = (-0.5 * diff * diff).exp();
            }
            p += 9;
            cf_dyn[p..p + 9].copy_from_slice(&rset_probs[h]);
            p += 9;
            cf_dyn[p..p + 9].copy_from_slice(&rset_probs[v]);
            p += 9;
            cf_dyn[p..p + 9].copy_from_slice(&probs[i]);
            p += 9;
            cf_dyn[p] = req_h / 9.0;
            cf_dyn[p + 1] = req_v / 9.0;
            cf_dyn[p + 2] = nu_r[h];
            cf_dyn[p + 3] = nu_r[v];
            cf_dyn[p + 4] = run_err[h];
            cf_dyn[p + 5] = run_err[v];
            cf_dyn[p + 6] = run_sat[h];
            cf_dyn[p + 7] = run_sat[v];

            let mut cmsg_h = [0.0f32; HC2];
            linear_vec(&cf_dyn, &w.cell_msg0_w_dyn, Some(&cell_msg0_base[i]), &mut cmsg_h);
            for j in 0..HC2 {
                cmsg_h[j] = silu(cmsg_h[j]);
            }
            let mut delta_c = [0.0f32; HC];
            linear_vec(&cmsg_h, &w.cell_msg2_w, Some(&w.cell_msg2_b), &mut delta_c);
            let mut u_c = [0.0f32; HC];
            for j in 0..HC {
                u_c[j] = z_c_norm[i][j] + delta_c[j];
            }
            let mut z_c_next = [0.0f32; HC];
            w.cell_mimo.step_node(&u_c, &mut h_c[i], &mut z_c_next);
            z_c[i] = z_c_next;
            let mut z_c_on = [0.0f32; HC];
            rmsnorm(&z_c[i], &w.norm_c_out, &mut z_c_on);
            linear_vec(&z_c_on, &w.head_w, Some(&w.head_b), &mut last_logits[i]);
            if fixed[i] > 0 {
                probs[i] = [0.0; 9];
                probs[i][(fixed[i] - 1) as usize] = 1.0;
                preds[i] = fixed[i];
                confs[i] = 1.0;
            } else {
                softmax9(&last_logits[i], &mut probs[i]);
                let mut best_d = 0usize;
                for d in 1..9 {
                    if probs[i][d] > probs[i][best_d] {
                        best_d = d;
                    }
                }
                preds[i] = (best_d + 1) as u8;
                confs[i] = probs[i][best_d];
            }
        }

        // Compute post-step run violation energy
        let mut f_sum = vec![0.0f32; r];
        let mut f_occ = vec![[0.0f32; 9]; r];
        for i in 0..m {
            let mut mui = 0.0f32;
            for d in 0..9 {
                mui += ((d + 1) as f32) * probs[i][d];
            }
            let (h, v) = (b.h_run[i], b.v_run[i]);
            f_sum[h] += mui;
            f_sum[v] += mui;
            for d in 0..9 {
                f_occ[h][d] += probs[i][d];
                f_occ[v][d] += probs[i][d];
            }
        }
        let mut rviol = vec![0.0f32; r];
        let mut energy = 0.0f32;
        for rid in 0..r {
            let mut dup = 0.0f32;
            for d in 0..9 {
                if f_occ[rid][d] > 1.0 {
                    dup += f_occ[rid][d] - 1.0;
                }
            }
            let v = (f_sum[rid] - (b.rt[rid] as f32)).abs() + 2.0 * dup;
            rviol[rid] = v;
            energy += v;
        }
        let solved = verify_board(&preds, b);
        frames.push(TraceFrame {
            k: step + 1,
            preds: preds.clone(),
            confs,
            nu_r: nu_r.clone(),
            run_viol: rviol,
            energy,
            solved,
        });
    }
    frames
}

// =====================================================================
// Minimal Zero-Crate JSON Field Extractors
// =====================================================================
fn json_str<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)? + pat.len();
    let rest = &body[pos..];
    let colon = rest.find(':')? + 1;
    let rest2 = rest[colon..].trim_start();
    if !rest2.starts_with('"') {
        return None;
    }
    let inner = &rest2[1..];
    let end = inner.find('"')?;
    Some(&inner[..end])
}

fn json_usize(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)? + pat.len();
    let rest = &body[pos..];
    let colon = rest.find(':')? + 1;
    let s = rest[colon..].trim_start();
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

fn json_usize_array(body: &str, key: &str) -> Option<Vec<usize>> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)? + pat.len();
    let rest = &body[pos..];
    let lb = rest.find('[')? + 1;
    let rb = rest[lb..].find(']')?;
    let inside = rest[lb..lb + rb].trim();
    if inside.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for tok in inside.split(',') {
        out.push(tok.trim().parse().ok()?);
    }
    Some(out)
}

fn json_u8_array(body: &str, key: &str) -> Option<Vec<u8>> {
    let v = json_usize_array(body, key)?;
    Some(v.into_iter().map(|x| x as u8).collect())
}

fn parse_board_from_json(body: &str) -> Option<Board> {
    let grid_h = json_usize(body, "grid_h").unwrap_or(7);
    let grid_w = json_usize(body, "grid_w").unwrap_or(7);
    let h_run = json_usize_array(body, "h_run")?;
    let v_run = json_usize_array(body, "v_run")?;
    let rt = json_usize_array(body, "rt")?;
    let rl = json_usize_array(body, "rl")?;
    let m = h_run.len();
    let r = rt.len();
    let sol = json_u8_array(body, "sol").unwrap_or_else(|| vec![1u8; m]);
    Some(Board { grid_h, grid_w, m, r, diff: String::from("live"), h_run, v_run, rt, rl, sol })
}

fn fmt_u8_arr(v: &[u8]) -> String {
    let mut s = String::with_capacity(v.len() * 2 + 2);
    s.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 { s.push(','); }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

fn fmt_f32_arr(v: &[f32]) -> String {
    let mut s = String::with_capacity(v.len() * 7 + 2);
    s.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 { s.push(','); }
        s.push_str(&format!("{:.4}", x));
    }
    s.push(']');
    s
}

// =====================================================================
// Server State & Request Handlers
// =====================================================================
struct LoadedModel {
    id: String,
    label: String,
    weights: ModelWeights,
}

struct ServerState {
    models: Vec<LoadedModel>,
    tables: PartitionTables,
    seed_counter: AtomicU64,
    html_path: String,
}

impl ServerState {
    fn get_model(&self, id: &str) -> &LoadedModel {
        self.models.iter().find(|m| m.id == id).unwrap_or(&self.models[0])
    }
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, content_type, body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream, state: &ServerState) {
    let mut buf = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;

    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    while let Ok(n) = stream.read(&mut chunk) {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hstr = String::from_utf8_lossy(&buf[..pos]);
                for line in hstr.lines() {
                    if line.to_ascii_lowercase().starts_with("content-length:") {
                        if let Ok(cl) = line[15..].trim().parse::<usize>() {
                            content_len = cl;
                        }
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if buf.len() >= he + content_len {
                break;
            }
        }
    }

    let he = match header_end {
        Some(v) => v,
        None => return,
    };
    let head = String::from_utf8_lossy(&buf[..he - 4]).to_string();
    let mut first = head.lines().next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("");
    let path = first.next().unwrap_or("/");
    let body = String::from_utf8_lossy(&buf[he..(he + content_len).min(buf.len())]).to_string();

    if method == "OPTIONS" {
        let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        return;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            match fs::read(&state.html_path) {
                Ok(html) => send_response(&mut stream, "200 OK", "text/html; charset=utf-8", &html),
                Err(e) => send_response(&mut stream, "500 Internal Server Error", "text/plain", format!("Missing {}: {}", state.html_path, e).as_bytes()),
            }
        }
        ("GET", "/api/models") => {
            let mut items = Vec::new();
            for m in &state.models {
                items.push(format!("{{\"id\":\"{}\",\"label\":\"{}\"}}", m.id, m.label));
            }
            let out = format!("{{\"models\":[{}]}}", items.join(","));
            send_response(&mut stream, "200 OK", "application/json", out.as_bytes());
        }
        ("POST", "/api/new") => {
            let size = json_usize(&body, "size").unwrap_or(7).clamp(5, 10);
            let diff_req = json_str(&body, "diff").unwrap_or("any");
            let td = match diff_req {
                "easy" | "medium" | "hard" => Some(diff_req),
                _ => None,
            };
            let seed = state.seed_counter.fetch_add(1, Ordering::Relaxed);
            let t0 = Instant::now();
            let puz = generate_2d_puzzle(size, td, &state.tables, seed);
            let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let cells_json: Vec<String> = (0..puz.topo.num_cells)
                .map(|i| {
                    let (r, c) = puz.topo.cell_rc[i];
                    format!("[{},{},{},{},{}]", r, c, puz.topo.cell_h_run[i], puz.topo.cell_v_run[i], puz.sol[i])
                })
                .collect();
            let runs_json: Vec<String> = (0..puz.topo.num_runs)
                .map(|rid| {
                    let rm = &puz.topo.runs[rid];
                    format!(
                        "{{\"id\":{},\"dir\":\"{}\",\"r\":{},\"c\":{},\"target\":{},\"len\":{}}}",
                        rid, rm.dir, rm.clue_r, rm.clue_c, puz.rt[rid], rm.len
                    )
                })
                .collect();
            let out = format!(
                "{{\"grid_h\":{},\"grid_w\":{},\"m\":{},\"r\":{},\"difficulty\":\"{}\",\"ac3_passes\":{},\"gen_ms\":{:.2},\"cells\":[{}],\"runs\":[{}]}}",
                puz.topo.grid_h, puz.topo.grid_w, puz.topo.num_cells, puz.topo.num_runs,
                puz.diff, puz.ac3_passes, gen_ms, cells_json.join(","), runs_json.join(",")
            );
            send_response(&mut stream, "200 OK", "application/json", out.as_bytes());
        }
        ("POST", "/api/hint") => {
            let b = match parse_board_from_json(&body) {
                Some(v) => v,
                None => {
                    send_response(&mut stream, "400 Bad Request", "application/json", b"{\"error\":\"bad board\"}");
                    return;
                }
            };
            let model_id = json_str(&body, "model").unwrap_or("online_c2_cls");
            let fixed = json_u8_array(&body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let steps = json_usize(&body, "steps").unwrap_or(32).clamp(4, 96);
            let lm = state.get_model(model_id);

            let t0 = Instant::now();
            let cleg = compute_dynamic_legal(&b, &fixed, &state.tables);
            let out = forward_board_ext(&lm.weights, &b, &fixed, &cleg, &state.tables, steps, true);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut best_i: isize = -1;
            let mut best_dig = 0u8;
            let mut best_conf = 0.0f32;
            let mut best_score = f32::NEG_INFINITY;
            let mut top3_all = Vec::with_capacity(b.m);

            for i in 0..b.m {
                let mut pr = [0.0f32; 9];
                softmax9(&out.logits[i], &mut pr);
                let mut ord = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
                ord.sort_by(|&a, &c| pr[c].partial_cmp(&pr[a]).unwrap());
                top3_all.push(format!(
                    "[[{},{:.3}],[{},{:.3}],[{},{:.3}]]",
                    ord[0] + 1, pr[ord[0]], ord[1] + 1, pr[ord[1]], ord[2] + 1, pr[ord[2]]
                ));
                if fixed[i] == 0 {
                    let c = pr[ord[0]];
                    let sc = cell_commit_score(c, b.h_run[i], b.v_run[i], &out, "nu", 0.10);
                    if sc > best_score {
                        best_score = sc;
                        best_i = i as isize;
                        best_dig = (ord[0] + 1) as u8;
                        best_conf = c;
                    }
                }
            }
            let solved = verify_board(&out.preds, &b);
            let resp = format!(
                "{{\"model\":\"{}\",\"ms\":{:.2},\"used_steps\":{},\"solved\":{},\"energy\":{:.3},\"best_cell\":{},\"best_digit\":{},\"best_conf\":{:.4},\"best_score\":{:.4},\"preds\":{},\"nu_r\":{},\"run_sat\":{},\"top3\":[{}]}}",
                lm.id, ms, out.used, solved, out.soft_energy,
                best_i, best_dig, best_conf, if best_i >= 0 { best_score } else { 0.0 },
                fmt_u8_arr(&out.preds), fmt_f32_arr(&out.nu_r), fmt_f32_arr(&out.run_sat),
                top3_all.join(",")
            );
            send_response(&mut stream, "200 OK", "application/json", resp.as_bytes());
        }
        ("POST", "/api/trace") => {
            let b = match parse_board_from_json(&body) {
                Some(v) => v,
                None => {
                    send_response(&mut stream, "400 Bad Request", "application/json", b"{\"error\":\"bad board\"}");
                    return;
                }
            };
            let model_id = json_str(&body, "model").unwrap_or("online_c2_cls");
            let fixed = json_u8_array(&body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let steps = json_usize(&body, "steps").unwrap_or(48).clamp(8, 64);
            let lm = state.get_model(model_id);

            let t0 = Instant::now();
            let cleg = compute_dynamic_legal(&b, &fixed, &state.tables);
            let frames = forward_board_trace(&lm.weights, &b, &fixed, &cleg, &state.tables, steps);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            let f_json: Vec<String> = frames
                .iter()
                .map(|f| {
                    format!(
                        "{{\"k\":{},\"solved\":{},\"energy\":{:.3},\"preds\":{},\"confs\":{},\"nu_r\":{},\"run_viol\":{}}}",
                        f.k, f.solved, f.energy, fmt_u8_arr(&f.preds), fmt_f32_arr(&f.confs),
                        fmt_f32_arr(&f.nu_r), fmt_f32_arr(&f.run_viol)
                    )
                })
                .collect();
            let resp = format!("{{\"model\":\"{}\",\"ms\":{:.2},\"frames\":[{}]}}", lm.id, ms, f_json.join(","));
            send_response(&mut stream, "200 OK", "application/json", resp.as_bytes());
        }
        ("POST", "/api/solve") => {
            let b = match parse_board_from_json(&body) {
                Some(v) => v,
                None => {
                    send_response(&mut stream, "400 Bad Request", "application/json", b"{\"error\":\"bad board\"}");
                    return;
                }
            };
            let model_id = json_str(&body, "model").unwrap_or("online_c2_cls");
            let mode = json_str(&body, "mode").unwrap_or("oneshot");
            let fixed = json_u8_array(&body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let from_blank = json_usize(&body, "from_blank").unwrap_or(0) == 1;
            let lm = state.get_model(model_id);

            let t0 = Instant::now();
            let (preds, used, nu_r) = if from_blank || fixed.iter().all(|&x| x == 0) {
                match mode {
                    "bifurcate" => {
                        let (pr, u, _) = solve_board_bifurcate(&lm.weights, &b, &state.tables, 48, 32, 2);
                        let cleg = compute_dynamic_legal(&b, &pr, &state.tables);
                        let ext = forward_board_ext(&lm.weights, &b, &pr, &cleg, &state.tables, 1, false);
                        (pr, u, ext.nu_r)
                    }
                    "iter_nu" => {
                        let (pr, u) = solve_board_iter(&lm.weights, &b, &state.tables, 16, true, "1cell", 0.90, "nu", 0.10);
                        let cleg = compute_dynamic_legal(&b, &pr, &state.tables);
                        let ext = forward_board_ext(&lm.weights, &b, &pr, &cleg, &state.tables, 1, false);
                        (pr, u, ext.nu_r)
                    }
                    "reviter" => {
                        let (pr, u, _) = solve_board_iter_reversible(&lm.weights, &b, &state.tables, 16, true, "nu", 0.10, 8, 0.0);
                        let cleg = compute_dynamic_legal(&b, &pr, &state.tables);
                        let ext = forward_board_ext(&lm.weights, &b, &pr, &cleg, &state.tables, 1, false);
                        (pr, u, ext.nu_r)
                    }
                    _ => {
                        let zf = vec![0u8; b.m];
                        let cleg = compute_dynamic_legal(&b, &zf, &state.tables);
                        let ext = forward_board_ext(&lm.weights, &b, &zf, &cleg, &state.tables, 64, true);
                        (ext.preds, ext.used, ext.nu_r)
                    }
                }
            } else {
                // Solve starting from player's current partial board!
                let cleg = compute_dynamic_legal(&b, &fixed, &state.tables);
                let ext = forward_board_ext(&lm.weights, &b, &fixed, &cleg, &state.tables, 64, true);
                (ext.preds, ext.used, ext.nu_r)
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let solved = verify_board(&preds, &b);
            let resp = format!(
                "{{\"model\":\"{}\",\"mode\":\"{}\",\"ms\":{:.2},\"used_steps\":{},\"solved\":{},\"preds\":{},\"nu_r\":{}}}",
                lm.id, mode, ms, used, solved, fmt_u8_arr(&preds), fmt_f32_arr(&nu_r)
            );
            send_response(&mut stream, "200 OK", "application/json", resp.as_bytes());
        }
        ("POST", "/api/algo") => {
            let b = match parse_board_from_json(&body) {
                Some(v) => v,
                None => {
                    send_response(&mut stream, "400 Bad Request", "application/json", b"{\"error\":\"bad board\"}");
                    return;
                }
            };
            let algo = json_str(&body, "algo").unwrap_or("mrv");
            let from_blank = json_usize(&body, "from_blank").unwrap_or(1) == 1;
            let fixed = if from_blank {
                vec![0u8; b.m]
            } else {
                json_u8_array(&body, "fixed").unwrap_or_else(|| vec![0u8; b.m])
            };

            let t0 = Instant::now();
            if algo == "ac3" {
                let (preds, resolved, passes, contradiction) = algo_ac3_board(&b, &fixed, &state.tables);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let solved = !contradiction && resolved == b.m && verify_board(&preds, &b);
                let resp = format!(
                    "{{\"algo\":\"ac3\",\"ms\":{:.3},\"solved\":{},\"contradiction\":{},\"resolved\":{},\"stalled\":{},\"passes\":{},\"preds\":{}}}",
                    ms, solved, contradiction, resolved, b.m - resolved, passes, fmt_u8_arr(&preds)
                );
                send_response(&mut stream, "200 OK", "application/json", resp.as_bytes());
            } else {
                let (preds, ok, nodes, backtracks) = algo_mrv_board(&b, &fixed, &state.tables, 200_000);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let solved = ok && verify_board(&preds, &b);
                let resp = format!(
                    "{{\"algo\":\"mrv\",\"ms\":{:.3},\"solved\":{},\"nodes\":{},\"backtracks\":{},\"preds\":{}}}",
                    ms, solved, nodes, backtracks, fmt_u8_arr(&preds)
                );
                send_response(&mut stream, "200 OK", "application/json", resp.as_bytes());
            }
        }
        _ => send_response(&mut stream, "404 Not Found", "text/plain", b"Not found"),
    }
}

fn algo_ac3_board(
    b: &Board,
    fixed: &[u8],
    tables: &PartitionTables,
) -> (Vec<u8>, usize, usize, bool) {
    let mut run_cells: Vec<Vec<usize>> = vec![Vec::new(); b.r];
    for ci in 0..b.m {
        run_cells[b.h_run[ci]].push(ci);
        run_cells[b.v_run[ci]].push(ci);
    }
    let mut doms = vec![0u16; b.m];
    for i in 0..b.m {
        if fixed[i] >= 1 && fixed[i] <= 9 {
            doms[i] = 1u16 << (fixed[i] - 1);
        } else {
            let (h, v) = (b.h_run[i], b.v_run[i]);
            doms[i] = union_mask_of(tables, b.rl[h], b.rt[h]) & union_mask_of(tables, b.rl[v], b.rt[v]);
        }
    }

    let mut passes = 0usize;
    let mut contradiction = false;
    let mut cur = Vec::with_capacity(9);
    loop {
        let mut changed = false;
        passes += 1;
        for rid in 0..b.r {
            cur.clear();
            for &ci in &run_cells[rid] {
                cur.push(doms[ci]);
            }
            if let Some(upd) = run_gac_2d(&cur, b.rt[rid], tables) {
                for (&ci, nd) in run_cells[rid].iter().zip(upd.into_iter()) {
                    if nd != doms[ci] {
                        doms[ci] = nd;
                        changed = true;
                    }
                }
            } else {
                contradiction = true;
                break;
            }
        }
        if contradiction || !changed {
            break;
        }
    }

    let mut preds = vec![0u8; b.m];
    let mut resolved = 0usize;
    for i in 0..b.m {
        if doms[i].count_ones() == 1 {
            preds[i] = (doms[i].trailing_zeros() + 1) as u8;
            resolved += 1;
        }
    }
    (preds, resolved, passes, contradiction)
}

fn algo_mrv_board(
    b: &Board,
    fixed: &[u8],
    tables: &PartitionTables,
    max_nodes: usize,
) -> (Vec<u8>, bool, usize, usize) {
    let m = b.m;
    let r = b.r;
    let mut vals = vec![0u8; m];
    let mut run_used = vec![0u16; r];
    let mut run_rem_sum = b.rt.clone();
    let mut run_rem_len = b.rl.clone();
    let mut rem_cells = m;

    for i in 0..m {
        let d = fixed[i] as usize;
        if d >= 1 && d <= 9 {
            let bit = 1u16 << (d - 1);
            let (h, v) = (b.h_run[i], b.v_run[i]);
            if (run_used[h] & bit) != 0 || (run_used[v] & bit) != 0
                || run_rem_sum[h] < d || run_rem_sum[v] < d
            {
                return (vec![0u8; m], false, 1, 1);
            }
            vals[i] = d as u8;
            run_used[h] |= bit;
            run_used[v] |= bit;
            run_rem_sum[h] -= d;
            run_rem_sum[v] -= d;
            run_rem_len[h] -= 1;
            run_rem_len[v] -= 1;
            rem_cells -= 1;
        }
    }

    let mut run_allowed = vec![0u16; r];
    for rid in 0..r {
        let a = if run_rem_len[rid] == 0 {
            if run_rem_sum[rid] == 0 { 0x1FF } else { 0 }
        } else {
            tables.allowed_given_used(run_rem_len[rid], run_rem_sum[rid], run_used[rid])
        };
        if a == 0 {
            return (vec![0u8; m], false, 1, 1);
        }
        run_allowed[rid] = a;
    }

    let mut nodes = 0usize;
    let mut backtracks = 0usize;
    let mut sol: Option<Vec<u8>> = None;

    fn bt(
        rem: usize, b: &Board, tables: &PartitionTables, vals: &mut [u8],
        run_used: &mut [u16], run_rem_sum: &mut [usize], run_rem_len: &mut [usize],
        run_allowed: &mut [u16], sol: &mut Option<Vec<u8>>,
        nodes: &mut usize, backtracks: &mut usize, max_nodes: usize,
    ) {
        if sol.is_some() || *nodes >= max_nodes {
            return;
        }
        *nodes += 1;
        if rem == 0 {
            *sol = Some(vals.to_vec());
            return;
        }
        let mut best_i = usize::MAX;
        let mut best_cand = 0u16;
        let mut best_cnt = 10u32;
        for i in 0..b.m {
            if vals[i] != 0 {
                continue;
            }
            let cand = run_allowed[b.h_run[i]] & run_allowed[b.v_run[i]];
            let cnt = cand.count_ones();
            if cnt == 0 {
                *backtracks += 1;
                return;
            }
            if cnt < best_cnt {
                best_cnt = cnt;
                best_i = i;
                best_cand = cand;
                if cnt == 1 {
                    break;
                }
            }
        }
        let (h, v) = (b.h_run[best_i], b.v_run[best_i]);
        let (old_ah, old_av) = (run_allowed[h], run_allowed[v]);
        let mut cand = best_cand;
        let mut tried_any = false;
        while cand != 0 && sol.is_none() && *nodes < max_nodes {
            let lsb = cand & cand.wrapping_neg();
            cand ^= lsb;
            let d = (lsb.trailing_zeros() + 1) as usize;
            if run_rem_sum[h] >= d && run_rem_sum[v] >= d {
                tried_any = true;
                vals[best_i] = d as u8;
                run_used[h] |= lsb;
                run_rem_sum[h] -= d;
                run_rem_len[h] -= 1;
                run_used[v] |= lsb;
                run_rem_sum[v] -= d;
                run_rem_len[v] -= 1;
                let ah = if run_rem_len[h] == 0 {
                    if run_rem_sum[h] == 0 { 0x1FF } else { 0 }
                } else {
                    tables.allowed_given_used(run_rem_len[h], run_rem_sum[h], run_used[h])
                };
                if ah != 0 {
                    let av = if run_rem_len[v] == 0 {
                        if run_rem_sum[v] == 0 { 0x1FF } else { 0 }
                    } else {
                        tables.allowed_given_used(run_rem_len[v], run_rem_sum[v], run_used[v])
                    };
                    if av != 0 {
                        run_allowed[h] = ah;
                        run_allowed[v] = av;
                        bt(
                            rem - 1, b, tables, vals, run_used, run_rem_sum, run_rem_len,
                            run_allowed, sol, nodes, backtracks, max_nodes,
                        );
                    } else {
                        *backtracks += 1;
                    }
                } else {
                    *backtracks += 1;
                }
                run_allowed[h] = old_ah;
                run_allowed[v] = old_av;
                run_used[h] ^= lsb;
                run_rem_sum[h] += d;
                run_rem_len[h] += 1;
                run_used[v] ^= lsb;
                run_rem_sum[v] += d;
                run_rem_len[v] += 1;
                vals[best_i] = 0;
            }
        }
        if !tried_any {
            *backtracks += 1;
        }
    }

    bt(
        rem_cells, b, tables, &mut vals, &mut run_used, &mut run_rem_sum, &mut run_rem_len,
        &mut run_allowed, &mut sol, &mut nodes, &mut backtracks, max_nodes,
    );
    match sol {
        Some(s) => (s, true, nodes, backtracks),
        None => (vec![0u8; m], false, nodes, backtracks),
    }
}

pub fn run_server(port: u16, ckpt_dir: &str, html_path: &str) {
    let candidates = [
        ("online_c2_cls", "ZeroBP + Online CLS (v2 + 38 unlabeled 9x9 updates)", "amadeus_lagrange_kakuro_online_c2_cls.safetensors"),
        ("v2_eprop_8k", "100% Zero-Backprop e-prop (v2_eprop_8k)", "amadeus_lagrange_kakuro_v2_eprop_8k.safetensors"),
        ("v2_bptt_8k", "Exact 16-Step BPTT Reference (v2_bptt_8k)", "amadeus_lagrange_kakuro_v2_bptt_8k.safetensors"),
    ];
    let mut models = Vec::new();
    for (id, label, fname) in candidates {
        let full = format!("{}/{}", ckpt_dir.trim_end_matches(&['/', '\\'][..]), fname);
        if Path::new(&full).exists() {
            println!("  [LOAD] {} <- {}", id, full);
            models.push(LoadedModel {
                id: id.to_string(),
                label: label.to_string(),
                weights: ModelWeights::load(&full, 1.0),
            });
        }
    }
    assert!(!models.is_empty(), "No .safetensors checkpoints found in '{}'", ckpt_dir);

    let seed_now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(20261220);

    let state = Arc::new(ServerState {
        models,
        tables: PartitionTables::build(),
        seed_counter: AtomicU64::new(seed_now),
        html_path: html_path.to_string(),
    });

    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("Failed to bind {}: {}", addr, e));
    println!("=========================================================================");
    println!(" AMADEUS-LAGRANGE-KAKURO — PURE RUST AVX2+FMA GAME & BRAIN INSPECTOR");
    println!(" Open in browser:  http://{}", addr);
    println!(" Loaded {} neural models in RAM (zero crates, ~5-30ms inference)", state.models.len());
    println!("=========================================================================");

    for incoming in listener.incoming() {
        if let Ok(stream) = incoming {
            let st = Arc::clone(&state);
            std::thread::spawn(move || {
                handle_client(stream, &st);
            });
        }
    }
}
