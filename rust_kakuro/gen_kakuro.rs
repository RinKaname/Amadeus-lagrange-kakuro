//! Pure-Rust Zero-Crate Multi-Threaded Unique-Solution Kakuro Generator & Verifier
//! ===============================================================================
//! Generates guaranteed unique-solution Kakuro puzzles for arbitrary grid sizes
//! (5x5 through 9x9+), classifies each board via exact Combinatorial GAC (AC-3)
//! into `easy` (<=2 passes), `medium` (>=3 passes), or `hard` (AC-3 stalls:
//! Box technique / branching required), and writes a fast 1-line-per-board text format.
//!
//! Compile (1-2 seconds, zero crates):
//!   rustc -C opt-level=3 -C target-cpu=native rust_kakuro/gen_kakuro.rs -o rust_kakuro/gen_kakuro.exe
//!
//! Usage:
//!   gen_kakuro.exe --out data/train_8k.txt --sizes 5x5,6x6,7x7,8x8 --count 8000 --seed 42 --threads 8

use std::collections::VecDeque;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// =====================================================================
// Fast Deterministic SplitMix64 / XorShift64* PRNG
// =====================================================================
#[derive(Clone)]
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
        for i in (1..slice.len()).rev() {
            let j = self.range(i + 1);
            slice.swap(i, j);
        }
    }
}

// =====================================================================
// Precomputed Exact 512-Subset Partition Tables
// =====================================================================
struct PartitionTables {
    subsets: Vec<Vec<Vec<u16>>>, // [L][T] -> list of 9-bit masks
    union_mask: [[u16; 46]; 10],
}

impl PartitionTables {
    fn build() -> Self {
        let mut subsets = vec![vec![Vec::new(); 46]; 10];
        let mut union_mask = [[0u16; 46]; 10];
        subsets[0][0].push(0);
        for mask in 1u16..(1u16 << 9) {
            let len = mask.count_ones() as usize;
            let mut sum = 0usize;
            for d in 1..=9 {
                if (mask & (1 << (d - 1))) != 0 {
                    sum += d;
                }
            }
            subsets[len][sum].push(mask);
            union_mask[len][sum] |= mask;
        }
        Self { subsets, union_mask }
    }

    #[inline(always)]
    fn allowed_given_used(&self, l_rem: usize, t_rem: usize, used: u16) -> u16 {
        if l_rem == 0 {
            return if t_rem == 0 { 0x1FF } else { 0 };
        }
        if l_rem > 9 || t_rem == 0 || t_rem > 45 {
            return 0;
        }
        let mut out = 0u16;
        for &s in &self.subsets[l_rem][t_rem] {
            if (s & used) == 0 {
                out |= s;
            }
        }
        out
    }
}

// =====================================================================
// Topology Representation
// =====================================================================
struct Topo {
    grid_h: usize,
    grid_w: usize,
    num_cells: usize,
    num_runs: usize,
    cell_h_run: Vec<usize>,
    cell_v_run: Vec<usize>,
    run_len: Vec<usize>,
    run_cells: Vec<Vec<usize>>,
}

struct Puzzle {
    grid_h: usize,
    grid_w: usize,
    num_cells: usize,
    num_runs: usize,
    cell_h_run: Vec<usize>,
    cell_v_run: Vec<usize>,
    run_target: Vec<usize>,
    run_len: Vec<usize>,
    solution: Vec<u8>,
    difficulty: &'static str,
    ac3_passes: usize,
}

fn extract_runs_from_mask(mask: &[bool], h: usize, w: usize, max_run: usize) -> Option<Topo> {
    for c in 0..w {
        if mask[c] {
            return None;
        }
    }
    for r in 0..h {
        if mask[r * w] {
            return None;
        }
    }

    let mut coord_to_id = vec![usize::MAX; h * w];
    let mut coords = Vec::new();
    for r in 1..h {
        for c in 1..w {
            if mask[r * w + c] {
                coord_to_id[r * w + c] = coords.len();
                coords.push((r, c));
            }
        }
    }
    let num_cells = coords.len();
    if num_cells < 4 {
        return None;
    }

    // 4-connectivity BFS
    let mut visited = vec![false; num_cells];
    let mut q = VecDeque::new();
    visited[0] = true;
    q.push_back(coords[0]);
    let mut vis_cnt = 1usize;
    while let Some((cr, cc)) = q.pop_front() {
        let nbrs = [
            (cr.wrapping_sub(1), cc),
            (cr + 1, cc),
            (cr, cc.wrapping_sub(1)),
            (cr, cc + 1),
        ];
        for (nr, nc) in nbrs {
            if nr < h && nc < w {
                let cid = coord_to_id[nr * w + nc];
                if cid != usize::MAX && !visited[cid] {
                    visited[cid] = true;
                    vis_cnt += 1;
                    q.push_back((nr, nc));
                }
            }
        }
    }
    if vis_cnt != num_cells {
        return None;
    }

    let mut cell_h_run = vec![usize::MAX; num_cells];
    let mut cell_v_run = vec![usize::MAX; num_cells];
    let mut run_len = Vec::new();
    let mut run_cells = Vec::new();

    // Horizontal runs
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
            let rid = run_len.len();
            let mut mem = Vec::with_capacity(len);
            for cc in start..c {
                let cid = coord_to_id[r * w + cc];
                cell_h_run[cid] = rid;
                mem.push(cid);
            }
            run_len.push(len);
            run_cells.push(mem);
        }
    }

    // Vertical runs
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
            let rid = run_len.len();
            let mut mem = Vec::with_capacity(len);
            for rr in start..r {
                let cid = coord_to_id[rr * w + c];
                cell_v_run[cid] = rid;
                mem.push(cid);
            }
            run_len.push(len);
            run_cells.push(mem);
        }
    }

    if cell_h_run.iter().any(|&x| x == usize::MAX) || cell_v_run.iter().any(|&x| x == usize::MAX) {
        return None;
    }

    Some(Topo {
        grid_h: h,
        grid_w: w,
        num_cells,
        num_runs: run_len.len(),
        cell_h_run,
        cell_v_run,
        run_len,
        run_cells,
    })
}

fn sample_valid_mask(h: usize, w: usize, rng: &mut Rng) -> Option<Topo> {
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

        // Break over-long runs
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

        // Repair isolated length-1 white cells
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

        let wcnt = mask.iter().filter(|&&b| b).count();
        if wcnt < min_white {
            continue;
        }
        if let Some(topo) = extract_runs_from_mask(&mask, h, w, max_run) {
            return Some(topo);
        }
    }
    None
}

// =====================================================================
// Fast Digit Filler & Fast Exact Uniqueness Solver
// =====================================================================
fn fill_valid_digits(topo: &Topo, rng: &mut Rng, extreme_bias: f64) -> Option<Vec<u8>> {
    let m = topo.num_cells;
    let mut vals = vec![0u8; m];
    let mut run_used = vec![0u16; topo.num_runs];
    let weights: [f64; 9] = [
        1.0 + extreme_bias,
        1.0 + 0.75 * extreme_bias,
        1.0 + 0.50 * extreme_bias,
        1.0 + 0.25 * extreme_bias,
        1.0,
        1.0 + 0.25 * extreme_bias,
        1.0 + 0.50 * extreme_bias,
        1.0 + 0.75 * extreme_bias,
        1.0 + extreme_bias,
    ];

    fn bt(
        filled: usize,
        topo: &Topo,
        vals: &mut [u8],
        run_used: &mut [u16],
        rng: &mut Rng,
        extreme_bias: f64,
        weights: &[f64; 9],
        nodes: &mut usize,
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
        if extreme_bias > 0.0 {
            let mut keys = [0.0f64; 9];
            for k in 0..nc {
                let d = cands[k] as usize;
                keys[k] = rng.next_f64() / weights[d - 1];
            }
            // insertion sort tiny array <= 9
            for a in 1..nc {
                let dk = cands[a];
                let kk = keys[a];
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

        let h = topo.cell_h_run[best_i];
        let v = topo.cell_v_run[best_i];
        for k in 0..nc {
            let d = cands[k];
            let bit = 1u16 << (d - 1);
            vals[best_i] = d;
            run_used[h] |= bit;
            run_used[v] |= bit;
            if bt(filled + 1, topo, vals, run_used, rng, extreme_bias, weights, nodes) {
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

fn solve_fast_count(
    topo: &Topo,
    rt: &[usize],
    tables: &PartitionTables,
    max_solutions: usize,
    max_nodes: usize,
) -> (Vec<Vec<u8>>, bool) {
    let m = topo.num_cells;
    let r = topo.num_runs;
    let mut vals = vec![0u8; m];
    let mut run_used = vec![0u16; r];
    let mut run_rem_sum = rt.to_vec();
    let mut run_rem_len = topo.run_len.clone();
    let mut run_allowed = vec![0u16; r];
    for rid in 0..r {
        let a = tables.union_mask[topo.run_len[rid]][rt[rid]];
        if a == 0 {
            return (Vec::new(), false);
        }
        run_allowed[rid] = a;
    }

    let mut solutions = Vec::with_capacity(max_solutions);
    let mut nodes = 0usize;
    let mut aborted = false;

    fn bt(
        rem: usize,
        topo: &Topo,
        tables: &PartitionTables,
        vals: &mut [u8],
        run_used: &mut [u16],
        run_rem_sum: &mut [usize],
        run_rem_len: &mut [usize],
        run_allowed: &mut [u16],
        solutions: &mut Vec<Vec<u8>>,
        max_solutions: usize,
        nodes: &mut usize,
        max_nodes: usize,
        aborted: &mut bool,
    ) {
        if solutions.len() >= max_solutions || *aborted {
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

        let h = topo.cell_h_run[best_i];
        let v = topo.cell_v_run[best_i];
        let old_ah = run_allowed[h];
        let old_av = run_allowed[v];

        let mut cand = best_cand;
        while cand != 0 && solutions.len() < max_solutions && !*aborted {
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

                let ah = tables.allowed_given_used(run_rem_len[h], run_rem_sum[h], run_used[h]);
                if ah != 0 {
                    let av = tables.allowed_given_used(run_rem_len[v], run_rem_sum[v], run_used[v]);
                    if av != 0 {
                        run_allowed[h] = ah;
                        run_allowed[v] = av;
                        bt(
                            rem - 1, topo, tables, vals, run_used, run_rem_sum,
                            run_rem_len, run_allowed, solutions, max_solutions,
                            nodes, max_nodes, aborted,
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
        m, topo, tables, &mut vals, &mut run_used, &mut run_rem_sum,
        &mut run_rem_len, &mut run_allowed, &mut solutions, max_solutions,
        &mut nodes, max_nodes, &mut aborted,
    );
    (solutions, aborted)
}

// =====================================================================
// Exact Combinatorial GAC (AC-3) Classifier (Memoized Bitmask DP)
// =====================================================================
fn run_gac_domains(member_doms: &[u16], target: usize, tables: &PartitionTables) -> Option<Vec<u16>> {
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
    // memo: 0 = unvisited, 1 = false, 2 = true (indexed by 9-bit mask 0..512!)
    let mut memo = [0u8; 512];

    fn can_match(
        pos_k: usize,
        rem_bits: u16,
        ord_doms: &[u16; 9],
        new_ord: &mut [u16; 9],
        memo: &mut [u8; 512],
    ) -> bool {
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

fn classify_ac3(topo: &Topo, rt: &[usize], tables: &PartitionTables) -> (&'static str, usize) {
    let m = topo.num_cells;
    let mut doms = vec![0u16; m];
    for i in 0..m {
        let h = topo.cell_h_run[i];
        let v = topo.cell_v_run[i];
        doms[i] = tables.union_mask[topo.run_len[h]][rt[h]] & tables.union_mask[topo.run_len[v]][rt[v]];
    }

    let mut passes = 0usize;
    let mut cur = Vec::with_capacity(9);
    loop {
        let mut changed = false;
        passes += 1;
        for rid in 0..topo.num_runs {
            cur.clear();
            for &ci in &topo.run_cells[rid] {
                cur.push(doms[ci]);
            }
            if let Some(upd) = run_gac_domains(&cur, rt[rid], tables) {
                for (&ci, nd) in topo.run_cells[rid].iter().zip(upd.into_iter()) {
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
            let diff = if passes <= 2 { "easy" } else { "medium" };
            return (diff, passes);
        }
        if !changed {
            return ("hard", passes);
        }
    }
}

fn generate_one(
    gh: usize,
    gw: usize,
    rng: &mut Rng,
    tables: &PartitionTables,
    target_diff: Option<&str>,
) -> Puzzle {
    let max_nodes = if gh.max(gw) <= 7 { 6000 } else { 15000 };
    loop {
        let topo = match sample_valid_mask(gh, gw, rng) {
            Some(t) => t,
            None => continue,
        };
        let m = topo.num_cells;
        let r = topo.num_runs;

        for fill_try in 0..6 {
            let bias = if target_diff == Some("hard") || fill_try % 2 == 0 {
                0.0
            } else {
                0.95
            };
            let mut sol = match fill_valid_digits(&topo, rng, bias) {
                Some(s) => s,
                None => continue,
            };

            let mut run_used = vec![0u16; r];
            let mut rt = vec![0usize; r];
            for i in 0..m {
                let d = sol[i] as usize;
                let bit = 1u16 << (d - 1);
                let h = topo.cell_h_run[i];
                let v = topo.cell_v_run[i];
                run_used[h] |= bit;
                run_used[v] |= bit;
                rt[h] += d;
                rt[v] += d;
            }

            // Up to 10 ambiguity-breaking mutations on cells where sol1 != sol2
            for _mut in 0..11 {
                let (sols, aborted) = solve_fast_count(&topo, &rt, tables, 2, max_nodes);
                if !aborted && sols.len() == 1 {
                    let (diff, passes) = classify_ac3(&topo, &rt, tables);
                    if let Some(td) = target_diff {
                        if diff != td {
                            break;
                        }
                    }
                    return Puzzle {
                        grid_h: topo.grid_h,
                        grid_w: topo.grid_w,
                        num_cells: m,
                        num_runs: r,
                        cell_h_run: topo.cell_h_run.clone(),
                        cell_v_run: topo.cell_v_run.clone(),
                        run_target: rt,
                        run_len: topo.run_len.clone(),
                        solution: sol,
                        difficulty: diff,
                        ac3_passes: passes,
                    };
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
                    let h = topo.cell_h_run[ci];
                    let v = topo.cell_v_run[ci];
                    let old_d = sol[ci] as usize;
                    let old_bit = 1u16 << (old_d - 1);
                    let used_other = (run_used[h] ^ old_bit) | (run_used[v] ^ old_bit);
                    let avail = (!(used_other | old_bit)) & 0x1FF;
                    if avail == 0 {
                        continue;
                    }
                    let mut best_d = 0usize;
                    let mut best_score = -1.0f64;
                    for d in 1..=9 {
                        if (avail & (1 << (d - 1))) != 0 {
                            let sc = ((d as isize - 5).abs() as f64) + rng.uniform(0.0, 2.5);
                            if sc > best_score {
                                best_score = sc;
                                best_d = d;
                            }
                        }
                    }
                    let new_bit = 1u16 << (best_d - 1);
                    sol[ci] = best_d as u8;
                    run_used[h] = (run_used[h] ^ old_bit) | new_bit;
                    run_used[v] = (run_used[v] ^ old_bit) | new_bit;
                    rt[h] = rt[h] + best_d - old_d;
                    rt[v] = rt[v] + best_d - old_d;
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

fn format_csv_usize(v: &[usize]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn format_csv_u8(v: &[u8]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_path = String::from("data/kakuro_gen.txt");
    let mut sizes_str = String::from("5x5,6x6,7x7,8x8");
    let mut count = 1000usize;
    let mut seed = 42u64;
    let mut threads = 8usize;
    let mut target_diff: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--sizes" => { i += 1; sizes_str = args[i].clone(); }
            "--count" => { i += 1; count = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--diff" => { i += 1; target_diff = Some(args[i].clone()); }
            _ => {}
        }
        i += 1;
    }

    let sizes: Vec<(usize, usize)> = sizes_str
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let mut it = s.trim().split('x');
            (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap())
        })
        .collect();

    let tables = PartitionTables::build();
    let t0 = Instant::now();
    let done = AtomicUsize::new(0);
    let mut results: Vec<Option<Puzzle>> = (0..count).map(|_| None).collect();

    let n_threads = threads.max(1).min(count.max(1));
    let chunk = (count + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        let mut rest = results.as_mut_slice();
        let mut base = 0usize;
        for _tid in 0..n_threads {
            let take = chunk.min(rest.len());
            let (slice, next_rest) = rest.split_at_mut(take);
            rest = next_rest;
            let start_idx = base;
            base += take;

            let sizes_ref = &sizes;
            let tables_ref = &tables;
            let done_ref = &done;
            let td_ref = target_diff.as_deref();

            s.spawn(move || {
                for (local_k, slot) in slice.iter_mut().enumerate() {
                    let global_idx = start_idx + local_k;
                    let (gh, gw) = sizes_ref[global_idx % sizes_ref.len()];
                    let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(global_idx as u64 + 1));
                    let p = generate_one(gh, gw, &mut rng, tables_ref, td_ref);
                    *slot = Some(p);
                    done_ref.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });

    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).unwrap();
        }
    }
    let file = File::create(&out_path).expect("Failed to create output file");
    let mut writer = BufWriter::new(file);

    let mut easy = 0usize;
    let mut med = 0usize;
    let mut hard = 0usize;
    for slot in &results {
        let p = slot.as_ref().unwrap();
        match p.difficulty {
            "easy" => easy += 1,
            "medium" => med += 1,
            _ => hard += 1,
        }
        writeln!(
            writer,
            "{} {} {} {} {} {} | {} | {} | {} | {} | {}",
            p.grid_h,
            p.grid_w,
            p.num_cells,
            p.num_runs,
            p.difficulty,
            p.ac3_passes,
            format_csv_usize(&p.cell_h_run),
            format_csv_usize(&p.cell_v_run),
            format_csv_usize(&p.run_target),
            format_csv_usize(&p.run_len),
            format_csv_u8(&p.solution),
        )
        .unwrap();
    }
    writer.flush().unwrap();

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Generated {} unique Kakuro boards ({}) -> {} in {:.2}s ({:.1} b/s) | easy={} medium={} hard={}",
        count, sizes_str, out_path, dt, (count as f64) / dt.max(1e-6), easy, med, hard
    );
}
