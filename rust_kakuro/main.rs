//! Pure-Rust Zero-Crate AVX2+FMA Inference Engine for Amadeus-Lagrange-Kakuro
//! ==========================================================================
//! Zero external crates. Supports arbitrary Kakuro board sizes (5x5 through 13x13+),
//! Gated DeltaNet MIMO working memory (both Cells & Runs), explicit Lagrange dual
//! accumulator `nu_r`, exact O(M) bipartite scatter/gather, bitmask `--early-exit`,
//! and dynamic remaining-partition `--iter` (`batch` & `1cell`).
//!
//! Compile (1-2 seconds, zero crates):
//!   rustc -C opt-level=3 -C target-cpu=native -C lto=fat rust_kakuro/main.rs -o rust_kakuro/amadeus_kakuro.exe
//!
//! Usage:
//!   amadeus_kakuro.exe --ckpt checkpoints/amadeus_lagrange_kakuro_v2_eprop_8k.safetensors \
//!                      --bench data/bench_kakuro_2026.txt --steps 48 --early-exit --threads 8

use std::collections::HashMap;
use std::convert::TryInto;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::*;

mod eprop_train;
mod game_server;
#[cfg(target_arch = "wasm32")]
mod wasm_api;

// =====================================================================
// Model Geometry (AmadeusLagrangeKakuro default: 279,334 clean params)
// =====================================================================
const HC: usize = 128;
const HC2: usize = 256;
const HR: usize = 64;
const HR2: usize = 128;
const MSG_DIM: usize = 32;
const N_STATE: usize = 8;
const P_HEAD: usize = 8;
const RANK: usize = 2;
const NR: usize = N_STATE * RANK; // 16
const PR: usize = P_HEAD * RANK;  // 16
const NP: usize = N_STATE * P_HEAD; // 64
const RUN_MSG_STATIC: usize = HR + 9;                     // 73 (x_run + rleg)
const RUN_MSG_DYN: usize = 120;                           // 119 dynamic + 1 zero pad (15x8)
const CELL_MSG_DYN: usize = 264;                          // 263 dynamic + 1 zero pad (33x8)
const RMS_EPS: f32 = 1.1920929e-7; // torch.finfo(torch.float32).eps
const KEY_EPS: f32 = 1e-6;

// =====================================================================
// Minimal Zero-Crate Safetensors Parser
// =====================================================================
struct SafeTensors {
    tensors: HashMap<String, Vec<f32>>,
}

impl SafeTensors {
    #[cfg(not(target_arch = "wasm32"))]
    fn load(path: &str) -> Self {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path, e));
        Self::from_bytes(&bytes)
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= 8, "Invalid safetensors file");
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len]).expect("Invalid UTF-8 header");
        let data_base = 8 + header_len;

        let mut tensors = HashMap::new();
        let hb = header_str.as_bytes();
        let mut idx = 0;

        while idx < hb.len() {
            while idx < hb.len() && hb[idx] != b'"' {
                idx += 1;
            }
            if idx >= hb.len() {
                break;
            }
            let key_start = idx + 1;
            idx += 1;
            while idx < hb.len() && hb[idx] != b'"' {
                idx += 1;
            }
            let key = &header_str[key_start..idx];
            idx += 1;

            while idx < hb.len() && hb[idx] != b'{' {
                idx += 1;
            }
            if idx >= hb.len() {
                break;
            }
            let obj_start = idx;
            let mut depth = 0usize;
            while idx < hb.len() {
                if hb[idx] == b'{' {
                    depth += 1;
                } else if hb[idx] == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        idx += 1;
                        break;
                    }
                }
                idx += 1;
            }
            if key == "__metadata__" {
                continue;
            }
            let obj = &header_str[obj_start..idx];
            if let Some(pos) = obj.find("\"data_offsets\"") {
                let sub = &obj[pos..];
                let lb = sub.find('[').unwrap() + 1;
                let rb = sub.find(']').unwrap();
                let mut parts = sub[lb..rb].split(',');
                let s: usize = parts.next().unwrap().trim().parse().unwrap();
                let e: usize = parts.next().unwrap().trim().parse().unwrap();
                let slice = &bytes[data_base + s..data_base + e];
                let mut vals = Vec::with_capacity(slice.len() / 4);
                for ch in slice.chunks_exact(4) {
                    vals.push(f32::from_le_bytes(ch.try_into().unwrap()));
                }
                tensors.insert(key.to_string(), vals);
            }
        }
        Self { tensors }
    }

    fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn take(&mut self, key: &str) -> Vec<f32> {
        self.tensors
            .remove(key)
            .unwrap_or_else(|| panic!("Missing tensor '{}' in safetensors", key))
    }
}

// =====================================================================
// AVX2+FMA Vector Primitives (4-Row Unrolled GEMV)
// =====================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut res = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        res += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_linear_vec(x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    let px = x.as_ptr();
    let pw = w.as_ptr();
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = pw.add(o * in_dim);
        let r1 = pw.add((o + 1) * in_dim);
        let r2 = pw.add((o + 2) * in_dim);
        let r3 = pw.add((o + 3) * in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= in_dim {
            let vx = _mm256_loadu_ps(px.add(i));
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r0.add(i)), a0);
            a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r1.add(i)), a1);
            a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r2.add(i)), a2);
            a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r3.add(i)), a3);
            i += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while i < in_dim {
            let xv = *px.add(i);
            s0 += xv * *r0.add(i);
            s1 += xv * *r1.add(i);
            s2 += xv * *r2.add(i);
            s3 += xv * *r3.add(i);
            i += 1;
        }
        if let Some(b) = bias {
            s0 += *b.get_unchecked(o);
            s1 += *b.get_unchecked(o + 1);
            s2 += *b.get_unchecked(o + 2);
            s3 += *b.get_unchecked(o + 3);
        }
        *out.get_unchecked_mut(o) = s0;
        *out.get_unchecked_mut(o + 1) = s1;
        *out.get_unchecked_mut(o + 2) = s2;
        *out.get_unchecked_mut(o + 3) = s3;
        o += 4;
    }
    while o < out_dim {
        let r0 = pw.add(o * in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= in_dim {
            let vx = _mm256_loadu_ps(px.add(i));
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r0.add(i)), a0);
            i += 8;
        }
        let mut s0 = hsum256_ps(a0);
        while i < in_dim {
            s0 += *px.add(i) * *r0.add(i);
            i += 1;
        }
        if let Some(b) = bias {
            s0 += *b.get_unchecked(o);
        }
        *out.get_unchecked_mut(o) = s0;
        o += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn hsum128_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        + f32x4_extract_lane::<1>(v)
        + f32x4_extract_lane::<2>(v)
        + f32x4_extract_lane::<3>(v)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn wasm_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = f32x4_add(acc0, f32x4_mul(v128_load(pa.add(i) as *const v128), v128_load(pb.add(i) as *const v128)));
        acc1 = f32x4_add(acc1, f32x4_mul(v128_load(pa.add(i + 4) as *const v128), v128_load(pb.add(i + 4) as *const v128)));
        i += 8;
    }
    while i + 4 <= n {
        acc0 = f32x4_add(acc0, f32x4_mul(v128_load(pa.add(i) as *const v128), v128_load(pb.add(i) as *const v128)));
        i += 4;
    }
    let mut res = hsum128_f32x4(f32x4_add(acc0, acc1));
    while i < n {
        res += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    res
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn wasm_linear_vec(x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    let px = x.as_ptr();
    let pw = w.as_ptr();
    let mut o = 0usize;
    while o + 4 <= out_dim {
        let r0 = pw.add(o * in_dim);
        let r1 = pw.add((o + 1) * in_dim);
        let r2 = pw.add((o + 2) * in_dim);
        let r3 = pw.add((o + 3) * in_dim);
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= in_dim {
            let vx = v128_load(px.add(i) as *const v128);
            a0 = f32x4_add(a0, f32x4_mul(vx, v128_load(r0.add(i) as *const v128)));
            a1 = f32x4_add(a1, f32x4_mul(vx, v128_load(r1.add(i) as *const v128)));
            a2 = f32x4_add(a2, f32x4_mul(vx, v128_load(r2.add(i) as *const v128)));
            a3 = f32x4_add(a3, f32x4_mul(vx, v128_load(r3.add(i) as *const v128)));
            i += 4;
        }
        let mut s0 = hsum128_f32x4(a0);
        let mut s1 = hsum128_f32x4(a1);
        let mut s2 = hsum128_f32x4(a2);
        let mut s3 = hsum128_f32x4(a3);
        while i < in_dim {
            let xv = *px.add(i);
            s0 += xv * *r0.add(i);
            s1 += xv * *r1.add(i);
            s2 += xv * *r2.add(i);
            s3 += xv * *r3.add(i);
            i += 1;
        }
        if let Some(b) = bias {
            s0 += *b.get_unchecked(o);
            s1 += *b.get_unchecked(o + 1);
            s2 += *b.get_unchecked(o + 2);
            s3 += *b.get_unchecked(o + 3);
        }
        *out.get_unchecked_mut(o) = s0;
        *out.get_unchecked_mut(o + 1) = s1;
        *out.get_unchecked_mut(o + 2) = s2;
        *out.get_unchecked_mut(o + 3) = s3;
        o += 4;
    }
    while o < out_dim {
        let r0 = pw.add(o * in_dim);
        let mut a0 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= in_dim {
            let vx = v128_load(px.add(i) as *const v128);
            a0 = f32x4_add(a0, f32x4_mul(vx, v128_load(r0.add(i) as *const v128)));
            i += 4;
        }
        let mut s0 = hsum128_f32x4(a0);
        while i < in_dim {
            s0 += *px.add(i) * *r0.add(i);
            i += 1;
        }
        if let Some(b) = bias {
            s0 += *b.get_unchecked(o);
        }
        *out.get_unchecked_mut(o) = s0;
        o += 1;
    }
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { avx2_dot(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return unsafe { wasm_dot(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for i in 0..a.len() {
            s += a[i] * b[i];
        }
        s
    }
}

#[inline(always)]
fn linear_vec(x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { avx2_linear_vec(x, w, bias, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm_linear_vec(x, w, bias, out) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let in_dim = x.len();
        let out_dim = out.len();
        for o in 0..out_dim {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut v = 0.0f32;
            for i in 0..in_dim {
                v += x[i] * row[i];
            }
            if let Some(b) = bias {
                v += b[o];
            }
            out[o] = v;
        }
    }
}

#[inline(always)]
fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let n = x.len();
    let sq = dot_f32(x, x) / (n as f32);
    let inv = 1.0f32 / (sq + RMS_EPS).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
fn softmax9(logits: &[f32; 9], probs: &mut [f32; 9]) {
    let mut mx = logits[0];
    for &v in &logits[1..] {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..9 {
        let e = (logits[i] - mx).exp();
        probs[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for i in 0..9 {
        probs[i] *= inv;
    }
}

// =====================================================================
// Partition Tables (Exact 512-Subset Kakuro Affordances)
// =====================================================================
struct PartitionTables {
    subsets: Vec<Vec<Vec<u16>>>,
    union_float: [[[f32; 9]; 46]; 10],
}

impl PartitionTables {
    fn build() -> Self {
        let mut subsets = vec![vec![Vec::new(); 46]; 10];
        let mut union_mask = [[0u16; 46]; 10];
        let mut union_float = [[[0.0f32; 9]; 46]; 10];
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
        for l in 1..10 {
            for t in 1..46 {
                let bm = union_mask[l][t];
                for d in 0..9 {
                    if (bm & (1 << d)) != 0 {
                        union_float[l][t][d] = 1.0;
                    }
                }
            }
        }
        Self { subsets, union_float }
    }

    fn allowed_given_used(&self, l_rem: usize, t_rem: usize, used: u16) -> u16 {
        if l_rem == 0 || l_rem > 9 || t_rem == 0 || t_rem > 45 {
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
// Model Weights (Gated DeltaNet MIMO + Bipartite Lagrange Factor Graph)
// =====================================================================
struct DeltaNetWeights {
    h: usize,
    is_gdn2: bool,
    norm: Vec<f32>,
    norm_ly2: Vec<f32>,
    w_fused: Vec<f32>,  // deltanet: (58, H); gdn2: (88, H) = [W_B(16), W_C(16), W_X(16), W_lam(8), W_b(16), W_w(16)]
    b_fused: Vec<f32>,  // deltanet: (58);    gdn2: (88)
    w_out: Vec<f32>,    // (H, 16)
    mlp0_w: Vec<f32>,   // (2H, H)
    mlp0_b: Vec<f32>,   // (2H)
    mlp2_w: Vec<f32>,   // (H, 2H)
    mlp2_b: Vec<f32>,   // (H)
    beta_max: f32,
}

impl DeltaNetWeights {
    fn load(st: &mut SafeTensors, prefix: &str, h: usize, beta_max: f32) -> Self {
        let is_gdn2 = st.contains(&format!("{}.W_b.weight", prefix));
        let w_b = st.take(&format!("{}.W_B.weight", prefix));
        let w_c = st.take(&format!("{}.W_C.weight", prefix));
        let w_x = st.take(&format!("{}.W_X.weight", prefix));
        let w_lam = st.take(&format!("{}.W_lambda.weight", prefix));
        let b_lam = st.take(&format!("{}.W_lambda.bias", prefix));
        let (w_fused, b_fused) = if is_gdn2 {
            let w_eg = st.take(&format!("{}.W_b.weight", prefix));
            let b_eg = st.take(&format!("{}.W_b.bias", prefix));
            let w_wg = st.take(&format!("{}.W_w.weight", prefix));
            let b_wg = st.take(&format!("{}.W_w.bias", prefix));
            let mut wf = Vec::with_capacity(88 * h);
            wf.extend_from_slice(&w_b);
            wf.extend_from_slice(&w_c);
            wf.extend_from_slice(&w_x);
            wf.extend_from_slice(&w_lam);
            wf.extend_from_slice(&w_eg);
            wf.extend_from_slice(&w_wg);
            let mut bf = vec![0.0f32; 88];
            bf[48..56].copy_from_slice(&b_lam);
            bf[56..72].copy_from_slice(&b_eg);
            bf[72..88].copy_from_slice(&b_wg);
            (wf, bf)
        } else {
            let w_beta = st.take(&format!("{}.W_beta.weight", prefix));
            let b_beta = st.take(&format!("{}.W_beta.bias", prefix));
            let mut wf = Vec::with_capacity(58 * h);
            wf.extend_from_slice(&w_b);
            wf.extend_from_slice(&w_c);
            wf.extend_from_slice(&w_x);
            wf.extend_from_slice(&w_lam);
            wf.extend_from_slice(&w_beta);
            let mut bf = vec![0.0f32; 58];
            bf[48..56].copy_from_slice(&b_lam);
            bf[56..58].copy_from_slice(&b_beta);
            (wf, bf)
        };
        Self {
            h,
            is_gdn2,
            norm: st.take(&format!("{}.norm.weight", prefix)),
            norm_ly2: st.take(&format!("{}.norm_ly2.weight", prefix)),
            w_fused,
            b_fused,
            w_out: st.take(&format!("{}.W_out.weight", prefix)),
            mlp0_w: st.take(&format!("{}.mlp.0.weight", prefix)),
            mlp0_b: st.take(&format!("{}.mlp.0.bias", prefix)),
            mlp2_w: st.take(&format!("{}.mlp.2.weight", prefix)),
            mlp2_b: st.take(&format!("{}.mlp.2.bias", prefix)),
            beta_max,
        }
    }

    fn step_node(&self, u_in: &[f32], h_state: &mut [f32; NP], z_out: &mut [f32]) {
        let h = self.h;
        let mut x_norm = [0.0f32; HC];
        rmsnorm(u_in, &self.norm, &mut x_norm[..h]);

        let mut fused = [0.0f32; 88];
        let f_len = if self.is_gdn2 { 88 } else { 58 };
        linear_vec(&x_norm[..h], &self.w_fused, Some(&self.b_fused), &mut fused[..f_len]);
        let b_raw = &fused[0..NR];
        let c_t = &fused[NR..2 * NR];
        let x_t = &fused[2 * NR..2 * NR + PR];
        let lam_raw = &fused[48..56];

        // L2-normalize B along N per rank r in 0..2
        let mut b_unit = [0.0f32; NR];
        for r in 0..RANK {
            let mut sq = 0.0f32;
            for n in 0..N_STATE {
                let v = b_raw[n * RANK + r];
                sq += v * v;
            }
            let inv = 1.0 / (sq + KEY_EPS).sqrt();
            for n in 0..N_STATE {
                b_unit[n * RANK + r] = b_raw[n * RANK + r] * inv;
            }
        }

        // H_tilde = lam_n * H_prev
        let mut h_tilde = [0.0f32; NP];
        for n in 0..N_STATE {
            let lam = sigmoid(lam_raw[n]);
            let base = n * P_HEAD;
            for p in 0..P_HEAD {
                h_tilde[base + p] = lam * h_state[base + p];
            }
        }

        if self.is_gdn2 {
            // Gated DeltaNet-2 (arXiv:2605.22791v2): decoupled channel-wise erase b_t & write w_t
            let b_eg_raw = &fused[56..72];
            let w_wg_raw = &fused[72..88];
            let mut e_t = [0.0f32; NR];
            for i in 0..NR {
                e_t[i] = (self.beta_max / (RANK as f32)) * sigmoid(b_eg_raw[i]) * b_unit[i];
            }
            let mut z_t = [0.0f32; PR];
            for i in 0..PR {
                z_t[i] = (1.0 / (RANK as f32)) * sigmoid(w_wg_raw[i]) * x_t[i];
            }
            // R_t = H_tilde^T @ E_t (P x R), dZ = Z_t - R_t
            let mut dz = [0.0f32; PR];
            for p in 0..P_HEAD {
                for r in 0..RANK {
                    let mut s = 0.0f32;
                    for n in 0..N_STATE {
                        s += h_tilde[n * P_HEAD + p] * e_t[n * RANK + r];
                    }
                    dz[p * RANK + r] = z_t[p * RANK + r] - s;
                }
            }
            // H_new = H_tilde + B_unit @ dZ^T
            for n in 0..N_STATE {
                let b0 = b_unit[n * RANK];
                let b1 = b_unit[n * RANK + 1];
                let base = n * P_HEAD;
                for p in 0..P_HEAD {
                    h_state[base + p] = h_tilde[base + p] + b0 * dz[p * RANK] + b1 * dz[p * RANK + 1];
                }
            }
        } else {
            let beta_raw = &fused[56..58];
            let mut beta_tilde = [0.0f32; RANK];
            for r in 0..RANK {
                beta_tilde[r] = (self.beta_max / (RANK as f32)) * sigmoid(beta_raw[r]);
            }

            // X_hat = H_tilde^T @ B_unit  (P x R)
            let mut dx = [0.0f32; PR];
            for p in 0..P_HEAD {
                for r in 0..RANK {
                    let mut s = 0.0f32;
                    for n in 0..N_STATE {
                        s += h_tilde[n * P_HEAD + p] * b_unit[n * RANK + r];
                    }
                    dx[p * RANK + r] = x_t[p * RANK + r] - s;
                }
            }

            // H_new = H_tilde + (B_unit * beta_tilde) @ dX^T
            for n in 0..N_STATE {
                let b0 = b_unit[n * RANK] * beta_tilde[0];
                let b1 = b_unit[n * RANK + 1] * beta_tilde[1];
                let base = n * P_HEAD;
                for p in 0..P_HEAD {
                    h_state[base + p] = h_tilde[base + p] + b0 * dx[p * RANK] + b1 * dx[p * RANK + 1];
                }
            }
        }

        // Y_t = H_new^T @ C_t  (P x R -> flat 16)
        let mut y_flat = [0.0f32; PR];
        for p in 0..P_HEAD {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for n in 0..N_STATE {
                let hv = h_state[n * P_HEAD + p];
                s0 += hv * c_t[n * RANK];
                s1 += hv * c_t[n * RANK + 1];
            }
            y_flat[p * RANK] = s0;
            y_flat[p * RANK + 1] = s1;
        }

        let mut y_out = [0.0f32; HC];
        linear_vec(&y_flat, &self.w_out, None, &mut y_out[..h]);
        let mut y = [0.0f32; HC];
        for i in 0..h {
            y[i] = u_in[i] + y_out[i];
        }

        let mut y_norm = [0.0f32; HC];
        rmsnorm(&y[..h], &self.norm_ly2, &mut y_norm[..h]);

        let mut mlp_h = [0.0f32; HC2];
        linear_vec(&y_norm[..h], &self.mlp0_w, Some(&self.mlp0_b), &mut mlp_h[..h * 2]);
        for i in 0..h * 2 {
            mlp_h[i] = silu(mlp_h[i]);
        }

        let mut mlp_out = [0.0f32; HC];
        linear_vec(&mlp_h[..h * 2], &self.mlp2_w, Some(&self.mlp2_b), &mut mlp_out[..h]);
        for i in 0..h {
            z_out[i] = y[i] + mlp_out[i];
        }
    }
}

struct ModelWeights {
    run_target_emb: Vec<f32>,  // (46, 64)
    run_len_emb: Vec<f32>,     // (10, 64)
    run_scalar_w: Vec<f32>,    // (64, 12)
    run_scalar_b: Vec<f32>,    // (64)

    digit_emb: Vec<f32>,       // (10, 128)
    cell_feat_w: Vec<f32>,     // (128, 15)
    cell_feat_b: Vec<f32>,     // (128)

    norm_c_msg: Vec<f32>,      // (128)
    norm_r_msg: Vec<f32>,      // (64)
    norm_r_out: Vec<f32>,      // (64)
    norm_c_out: Vec<f32>,      // (128)

    w_c2r: Vec<f32>,           // (32, 128)
    w_r2c: Vec<f32>,           // (32, 64)

    run_msg0_w_static: Vec<f32>, // (128, 73): cols [0..64] + [169..178]
    run_msg0_w_dyn: Vec<f32>,    // (128, 120): cols [64..169] + [178..192] + 0 pad
    run_msg0_b: Vec<f32>,        // (128)
    run_msg2_w: Vec<f32>,        // (64, 128)
    run_msg2_b: Vec<f32>,        // (64)
    run_mimo: DeltaNetWeights,
    run_head_w: Vec<f32>,        // (9, 64)
    run_head_b: Vec<f32>,        // (9)

    cell_msg0_w_static: Vec<f32>, // (256, 128): cols [0..128]
    cell_msg0_w_dyn: Vec<f32>,    // (256, 264): cols [128..391] + 0 pad
    cell_msg0_b: Vec<f32>,        // (256)
    cell_msg2_w: Vec<f32>,        // (128, 256)
    cell_msg2_b: Vec<f32>,        // (128)
    cell_mimo: DeltaNetWeights,
    head_w: Vec<f32>,             // (9, 128)
    head_b: Vec<f32>,             // (9)
}

impl ModelWeights {
    #[cfg(not(target_arch = "wasm32"))]
    fn load(path: &str, beta_max: f32) -> Self {
        let mut st = SafeTensors::load(path);
        Self::from_safetensors(&mut st, beta_max)
    }

    pub(crate) fn from_bytes(bytes: &[u8], beta_max: f32) -> Self {
        let mut st = SafeTensors::from_bytes(bytes);
        Self::from_safetensors(&mut st, beta_max)
    }

    fn from_safetensors(st: &mut SafeTensors, beta_max: f32) -> Self {
        let run_mimo = DeltaNetWeights::load(st, "run_mimo", HR, beta_max);
        let cell_mimo = DeltaNetWeights::load(st, "cell_mimo", HC, beta_max);

        // Split run_msg_mlp.0 (128 x 192) into static (128 x 73) & padded dynamic (128 x 120)
        let run_msg0_w_full = st.take("run_msg_mlp.0.weight");
        let mut run_msg0_w_static = vec![0.0f32; HR2 * RUN_MSG_STATIC];
        let mut run_msg0_w_dyn = vec![0.0f32; HR2 * RUN_MSG_DYN];
        for o in 0..HR2 {
            let src = &run_msg0_w_full[o * 192..(o + 1) * 192];
            let dst_s = &mut run_msg0_w_static[o * RUN_MSG_STATIC..(o + 1) * RUN_MSG_STATIC];
            dst_s[0..HR].copy_from_slice(&src[0..HR]);
            dst_s[HR..HR + 9].copy_from_slice(&src[169..178]);
            let dst_d = &mut run_msg0_w_dyn[o * RUN_MSG_DYN..(o + 1) * RUN_MSG_DYN];
            dst_d[0..105].copy_from_slice(&src[64..169]);
            dst_d[105..119].copy_from_slice(&src[178..192]);
            dst_d[119] = 0.0;
        }

        // Split cell_msg_mlp.0 (256 x 391) into static (256 x 128) & padded dynamic (256 x 264)
        let cell_msg0_w_full = st.take("cell_msg_mlp.0.weight");
        let mut cell_msg0_w_static = vec![0.0f32; HC2 * HC];
        let mut cell_msg0_w_dyn = vec![0.0f32; HC2 * CELL_MSG_DYN];
        for o in 0..HC2 {
            let src = &cell_msg0_w_full[o * 391..(o + 1) * 391];
            cell_msg0_w_static[o * HC..(o + 1) * HC].copy_from_slice(&src[0..HC]);
            let dst_d = &mut cell_msg0_w_dyn[o * CELL_MSG_DYN..(o + 1) * CELL_MSG_DYN];
            dst_d[0..263].copy_from_slice(&src[HC..391]);
            dst_d[263] = 0.0;
        }

        Self {
            run_target_emb: st.take("run_target_emb.weight"),
            run_len_emb: st.take("run_len_emb.weight"),
            run_scalar_w: st.take("run_scalar_proj.weight"),
            run_scalar_b: st.take("run_scalar_proj.bias"),
            digit_emb: st.take("digit_emb.weight"),
            cell_feat_w: st.take("cell_feat_proj.weight"),
            cell_feat_b: st.take("cell_feat_proj.bias"),
            norm_c_msg: st.take("norm_c_msg.weight"),
            norm_r_msg: st.take("norm_r_msg.weight"),
            norm_r_out: st.take("norm_r_out.weight"),
            norm_c_out: st.take("norm_c_out.weight"),
            w_c2r: st.take("W_c2r.weight"),
            w_r2c: st.take("W_r2c.weight"),
            run_msg0_w_static,
            run_msg0_w_dyn,
            run_msg0_b: st.take("run_msg_mlp.0.bias"),
            run_msg2_w: st.take("run_msg_mlp.2.weight"),
            run_msg2_b: st.take("run_msg_mlp.2.bias"),
            run_mimo,
            run_head_w: st.take("run_head.weight"),
            run_head_b: st.take("run_head.bias"),
            cell_msg0_w_static,
            cell_msg0_w_dyn,
            cell_msg0_b: st.take("cell_msg_mlp.0.bias"),
            cell_msg2_w: st.take("cell_msg_mlp.2.weight"),
            cell_msg2_b: st.take("cell_msg_mlp.2.bias"),
            cell_mimo,
            head_w: st.take("head.weight"),
            head_b: st.take("head.bias"),
        }
    }
}

// =====================================================================
// Board Parsing & Exact O(M) Bitmask Verifier
// =====================================================================
#[derive(Clone)]
struct Board {
    grid_h: usize,
    grid_w: usize,
    m: usize,
    r: usize,
    diff: String,
    h_run: Vec<usize>,
    v_run: Vec<usize>,
    rt: Vec<usize>,
    rl: Vec<usize>,
    sol: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
fn load_boards(path: &str) -> Vec<Board> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path, e));
    let mut out = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = s.split('|').map(|p| p.trim()).collect();
        if parts.len() != 6 {
            continue;
        }
        let hdr: Vec<&str> = parts[0].split_whitespace().collect();
        let grid_h: usize = hdr[0].parse().unwrap();
        let grid_w: usize = hdr[1].parse().unwrap();
        let m: usize = hdr[2].parse().unwrap();
        let r: usize = hdr[3].parse().unwrap();
        let diff = hdr[4].to_string();
        let parse_us = |st: &str| -> Vec<usize> { st.split(',').map(|x| x.trim().parse().unwrap()).collect() };
        let parse_u8 = |st: &str| -> Vec<u8> { st.split(',').map(|x| x.trim().parse().unwrap()).collect() };
        out.push(Board {
            grid_h,
            grid_w,
            m,
            r,
            diff,
            h_run: parse_us(parts[1]),
            v_run: parse_us(parts[2]),
            rt: parse_us(parts[3]),
            rl: parse_us(parts[4]),
            sol: parse_u8(parts[5]),
        });
    }
    out
}

#[inline(always)]
fn verify_board(preds: &[u8], b: &Board) -> bool {
    if b.r <= 128 {
        let mut r_sum = [0usize; 128];
        let mut r_mask = [0u16; 128];
        for i in 0..b.m {
            let d = preds[i] as usize;
            if d < 1 || d > 9 {
                return false;
            }
            let bit = 1u16 << (d - 1);
            let h = b.h_run[i];
            let v = b.v_run[i];
            if (r_mask[h] & bit) != 0 || (r_mask[v] & bit) != 0 {
                return false;
            }
            r_mask[h] |= bit;
            r_mask[v] |= bit;
            r_sum[h] += d;
            r_sum[v] += d;
        }
        for rid in 0..b.r {
            if r_sum[rid] != b.rt[rid] {
                return false;
            }
        }
        return true;
    }
    let mut r_sum = vec![0usize; b.r];
    let mut r_mask = vec![0u16; b.r];
    for i in 0..b.m {
        let d = preds[i] as usize;
        if d < 1 || d > 9 {
            return false;
        }
        let bit = 1u16 << (d - 1);
        let h = b.h_run[i];
        let v = b.v_run[i];
        if (r_mask[h] & bit) != 0 || (r_mask[v] & bit) != 0 {
            return false;
        }
        r_mask[h] |= bit;
        r_mask[v] |= bit;
        r_sum[h] += d;
        r_sum[v] += d;
    }
    for rid in 0..b.r {
        if r_sum[rid] != b.rt[rid] {
            return false;
        }
    }
    true
}

fn compute_dynamic_legal(b: &Board, fixed: &[u8], tables: &PartitionTables) -> Vec<[f32; 9]> {
    let mut run_used = vec![0u16; b.r];
    let mut run_fsum = vec![0usize; b.r];
    let mut run_fcnt = vec![0usize; b.r];
    for i in 0..b.m {
        let d = fixed[i] as usize;
        if d > 0 {
            let bit = 1u16 << (d - 1);
            let h = b.h_run[i];
            let v = b.v_run[i];
            run_used[h] |= bit;
            run_fsum[h] += d;
            run_fcnt[h] += 1;
            run_used[v] |= bit;
            run_fsum[v] += d;
            run_fcnt[v] += 1;
        }
    }
    let mut run_allowed = vec![0u16; b.r];
    for rid in 0..b.r {
        let l_rem = b.rl[rid].saturating_sub(run_fcnt[rid]);
        let t_rem = b.rt[rid].saturating_sub(run_fsum[rid]);
        if l_rem > 0 {
            run_allowed[rid] = tables.allowed_given_used(l_rem, t_rem, run_used[rid]);
        }
    }
    let mut out = vec![[0.0f32; 9]; b.m];
    for i in 0..b.m {
        let d = fixed[i] as usize;
        if d > 0 {
            out[i][d - 1] = 1.0;
        } else {
            let h = b.h_run[i];
            let v = b.v_run[i];
            let mut bm = run_allowed[h] & run_allowed[v];
            if bm == 0 {
                bm = (!(run_used[h] | run_used[v])) & 0x1FF;
                if bm == 0 {
                    bm = 0x1FF;
                }
            }
            for dig in 0..9 {
                if (bm & (1 << dig)) != 0 {
                    out[i][dig] = 1.0;
                }
            }
        }
    }
    out
}

fn compute_dynamic_legal_forbid(
    b: &Board,
    fixed: &[u8],
    forbidden: &[u16],
    tables: &PartitionTables,
) -> (Vec<[f32; 9]>, bool) {
    let mut run_used = vec![0u16; b.r];
    let mut run_fsum = vec![0usize; b.r];
    let mut run_fcnt = vec![0usize; b.r];
    let mut contra = false;
    for i in 0..b.m {
        let d = fixed[i] as usize;
        if d > 0 {
            let bit = 1u16 << (d - 1);
            let h = b.h_run[i];
            let v = b.v_run[i];
            if (run_used[h] & bit) != 0 || (run_used[v] & bit) != 0 {
                contra = true;
            }
            run_used[h] |= bit;
            run_fsum[h] += d;
            run_fcnt[h] += 1;
            run_used[v] |= bit;
            run_fsum[v] += d;
            run_fcnt[v] += 1;
        }
    }
    let mut run_allowed = vec![0u16; b.r];
    for rid in 0..b.r {
        if run_fcnt[rid] == b.rl[rid] {
            if run_fsum[rid] != b.rt[rid] {
                contra = true;
            }
        } else if run_fsum[rid] >= b.rt[rid] {
            contra = true;
        } else {
            let l_rem = b.rl[rid] - run_fcnt[rid];
            let t_rem = b.rt[rid] - run_fsum[rid];
            let mask = tables.allowed_given_used(l_rem, t_rem, run_used[rid]);
            if mask == 0 {
                contra = true;
            }
            run_allowed[rid] = mask;
        }
    }
    let mut out = vec![[0.0f32; 9]; b.m];
    for i in 0..b.m {
        let d = fixed[i] as usize;
        if d > 0 {
            out[i][d - 1] = 1.0;
        } else {
            let h = b.h_run[i];
            let v = b.v_run[i];
            let mut bm = (run_allowed[h] & run_allowed[v]) & !forbidden[i];
            if bm == 0 {
                contra = true;
                bm = (!(run_used[h] | run_used[v])) & !forbidden[i] & 0x1FF;
                if bm == 0 {
                    bm = 0x1FF;
                }
            }
            for dig in 0..9 {
                if (bm & (1 << dig)) != 0 {
                    out[i][dig] = 1.0;
                }
            }
        }
    }
    (out, contra)
}

struct ForwardOut {
    logits: Vec<[f32; 9]>,
    preds: Vec<u8>,
    used: usize,
    nu_r: Vec<f32>,
    run_sat: Vec<f32>,
    run_viol: Vec<f32>,
    soft_energy: f32,
}

fn compute_final_run_metrics(
    b: &Board,
    probs: &[[f32; 9]],
) -> (Vec<f32>, Vec<f32>, f32) {
    let r = b.r;
    let mut r_sum = vec![0.0f32; r];
    let mut r_occ = vec![[0.0f32; 9]; r];
    for i in 0..b.m {
        let mut mui = 0.0f32;
        for d in 0..9 {
            mui += ((d + 1) as f32) * probs[i][d];
        }
        let h = b.h_run[i];
        let v = b.v_run[i];
        r_sum[h] += mui;
        r_sum[v] += mui;
        for d in 0..9 {
            r_occ[h][d] += probs[i][d];
            r_occ[v][d] += probs[i][d];
        }
    }
    let mut run_sat = vec![0.0f32; r];
    let mut run_viol = vec![0.0f32; r];
    let mut soft_energy = 0.0f32;
    for rid in 0..r {
        let mut dup = 0.0f32;
        for d in 0..9 {
            if r_occ[rid][d] > 1.0 {
                dup += r_occ[rid][d] - 1.0;
            }
        }
        let v = (r_sum[rid] - (b.rt[rid] as f32)).abs() + 2.0 * dup;
        run_viol[rid] = v;
        run_sat[rid] = (-v).exp();
        soft_energy += v;
    }
    (run_sat, run_viol, soft_energy)
}

// =====================================================================
// Exact Forward Thinking Loop (matches PyTorch model.py to < 1e-5!)
// =====================================================================
fn forward_board(
    w: &ModelWeights,
    b: &Board,
    fixed: &[u8],
    cell_legal: &[[f32; 9]],
    tables: &PartitionTables,
    num_steps: usize,
    early_exit: bool,
) -> (Vec<[f32; 9]>, Vec<u8>, usize) {
    let out = forward_board_ext(w, b, fixed, cell_legal, tables, num_steps, early_exit);
    (out.logits, out.preds, out.used)
}

fn forward_board_ext(
    w: &ModelWeights,
    b: &Board,
    fixed: &[u8],
    cell_legal: &[[f32; 9]],
    tables: &PartitionTables,
    num_steps: usize,
    early_exit: bool,
) -> ForwardOut {
    let m = b.m;
    let r = b.r;

    // 1. Static Run Embeddings x_run (R x HR), precomputed run_msg0_base, & initial rset_probs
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

    // 2. Static Cell Embeddings x_cell (M x HC), precomputed cell_msg0_base, & initial probs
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

    for step in 0..num_steps {
        // 1. Exact O(M) Run aggregations (occ, sum, dup, err, Lagrange nu_r, sat)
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

            let h = b.h_run[i];
            let v = b.v_run[i];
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

        // 2. Factor (Run) Update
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
            let base = HR + MSG_DIM; // 96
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
                rset_probs[rid][d] = sigmoid(rlg[d]);
            }
            linear_vec(&z_r_on, &w.w_r2c, None, &mut r_msg[rid]);
        }

        // 3. Variable (Cell) Update
        for i in 0..m {
            let h = b.h_run[i];
            let v = b.v_run[i];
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
            } else {
                softmax9(&last_logits[i], &mut probs[i]);
                let mut best_d = 0usize;
                for d in 1..9 {
                    if last_logits[i][d] > last_logits[i][best_d] {
                        best_d = d;
                    }
                }
                preds[i] = (best_d + 1) as u8;
            }
        }

        // 4. Optional zero-loss bitmask early-exit (every 4 steps from k=8)
        let k_num = step + 1;
        if early_exit && k_num >= 8 && ((k_num - 8) % 4 == 0) {
            if verify_board(&preds, b) {
                let (fsat, fviol, fenergy) = compute_final_run_metrics(b, &probs);
                return ForwardOut {
                    logits: last_logits,
                    preds,
                    used: k_num,
                    nu_r,
                    run_sat: fsat,
                    run_viol: fviol,
                    soft_energy: fenergy,
                };
            }
        }
    }

    let (fsat, fviol, fenergy) = compute_final_run_metrics(b, &probs);
    ForwardOut {
        logits: last_logits,
        preds,
        used: num_steps,
        nu_r,
        run_sat: fsat,
        run_viol: fviol,
        soft_energy: fenergy,
    }
}

fn cell_commit_score(
    c: f32,
    h: usize,
    v: usize,
    out: &ForwardOut,
    gate_mode: &str,
    gate_alpha: f32,
) -> f32 {
    match gate_mode {
        "nu" => c - gate_alpha * (out.nu_r[h].abs() + out.nu_r[v].abs()),
        "err" => c - gate_alpha * (out.run_viol[h] + out.run_viol[v]) / 9.0,
        "sat" => c * (out.run_sat[h] * out.run_sat[v]).powf(gate_alpha),
        _ => c,
    }
}

fn solve_board_iter(
    w: &ModelWeights,
    b: &Board,
    tables: &PartitionTables,
    num_steps: usize,
    early_exit: bool,
    commit_mode: &str,
    conf_thresh: f32,
    gate_mode: &str,
    gate_alpha: f32,
) -> (Vec<u8>, usize) {
    let mut fixed = vec![0u8; b.m];
    let mut total_steps = 0usize;
    for _ in 0..b.m {
        if fixed.iter().all(|&d| d > 0) {
            break;
        }
        let dyn_leg = compute_dynamic_legal(b, &fixed, tables);
        let out = forward_board_ext(w, b, &fixed, &dyn_leg, tables, num_steps, early_exit);
        total_steps += out.used;
        if verify_board(&out.preds, b) {
            return (out.preds, total_steps);
        }

        let mut probs = [0.0f32; 9];
        let mut best_i = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_dig = 1u8;
        let mut committed_any = false;

        for i in 0..b.m {
            if fixed[i] > 0 {
                continue;
            }
            softmax9(&out.logits[i], &mut probs);
            let mut bd = 0usize;
            for d in 1..9 {
                if probs[d] > probs[bd] {
                    bd = d;
                }
            }
            let c = probs[bd];
            let sc = cell_commit_score(c, b.h_run[i], b.v_run[i], &out, gate_mode, gate_alpha);
            if commit_mode == "batch" && sc >= conf_thresh {
                fixed[i] = (bd + 1) as u8;
                committed_any = true;
            }
            if sc > best_score {
                best_score = sc;
                best_i = i;
                best_dig = (bd + 1) as u8;
            }
        }
        if !committed_any && best_i != usize::MAX {
            fixed[best_i] = best_dig;
        }
    }
    (fixed, total_steps)
}

fn solve_board_iter_reversible(
    w: &ModelWeights,
    b: &Board,
    tables: &PartitionTables,
    num_steps: usize,
    early_exit: bool,
    gate_mode: &str,
    gate_alpha: f32,
    max_uncommits: usize,
    spike_thresh: f32,
) -> (Vec<u8>, usize, usize) {
    let mut fixed = vec![0u8; b.m];
    let mut forbidden = vec![0u16; b.m];
    let mut stack: Vec<(usize, u8, f32)> = Vec::new();
    let mut total_steps = 0usize;
    let mut uncommits = 0usize;
    let mut prev_energy = f32::INFINITY;

    let max_iters = b.m + max_uncommits * 2 + 4;
    for _ in 0..max_iters {
        let (dyn_leg, contra) = compute_dynamic_legal_forbid(b, &fixed, &forbidden, tables);
        if contra {
            if uncommits < max_uncommits && !stack.is_empty() {
                let (ci, d, pe) = stack.pop().unwrap();
                fixed[ci] = 0;
                forbidden[ci] |= 1u16 << (d - 1);
                prev_energy = pe;
                uncommits += 1;
                continue;
            } else {
                break;
            }
        }
        if fixed.iter().all(|&d| d > 0) {
            if verify_board(&fixed, b) {
                return (fixed, total_steps, uncommits);
            }
            if uncommits < max_uncommits && !stack.is_empty() {
                let (ci, d, pe) = stack.pop().unwrap();
                fixed[ci] = 0;
                forbidden[ci] |= 1u16 << (d - 1);
                prev_energy = pe;
                uncommits += 1;
                continue;
            }
            break;
        }

        let out = forward_board_ext(w, b, &fixed, &dyn_leg, tables, num_steps, early_exit);
        total_steps += out.used;
        if verify_board(&out.preds, b) {
            return (out.preds, total_steps, uncommits);
        }

        // Reversible spike detection: if last commit caused violation energy to spike
        if !stack.is_empty()
            && uncommits < max_uncommits
            && spike_thresh > 0.0
            && out.soft_energy > prev_energy + spike_thresh
        {
            let (ci, d, pe) = stack.pop().unwrap();
            fixed[ci] = 0;
            forbidden[ci] |= 1u16 << (d - 1);
            prev_energy = pe;
            uncommits += 1;
            continue;
        }

        let mut probs = [0.0f32; 9];
        let mut best_i = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_dig = 1u8;

        for i in 0..b.m {
            if fixed[i] > 0 {
                continue;
            }
            softmax9(&out.logits[i], &mut probs);
            let mut bd = usize::MAX;
            let mut bc = -1.0f32;
            for d in 0..9 {
                if (forbidden[i] & (1u16 << d)) != 0 {
                    continue;
                }
                if probs[d] > bc {
                    bc = probs[d];
                    bd = d;
                }
            }
            if bd == usize::MAX {
                continue;
            }
            let sc = cell_commit_score(bc, b.h_run[i], b.v_run[i], &out, gate_mode, gate_alpha);
            if sc > best_score {
                best_score = sc;
                best_i = i;
                best_dig = (bd + 1) as u8;
            }
        }

        if best_i == usize::MAX {
            if uncommits < max_uncommits && !stack.is_empty() {
                let (ci, d, pe) = stack.pop().unwrap();
                fixed[ci] = 0;
                // Clear forbidden for cells that had no options below this decision
                for j in 0..b.m {
                    if j != ci && fixed[j] == 0 {
                        forbidden[j] = 0;
                    }
                }
                forbidden[ci] |= 1u16 << (d - 1);
                prev_energy = pe;
                uncommits += 1;
                continue;
            }
            break;
        }

        stack.push((best_i, best_dig, out.soft_energy));
        fixed[best_i] = best_dig;
        prev_energy = out.soft_energy;
    }
    (fixed, total_steps, uncommits)
}

struct BifurcateDiag {
    stalled: usize,
    truth_in_top2: usize,
    energy_picks_true: usize,
    energy_compared: usize,
}

fn solve_board_bifurcate(
    w: &ModelWeights,
    b: &Board,
    tables: &PartitionTables,
    init_steps: usize,
    branch_steps: usize,
    rounds: usize,
) -> (Vec<u8>, usize, BifurcateDiag) {
    let mut diag = BifurcateDiag {
        stalled: 0,
        truth_in_top2: 0,
        energy_picks_true: 0,
        energy_compared: 0,
    };
    let mut fixed = vec![0u8; b.m];
    let cleg0 = compute_dynamic_legal(b, &fixed, tables);
    let mut cur = forward_board_ext(w, b, &fixed, &cleg0, tables, init_steps, true);
    let mut total_steps = cur.used;
    if verify_board(&cur.preds, b) {
        return (cur.preds, total_steps, diag);
    }
    diag.stalled = 1;

    for r_idx in 0..rounds {
        // 1. Find most violated run that still has at least one blank cell
        let mut best_run = usize::MAX;
        let mut best_rscore = -1.0f32;
        for rid in 0..b.r {
            let mut has_blank = false;
            for ci in 0..b.m {
                if fixed[ci] == 0 && (b.h_run[ci] == rid || b.v_run[ci] == rid) {
                    has_blank = true;
                    break;
                }
            }
            if !has_blank {
                continue;
            }
            let rsc = cur.run_viol[rid] + 0.25 * cur.nu_r[rid].abs();
            if rsc > best_rscore {
                best_rscore = rsc;
                best_run = rid;
            }
        }
        if best_run == usize::MAX {
            break;
        }

        // 2. Within most violated run, pick highest-entropy blank cell
        let mut best_cell = usize::MAX;
        let mut best_ent = -1.0f32;
        let mut best_top1 = 1u8;
        let mut best_top2 = 2u8;
        for ci in 0..b.m {
            if fixed[ci] != 0 || (b.h_run[ci] != best_run && b.v_run[ci] != best_run) {
                continue;
            }
            let mut pr = [0.0f32; 9];
            softmax9(&cur.logits[ci], &mut pr);
            let mut ent = 0.0f32;
            let mut d1 = 0usize;
            let mut d2 = 1usize;
            if pr[1] > pr[0] {
                d1 = 1;
                d2 = 0;
            }
            for d in 0..9 {
                let p = pr[d].max(1e-12);
                ent -= p * p.ln();
                if d >= 2 {
                    if pr[d] > pr[d1] {
                        d2 = d1;
                        d1 = d;
                    } else if pr[d] > pr[d2] {
                        d2 = d;
                    }
                }
            }
            if ent > best_ent {
                best_ent = ent;
                best_cell = ci;
                best_top1 = (d1 + 1) as u8;
                best_top2 = (d2 + 1) as u8;
            }
        }
        if best_cell == usize::MAX {
            break;
        }

        let sol_d = b.sol[best_cell];
        let in_top2 = sol_d == best_top1 || sol_d == best_top2;
        if r_idx == 0 && in_top2 {
            diag.truth_in_top2 = 1;
        }

        // 3. Fork into Branch 1 (top-1) and Branch 2 (top-2)
        let mut f1 = fixed.clone();
        f1[best_cell] = best_top1;
        let leg1 = compute_dynamic_legal(b, &f1, tables);
        let out1 = forward_board_ext(w, b, &f1, &leg1, tables, branch_steps, true);
        total_steps += out1.used;
        let ok1 = verify_board(&out1.preds, b);

        let mut f2 = fixed.clone();
        f2[best_cell] = best_top2;
        let leg2 = compute_dynamic_legal(b, &f2, tables);
        let out2 = forward_board_ext(w, b, &f2, &leg2, tables, branch_steps, true);
        total_steps += out2.used;
        let ok2 = verify_board(&out2.preds, b);

        if r_idx == 0 && in_top2 {
            diag.energy_compared = 1;
            let e1_wins = out1.soft_energy <= out2.soft_energy;
            let true_is_1 = sol_d == best_top1;
            if (e1_wins && true_is_1) || (!e1_wins && !true_is_1) {
                diag.energy_picks_true = 1;
            }
        }

        if ok1 {
            return (out1.preds, total_steps, diag);
        }
        if ok2 {
            return (out2.preds, total_steps, diag);
        }

        // Keep branch with lower soft violation energy
        if out1.soft_energy <= out2.soft_energy {
            fixed = f1;
            cur = out1;
        } else {
            fixed = f2;
            cur = out2;
        }
    }

    (cur.preds, total_steps, diag)
}

// =====================================================================
// H-KAKURO-10: Neuro-Symbolic Verify-and-Repair (1-Shot -> Erase -> Retry)
// 100% Label-Free (NEVER reads b.sol) & Zero Symbolic Digit Solving!
// Symbolic verifier ONLY checks rules and erases invalid runs.
// =====================================================================
pub(crate) fn solve_board_repair(
    w: &ModelWeights,
    b: &Board,
    init_fixed: &[u8],
    tables: &PartitionTables,
    steps_per_round: usize,
    max_rounds: usize,
    conf_keep: f32,
    widen_on_stall: bool,
    ban_on_loop: bool,
) -> (Vec<u8>, usize, usize, Vec<f32>, Vec<usize>) {
    let m = b.m;
    let r = b.r;
    let mut fixed = init_fixed.to_vec();
    let mut forbidden = vec![0u16; m];
    let mut seen_pairs: Vec<(Vec<u8>, Vec<u16>)> = Vec::new();
    let mut seen_fixed: Vec<Vec<u8>> = Vec::new();
    let mut tabu_step = 0usize;
    let mut total_steps = 0usize;
    let mut last_preds = vec![1u8; m];
    let mut last_nu = vec![0.0f32; r];
    let mut kept_hist: Vec<usize> = Vec::new();
    let forbidden_none = vec![0u16; m];

    for round in 1..=max_rounds.max(1) {
        let (cleg, _) = compute_dynamic_legal_forbid(b, &fixed, &forbidden, tables);
        let out = forward_board_ext(w, b, &fixed, &cleg, tables, steps_per_round, true);
        total_steps += out.used;
        last_preds = out.preds;
        last_nu = out.nu_r;

        if verify_board(&last_preds, b) {
            kept_hist.push(m);
            return (last_preds, total_steps, round, last_nu, kept_hist);
        }
        if round == max_rounds {
            break;
        }
        seen_pairs.push((fixed.clone(), forbidden.clone()));
        if !seen_fixed.iter().any(|s| s == &fixed) {
            seen_fixed.push(fixed.clone());
        }

        // Pure Rule Checker: mark each run valid iff sum == rt AND all digits distinct!
        let mut r_sum = vec![0usize; r];
        let mut r_mask = vec![0u16; r];
        let mut r_dup = vec![false; r];
        for i in 0..m {
            let d = last_preds[i] as usize;
            let h = b.h_run[i];
            let v = b.v_run[i];
            if d < 1 || d > 9 {
                r_dup[h] = true;
                r_dup[v] = true;
                continue;
            }
            let bit = 1u16 << (d - 1);
            if (r_mask[h] & bit) != 0 { r_dup[h] = true; }
            if (r_mask[v] & bit) != 0 { r_dup[v] = true; }
            r_mask[h] |= bit;
            r_mask[v] |= bit;
            r_sum[h] += d;
            r_sum[v] += d;
        }
        let mut run_ok = vec![false; r];
        for rid in 0..r {
            run_ok[rid] = !r_dup[rid] && r_sum[rid] == b.rt[rid];
        }

        // Cell confidence + Lagrange pressure score
        let mut cell_conf = vec![1.0f32; m];
        let mut cell_trust = vec![1.0f32; m];
        for i in 0..m {
            let mut pr = [0.0f32; 9];
            softmax9(&out.logits[i], &mut pr);
            let d = (last_preds[i].clamp(1, 9) - 1) as usize;
            cell_conf[i] = pr[d];
            let nu_p = last_nu[b.h_run[i]].abs() + last_nu[b.v_run[i]].abs();
            cell_trust[i] = pr[d] - 0.15 * nu_p;
        }

        // Keep ONLY cells where BOTH h_run and v_run are 100% rule-valid (and >= conf_keep)!
        let mut next_fixed = vec![0u8; m];
        for i in 0..m {
            if init_fixed[i] > 0 {
                next_fixed[i] = init_fixed[i];
            } else if run_ok[b.h_run[i]] && run_ok[b.v_run[i]] && cell_conf[i] >= conf_keep {
                next_fixed[i] = last_preds[i];
            }
        }

        // Clear bans only on cells that are now kept fixed
        for i in 0..m {
            if next_fixed[i] > 0 {
                forbidden[i] = 0;
            }
        }

        // Pure rule-only Tabu loop-breaker & contradiction guard:
        // NEVER wipe `forbidden` unless a hard contradiction occurs, and NEVER revisit an already-seen (fixed, forbidden) pair!
        let (_, contra_base) = compute_dynamic_legal_forbid(b, &next_fixed, &forbidden_none, tables);
        let (_, contra_with_forb) = compute_dynamic_legal_forbid(b, &next_fixed, &forbidden, tables);
        if contra_with_forb && !contra_base {
            forbidden.fill(0);
        }
        let is_repeat_pair = seen_pairs.iter().any(|(sf, sb)| sf == &next_fixed && sb == &forbidden);
        let is_repeat_fixed = next_fixed == fixed || seen_fixed.iter().any(|sf| sf == &next_fixed);
        let mut resolved_state = !contra_base && !is_repeat_pair && !is_repeat_fixed;

        // 1. Try persistent digit-ban on the lowest-confidence broken cell FIRST (preserves good cells!)
        if !resolved_state && ban_on_loop && !contra_base {
            let mut cands: Vec<usize> = (0..m)
                .filter(|&i| next_fixed[i] == 0 && init_fixed[i] == 0)
                .collect();
            cands.sort_by(|&a, &c| cell_trust[a].partial_cmp(&cell_trust[c]).unwrap_or(std::cmp::Ordering::Equal));
            for ci in cands {
                let d = last_preds[ci] as usize;
                if d < 1 || d > 9 {
                    continue;
                }
                let bit = 1u16 << (d - 1);
                if (forbidden[ci] & bit) != 0 {
                    continue;
                }
                let mut try_forb = forbidden.clone();
                try_forb[ci] |= bit;
                let (_, c_try) = compute_dynamic_legal_forbid(b, &next_fixed, &try_forb, tables);
                if !c_try && !seen_pairs.iter().any(|(sf, sb)| sf == &next_fixed && sb == &try_forb) {
                    forbidden = try_forb;
                    resolved_state = true;
                    break;
                }
            }
        }

        // 2. If still contradicted or all bans on this kept set were already tried,
        //    use rotating Tabu erasure over kept cells so we NEVER ping-pong 28 <-> 26!
        if !resolved_state && widen_on_stall {
            tabu_step += 1;
            let mut adj_bad = vec![false; r];
            for i in 0..m {
                let h = b.h_run[i];
                let v = b.v_run[i];
                if !run_ok[h] || !run_ok[v] {
                    adj_bad[h] = true;
                    adj_bad[v] = true;
                }
            }
            let mut widened = vec![0u8; m];
            for i in 0..m {
                if init_fixed[i] > 0 {
                    widened[i] = init_fixed[i];
                } else if next_fixed[i] > 0 && !adj_bad[b.h_run[i]] && !adj_bad[b.v_run[i]] {
                    widened[i] = next_fixed[i];
                }
            }
            // Only clear bans on contradiction; otherwise keep tabu digit memory!
            if contra_base {
                forbidden.fill(0);
            }
            let (_, cw) = compute_dynamic_legal_forbid(b, &widened, &forbidden, tables);
            let w_seen = seen_pairs.iter().any(|(sf, sb)| sf == &widened && sb == &forbidden);
            if !cw && !w_seen && widened != fixed {
                next_fixed = widened;
            } else {
                // Rotating Tabu drop on kept cells sorted by lowest trust (breaks 2x2 false swaps!)
                let mut kept_idx: Vec<usize> = (0..m)
                    .filter(|&i| init_fixed[i] == 0 && next_fixed[i] > 0)
                    .collect();
                kept_idx.sort_by(|&a, &c| cell_trust[a].partial_cmp(&cell_trust[c]).unwrap_or(std::cmp::Ordering::Equal));
                let mut found_fresh = false;
                if !kept_idx.is_empty() {
                    // Try dropping a rotating window of kept cells (size grows gently with tabu_step)
                    let klen = kept_idx.len();
                    let base_drop = ((tabu_step + 1) / 2).clamp(1, (klen / 2).max(1));
                    for shift in 0..klen {
                        let mut cand = next_fixed.clone();
                        for j in 0..base_drop {
                            let ci = kept_idx[(shift + tabu_step - 1 + j) % klen];
                            cand[ci] = 0;
                        }
                        let (_, cc) = compute_dynamic_legal_forbid(b, &cand, &forbidden, tables);
                        if !cc && !seen_pairs.iter().any(|(sf, sb)| sf == &cand && sb == &forbidden) {
                            next_fixed = cand;
                            found_fresh = true;
                            break;
                        }
                    }
                }
                if !found_fresh {
                    // Last resort: drop the lowest-trust half of kept cells + clear stale bans
                    forbidden.fill(0);
                    let drop_n = ((kept_idx.len() + 1) / 2).max(1).min(kept_idx.len());
                    for &ci in kept_idx.iter().take(drop_n) {
                        next_fixed[ci] = 0;
                    }
                }
            }
        }

        let kept_n = next_fixed.iter().filter(|&&v| v > 0).count();
        kept_hist.push(kept_n);
        fixed = next_fixed;
    }

    (last_preds, total_steps, max_rounds, last_nu, kept_hist)
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_errors(preds: &[u8], b: &Board) -> (usize, usize) {
    let mut r_sum = vec![0usize; b.r];
    let mut r_mask = vec![0u16; b.r];
    let mut dup_errs = 0usize;
    for i in 0..b.m {
        let d = preds[i] as usize;
        if d < 1 || d > 9 {
            return (b.r, b.m);
        }
        let bit = 1u16 << (d - 1);
        let h = b.h_run[i];
        let v = b.v_run[i];
        if (r_mask[h] & bit) != 0 {
            dup_errs += 1;
        }
        if (r_mask[v] & bit) != 0 {
            dup_errs += 1;
        }
        r_mask[h] |= bit;
        r_mask[v] |= bit;
        r_sum[h] += d;
        r_sum[v] += d;
    }
    let mut sum_errs = 0usize;
    for rid in 0..b.r {
        if r_sum[rid] != b.rt[rid] {
            sum_errs += 1;
        }
    }
    (sum_errs, dup_errs)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_autopsy(w: &ModelWeights, boards: &[Board], tables: &PartitionTables, steps: usize) {
    let hard_boards: Vec<&Board> = boards.iter().filter(|b| b.diff == "hard").collect();
    println!("AUTOPSY on {} Hard (Non-AC-3) boards (1-Shot K={}-EE + Iter1 K=16):", hard_boards.len(), steps);
    let mut by_sz: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut sum_only = 0usize;
    let mut dup_only = 0usize;
    let mut both_err = 0usize;
    let mut tot_se = 0usize;
    let mut tot_de = 0usize;
    let mut wrong_cells: Vec<usize> = Vec::new();
    let mut first_err_confs: Vec<f32> = Vec::new();
    let mut first_err_steps: Vec<usize> = Vec::new();
    let mut iter_solved_hard = 0usize;

    for &b in &hard_boards {
        let e = by_sz.entry((b.grid_h, b.grid_w)).or_insert((0, 0));
        e.1 += 1;
        let fixed0 = vec![0u8; b.m];
        let cleg0 = compute_dynamic_legal(b, &fixed0, tables);
        let (_, preds, _) = forward_board(w, b, &fixed0, &cleg0, tables, steps, true);
        let (se, de) = verify_errors(&preds, b);
        if se == 0 && de == 0 {
            e.0 += 1;
            iter_solved_hard += 1;
            continue;
        }
        tot_se += se;
        tot_de += de;
        if se > 0 && de == 0 {
            sum_only += 1;
        } else if de > 0 && se == 0 {
            dup_only += 1;
        } else {
            both_err += 1;
        }
        let mut wc = 0usize;
        for ci in 0..b.m {
            if preds[ci] != b.sol[ci] {
                wc += 1;
            }
        }
        wrong_cells.push(wc);

        // 1-cell Iter-Commit 1st-error autopsy (K=16)
        let mut fixed = vec![0u8; b.m];
        let mut failed_iter = false;
        for step_c in 0..b.m {
            if fixed.iter().all(|&d| d > 0) {
                break;
            }
            let dleg = compute_dynamic_legal(b, &fixed, tables);
            let (lg, pr, _) = forward_board(w, b, &fixed, &dleg, tables, 16, true);
            if verify_board(&pr, b) {
                break;
            }
            let mut best_i = usize::MAX;
            let mut best_conf = -1.0f32;
            let mut best_d = 1u8;
            for ci in 0..b.m {
                if fixed[ci] > 0 {
                    continue;
                }
                let mut prb = [0.0f32; 9];
                softmax9(&lg[ci], &mut prb);
                let mut bd = 0usize;
                for d in 1..9 {
                    if prb[d] > prb[bd] {
                        bd = d;
                    }
                }
                if prb[bd] > best_conf {
                    best_conf = prb[bd];
                    best_i = ci;
                    best_d = (bd + 1) as u8;
                }
            }
            if best_i == usize::MAX {
                break;
            }
            if best_d != b.sol[best_i] {
                first_err_confs.push(best_conf);
                first_err_steps.push(step_c);
                failed_iter = true;
                break;
            }
            fixed[best_i] = best_d;
        }
        if !failed_iter {
            iter_solved_hard += 1;
        }
    }

    let tot_n = hard_boards.len();
    let tot_s: usize = by_sz.values().map(|v| v.0).sum();
    println!("  Hard 1-Shot K={}-EE: {}/{} ({:.1}%) | Iter1 K=16: {}/{} ({:.1}%)",
        steps, tot_s, tot_n, 100.0 * tot_s as f64 / tot_n as f64,
        iter_solved_hard, tot_n, 100.0 * iter_solved_hard as f64 / tot_n as f64);
    let mut keys: Vec<(usize, usize)> = by_sz.keys().copied().collect();
    keys.sort();
    for k in keys {
        let (s, n) = by_sz[&k];
        println!("    * {}x{} Hard: {:2}/{:2} ({:5.1}%)", k.0, k.1, s, n, 100.0 * s as f64 / n as f64);
    }
    let n_fail = tot_n - tot_s;
    if n_fail > 0 {
        wrong_cells.sort();
        let med_wc = wrong_cells[wrong_cells.len() / 2];
        println!("  1-Shot Failure Profile ({} failed Hard boards):", n_fail);
        println!("    * Sum-only violations (Box/Linear) : {} ({:.1}%)", sum_only, 100.0 * sum_only as f64 / n_fail as f64);
        println!("    * Dup-only violations (AllDiff)    : {} ({:.1}%)", dup_only, 100.0 * dup_only as f64 / n_fail as f64);
        println!("    * Both sum + dup violations        : {} ({:.1}%)", both_err, 100.0 * both_err as f64 / n_fail as f64);
        println!("    * Avg sum_errs={:.2}, avg dup_errs={:.2}, median wrong cells={}",
            tot_se as f64 / n_fail as f64, tot_de as f64 / n_fail as f64, med_wc);
    }
    if !first_err_confs.is_empty() {
        first_err_confs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        first_err_steps.sort();
        let m = first_err_confs.len();
        println!("  Iter-Commit 1st-Error Profile ({} failed in Iter1 K=16):", m);
        println!("    * Median conf on 1st wrong commit  : {:.3} (p25={:.3}, p75={:.3})",
            first_err_confs[m / 2], first_err_confs[m / 4], first_err_confs[(3 * m) / 4]);
        println!("    * Median commit step of 1st error  : {}", first_err_steps[m / 2]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let args: Vec<String> = env::args().collect();
    let mut ckpt = String::new();
    let mut bench = String::new();
    let mut steps = 48usize;
    let mut threads = 8usize;
    let mut beta_max = 1.0f32;
    let mut early_exit = false;
    let mut iter_mode = false;
    let mut commit_mode = String::from("batch");
    let mut conf_thresh = 0.90f32;
    let mut parity = false;
    let mut autopsy = false;
    let mut gate_mode = String::from("none");
    let mut gate_alpha = 0.0f32;
    let mut reversible = false;
    let mut max_uncommits = 8usize;
    let mut spike_thresh = 2.0f32;
    let mut bifurcate = false;
    let mut bifurcate_rounds = 1usize;
    let mut branch_steps = 32usize;
    let mut serve_port: u16 = 0;
    let mut ckpt_dir = String::from("checkpoints");
    let mut html_path = String::from("game/index.html");
    let mut verify_train_out = String::new();
    let mut bench_tt_eprop = false;
    let mut repair = false;
    let mut repair_rounds = 10usize;
    let mut repair_conf = 0.0f32;
    let mut repair_widen = false;
    let mut repair_ban = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" => { i += 1; ckpt = args[i].clone(); }
            "--bench" => { i += 1; bench = args[i].clone(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--beta-max" => { i += 1; beta_max = args[i].parse().unwrap(); }
            "--early-exit" => { early_exit = true; }
            "--iter" => { iter_mode = true; }
            "--commit-mode" => { i += 1; commit_mode = args[i].clone(); }
            "--conf" => { i += 1; conf_thresh = args[i].parse().unwrap(); }
            "--parity" => { parity = true; }
            "--autopsy" => { autopsy = true; }
            "--gate-mode" => { i += 1; gate_mode = args[i].clone(); }
            "--gate-alpha" => { i += 1; gate_alpha = args[i].parse().unwrap(); }
            "--reversible" => { reversible = true; iter_mode = true; }
            "--max-uncommits" => { i += 1; max_uncommits = args[i].parse().unwrap(); }
            "--spike-thresh" => { i += 1; spike_thresh = args[i].parse().unwrap(); }
            "--bifurcate" => { bifurcate = true; }
            "--bifurcate-rounds" => { i += 1; bifurcate_rounds = args[i].parse().unwrap(); }
            "--branch-steps" => { i += 1; branch_steps = args[i].parse().unwrap(); }
            "--serve" => { i += 1; serve_port = args[i].parse().unwrap(); }
            "--ckpt-dir" => { i += 1; ckpt_dir = args[i].clone(); }
            "--html" => { i += 1; html_path = args[i].clone(); }
            "--verify-train" => { i += 1; verify_train_out = args[i].clone(); }
            "--bench-tt-eprop" => { bench_tt_eprop = true; }
            "--repair" => { repair = true; }
            "--repair-rounds" => { i += 1; repair_rounds = args[i].parse().unwrap(); }
            "--repair-conf" => { i += 1; repair_conf = args[i].parse().unwrap(); }
            "--repair-widen" => { repair_widen = true; }
            "--repair-ban" => { repair_ban = true; }
            _ => {}
        }
        i += 1;
    }

    if !verify_train_out.is_empty() {
        let rec = if steps > 1 { 4 } else { 0 };
        eprop_train::run_verify_train(&ckpt, &bench, &verify_train_out, steps, rec);
        return;
    }

    if bench_tt_eprop {
        eprop_train::run_bench_tt_eprop(&ckpt, &bench, threads);
        return;
    }

    if serve_port > 0 {
        game_server::run_server(serve_port, &ckpt_dir, &html_path);
        return;
    }

    let weights = ModelWeights::load(&ckpt, beta_max);
    let boards = load_boards(&bench);
    let tables = PartitionTables::build();

    if autopsy {
        run_autopsy(&weights, &boards, &tables, steps);
        return;
    }

    if parity {
        let b = &boards[0];
        let fixed = vec![0u8; b.m];
        let cleg = compute_dynamic_legal(b, &fixed, &tables);
        let (logits, preds, _) = forward_board(&weights, b, &fixed, &cleg, &tables, steps, false);
        println!("PARITY_M {}", b.m);
        for ci in 0..b.m {
            let line: Vec<String> = logits[ci].iter().map(|v| format!("{:.7}", v)).collect();
            println!("LOGITS {} {}", ci, line.join(" "));
        }
        let p_str: Vec<String> = preds.iter().map(|v| v.to_string()).collect();
        println!("PREDS {}", p_str.join(","));
        return;
    }

    let n = boards.len();
    let t0 = Instant::now();
    let solved_vec: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let cell_ok_vec: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let step_vec: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let rev_total = AtomicUsize::new(0);
    let bif_stalled = AtomicUsize::new(0);
    let bif_top2 = AtomicUsize::new(0);
    let bif_etrue = AtomicUsize::new(0);
    let bif_ecmp = AtomicUsize::new(0);
    let next_idx = AtomicUsize::new(0);

    let nt = threads.max(1).min(n.max(1));
    std::thread::scope(|s| {
        for _ in 0..nt {
            let w_ref = &weights;
            let b_ref = &boards;
            let t_ref = &tables;
            let sv_ref = &solved_vec;
            let cv_ref = &cell_ok_vec;
            let st_ref = &step_vec;
            let idx_ref = &next_idx;
            let cm_ref = &commit_mode;
            let gm_ref = &gate_mode;
            let rev_ref = &rev_total;
            let bs_ref = &bif_stalled;
            let bt_ref = &bif_top2;
            let be_ref = &bif_etrue;
            let bc_ref = &bif_ecmp;

            s.spawn(move || {
                loop {
                    let bi = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if bi >= b_ref.len() {
                        break;
                    }
                    let b = &b_ref[bi];
                    let (preds, used) = if repair {
                        let zf = vec![0u8; b.m];
                        let (pr, u, _, _, _) = solve_board_repair(
                            w_ref, b, &zf, t_ref, steps, repair_rounds, repair_conf, repair_widen, repair_ban,
                        );
                        (pr, u)
                    } else if bifurcate {
                        let (pr, u, dg) = solve_board_bifurcate(
                            w_ref, b, t_ref, steps, branch_steps, bifurcate_rounds,
                        );
                        bs_ref.fetch_add(dg.stalled, Ordering::Relaxed);
                        bt_ref.fetch_add(dg.truth_in_top2, Ordering::Relaxed);
                        be_ref.fetch_add(dg.energy_picks_true, Ordering::Relaxed);
                        bc_ref.fetch_add(dg.energy_compared, Ordering::Relaxed);
                        (pr, u)
                    } else if reversible {
                        let (pr, u, rv) = solve_board_iter_reversible(
                            w_ref, b, t_ref, steps, early_exit, gm_ref, gate_alpha, max_uncommits, spike_thresh,
                        );
                        rev_ref.fetch_add(rv, Ordering::Relaxed);
                        (pr, u)
                    } else if iter_mode {
                        solve_board_iter(
                            w_ref, b, t_ref, steps, early_exit, cm_ref, conf_thresh, gm_ref, gate_alpha,
                        )
                    } else {
                        let fixed = vec![0u8; b.m];
                        let cleg = compute_dynamic_legal(b, &fixed, t_ref);
                        let (_, pr, u) = forward_board(w_ref, b, &fixed, &cleg, t_ref, steps, early_exit);
                        (pr, u)
                    };
                    let ok = verify_board(&preds, b);
                    let mut cok = 0usize;
                    for ci in 0..b.m {
                        if preds[ci] == b.sol[ci] {
                            cok += 1;
                        }
                    }
                    sv_ref[bi].store(if ok { 1 } else { 0 }, Ordering::Relaxed);
                    cv_ref[bi].store(cok, Ordering::Relaxed);
                    st_ref[bi].store(used, Ordering::Relaxed);
                }
            });
        }
    });

    let dt = t0.elapsed().as_secs_f64();
    let mut tot_solved = 0usize;
    let mut tot_cells = 0usize;
    let mut tot_cok = 0usize;
    let mut tot_steps = 0usize;

    let mut by_size: HashMap<(usize, usize), (usize, usize, usize, usize)> = HashMap::new();
    let mut by_diff: HashMap<&str, (usize, usize)> = HashMap::new();

    for bi in 0..n {
        let b = &boards[bi];
        let s_ok = solved_vec[bi].load(Ordering::Relaxed);
        let c_ok = cell_ok_vec[bi].load(Ordering::Relaxed);
        let st_u = step_vec[bi].load(Ordering::Relaxed);
        tot_solved += s_ok;
        tot_cells += b.m;
        tot_cok += c_ok;
        tot_steps += st_u;

        let e = by_size.entry((b.grid_h, b.grid_w)).or_insert((0, 0, 0, 0));
        e.0 += s_ok;
        e.1 += 1;
        e.2 += c_ok;
        e.3 += b.m;

        let d = by_diff.entry(b.diff.as_str()).or_insert((0, 0));
        d.0 += s_ok;
        d.1 += 1;
    }

    let mode_tag = if repair {
        format!(
            "Repair(R={}, K={}, c={:.2}{}{})",
            repair_rounds, steps, repair_conf,
            if repair_widen { ", widen" } else { "" },
            if repair_ban { ", ban" } else { "" }
        )
    } else if bifurcate {
        format!("Bifurcate(r={}, K={}+{})", bifurcate_rounds, steps, branch_steps)
    } else if reversible {
        format!("RevIter(g={}:{:.2}, maxR={}, spk={:.1}) K={}", gate_mode, gate_alpha, max_uncommits, spike_thresh, steps)
    } else if iter_mode {
        if gate_mode != "none" {
            format!("Iter({}, g={}:{:.2}) K={}{}", commit_mode, gate_mode, gate_alpha, steps, if early_exit { " --early-exit" } else { "" })
        } else {
            format!("Iter({}) K={}{}", commit_mode, steps, if early_exit { " --early-exit" } else { "" })
        }
    } else {
        format!("1-Shot K={}{}", steps, if early_exit { " --early-exit" } else { "" })
    };
    println!(
        "RUST AVX2 [{}] | {}/{} ({:.1}% solved, {:.1}% cell) | avgK={:.1} | {:.2} ms/b ({:.1} b/s, {}T)",
        mode_tag,
        tot_solved,
        n,
        100.0 * (tot_solved as f64) / (n as f64),
        100.0 * (tot_cok as f64) / (tot_cells as f64),
        (tot_steps as f64) / (n as f64),
        1000.0 * dt / (n as f64),
        (n as f64) / dt.max(1e-9),
        nt
    );
    if bifurcate {
        let st = bif_stalled.load(Ordering::Relaxed);
        let t2 = bif_top2.load(Ordering::Relaxed);
        let et = bif_etrue.load(Ordering::Relaxed);
        let ec = bif_ecmp.load(Ordering::Relaxed);
        println!(
            "  Bifurcate Diag: stalled={} | truth_in_top2={}/{} ({:.1}%) | energy_picks_true={}/{} ({:.1}%)",
            st,
            t2, st, if st > 0 { 100.0 * t2 as f64 / st as f64 } else { 0.0 },
            et, ec, if ec > 0 { 100.0 * et as f64 / ec as f64 } else { 0.0 },
        );
    }
    if reversible {
        let rv = rev_total.load(Ordering::Relaxed);
        println!("  Reversible Diag: total_uncommits={} ({:.2}/board)", rv, rv as f64 / n as f64);
    }

    let mut sz_keys: Vec<(usize, usize)> = by_size.keys().copied().collect();
    sz_keys.sort();
    print!("  By Size  :");
    for k in sz_keys {
        let (so, to, co, ct) = by_size[&k];
        print!(" {}x{}: {}/{}({:.1}%, {:.1}%c)", k.0, k.1, so, to, 100.0 * so as f64 / to as f64, 100.0 * co as f64 / ct as f64);
    }
    println!();
    print!("  By Regime:");
    for dk in ["easy", "medium", "hard"] {
        if let Some(&(so, to)) = by_diff.get(dk) {
            print!(" {}: {}/{}({:.1}%)", dk, so, to, 100.0 * so as f64 / to as f64);
        }
    }
    println!();
}
