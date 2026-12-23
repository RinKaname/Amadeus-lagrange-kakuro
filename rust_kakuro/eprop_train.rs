//! 100% Pure-Rust Zero-Crate Zero-Backprop (`e-prop` + Kolen-Pollack + Weight Mirroring + CLS)
//! ===========================================================================================
//! Trains `AmadeusLagrangeKakuro` (Gated DeltaNet MIMO + Bipartite Factor Graph + Lagrange nu_r)
//! LIVE in real time on CPU with ZERO PyTorch, ZERO autograd, ZERO weight transport, and ZERO crates!
//!
//! Includes:
//!   - Exact forward-mode `e-prop` eligibility traces (`e_X`, `beta_bar`) through rank-R DeltaNet
//!   - True Kolen-Pollack feedback twins `B_*` aligned purely via local Hebbian Weight Mirroring
//!   - Exact 4x Kakuro symmetry augmentation (Transpose + Digit Complement)
//!   - Complementary Learning Systems (Hippocampal Replay + L2 anchor + AdamW)
//!   - Zero-crate `.safetensors` FP32 exporter (100% PyTorch-compatible, strips KP twins)
//!   - `--verify-train` exact gradient dump for 1-step PyTorch autograd verification (`cos > 0.9999`)

#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use super::{
    compute_dynamic_legal, dot_f32, forward_board_ext, linear_vec, sigmoid, silu, softmax9,
    verify_board, Board, DeltaNetWeights, ModelWeights, PartitionTables, SafeTensors,
    CELL_MSG_DYN, HC, HC2, HR, HR2, KEY_EPS, MSG_DIM, NP, NR, N_STATE, PR, P_HEAD, RANK, RMS_EPS,
    RUN_MSG_DYN, RUN_MSG_STATIC,
};

const RUN_MSG_IN: usize = HR * 2 + MSG_DIM + 32; // 192
const CELL_MSG_IN: usize = HC * 2 + MSG_DIM * 2 + 71; // 391

// =====================================================================
// Fast Deterministic PRNG (Normal + Uniform) for Local Weight Mirroring
// =====================================================================
pub struct TrainRng {
    state: u64,
}

impl TrainRng {
    pub fn new(seed: u64) -> Self {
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
    fn next_f32(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) + 0.5) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline(always)]
    fn randn(&mut self) -> f32 {
        let u1 = self.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    #[inline(always)]
    pub fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

// =====================================================================
// Local Vector Primitives (Outer Products, Transpose GEMV, Local Norms)
// =====================================================================
#[inline(always)]
fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline(always)]
fn rmsnorm_parts(x: &[f32], w: &[f32], out: &mut [f32], unit: &mut [f32]) -> f32 {
    let n = x.len();
    let sq = dot_f32(x, x) / (n as f32);
    let inv = 1.0f32 / (sq + RMS_EPS).sqrt();
    for i in 0..n {
        let u = x[i] * inv;
        unit[i] = u;
        out[i] = u * w[i];
    }
    inv
}

#[inline(always)]
fn rmsnorm_local(
    l_out: &[f32],
    unit: &[f32],
    inv: f32,
    w: &[f32],
    l_in: &mut [f32],
    g_w: &mut [f32],
) {
    let n = l_out.len();
    let mut dm = 0.0f32;
    for i in 0..n {
        let lo = l_out[i];
        let u = unit[i];
        g_w[i] += lo * u;
        dm += lo * w[i] * u;
    }
    dm /= n as f32;
    for i in 0..n {
        l_in[i] = inv * (l_out[i] * w[i] - unit[i] * dm);
    }
}

/// Accumulates outer product: `grad[o, i] += l_out[o] * x[i]`
#[inline(always)]
fn accum_outer(grad: &mut [f32], l_out: &[f32], x: &[f32]) {
    let in_dim = x.len();
    for (o, &lv) in l_out.iter().enumerate() {
        if lv == 0.0 {
            continue;
        }
        let row = &mut grad[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            row[i] += lv * x[i];
        }
    }
}

#[inline(always)]
fn accum_bias(grad: &mut [f32], l_out: &[f32]) {
    for (g, &lv) in grad.iter_mut().zip(l_out.iter()) {
        *g += lv;
    }
}

/// Computes `out[i] += sum_o l_out[o] * b[o, i]` (zero-transport KP feedback projection)
#[inline(always)]
fn add_linear_t(l_out: &[f32], b: &[f32], out: &mut [f32]) {
    let in_dim = out.len();
    for (o, &lv) in l_out.iter().enumerate() {
        if lv == 0.0 {
            continue;
        }
        let row = &b[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            out[i] += lv * row[i];
        }
    }
}

/// Sets `out[i] = sum_o l_out[o] * b[o, i]`
#[inline(always)]
fn linear_t(l_out: &[f32], b: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    add_linear_t(l_out, b, out);
}

// =====================================================================
// Exact Un-Split Trainable Weights + KP Feedback Twins + Gradients
// =====================================================================
#[derive(Clone)]
pub struct DeltaNetTrainWeights {
    pub h: usize,
    pub beta_max: f32,
    pub norm: Vec<f32>,
    pub norm_ly2: Vec<f32>,
    pub w_b: Vec<f32>,      // (NR, H)
    pub w_c: Vec<f32>,      // (NR, H)
    pub w_x: Vec<f32>,      // (PR, H)
    pub w_lam: Vec<f32>,    // (N, H)
    pub b_lam: Vec<f32>,    // (N)
    pub w_beta: Vec<f32>,   // (R, H)
    pub b_beta: Vec<f32>,   // (R)
    pub w_out: Vec<f32>,    // (H, PR)
    pub mlp0_w: Vec<f32>,   // (2H, H)
    pub mlp0_b: Vec<f32>,   // (2H)
    pub mlp2_w: Vec<f32>,   // (H, 2H)
    pub mlp2_b: Vec<f32>,   // (H)
}

impl DeltaNetTrainWeights {
    fn load(st: &mut SafeTensors, prefix: &str, h: usize, beta_max: f32) -> Self {
        Self {
            h,
            beta_max,
            norm: st.take(&format!("{}.norm.weight", prefix)),
            norm_ly2: st.take(&format!("{}.norm_ly2.weight", prefix)),
            w_b: st.take(&format!("{}.W_B.weight", prefix)),
            w_c: st.take(&format!("{}.W_C.weight", prefix)),
            w_x: st.take(&format!("{}.W_X.weight", prefix)),
            w_lam: st.take(&format!("{}.W_lambda.weight", prefix)),
            b_lam: st.take(&format!("{}.W_lambda.bias", prefix)),
            w_beta: st.take(&format!("{}.W_beta.weight", prefix)),
            b_beta: st.take(&format!("{}.W_beta.bias", prefix)),
            w_out: st.take(&format!("{}.W_out.weight", prefix)),
            mlp0_w: st.take(&format!("{}.mlp.0.weight", prefix)),
            mlp0_b: st.take(&format!("{}.mlp.0.bias", prefix)),
            mlp2_w: st.take(&format!("{}.mlp.2.weight", prefix)),
            mlp2_b: st.take(&format!("{}.mlp.2.bias", prefix)),
        }
    }

    fn zeros_like(&self) -> Self {
        Self {
            h: self.h,
            beta_max: self.beta_max,
            norm: vec![0.0; self.norm.len()],
            norm_ly2: vec![0.0; self.norm_ly2.len()],
            w_b: vec![0.0; self.w_b.len()],
            w_c: vec![0.0; self.w_c.len()],
            w_x: vec![0.0; self.w_x.len()],
            w_lam: vec![0.0; self.w_lam.len()],
            b_lam: vec![0.0; self.b_lam.len()],
            w_beta: vec![0.0; self.w_beta.len()],
            b_beta: vec![0.0; self.b_beta.len()],
            w_out: vec![0.0; self.w_out.len()],
            mlp0_w: vec![0.0; self.mlp0_w.len()],
            mlp0_b: vec![0.0; self.mlp0_b.len()],
            mlp2_w: vec![0.0; self.mlp2_w.len()],
            mlp2_b: vec![0.0; self.mlp2_b.len()],
        }
    }

    fn to_inference(&self) -> DeltaNetWeights {
        let mut w_fused = Vec::with_capacity(58 * self.h);
        w_fused.extend_from_slice(&self.w_b);
        w_fused.extend_from_slice(&self.w_c);
        w_fused.extend_from_slice(&self.w_x);
        w_fused.extend_from_slice(&self.w_lam);
        w_fused.extend_from_slice(&self.w_beta);
        let mut b_fused = vec![0.0f32; 58];
        b_fused[48..56].copy_from_slice(&self.b_lam);
        b_fused[56..58].copy_from_slice(&self.b_beta);
        DeltaNetWeights {
            h: self.h,
            is_gdn2: false,
            norm: self.norm.clone(),
            norm_ly2: self.norm_ly2.clone(),
            w_fused,
            b_fused,
            w_out: self.w_out.clone(),
            mlp0_w: self.mlp0_w.clone(),
            mlp0_b: self.mlp0_b.clone(),
            mlp2_w: self.mlp2_w.clone(),
            mlp2_b: self.mlp2_b.clone(),
            beta_max: self.beta_max,
        }
    }
}

#[derive(Clone)]
pub struct DeltaNetKpTwins {
    pub b_mlp2: Vec<f32>,
    pub b_mlp0: Vec<f32>,
    pub b_out: Vec<f32>,
    pub b_c: Vec<f32>,
    pub b_b: Vec<f32>,
    pub b_x: Vec<f32>,
    pub b_lam: Vec<f32>,
    pub b_beta: Vec<f32>,
}

impl DeltaNetKpTwins {
    fn new_random(w: &DeltaNetTrainWeights, rng: &mut TrainRng) -> Self {
        let mut mk = |len: usize| -> Vec<f32> {
            (0..len).map(|_| rng.randn() * 0.05).collect()
        };
        Self {
            b_mlp2: mk(w.mlp2_w.len()),
            b_mlp0: mk(w.mlp0_w.len()),
            b_out: mk(w.w_out.len()),
            b_c: mk(w.w_c.len()),
            b_b: mk(w.w_b.len()),
            b_x: mk(w.w_x.len()),
            b_lam: mk(w.w_lam.len()),
            b_beta: mk(w.w_beta.len()),
        }
    }

    fn copy_from_w(w: &DeltaNetTrainWeights) -> Self {
        Self {
            b_mlp2: w.mlp2_w.clone(),
            b_mlp0: w.mlp0_w.clone(),
            b_out: w.w_out.clone(),
            b_c: w.w_c.clone(),
            b_b: w.w_b.clone(),
            b_x: w.w_x.clone(),
            b_lam: w.w_lam.clone(),
            b_beta: w.w_beta.clone(),
        }
    }
}

#[derive(Clone)]
pub struct TrainableWeights {
    pub run_target_emb: Vec<f32>, // (46, 64)
    pub run_len_emb: Vec<f32>,    // (10, 64)
    pub run_scalar_w: Vec<f32>,   // (64, 12)
    pub run_scalar_b: Vec<f32>,   // (64)

    pub digit_emb: Vec<f32>,      // (10, 128)
    pub cell_feat_w: Vec<f32>,    // (128, 15)
    pub cell_feat_b: Vec<f32>,    // (128)

    pub norm_c_msg: Vec<f32>,     // (128)
    pub norm_r_msg: Vec<f32>,     // (64)
    pub norm_r_out: Vec<f32>,     // (64)
    pub norm_c_out: Vec<f32>,     // (128)

    pub w_c2r: Vec<f32>,          // (32, 128)
    pub w_r2c: Vec<f32>,          // (32, 64)

    pub run_msg0_w: Vec<f32>,     // (128, 192)
    pub run_msg0_b: Vec<f32>,     // (128)
    pub run_msg2_w: Vec<f32>,     // (64, 128)
    pub run_msg2_b: Vec<f32>,     // (64)
    pub run_mimo: DeltaNetTrainWeights,
    pub run_head_w: Vec<f32>,     // (9, 64)
    pub run_head_b: Vec<f32>,     // (9)

    pub cell_msg0_w: Vec<f32>,    // (256, 391)
    pub cell_msg0_b: Vec<f32>,    // (256)
    pub cell_msg2_w: Vec<f32>,    // (128, 256)
    pub cell_msg2_b: Vec<f32>,    // (128)
    pub cell_mimo: DeltaNetTrainWeights,
    pub head_w: Vec<f32>,         // (9, 128)
    pub head_b: Vec<f32>,         // (9)
}

#[derive(Clone)]
pub struct KpTwins {
    pub b_head: Vec<f32>,
    pub b_run_head: Vec<f32>,
    pub b_c_msg2: Vec<f32>,
    pub b_c_msg0: Vec<f32>,
    pub b_r_msg2: Vec<f32>,
    pub b_r_msg0: Vec<f32>,
    pub b_r2c: Vec<f32>,
    pub run_mimo: DeltaNetKpTwins,
    pub cell_mimo: DeltaNetKpTwins,
}

impl TrainableWeights {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &str, beta_max: f32) -> Self {
        let mut st = SafeTensors::load(path);
        Self::from_safetensors(&mut st, beta_max)
    }

    pub fn from_bytes(bytes: &[u8], beta_max: f32) -> Self {
        let mut st = SafeTensors::from_bytes(bytes);
        Self::from_safetensors(&mut st, beta_max)
    }

    fn from_safetensors(st: &mut SafeTensors, beta_max: f32) -> Self {
        let run_mimo = DeltaNetTrainWeights::load(st, "run_mimo", HR, beta_max);
        let cell_mimo = DeltaNetTrainWeights::load(st, "cell_mimo", HC, beta_max);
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
            run_msg0_w: st.take("run_msg_mlp.0.weight"),
            run_msg0_b: st.take("run_msg_mlp.0.bias"),
            run_msg2_w: st.take("run_msg_mlp.2.weight"),
            run_msg2_b: st.take("run_msg_mlp.2.bias"),
            run_mimo,
            run_head_w: st.take("run_head.weight"),
            run_head_b: st.take("run_head.bias"),
            cell_msg0_w: st.take("cell_msg_mlp.0.weight"),
            cell_msg0_b: st.take("cell_msg_mlp.0.bias"),
            cell_msg2_w: st.take("cell_msg_mlp.2.weight"),
            cell_msg2_b: st.take("cell_msg_mlp.2.bias"),
            cell_mimo,
            head_w: st.take("head.weight"),
            head_b: st.take("head.bias"),
        }
    }

    pub fn zeros_like(&self) -> Self {
        Self {
            run_target_emb: vec![0.0; self.run_target_emb.len()],
            run_len_emb: vec![0.0; self.run_len_emb.len()],
            run_scalar_w: vec![0.0; self.run_scalar_w.len()],
            run_scalar_b: vec![0.0; self.run_scalar_b.len()],
            digit_emb: vec![0.0; self.digit_emb.len()],
            cell_feat_w: vec![0.0; self.cell_feat_w.len()],
            cell_feat_b: vec![0.0; self.cell_feat_b.len()],
            norm_c_msg: vec![0.0; self.norm_c_msg.len()],
            norm_r_msg: vec![0.0; self.norm_r_msg.len()],
            norm_r_out: vec![0.0; self.norm_r_out.len()],
            norm_c_out: vec![0.0; self.norm_c_out.len()],
            w_c2r: vec![0.0; self.w_c2r.len()],
            w_r2c: vec![0.0; self.w_r2c.len()],
            run_msg0_w: vec![0.0; self.run_msg0_w.len()],
            run_msg0_b: vec![0.0; self.run_msg0_b.len()],
            run_msg2_w: vec![0.0; self.run_msg2_w.len()],
            run_msg2_b: vec![0.0; self.run_msg2_b.len()],
            run_mimo: self.run_mimo.zeros_like(),
            run_head_w: vec![0.0; self.run_head_w.len()],
            run_head_b: vec![0.0; self.run_head_b.len()],
            cell_msg0_w: vec![0.0; self.cell_msg0_w.len()],
            cell_msg0_b: vec![0.0; self.cell_msg0_b.len()],
            cell_msg2_w: vec![0.0; self.cell_msg2_w.len()],
            cell_msg2_b: vec![0.0; self.cell_msg2_b.len()],
            cell_mimo: self.cell_mimo.zeros_like(),
            head_w: vec![0.0; self.head_w.len()],
            head_b: vec![0.0; self.head_b.len()],
        }
    }

    pub fn to_model_weights(&self) -> ModelWeights {
        let mut run_msg0_w_static = vec![0.0f32; HR2 * RUN_MSG_STATIC];
        let mut run_msg0_w_dyn = vec![0.0f32; HR2 * RUN_MSG_DYN];
        for o in 0..HR2 {
            let src = &self.run_msg0_w[o * 192..(o + 1) * 192];
            let dst_s = &mut run_msg0_w_static[o * RUN_MSG_STATIC..(o + 1) * RUN_MSG_STATIC];
            dst_s[0..HR].copy_from_slice(&src[0..HR]);
            dst_s[HR..HR + 9].copy_from_slice(&src[169..178]);
            let dst_d = &mut run_msg0_w_dyn[o * RUN_MSG_DYN..(o + 1) * RUN_MSG_DYN];
            dst_d[0..105].copy_from_slice(&src[64..169]);
            dst_d[105..119].copy_from_slice(&src[178..192]);
            dst_d[119] = 0.0;
        }

        let mut cell_msg0_w_static = vec![0.0f32; HC2 * HC];
        let mut cell_msg0_w_dyn = vec![0.0f32; HC2 * CELL_MSG_DYN];
        for o in 0..HC2 {
            let src = &self.cell_msg0_w[o * 391..(o + 1) * 391];
            cell_msg0_w_static[o * HC..(o + 1) * HC].copy_from_slice(&src[0..HC]);
            let dst_d = &mut cell_msg0_w_dyn[o * CELL_MSG_DYN..(o + 1) * CELL_MSG_DYN];
            dst_d[0..263].copy_from_slice(&src[HC..391]);
            dst_d[263] = 0.0;
        }

        ModelWeights {
            run_target_emb: self.run_target_emb.clone(),
            run_len_emb: self.run_len_emb.clone(),
            run_scalar_w: self.run_scalar_w.clone(),
            run_scalar_b: self.run_scalar_b.clone(),
            digit_emb: self.digit_emb.clone(),
            cell_feat_w: self.cell_feat_w.clone(),
            cell_feat_b: self.cell_feat_b.clone(),
            norm_c_msg: self.norm_c_msg.clone(),
            norm_r_msg: self.norm_r_msg.clone(),
            norm_r_out: self.norm_r_out.clone(),
            norm_c_out: self.norm_c_out.clone(),
            w_c2r: self.w_c2r.clone(),
            w_r2c: self.w_r2c.clone(),
            run_msg0_w_static,
            run_msg0_w_dyn,
            run_msg0_b: self.run_msg0_b.clone(),
            run_msg2_w: self.run_msg2_w.clone(),
            run_msg2_b: self.run_msg2_b.clone(),
            run_mimo: self.run_mimo.to_inference(),
            run_head_w: self.run_head_w.clone(),
            run_head_b: self.run_head_b.clone(),
            cell_msg0_w_static,
            cell_msg0_w_dyn,
            cell_msg0_b: self.cell_msg0_b.clone(),
            cell_msg2_w: self.cell_msg2_w.clone(),
            cell_msg2_b: self.cell_msg2_b.clone(),
            cell_mimo: self.cell_mimo.to_inference(),
            head_w: self.head_w.clone(),
            head_b: self.head_b.clone(),
        }
    }

    pub fn named_tensors(&self) -> Vec<(&'static str, Vec<usize>, &[f32])> {
        vec![
            ("run_target_emb.weight", vec![46, HR], &self.run_target_emb),
            ("run_len_emb.weight", vec![10, HR], &self.run_len_emb),
            ("run_scalar_proj.weight", vec![HR, 12], &self.run_scalar_w),
            ("run_scalar_proj.bias", vec![HR], &self.run_scalar_b),
            ("digit_emb.weight", vec![10, HC], &self.digit_emb),
            ("cell_feat_proj.weight", vec![HC, 15], &self.cell_feat_w),
            ("cell_feat_proj.bias", vec![HC], &self.cell_feat_b),
            ("norm_c_msg.weight", vec![HC], &self.norm_c_msg),
            ("norm_r_msg.weight", vec![HR], &self.norm_r_msg),
            ("norm_r_out.weight", vec![HR], &self.norm_r_out),
            ("norm_c_out.weight", vec![HC], &self.norm_c_out),
            ("W_c2r.weight", vec![MSG_DIM, HC], &self.w_c2r),
            ("W_r2c.weight", vec![MSG_DIM, HR], &self.w_r2c),
            ("run_msg_mlp.0.weight", vec![HR2, RUN_MSG_IN], &self.run_msg0_w),
            ("run_msg_mlp.0.bias", vec![HR2], &self.run_msg0_b),
            ("run_msg_mlp.2.weight", vec![HR, HR2], &self.run_msg2_w),
            ("run_msg_mlp.2.bias", vec![HR], &self.run_msg2_b),
            ("run_mimo.norm.weight", vec![HR], &self.run_mimo.norm),
            ("run_mimo.norm_ly2.weight", vec![HR], &self.run_mimo.norm_ly2),
            ("run_mimo.W_B.weight", vec![NR, HR], &self.run_mimo.w_b),
            ("run_mimo.W_C.weight", vec![NR, HR], &self.run_mimo.w_c),
            ("run_mimo.W_X.weight", vec![PR, HR], &self.run_mimo.w_x),
            ("run_mimo.W_lambda.weight", vec![N_STATE, HR], &self.run_mimo.w_lam),
            ("run_mimo.W_lambda.bias", vec![N_STATE], &self.run_mimo.b_lam),
            ("run_mimo.W_beta.weight", vec![RANK, HR], &self.run_mimo.w_beta),
            ("run_mimo.W_beta.bias", vec![RANK], &self.run_mimo.b_beta),
            ("run_mimo.W_out.weight", vec![HR, PR], &self.run_mimo.w_out),
            ("run_mimo.mlp.0.weight", vec![HR2, HR], &self.run_mimo.mlp0_w),
            ("run_mimo.mlp.0.bias", vec![HR2], &self.run_mimo.mlp0_b),
            ("run_mimo.mlp.2.weight", vec![HR, HR2], &self.run_mimo.mlp2_w),
            ("run_mimo.mlp.2.bias", vec![HR], &self.run_mimo.mlp2_b),
            ("run_head.weight", vec![9, HR], &self.run_head_w),
            ("run_head.bias", vec![9], &self.run_head_b),
            ("cell_msg_mlp.0.weight", vec![HC2, CELL_MSG_IN], &self.cell_msg0_w),
            ("cell_msg_mlp.0.bias", vec![HC2], &self.cell_msg0_b),
            ("cell_msg_mlp.2.weight", vec![HC, HC2], &self.cell_msg2_w),
            ("cell_msg_mlp.2.bias", vec![HC], &self.cell_msg2_b),
            ("cell_mimo.norm.weight", vec![HC], &self.cell_mimo.norm),
            ("cell_mimo.norm_ly2.weight", vec![HC], &self.cell_mimo.norm_ly2),
            ("cell_mimo.W_B.weight", vec![NR, HC], &self.cell_mimo.w_b),
            ("cell_mimo.W_C.weight", vec![NR, HC], &self.cell_mimo.w_c),
            ("cell_mimo.W_X.weight", vec![PR, HC], &self.cell_mimo.w_x),
            ("cell_mimo.W_lambda.weight", vec![N_STATE, HC], &self.cell_mimo.w_lam),
            ("cell_mimo.W_lambda.bias", vec![N_STATE], &self.cell_mimo.b_lam),
            ("cell_mimo.W_beta.weight", vec![RANK, HC], &self.cell_mimo.w_beta),
            ("cell_mimo.W_beta.bias", vec![RANK], &self.cell_mimo.b_beta),
            ("cell_mimo.W_out.weight", vec![HC, PR], &self.cell_mimo.w_out),
            ("cell_mimo.mlp.0.weight", vec![HC2, HC], &self.cell_mimo.mlp0_w),
            ("cell_mimo.mlp.0.bias", vec![HC2], &self.cell_mimo.mlp0_b),
            ("cell_mimo.mlp.2.weight", vec![HC, HC2], &self.cell_mimo.mlp2_w),
            ("cell_mimo.mlp.2.bias", vec![HC], &self.cell_mimo.mlp2_b),
            ("head.weight", vec![9, HC], &self.head_w),
            ("head.bias", vec![9], &self.head_b),
        ]
    }

    pub fn mut_slices(&mut self) -> Vec<&mut [f32]> {
        vec![
            &mut self.run_target_emb, &mut self.run_len_emb, &mut self.run_scalar_w, &mut self.run_scalar_b,
            &mut self.digit_emb, &mut self.cell_feat_w, &mut self.cell_feat_b,
            &mut self.norm_c_msg, &mut self.norm_r_msg, &mut self.norm_r_out, &mut self.norm_c_out,
            &mut self.w_c2r, &mut self.w_r2c,
            &mut self.run_msg0_w, &mut self.run_msg0_b, &mut self.run_msg2_w, &mut self.run_msg2_b,
            &mut self.run_mimo.norm, &mut self.run_mimo.norm_ly2,
            &mut self.run_mimo.w_b, &mut self.run_mimo.w_c, &mut self.run_mimo.w_x,
            &mut self.run_mimo.w_lam, &mut self.run_mimo.b_lam,
            &mut self.run_mimo.w_beta, &mut self.run_mimo.b_beta,
            &mut self.run_mimo.w_out,
            &mut self.run_mimo.mlp0_w, &mut self.run_mimo.mlp0_b,
            &mut self.run_mimo.mlp2_w, &mut self.run_mimo.mlp2_b,
            &mut self.run_head_w, &mut self.run_head_b,
            &mut self.cell_msg0_w, &mut self.cell_msg0_b, &mut self.cell_msg2_w, &mut self.cell_msg2_b,
            &mut self.cell_mimo.norm, &mut self.cell_mimo.norm_ly2,
            &mut self.cell_mimo.w_b, &mut self.cell_mimo.w_c, &mut self.cell_mimo.w_x,
            &mut self.cell_mimo.w_lam, &mut self.cell_mimo.b_lam,
            &mut self.cell_mimo.w_beta, &mut self.cell_mimo.b_beta,
            &mut self.cell_mimo.w_out,
            &mut self.cell_mimo.mlp0_w, &mut self.cell_mimo.mlp0_b,
            &mut self.cell_mimo.mlp2_w, &mut self.cell_mimo.mlp2_b,
            &mut self.head_w, &mut self.head_b,
        ]
    }

    pub fn ref_slices(&self) -> Vec<&[f32]> {
        vec![
            &self.run_target_emb, &self.run_len_emb, &self.run_scalar_w, &self.run_scalar_b,
            &self.digit_emb, &self.cell_feat_w, &self.cell_feat_b,
            &self.norm_c_msg, &self.norm_r_msg, &self.norm_r_out, &self.norm_c_out,
            &self.w_c2r, &self.w_r2c,
            &self.run_msg0_w, &self.run_msg0_b, &self.run_msg2_w, &self.run_msg2_b,
            &self.run_mimo.norm, &self.run_mimo.norm_ly2,
            &self.run_mimo.w_b, &self.run_mimo.w_c, &self.run_mimo.w_x,
            &self.run_mimo.w_lam, &self.run_mimo.b_lam,
            &self.run_mimo.w_beta, &self.run_mimo.b_beta,
            &self.run_mimo.w_out,
            &self.run_mimo.mlp0_w, &self.run_mimo.mlp0_b,
            &self.run_mimo.mlp2_w, &self.run_mimo.mlp2_b,
            &self.run_head_w, &self.run_head_b,
            &self.cell_msg0_w, &self.cell_msg0_b, &self.cell_msg2_w, &self.cell_msg2_b,
            &self.cell_mimo.norm, &self.cell_mimo.norm_ly2,
            &self.cell_mimo.w_b, &self.cell_mimo.w_c, &self.cell_mimo.w_x,
            &self.cell_mimo.w_lam, &self.cell_mimo.b_lam,
            &self.cell_mimo.w_beta, &self.cell_mimo.b_beta,
            &self.cell_mimo.w_out,
            &self.cell_mimo.mlp0_w, &self.cell_mimo.mlp0_b,
            &self.cell_mimo.mlp2_w, &self.cell_mimo.mlp2_b,
            &self.head_w, &self.head_b,
        ]
    }

    /// Zero-crate FP32 `.safetensors` exporter (100% PyTorch-compatible; strips KP twins!)
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_safetensors(&self, path: &str) -> Result<usize, String> {
        let items = self.named_tensors();
        let mut header_entries = Vec::with_capacity(items.len());
        let mut offset = 0usize;
        for (name, shape, data) in &items {
            let nbytes = data.len() * 4;
            let sh_str: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
            header_entries.push(format!(
                "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                name,
                sh_str.join(","),
                offset,
                offset + nbytes
            ));
            offset += nbytes;
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let mut header_bytes = header_json.into_bytes();
        // Pad header with spaces to 8-byte alignment (clean safetensors convention)
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_buf = Vec::with_capacity(8 + header_bytes.len() + offset);
        file_buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_buf.extend_from_slice(&header_bytes);
        for (_, _, data) in &items {
            for &v in *data {
                file_buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, &file_buf).map_err(|e| format!("Failed writing {}: {}", path, e))?;
        Ok(file_buf.len())
    }
}

impl KpTwins {
    pub fn new_random(w: &TrainableWeights, rng: &mut TrainRng) -> Self {
        let mut mk = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.randn() * 0.05).collect() };
        Self {
            b_head: mk(w.head_w.len()),
            b_run_head: mk(w.run_head_w.len()),
            b_c_msg2: mk(w.cell_msg2_w.len()),
            b_c_msg0: mk(w.cell_msg0_w.len()),
            b_r_msg2: mk(w.run_msg2_w.len()),
            b_r_msg0: mk(w.run_msg0_w.len()),
            b_r2c: mk(w.w_r2c.len()),
            run_mimo: DeltaNetKpTwins::new_random(&w.run_mimo, rng),
            cell_mimo: DeltaNetKpTwins::new_random(&w.cell_mimo, rng),
        }
    }

    /// Diagnostic only (for `--verify-train` K=1 exact math verification!)
    pub fn copy_from_w(w: &TrainableWeights) -> Self {
        Self {
            b_head: w.head_w.clone(),
            b_run_head: w.run_head_w.clone(),
            b_c_msg2: w.cell_msg2_w.clone(),
            b_c_msg0: w.cell_msg0_w.clone(),
            b_r_msg2: w.run_msg2_w.clone(),
            b_r_msg0: w.run_msg0_w.clone(),
            b_r2c: w.w_r2c.clone(),
            run_mimo: DeltaNetKpTwins::copy_from_w(&w.run_mimo),
            cell_mimo: DeltaNetKpTwins::copy_from_w(&w.cell_mimo),
        }
    }

    pub fn zeros_like(&self) -> Self {
        Self {
            b_head: vec![0.0; self.b_head.len()],
            b_run_head: vec![0.0; self.b_run_head.len()],
            b_c_msg2: vec![0.0; self.b_c_msg2.len()],
            b_c_msg0: vec![0.0; self.b_c_msg0.len()],
            b_r_msg2: vec![0.0; self.b_r_msg2.len()],
            b_r_msg0: vec![0.0; self.b_r_msg0.len()],
            b_r2c: vec![0.0; self.b_r2c.len()],
            run_mimo: DeltaNetKpTwins {
                b_mlp2: vec![0.0; self.run_mimo.b_mlp2.len()],
                b_mlp0: vec![0.0; self.run_mimo.b_mlp0.len()],
                b_out: vec![0.0; self.run_mimo.b_out.len()],
                b_c: vec![0.0; self.run_mimo.b_c.len()],
                b_b: vec![0.0; self.run_mimo.b_b.len()],
                b_x: vec![0.0; self.run_mimo.b_x.len()],
                b_lam: vec![0.0; self.run_mimo.b_lam.len()],
                b_beta: vec![0.0; self.run_mimo.b_beta.len()],
            },
            cell_mimo: DeltaNetKpTwins {
                b_mlp2: vec![0.0; self.cell_mimo.b_mlp2.len()],
                b_mlp0: vec![0.0; self.cell_mimo.b_mlp0.len()],
                b_out: vec![0.0; self.cell_mimo.b_out.len()],
                b_c: vec![0.0; self.cell_mimo.b_c.len()],
                b_b: vec![0.0; self.cell_mimo.b_b.len()],
                b_x: vec![0.0; self.cell_mimo.b_x.len()],
                b_lam: vec![0.0; self.cell_mimo.b_lam.len()],
                b_beta: vec![0.0; self.cell_mimo.b_beta.len()],
            },
        }
    }

    pub fn pairs<'a>(
        w: &'a TrainableWeights,
        b: &'a mut KpTwins,
    ) -> Vec<(&'a [f32], &'a mut [f32], usize, usize)> {
        vec![
            (&w.head_w, &mut b.b_head, 9, HC),
            (&w.run_head_w, &mut b.b_run_head, 9, HR),
            (&w.cell_msg2_w, &mut b.b_c_msg2, HC, HC2),
            (&w.cell_msg0_w, &mut b.b_c_msg0, HC2, CELL_MSG_IN),
            (&w.run_msg2_w, &mut b.b_r_msg2, HR, HR2),
            (&w.run_msg0_w, &mut b.b_r_msg0, HR2, RUN_MSG_IN),
            (&w.w_r2c, &mut b.b_r2c, MSG_DIM, HR),
            (&w.run_mimo.mlp2_w, &mut b.run_mimo.b_mlp2, HR, HR2),
            (&w.run_mimo.mlp0_w, &mut b.run_mimo.b_mlp0, HR2, HR),
            (&w.run_mimo.w_out, &mut b.run_mimo.b_out, HR, PR),
            (&w.run_mimo.w_c, &mut b.run_mimo.b_c, NR, HR),
            (&w.run_mimo.w_b, &mut b.run_mimo.b_b, NR, HR),
            (&w.run_mimo.w_x, &mut b.run_mimo.b_x, PR, HR),
            (&w.run_mimo.w_lam, &mut b.run_mimo.b_lam, N_STATE, HR),
            (&w.run_mimo.w_beta, &mut b.run_mimo.b_beta, RANK, HR),
            (&w.cell_mimo.mlp2_w, &mut b.cell_mimo.b_mlp2, HC, HC2),
            (&w.cell_mimo.mlp0_w, &mut b.cell_mimo.b_mlp0, HC2, HC),
            (&w.cell_mimo.w_out, &mut b.cell_mimo.b_out, HC, PR),
            (&w.cell_mimo.w_c, &mut b.cell_mimo.b_c, NR, HC),
            (&w.cell_mimo.w_b, &mut b.cell_mimo.b_b, NR, HC),
            (&w.cell_mimo.w_x, &mut b.cell_mimo.b_x, PR, HC),
            (&w.cell_mimo.w_lam, &mut b.cell_mimo.b_lam, N_STATE, HC),
            (&w.cell_mimo.w_beta, &mut b.cell_mimo.b_beta, RANK, HC),
        ]
    }

    pub fn mut_slices(&mut self) -> Vec<&mut [f32]> {
        vec![
            &mut self.b_head, &mut self.b_run_head,
            &mut self.b_c_msg2, &mut self.b_c_msg0,
            &mut self.b_r_msg2, &mut self.b_r_msg0, &mut self.b_r2c,
            &mut self.run_mimo.b_mlp2, &mut self.run_mimo.b_mlp0, &mut self.run_mimo.b_out,
            &mut self.run_mimo.b_c, &mut self.run_mimo.b_b, &mut self.run_mimo.b_x,
            &mut self.run_mimo.b_lam, &mut self.run_mimo.b_beta,
            &mut self.cell_mimo.b_mlp2, &mut self.cell_mimo.b_mlp0, &mut self.cell_mimo.b_out,
            &mut self.cell_mimo.b_c, &mut self.cell_mimo.b_b, &mut self.cell_mimo.b_x,
            &mut self.cell_mimo.b_lam, &mut self.cell_mimo.b_beta,
        ]
    }

    pub fn ref_slices(&self) -> Vec<&[f32]> {
        vec![
            &self.b_head, &self.b_run_head,
            &self.b_c_msg2, &self.b_c_msg0,
            &self.b_r_msg2, &self.b_r_msg0, &self.b_r2c,
            &self.run_mimo.b_mlp2, &self.run_mimo.b_mlp0, &self.run_mimo.b_out,
            &self.run_mimo.b_c, &self.run_mimo.b_b, &self.run_mimo.b_x,
            &self.run_mimo.b_lam, &self.run_mimo.b_beta,
            &self.cell_mimo.b_mlp2, &self.cell_mimo.b_mlp0, &self.cell_mimo.b_out,
            &self.cell_mimo.b_c, &self.cell_mimo.b_b, &self.cell_mimo.b_x,
            &self.cell_mimo.b_lam, &self.cell_mimo.b_beta,
        ]
    }

    /// Purely local Hebbian Weight Mirroring (Akrout et al., 2019) — ZERO weight transport!
    /// Parallelized across all 23 KP matrices via `std::thread::scope`.
    pub fn weight_mirror_step(
        w: &TrainableWeights,
        b: &mut KpTwins,
        rng: &mut TrainRng,
        n_noise: usize,
        eta: f32,
    ) {
        let inv_n = 1.0 / (n_noise as f32);
        let one_m = 1.0 - eta;
        let pairs = Self::pairs(w, b);
        let seeds: Vec<u64> = (0..pairs.len()).map(|_| rng.next_u64()).collect();
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::thread::scope(|s| {
                for ((wm, bm, out_d, in_d), sd) in pairs.into_iter().zip(seeds.into_iter()) {
                    s.spawn(move || {
                        let mut lrng = TrainRng::new(sd);
                        let mut est = vec![0.0f32; out_d * in_d];
                        let mut xi = vec![0.0f32; in_d];
                        let mut y = vec![0.0f32; out_d];
                        for _ in 0..n_noise {
                            for v in &mut xi {
                                *v = lrng.randn();
                            }
                            linear_vec(&xi, wm, None, &mut y);
                            accum_outer(&mut est, &y, &xi);
                        }
                        for i in 0..bm.len() {
                            bm[i] = one_m * bm[i] + (eta * inv_n) * est[i];
                        }
                    });
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            for ((wm, bm, out_d, in_d), sd) in pairs.into_iter().zip(seeds.into_iter()) {
                let mut lrng = TrainRng::new(sd);
                let mut est = vec![0.0f32; out_d * in_d];
                let mut xi = vec![0.0f32; in_d];
                let mut y = vec![0.0f32; out_d];
                for _ in 0..n_noise {
                    for v in &mut xi {
                        *v = lrng.randn();
                    }
                    linear_vec(&xi, wm, None, &mut y);
                    accum_outer(&mut est, &y, &xi);
                }
                for i in 0..bm.len() {
                    bm[i] = one_m * bm[i] + (eta * inv_n) * est[i];
                }
            }
        }
    }

    pub fn alignment_cosine(w: &TrainableWeights, b: &KpTwins) -> f32 {
        let mut sum_c = 0.0f64;
        let mut cnt = 0usize;
        let mut acc = |wm: &[f32], bm: &[f32]| {
            let mut d = 0.0f64;
            let mut nw = 0.0f64;
            let mut nb = 0.0f64;
            for i in 0..wm.len() {
                let a = wm[i] as f64;
                let c = bm[i] as f64;
                d += a * c;
                nw += a * a;
                nb += c * c;
            }
            sum_c += d / ((nw.sqrt() * nb.sqrt()) + 1e-12);
            cnt += 1;
        };
        acc(&w.head_w, &b.b_head);
        acc(&w.run_head_w, &b.b_run_head);
        acc(&w.cell_msg2_w, &b.b_c_msg2);
        acc(&w.cell_msg0_w, &b.b_c_msg0);
        acc(&w.run_msg2_w, &b.b_r_msg2);
        acc(&w.run_msg0_w, &b.b_r_msg0);
        acc(&w.w_r2c, &b.b_r2c);
        acc(&w.run_mimo.mlp2_w, &b.run_mimo.b_mlp2);
        acc(&w.run_mimo.mlp0_w, &b.run_mimo.b_mlp0);
        acc(&w.run_mimo.w_out, &b.run_mimo.b_out);
        acc(&w.run_mimo.w_c, &b.run_mimo.b_c);
        acc(&w.run_mimo.w_b, &b.run_mimo.b_b);
        acc(&w.run_mimo.w_x, &b.run_mimo.b_x);
        acc(&w.run_mimo.w_lam, &b.run_mimo.b_lam);
        acc(&w.run_mimo.w_beta, &b.run_mimo.b_beta);
        acc(&w.cell_mimo.mlp2_w, &b.cell_mimo.b_mlp2);
        acc(&w.cell_mimo.mlp0_w, &b.cell_mimo.b_mlp0);
        acc(&w.cell_mimo.w_out, &b.cell_mimo.b_out);
        acc(&w.cell_mimo.w_c, &b.cell_mimo.b_c);
        acc(&w.cell_mimo.w_b, &b.cell_mimo.b_b);
        acc(&w.cell_mimo.w_x, &b.cell_mimo.b_x);
        acc(&w.cell_mimo.w_lam, &b.cell_mimo.b_lam);
        acc(&w.cell_mimo.w_beta, &b.cell_mimo.b_beta);
        (sum_c / (cnt as f64)) as f32
    }
}

// =====================================================================
// DeltaNet Node Forward-with-Traces & Local KP Update (Exact e-prop!)
// =====================================================================
struct DeltaNetNodeCache {
    x_norm: Vec<f32>,    // H
    u_unit: Vec<f32>,    // H
    u_inv: f32,
    c_t: [f32; NR],
    b_t: [f32; NR],
    b_inv: [f32; RANK],
    sig_beta: [f32; RANK],
    beta_tilde: [f32; RANK],
    b_sc: [f32; NR],
    h_tilde: [f32; NP],
    dx: [f32; PR],
    h_new: [f32; NP],
    y_flat: [f32; PR],
    y_norm: Vec<f32>,    // H
    y_unit: Vec<f32>,    // H
    y_inv: f32,
    pre_mlp_h: Vec<f32>, // 2H
    mlp_h: Vec<f32>,     // 2H
}

fn deltanet_forward_node_traces(
    w: &DeltaNetTrainWeights,
    u_in: &[f32],
    h_state: &mut [f32; NP],
    e_x: &mut [f32], // len = N_STATE * RANK * H
    bbar: &mut [f32; NP],
    z_out: &mut [f32],
) -> DeltaNetNodeCache {
    let h = w.h;
    let mut x_norm = vec![0.0f32; h];
    let mut u_unit = vec![0.0f32; h];
    let u_inv = rmsnorm_parts(u_in, &w.norm, &mut x_norm, &mut u_unit);

    let mut b_raw = [0.0f32; NR];
    let mut c_t = [0.0f32; NR];
    let mut x_t = [0.0f32; PR];
    let mut lam_raw = [0.0f32; N_STATE];
    let mut beta_raw = [0.0f32; RANK];
    linear_vec(&x_norm, &w.w_b, None, &mut b_raw);
    linear_vec(&x_norm, &w.w_c, None, &mut c_t);
    linear_vec(&x_norm, &w.w_x, None, &mut x_t);
    linear_vec(&x_norm, &w.w_lam, Some(&w.b_lam), &mut lam_raw);
    linear_vec(&x_norm, &w.w_beta, Some(&w.b_beta), &mut beta_raw);

    let mut lam_n = [0.0f32; N_STATE];
    for n in 0..N_STATE {
        lam_n[n] = sigmoid(lam_raw[n]);
    }

    let mut b_t = [0.0f32; NR];
    let mut b_inv = [0.0f32; RANK];
    for r in 0..RANK {
        let mut sq = 0.0f32;
        for n in 0..N_STATE {
            let v = b_raw[n * RANK + r];
            sq += v * v;
        }
        let inv = 1.0 / (sq + KEY_EPS).sqrt();
        b_inv[r] = inv;
        for n in 0..N_STATE {
            b_t[n * RANK + r] = b_raw[n * RANK + r] * inv;
        }
    }

    let mut sig_beta = [0.0f32; RANK];
    let mut beta_tilde = [0.0f32; RANK];
    for r in 0..RANK {
        sig_beta[r] = sigmoid(beta_raw[r]);
        beta_tilde[r] = (w.beta_max / (RANK as f32)) * sig_beta[r];
    }

    let mut b_sc = [0.0f32; NR];
    for n in 0..N_STATE {
        for r in 0..RANK {
            b_sc[n * RANK + r] = b_t[n * RANK + r] * beta_tilde[r];
        }
    }

    let h_prev = *h_state;
    let mut h_tilde = [0.0f32; NP];
    for n in 0..N_STATE {
        let lam = lam_n[n];
        let base = n * P_HEAD;
        for p in 0..P_HEAD {
            h_tilde[base + p] = lam * h_prev[base + p];
        }
    }

    let mut dx = [0.0f32; PR];
    for p in 0..P_HEAD {
        for r in 0..RANK {
            let mut s = 0.0f32;
            for n in 0..N_STATE {
                s += h_tilde[n * P_HEAD + p] * b_t[n * RANK + r];
            }
            dx[p * RANK + r] = x_t[p * RANK + r] - s;
        }
    }

    for n in 0..N_STATE {
        let b0 = b_sc[n * RANK];
        let b1 = b_sc[n * RANK + 1];
        let base = n * P_HEAD;
        for p in 0..P_HEAD {
            h_state[base + p] = h_tilde[base + p] + b0 * dx[p * RANK] + b1 * dx[p * RANK + 1];
        }
    }
    let h_new = *h_state;

    // Exact forward e-prop eligibility trace through rank-R Householder transition T_t:
    //   e_dec = lam_n * e_X
    //   proj[r', r, h] = sum_n B_t[n, r'] * e_dec[n, r, h]
    //   e_X_new[n, r, h] = e_dec[n, r, h] - sum_{r'} B_sc[n, r'] * proj[r', r, h] + B_sc[n, r] * x_norm[h]
    let rh = RANK * h;
    for n in 0..N_STATE {
        let lam = lam_n[n];
        let row = &mut e_x[n * rh..(n + 1) * rh];
        for v in row.iter_mut() {
            *v *= lam;
        }
    }
    let mut proj0 = vec![0.0f32; rh];
    let mut proj1 = vec![0.0f32; rh];
    for n in 0..N_STATE {
        let bt0 = b_t[n * RANK];
        let bt1 = b_t[n * RANK + 1];
        let row = &e_x[n * rh..(n + 1) * rh];
        for j in 0..rh {
            proj0[j] += bt0 * row[j];
            proj1[j] += bt1 * row[j];
        }
    }
    for n in 0..N_STATE {
        let bs0 = b_sc[n * RANK];
        let bs1 = b_sc[n * RANK + 1];
        let row = &mut e_x[n * rh..(n + 1) * rh];
        // r = 0 slice: [0..h], r = 1 slice: [h..2h]
        for hi in 0..h {
            row[hi] = row[hi] - bs0 * proj0[hi] - bs1 * proj1[hi] + bs0 * x_norm[hi];
            row[h + hi] =
                row[h + hi] - bs0 * proj0[h + hi] - bs1 * proj1[h + hi] + bs1 * x_norm[hi];
        }
    }

    // Chrono decay forward trace
    for n in 0..N_STATE {
        let lam = lam_n[n];
        let dl = lam * (1.0 - lam);
        let base = n * P_HEAD;
        for p in 0..P_HEAD {
            bbar[base + p] = lam * bbar[base + p] + dl * h_prev[base + p];
        }
    }

    // Readout + FFN
    let mut y_flat = [0.0f32; PR];
    for p in 0..P_HEAD {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for n in 0..N_STATE {
            let hv = h_new[n * P_HEAD + p];
            s0 += hv * c_t[n * RANK];
            s1 += hv * c_t[n * RANK + 1];
        }
        y_flat[p * RANK] = s0;
        y_flat[p * RANK + 1] = s1;
    }

    let mut y_out = vec![0.0f32; h];
    linear_vec(&y_flat, &w.w_out, None, &mut y_out);
    let mut y = vec![0.0f32; h];
    for i in 0..h {
        y[i] = u_in[i] + y_out[i];
    }

    let mut y_norm = vec![0.0f32; h];
    let mut y_unit = vec![0.0f32; h];
    let y_inv = rmsnorm_parts(&y, &w.norm_ly2, &mut y_norm, &mut y_unit);

    let mut pre_mlp_h = vec![0.0f32; h * 2];
    linear_vec(&y_norm, &w.mlp0_w, Some(&w.mlp0_b), &mut pre_mlp_h);
    let mut mlp_h = vec![0.0f32; h * 2];
    for i in 0..h * 2 {
        mlp_h[i] = silu(pre_mlp_h[i]);
    }

    let mut mlp_out = vec![0.0f32; h];
    linear_vec(&mlp_h, &w.mlp2_w, Some(&w.mlp2_b), &mut mlp_out);
    for i in 0..h {
        z_out[i] = y[i] + mlp_out[i];
    }

    DeltaNetNodeCache {
        x_norm, u_unit, u_inv, c_t, b_t, b_inv, sig_beta, beta_tilde, b_sc,
        h_tilde, dx, h_new, y_flat, y_norm, y_unit, y_inv, pre_mlp_h, mlp_h,
    }
}

fn deltanet_local_kp_node(
    w: &DeltaNetTrainWeights,
    kp: &DeltaNetKpTwins,
    gw: &mut DeltaNetTrainWeights,
    gb: &mut DeltaNetKpTwins,
    l_z: &[f32],
    e_x: &[f32],
    bbar: &[f32; NP],
    c: &DeltaNetNodeCache,
    l_u_out: &mut [f32],
) {
    let h = w.h;

    // 1. FFN MLP (KP twins B_mlp2 & B_mlp0 + local norm_ly2)
    accum_outer(&mut gw.mlp2_w, l_z, &c.mlp_h);
    accum_bias(&mut gw.mlp2_b, l_z);
    accum_outer(&mut gb.b_mlp2, l_z, &c.mlp_h);

    let mut l_mlp_h = vec![0.0f32; h * 2];
    linear_t(l_z, &kp.b_mlp2, &mut l_mlp_h);
    for i in 0..h * 2 {
        l_mlp_h[i] *= silu_deriv(c.pre_mlp_h[i]);
    }

    accum_outer(&mut gw.mlp0_w, &l_mlp_h, &c.y_norm);
    accum_bias(&mut gw.mlp0_b, &l_mlp_h);
    accum_outer(&mut gb.b_mlp0, &l_mlp_h, &c.y_norm);

    let mut l_y_norm = vec![0.0f32; h];
    linear_t(&l_mlp_h, &kp.b_mlp0, &mut l_y_norm);
    let mut l_y_branch = vec![0.0f32; h];
    rmsnorm_local(&l_y_norm, &c.y_unit, c.y_inv, &w.norm_ly2, &mut l_y_branch, &mut gw.norm_ly2);
    let mut l_y = vec![0.0f32; h];
    for i in 0..h {
        l_y[i] = l_z[i] + l_y_branch[i];
    }

    // 2. MIMO Readout & 2D Matrix Memory
    accum_outer(&mut gw.w_out, &l_y, &c.y_flat);
    accum_outer(&mut gb.b_out, &l_y, &c.y_flat);

    let mut l_y_pr = [0.0f32; PR];
    linear_t(&l_y, &kp.b_out, &mut l_y_pr);

    // L_C[n, r] = sum_p H_new[n, p] * L_Y[p, r]
    let mut l_c = [0.0f32; NR];
    for n in 0..N_STATE {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for p in 0..P_HEAD {
            let hv = c.h_new[n * P_HEAD + p];
            s0 += hv * l_y_pr[p * RANK];
            s1 += hv * l_y_pr[p * RANK + 1];
        }
        l_c[n * RANK] = s0;
        l_c[n * RANK + 1] = s1;
    }

    // L_H[n, p] = sum_r C_t[n, r] * L_Y[p, r]
    let mut l_h = [0.0f32; NP];
    for n in 0..N_STATE {
        let c0 = c.c_t[n * RANK];
        let c1 = c.c_t[n * RANK + 1];
        for p in 0..P_HEAD {
            l_h[n * P_HEAD + p] = c0 * l_y_pr[p * RANK] + c1 * l_y_pr[p * RANK + 1];
        }
    }

    accum_outer(&mut gw.w_c, &l_c, &c.x_norm);
    accum_outer(&mut gb.b_c, &l_c, &c.x_norm);

    // W_X via exact forward e-prop eligibility trace e_X:
    //   d_X[(p, r), hi] += sum_n L_H[n, p] * e_X[n, r, hi]
    let rh = RANK * h;
    for p in 0..P_HEAD {
        let (dst_r0, dst_r1) = gw.w_x[(p * RANK) * h..(p * RANK + 2) * h].split_at_mut(h);
        let (b_r0, b_r1) = gb.b_x[(p * RANK) * h..(p * RANK + 2) * h].split_at_mut(h);
        for n in 0..N_STATE {
            let lhv = l_h[n * P_HEAD + p];
            let erow = &e_x[n * rh..(n + 1) * rh];
            for hi in 0..h {
                let g0 = lhv * erow[hi];
                let g1 = lhv * erow[h + hi];
                dst_r0[hi] += g0;
                b_r0[hi] += g0;
                dst_r1[hi] += g1;
                b_r1[hi] += g1;
            }
        }
    }

    // Exact local sensitivities through DeltaNet write
    let mut l_dx = [0.0f32; PR];
    for p in 0..P_HEAD {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for n in 0..N_STATE {
            let lhv = l_h[n * P_HEAD + p];
            s0 += lhv * c.b_sc[n * RANK];
            s1 += lhv * c.b_sc[n * RANK + 1];
        }
        l_dx[p * RANK] = s0;
        l_dx[p * RANK + 1] = s1;
    }

    let mut l_h_tilde = [0.0f32; NP];
    for n in 0..N_STATE {
        let bt0 = c.b_t[n * RANK];
        let bt1 = c.b_t[n * RANK + 1];
        for p in 0..P_HEAD {
            l_h_tilde[n * P_HEAD + p] =
                l_h[n * P_HEAD + p] - (bt0 * l_dx[p * RANK] + bt1 * l_dx[p * RANK + 1]);
        }
    }

    let mut l_b_sc = [0.0f32; NR];
    for n in 0..N_STATE {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for p in 0..P_HEAD {
            let lhv = l_h[n * P_HEAD + p];
            s0 += lhv * c.dx[p * RANK];
            s1 += lhv * c.dx[p * RANK + 1];
        }
        l_b_sc[n * RANK] = s0;
        l_b_sc[n * RANK + 1] = s1;
    }

    let mut l_beta = [0.0f32; RANK];
    for r in 0..RANK {
        let mut s = 0.0f32;
        for n in 0..N_STATE {
            s += l_b_sc[n * RANK + r] * c.b_t[n * RANK + r];
        }
        l_beta[r] = s * ((w.beta_max / (RANK as f32)) * c.sig_beta[r] * (1.0 - c.sig_beta[r]));
    }

    // L_B_unit = L_B_sc * beta_tilde - H_tilde @ L_dX
    let mut l_b_unit = [0.0f32; NR];
    for n in 0..N_STATE {
        let mut hdx0 = 0.0f32;
        let mut hdx1 = 0.0f32;
        for p in 0..P_HEAD {
            let htv = c.h_tilde[n * P_HEAD + p];
            hdx0 += htv * l_dx[p * RANK];
            hdx1 += htv * l_dx[p * RANK + 1];
        }
        l_b_unit[n * RANK] = l_b_sc[n * RANK] * c.beta_tilde[0] - hdx0;
        l_b_unit[n * RANK + 1] = l_b_sc[n * RANK + 1] * c.beta_tilde[1] - hdx1;
    }

    // Exact L2-norm local gradient
    let mut l_b_raw = [0.0f32; NR];
    for r in 0..RANK {
        let mut proj = 0.0f32;
        for n in 0..N_STATE {
            proj += l_b_unit[n * RANK + r] * c.b_t[n * RANK + r];
        }
        let inv = c.b_inv[r];
        for n in 0..N_STATE {
            l_b_raw[n * RANK + r] = inv * (l_b_unit[n * RANK + r] - c.b_t[n * RANK + r] * proj);
        }
    }

    let mut l_lam = [0.0f32; N_STATE];
    for n in 0..N_STATE {
        let mut s = 0.0f32;
        for p in 0..P_HEAD {
            s += l_h_tilde[n * P_HEAD + p] * bbar[n * P_HEAD + p];
        }
        l_lam[n] = s;
    }

    accum_outer(&mut gw.w_b, &l_b_raw, &c.x_norm);
    accum_outer(&mut gb.b_b, &l_b_raw, &c.x_norm);

    accum_outer(&mut gw.w_beta, &l_beta, &c.x_norm);
    accum_bias(&mut gw.b_beta, &l_beta);
    accum_outer(&mut gb.b_beta, &l_beta, &c.x_norm);

    accum_outer(&mut gw.w_lam, &l_lam, &c.x_norm);
    accum_bias(&mut gw.b_lam, &l_lam);
    accum_outer(&mut gb.b_lam, &l_lam, &c.x_norm);

    let mut l_xn = vec![0.0f32; h];
    add_linear_t(&l_c, &kp.b_c, &mut l_xn);
    add_linear_t(&l_b_raw, &kp.b_b, &mut l_xn);
    add_linear_t(&l_dx, &kp.b_x, &mut l_xn);
    add_linear_t(&l_lam, &kp.b_lam, &mut l_xn);
    add_linear_t(&l_beta, &kp.b_beta, &mut l_xn);

    let mut l_u_branch = vec![0.0f32; h];
    rmsnorm_local(&l_xn, &c.u_unit, c.u_inv, &w.norm, &mut l_u_branch, &mut gw.norm);
    for i in 0..h {
        l_u_out[i] = l_y[i] + l_u_branch[i];
    }
}

// =====================================================================
// Full Board Zero-Backprop Forward + Local e-prop Update (Exact Match!)
// =====================================================================
pub fn accum_board_eprop_grads(
    w: &TrainableWeights,
    kp: &KpTwins,
    b: &Board,
    tables: &PartitionTables,
    num_steps: usize,
    recycle_steps: usize,
    label_smoothing: f32,
    run_loss_weight: f32,
    gw: &mut TrainableWeights,
    gb: &mut KpTwins,
) -> (f32, f32) {
    let m = b.m;
    let nr = b.r;
    let fixed = vec![0u8; m];
    let cleg = compute_dynamic_legal(b, &fixed, tables);

    // Precompute run membership lists & ground-truth 9-bit run solution set
    let mut run_cells: Vec<Vec<usize>> = vec![Vec::new(); nr];
    let mut run_sol_set = vec![[0.0f32; 9]; nr];
    for ci in 0..m {
        let d = (b.sol[ci].clamp(1, 9) - 1) as usize;
        run_cells[b.h_run[ci]].push(ci);
        run_cells[b.v_run[ci]].push(ci);
        run_sol_set[b.h_run[ci]][d] = 1.0;
        run_sol_set[b.v_run[ci]][d] = 1.0;
    }

    // Static embeddings + raw scalar inputs (cached for local embedding updates)
    let mut x_run = vec![[0.0f32; HR]; nr];
    let mut run_sc_in = vec![[0.0f32; 12]; nr];
    let mut rleg = vec![[0.0f32; 9]; nr];
    let mut rset_probs = vec![[0.0f32; 9]; nr];
    for r in 0..nr {
        let t = b.rt[r].min(45);
        let l = b.rl[r].min(9);
        let lf = l.max(1) as f32;
        let rl_arr = tables.union_float[l][t];
        rleg[r] = rl_arr;
        let mut sc = [0.0f32; 12];
        sc[0] = (t as f32) / 45.0;
        sc[1] = (l as f32) / 9.0;
        sc[2] = (t as f32) / (9.0 * lf);
        sc[3..12].copy_from_slice(&rl_arr);
        run_sc_in[r] = sc;

        let mut sp = [0.0f32; HR];
        linear_vec(&sc, &w.run_scalar_w, Some(&w.run_scalar_b), &mut sp);
        let te = &w.run_target_emb[t * HR..(t + 1) * HR];
        let le = &w.run_len_emb[l * HR..(l + 1) * HR];
        for i in 0..HR {
            x_run[r][i] = te[i] + le[i] + sp[i];
        }
        let rsum: f32 = rl_arr.iter().sum::<f32>().max(1.0);
        let ratio = (lf / rsum).min(1.0);
        for d in 0..9 {
            rset_probs[r][d] = rl_arr[d] * ratio;
        }
    }

    let mut x_cell = vec![[0.0f32; HC]; m];
    let mut cell_sc_in = vec![[0.0f32; 15]; m];
    let mut probs = vec![[0.0f32; 9]; m];
    for ci in 0..m {
        let hr = b.h_run[ci];
        let vr = b.v_run[ci];
        let cl = cleg[ci];
        let lcnt: f32 = cl.iter().sum();
        let mut sc = [0.0f32; 15];
        sc[0..9].copy_from_slice(&cl);
        sc[9] = (b.rt[hr] as f32) / 45.0;
        sc[10] = (b.rl[hr] as f32) / 9.0;
        sc[11] = (b.rt[vr] as f32) / 45.0;
        sc[12] = (b.rl[vr] as f32) / 9.0;
        sc[13] = lcnt / 9.0;
        sc[14] = if (lcnt - 1.0).abs() < 0.5 { 1.0 } else { 0.0 };
        cell_sc_in[ci] = sc;

        let mut cp = [0.0f32; HC];
        linear_vec(&sc, &w.cell_feat_w, Some(&w.cell_feat_b), &mut cp);
        let de = &w.digit_emb[0..HC]; // blank = 0
        for i in 0..HC {
            x_cell[ci][i] = de[i] + cp[i];
        }
        if lcnt > 0.5 {
            for d in 0..9 {
                probs[ci][d] = cl[d] / lcnt;
            }
        } else {
            probs[ci] = [1.0 / 9.0; 9];
        }
    }

    let mut z_r = x_run.clone();
    let mut z_c = x_cell.clone();
    let mut h_r = vec![[0.0f32; NP]; nr];
    let mut h_c = vec![[0.0f32; NP]; m];
    let mut e_x_r = vec![vec![0.0f32; N_STATE * RANK * HR]; nr];
    let mut e_x_c = vec![vec![0.0f32; N_STATE * RANK * HC]; m];
    let mut bbar_r = vec![[0.0f32; NP]; nr];
    let mut bbar_c = vec![[0.0f32; NP]; m];
    let mut nu_r = vec![0.0f32; nr];

    // Precompute smoothed targets & normalizers
    let mut y_target = vec![[label_smoothing / 9.0; 9]; m];
    for ci in 0..m {
        let d = (b.sol[ci].clamp(1, 9) - 1) as usize;
        y_target[ci][d] += 1.0 - label_smoothing;
    }
    let mut r_target = vec![[0.0f32; 9]; nr];
    for r in 0..nr {
        for d in 0..9 {
            r_target[r][d] = run_sol_set[r][d] * (1.0 - label_smoothing) + 0.5 * label_smoothing;
        }
    }

    let cell_denom = (m as f32).max(1.0);
    let run_denom = ((nr * 9) as f32).max(1.0);
    let weight_sum: f32 = (0..num_steps)
        .map(|k| ((k + 1) as f32) / (num_steps as f32))
        .sum();

    let mut total_c_loss = 0.0f32;
    let mut total_r_loss = 0.0f32;
    let total_iters = recycle_steps + num_steps;

    // Step-scoped working buffers
    let mut z_c_norm = vec![[0.0f32; HC]; m];
    let mut zc_unit_msg = vec![[0.0f32; HC]; m];
    let mut zc_inv_msg = vec![0.0f32; m];

    let mut z_r_norm = vec![[0.0f32; HR]; nr];
    let mut zr_unit_msg = vec![[0.0f32; HR]; nr];
    let mut zr_inv_msg = vec![0.0f32; nr];

    let mut z_r_out_norm = vec![[0.0f32; HR]; nr];
    let mut zr_unit_out = vec![[0.0f32; HR]; nr];
    let mut zr_inv_out = vec![0.0f32; nr];

    let mut z_c_out_norm = vec![[0.0f32; HC]; m];
    let mut zc_unit_out = vec![[0.0f32; HC]; m];
    let mut zc_inv_out = vec![0.0f32; m];

    let mut run_feat_buf = vec![[0.0f32; RUN_MSG_IN]; nr];
    let mut pre_rmsg_h = vec![[0.0f32; HR2]; nr];
    let mut rmsg_h = vec![[0.0f32; HR2]; nr];
    let mut run_logits = vec![[0.0f32; 9]; nr];

    let mut cell_feat_buf = vec![[0.0f32; CELL_MSG_IN]; m];
    let mut pre_cmsg_h = vec![[0.0f32; HC2]; m];
    let mut cmsg_h = vec![[0.0f32; HC2]; m];
    let mut cell_logits = vec![[0.0f32; 9]; m];
    let mut pred_probs = vec![[0.0f32; 9]; m];

    for step_idx in 0..total_iters {
        let is_warmup = step_idx < recycle_steps;

        // 1. Dual Combinatorial + Lagrange signals
        let mut mu = vec![0.0f32; m];
        for ci in 0..m {
            let mut s = 0.0f32;
            for d in 0..9 {
                s += ((d + 1) as f32) * probs[ci][d];
            }
            mu[ci] = s;
        }
        let mut run_occ = vec![[0.0f32; 9]; nr];
        let mut run_sum = vec![0.0f32; nr];
        let mut run_dup = vec![0.0f32; nr];
        let mut run_err = vec![0.0f32; nr];
        let mut run_err_pc = vec![0.0f32; nr];
        let mut run_sat = vec![0.0f32; nr];

        for r in 0..nr {
            let mut occ = [0.0f32; 9];
            let mut sm = 0.0f32;
            for &ci in &run_cells[r] {
                for d in 0..9 {
                    occ[d] += probs[ci][d];
                }
                sm += mu[ci];
            }
            run_occ[r] = occ;
            run_sum[r] = sm;
            let mut dup = 0.0f32;
            for d in 0..9 {
                if occ[d] > 1.0 {
                    dup += occ[d] - 1.0;
                }
            }
            run_dup[r] = dup;
            let raw_e = sm - (b.rt[r] as f32);
            let lf = (b.rl[r].max(1)) as f32;
            run_err[r] = raw_e / 9.0;
            run_err_pc[r] = raw_e / lf;
            nu_r[r] = (0.85 * nu_r[r] + 0.30 * run_err_pc[r]).clamp(-4.0, 4.0);
            run_sat[r] = (-(raw_e.abs() + 2.0 * dup)).exp();
        }

        // 2. Norms & Cell -> Run message
        let mut c2r_cell = vec![[0.0f32; MSG_DIM]; m];
        for ci in 0..m {
            zc_inv_msg[ci] = rmsnorm_parts(
                &z_c[ci], &w.norm_c_msg, &mut z_c_norm[ci], &mut zc_unit_msg[ci],
            );
            linear_vec(&z_c_norm[ci], &w.w_c2r, None, &mut c2r_cell[ci]);
        }

        // 3. Run Factor Update
        let mut r_caches: Vec<DeltaNetNodeCache> = Vec::with_capacity(nr);
        let mut r_msg = vec![[0.0f32; MSG_DIM]; nr];
        for r in 0..nr {
            zr_inv_msg[r] = rmsnorm_parts(
                &z_r[r], &w.norm_r_msg, &mut z_r_norm[r], &mut zr_unit_msg[r],
            );
            let mut m_c2r = [0.0f32; MSG_DIM];
            let inv_l = 1.0 / (b.rl[r].max(1) as f32);
            for &ci in &run_cells[r] {
                for j in 0..MSG_DIM {
                    m_c2r[j] += c2r_cell[ci][j] * inv_l;
                }
            }

            let rf = &mut run_feat_buf[r];
            rf[0..HR].copy_from_slice(&x_run[r]);
            rf[HR..HR * 2].copy_from_slice(&z_r_norm[r]);
            rf[128..160].copy_from_slice(&m_c2r);
            for d in 0..9 {
                rf[160 + d] = run_occ[r][d] / 3.0;
            }
            rf[169..178].copy_from_slice(&rleg[r]);
            rf[178..187].copy_from_slice(&rset_probs[r]);
            rf[187] = run_err[r];
            rf[188] = run_err_pc[r];
            rf[189] = run_dup[r];
            rf[190] = nu_r[r];
            rf[191] = run_sat[r];

            linear_vec(rf, &w.run_msg0_w, Some(&w.run_msg0_b), &mut pre_rmsg_h[r]);
            for i in 0..HR2 {
                rmsg_h[r][i] = silu(pre_rmsg_h[r][i]);
            }
            let mut u_r = [0.0f32; HR];
            linear_vec(&rmsg_h[r], &w.run_msg2_w, Some(&w.run_msg2_b), &mut u_r);
            for i in 0..HR {
                u_r[i] += z_r_norm[r][i];
            }

            let rc = deltanet_forward_node_traces(
                &w.run_mimo, &u_r, &mut h_r[r], &mut e_x_r[r], &mut bbar_r[r], &mut z_r[r],
            );
            r_caches.push(rc);

            zr_inv_out[r] = rmsnorm_parts(
                &z_r[r], &w.norm_r_out, &mut z_r_out_norm[r], &mut zr_unit_out[r],
            );
            linear_vec(&z_r_out_norm[r], &w.run_head_w, Some(&w.run_head_b), &mut run_logits[r]);
            for d in 0..9 {
                rset_probs[r][d] = sigmoid(run_logits[r][d]);
            }
            linear_vec(&z_r_out_norm[r], &w.w_r2c, None, &mut r_msg[r]);
        }

        // 4. Cell Variable Update
        let mut c_caches: Vec<DeltaNetNodeCache> = Vec::with_capacity(m);
        for ci in 0..m {
            let hr = b.h_run[ci];
            let vr = b.v_run[ci];
            let req_h = (b.rt[hr] as f32) - (run_sum[hr] - mu[ci]);
            let req_v = (b.rt[vr] as f32) - (run_sum[vr] - mu[ci]);

            let cf = &mut cell_feat_buf[ci];
            cf[0..HC].copy_from_slice(&x_cell[ci]);
            cf[HC..HC * 2].copy_from_slice(&z_c_norm[ci]);
            cf[256..288].copy_from_slice(&r_msg[hr]);
            cf[288..320].copy_from_slice(&r_msg[vr]);
            for d in 0..9 {
                cf[320 + d] = (run_occ[hr][d] - probs[ci][d]) / 3.0;
                cf[329 + d] = (run_occ[vr][d] - probs[ci][d]) / 3.0;
                let df = (d + 1) as f32;
                let ah = (df - req_h) / 1.5;
                let av = (df - req_v) / 1.5;
                cf[338 + d] = (-0.5 * ah * ah).exp();
                cf[347 + d] = (-0.5 * av * av).exp();
                cf[356 + d] = rset_probs[hr][d];
                cf[365 + d] = rset_probs[vr][d];
                cf[374 + d] = probs[ci][d];
            }
            cf[383] = req_h / 9.0;
            cf[384] = req_v / 9.0;
            cf[385] = nu_r[hr];
            cf[386] = nu_r[vr];
            cf[387] = run_err[hr];
            cf[388] = run_err[vr];
            cf[389] = run_sat[hr];
            cf[390] = run_sat[vr];

            linear_vec(cf, &w.cell_msg0_w, Some(&w.cell_msg0_b), &mut pre_cmsg_h[ci]);
            for i in 0..HC2 {
                cmsg_h[ci][i] = silu(pre_cmsg_h[ci][i]);
            }
            let mut u_c = [0.0f32; HC];
            linear_vec(&cmsg_h[ci], &w.cell_msg2_w, Some(&w.cell_msg2_b), &mut u_c);
            for i in 0..HC {
                u_c[i] += z_c_norm[ci][i];
            }

            let cc = deltanet_forward_node_traces(
                &w.cell_mimo, &u_c, &mut h_c[ci], &mut e_x_c[ci], &mut bbar_c[ci], &mut z_c[ci],
            );
            c_caches.push(cc);

            zc_inv_out[ci] = rmsnorm_parts(
                &z_c[ci], &w.norm_c_out, &mut z_c_out_norm[ci], &mut zc_unit_out[ci],
            );
            linear_vec(&z_c_out_norm[ci], &w.head_w, Some(&w.head_b), &mut cell_logits[ci]);
            softmax9(&cell_logits[ci], &mut pred_probs[ci]);
            probs[ci] = pred_probs[ci];
        }

        if is_warmup {
            continue;
        }

        // =============================================================
        // 100% LOCAL ZERO-BACKPROP UPDATE (KOLEN-POLLACK + E-PROP)
        // =============================================================
        let k = step_idx - recycle_steps;
        let w_k = (((k + 1) as f32) / (num_steps as f32)) / weight_sum;

        let mut l_rmsg = vec![[0.0f32; MSG_DIM]; nr];

        // 1-3. Cell Head -> Cell MIMO -> Cell Message MLP -> Static Cell Embeddings
        let mut c_loss_step = 0.0f32;
        for ci in 0..m {
            // Stable log-softmax CE
            let mx = cell_logits[ci].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + cell_logits[ci].iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
            let mut ce = 0.0f32;
            let mut e_cl = [0.0f32; 9];
            let scale = w_k / cell_denom;
            for d in 0..9 {
                ce -= y_target[ci][d] * (cell_logits[ci][d] - lse);
                e_cl[d] = scale * (pred_probs[ci][d] - y_target[ci][d]);
            }
            c_loss_step += ce;

            accum_outer(&mut gw.head_w, &e_cl, &z_c_out_norm[ci]);
            accum_bias(&mut gw.head_b, &e_cl);
            accum_outer(&mut gb.b_head, &e_cl, &z_c_out_norm[ci]);

            let mut l_zc_out = [0.0f32; HC];
            linear_t(&e_cl, &kp.b_head, &mut l_zc_out);
            let mut l_zc = [0.0f32; HC];
            rmsnorm_local(
                &l_zc_out, &zc_unit_out[ci], zc_inv_out[ci], &w.norm_c_out, &mut l_zc, &mut gw.norm_c_out,
            );

            let mut l_uc = [0.0f32; HC];
            deltanet_local_kp_node(
                &w.cell_mimo, &kp.cell_mimo, &mut gw.cell_mimo, &mut gb.cell_mimo,
                &l_zc, &e_x_c[ci], &bbar_c[ci], &c_caches[ci], &mut l_uc,
            );

            accum_outer(&mut gw.cell_msg2_w, &l_uc, &cmsg_h[ci]);
            accum_bias(&mut gw.cell_msg2_b, &l_uc);
            accum_outer(&mut gb.b_c_msg2, &l_uc, &cmsg_h[ci]);

            let mut l_cmsg_h = [0.0f32; HC2];
            linear_t(&l_uc, &kp.b_c_msg2, &mut l_cmsg_h);
            for i in 0..HC2 {
                l_cmsg_h[i] *= silu_deriv(pre_cmsg_h[ci][i]);
            }

            accum_outer(&mut gw.cell_msg0_w, &l_cmsg_h, &cell_feat_buf[ci]);
            accum_bias(&mut gw.cell_msg0_b, &l_cmsg_h);
            accum_outer(&mut gb.b_c_msg0, &l_cmsg_h, &cell_feat_buf[ci]);

            let mut l_cfeat = [0.0f32; CELL_MSG_IN];
            linear_t(&l_cmsg_h, &kp.b_c_msg0, &mut l_cfeat);

            let l_xcell = &l_cfeat[0..HC];
            let mut l_zc_tot = [0.0f32; HC];
            for i in 0..HC {
                l_zc_tot[i] = l_uc[i] + l_cfeat[HC + i];
            }
            let mut _tmp = [0.0f32; HC];
            rmsnorm_local(
                &l_zc_tot, &zc_unit_msg[ci], zc_inv_msg[ci], &w.norm_c_msg, &mut _tmp, &mut gw.norm_c_msg,
            );

            accum_outer(&mut gw.cell_feat_w, l_xcell, &cell_sc_in[ci]);
            accum_bias(&mut gw.cell_feat_b, l_xcell);
            for i in 0..HC {
                gw.digit_emb[i] += l_xcell[i]; // fixed_digit == 0
            }

            // Scatter 1-hop Cell -> Run KP feedback onto H & V runs
            let hr = b.h_run[ci];
            let vr = b.v_run[ci];
            for j in 0..MSG_DIM {
                l_rmsg[hr][j] += l_cfeat[256 + j];
                l_rmsg[vr][j] += l_cfeat[288 + j];
            }
        }
        total_c_loss += w_k * (c_loss_step / cell_denom);

        // 4-6. Run Head BCE + 1-hop KP Feedback -> Run MIMO -> Run Message MLP -> W_c2r & Static Run Emb
        let mut r_loss_step = 0.0f32;
        let mut l_c2r_cell = vec![[0.0f32; MSG_DIM]; m];
        for r in 0..nr {
            accum_outer(&mut gw.w_r2c, &l_rmsg[r], &z_r_out_norm[r]);
            accum_outer(&mut gb.b_r2c, &l_rmsg[r], &z_r_out_norm[r]);

            let mut l_zr_out = [0.0f32; HR];
            linear_t(&l_rmsg[r], &kp.b_r2c, &mut l_zr_out);

            let mut e_rl = [0.0f32; 9];
            let r_scale = w_k * run_loss_weight / run_denom;
            for d in 0..9 {
                let lg = run_logits[r][d];
                let tgt = r_target[r][d];
                // Stable BCE-with-logits: max(lg, 0) - lg*tgt + ln(1 + exp(-|lg|))
                r_loss_step += lg.max(0.0) - lg * tgt + (1.0 + (-lg.abs()).exp()).ln();
                e_rl[d] = r_scale * (rset_probs[r][d] - tgt);
            }
            if run_loss_weight > 0.0 {
                accum_outer(&mut gw.run_head_w, &e_rl, &z_r_out_norm[r]);
                accum_bias(&mut gw.run_head_b, &e_rl);
                accum_outer(&mut gb.b_run_head, &e_rl, &z_r_out_norm[r]);
                add_linear_t(&e_rl, &kp.b_run_head, &mut l_zr_out);
            }

            let mut l_zr = [0.0f32; HR];
            rmsnorm_local(
                &l_zr_out, &zr_unit_out[r], zr_inv_out[r], &w.norm_r_out, &mut l_zr, &mut gw.norm_r_out,
            );

            let mut l_ur = [0.0f32; HR];
            deltanet_local_kp_node(
                &w.run_mimo, &kp.run_mimo, &mut gw.run_mimo, &mut gb.run_mimo,
                &l_zr, &e_x_r[r], &bbar_r[r], &r_caches[r], &mut l_ur,
            );

            accum_outer(&mut gw.run_msg2_w, &l_ur, &rmsg_h[r]);
            accum_bias(&mut gw.run_msg2_b, &l_ur);
            accum_outer(&mut gb.b_r_msg2, &l_ur, &rmsg_h[r]);

            let mut l_rmsg_h = [0.0f32; HR2];
            linear_t(&l_ur, &kp.b_r_msg2, &mut l_rmsg_h);
            for i in 0..HR2 {
                l_rmsg_h[i] *= silu_deriv(pre_rmsg_h[r][i]);
            }

            accum_outer(&mut gw.run_msg0_w, &l_rmsg_h, &run_feat_buf[r]);
            accum_bias(&mut gw.run_msg0_b, &l_rmsg_h);
            accum_outer(&mut gb.b_r_msg0, &l_rmsg_h, &run_feat_buf[r]);

            let mut l_rfeat = [0.0f32; RUN_MSG_IN];
            linear_t(&l_rmsg_h, &kp.b_r_msg0, &mut l_rfeat);

            let l_xrun = &l_rfeat[0..HR];
            let mut l_zr_tot = [0.0f32; HR];
            for i in 0..HR {
                l_zr_tot[i] = l_ur[i] + l_rfeat[HR + i];
            }
            let mut _tmp = [0.0f32; HR];
            rmsnorm_local(
                &l_zr_tot, &zr_unit_msg[r], zr_inv_msg[r], &w.norm_r_msg, &mut _tmp, &mut gw.norm_r_msg,
            );

            // Transpose incidence scatter to cells for W_c2r
            let inv_l = 1.0 / (b.rl[r].max(1) as f32);
            for &ci in &run_cells[r] {
                for j in 0..MSG_DIM {
                    l_c2r_cell[ci][j] += l_rfeat[128 + j] * inv_l;
                }
            }

            accum_outer(&mut gw.run_scalar_w, l_xrun, &run_sc_in[r]);
            accum_bias(&mut gw.run_scalar_b, l_xrun);
            let t = b.rt[r].min(45);
            let l = b.rl[r].min(9);
            for i in 0..HR {
                gw.run_target_emb[t * HR + i] += l_xrun[i];
                gw.run_len_emb[l * HR + i] += l_xrun[i];
            }
        }
        for ci in 0..m {
            accum_outer(&mut gw.w_c2r, &l_c2r_cell[ci], &z_c_norm[ci]);
        }
        total_r_loss += w_k * (r_loss_step / run_denom);
    }

    (total_c_loss, total_r_loss)
}

// =====================================================================
// Exact 4x Kakuro Symmetry Bijection (Transpose + Digit Complement)
// =====================================================================
pub fn augment_board_4x(b: &Board) -> Vec<Board> {
    let mut out = Vec::with_capacity(4);
    for transpose in [false, true] {
        for comp in [false, true] {
            let (h_run, v_run, gh, gw) = if transpose {
                (b.v_run.clone(), b.h_run.clone(), b.grid_w, b.grid_h)
            } else {
                (b.h_run.clone(), b.v_run.clone(), b.grid_h, b.grid_w)
            };
            let (sol, rt) = if comp {
                let s2: Vec<u8> = b.sol.iter().map(|&d| 10 - d).collect();
                let rt2: Vec<usize> = (0..b.r).map(|r| 10 * b.rl[r] - b.rt[r]).collect();
                (s2, rt2)
            } else {
                (b.sol.clone(), b.rt.clone())
            };
            out.push(Board {
                grid_h: gh,
                grid_w: gw,
                m: b.m,
                r: b.r,
                diff: b.diff.clone(),
                h_run,
                v_run,
                rt,
                rl: b.rl.clone(),
                sol,
            });
        }
    }
    out
}

// =====================================================================
// Live Online Zero-Backprop Complementary Learning Systems Session (v2)
// Matches `model.md` Section 6 (Exp C2 Zero-Forgetting Contract)
// =====================================================================
#[cfg(not(target_arch = "wasm32"))]
pub struct LearnReport {
    pub before_solved: bool,
    pub before_k: usize,
    pub after_solved: bool,
    pub after_k: usize,
    pub cell_loss: f32,
    pub run_loss: f32,
    pub cos_bw: f32,
    pub boards_learned: usize,
    pub total_steps: usize,
    pub replay_size: usize,
    pub user_exp_size: usize,
    pub canary_in: usize,
    pub canary_in_total: usize,
    pub canary_in_base: usize,
    pub canary_ood: usize,
    pub canary_ood_total: usize,
    pub canary_ood_base: usize,
    pub rolled_back: bool,
    pub ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_canary_set(mw: &ModelWeights, boards: &[Board], tables: &PartitionTables) -> usize {
    if boards.is_empty() {
        return 0;
    }
    let results: Vec<usize> = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(boards.len());
        for b in boards {
            hs.push(s.spawn(move || {
                let zf = vec![0u8; b.m];
                let cleg = compute_dynamic_legal(b, &zf, tables);
                let ext = forward_board_ext(mw, b, &zf, &cleg, tables, 48, true);
                if verify_board(&ext.preds, b) { 1 } else { 0 }
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().sum()
}

#[cfg(not(target_arch = "wasm32"))]
pub struct LiveClsTrainer {
    pub weights: TrainableWeights,
    pub anchor: TrainableWeights,
    pub kp: KpTwins,
    pub m_w: TrainableWeights,
    pub v_w: TrainableWeights,
    pub m_b: KpTwins,
    pub v_b: KpTwins,
    pub opt_step: u64,
    pub boards_learned: usize,
    pub replay_base: Vec<Board>,   // frozen diverse 5x5-8x8 Hippocampal Replay
    pub user_exp: Vec<Board>,      // rolling session-learned boards
    pub canary_in: Vec<Board>,     // frozen never-trained-on 6x6-8x8 Canary
    pub canary_ood: Vec<Board>,    // frozen never-trained-on 9x9 OOD Canary
    pub canary_in_base: usize,
    pub canary_ood_base: usize,
    pub canary_in_last: usize,
    pub canary_ood_last: usize,
    pub rng: TrainRng,
    pub last_loss: f32,
    pub last_ms: f64,
    pub last_cos_bw: f32,
}

#[cfg(not(target_arch = "wasm32"))]
impl LiveClsTrainer {
    pub fn init(
        base_ckpt: &str,
        replay_seed: Vec<Board>,
        canary_in: Vec<Board>,
        canary_ood: Vec<Board>,
        tables: &PartitionTables,
    ) -> Self {
        let t0 = Instant::now();
        let weights = TrainableWeights::load(base_ckpt, 1.0);
        let anchor = weights.clone();
        let mut rng = TrainRng::new(20261222);
        let mut kp = KpTwins::new_random(&weights, &mut rng);
        // model.md Sec 6.1: 30 pulses, n_noise=512, eta=0.2 -> cos(B,W) >= 0.985 from step 0!
        for _ in 0..30 {
            KpTwins::weight_mirror_step(&weights, &mut kp, &mut rng, 512, 0.2);
        }
        let cos_bw = KpTwins::alignment_cosine(&weights, &kp);
        let mw0 = weights.to_model_weights();
        let c_in_0 = eval_canary_set(&mw0, &canary_in, tables);
        let c_ood_0 = eval_canary_set(&mw0, &canary_ood, tables);
        let m_w = weights.zeros_like();
        let v_w = weights.zeros_like();
        let m_b = kp.zeros_like();
        let v_b = kp.zeros_like();
        println!(
            "  [LIVE-CLS v2] Ready in {:.0}ms | cos(B,W)={:+.4} | replay={} | Canary In={}/{} OOD={}/{}",
            t0.elapsed().as_secs_f64() * 1000.0,
            cos_bw,
            replay_seed.len(),
            c_in_0, canary_in.len(),
            c_ood_0, canary_ood.len(),
        );
        Self {
            weights,
            anchor,
            kp,
            m_w,
            v_w,
            m_b,
            v_b,
            opt_step: 0,
            boards_learned: 0,
            replay_base: replay_seed,
            user_exp: Vec::new(),
            canary_in,
            canary_ood,
            canary_in_base: c_in_0,
            canary_ood_base: c_ood_0,
            canary_in_last: c_in_0,
            canary_ood_last: c_ood_0,
            rng,
            last_loss: 0.0,
            last_ms: 0.0,
            last_cos_bw: cos_bw,
        }
    }

    pub fn reset(&mut self) -> ModelWeights {
        self.weights = self.anchor.clone();
        self.kp = KpTwins::new_random(&self.weights, &mut self.rng);
        for _ in 0..30 {
            KpTwins::weight_mirror_step(&self.weights, &mut self.kp, &mut self.rng, 512, 0.2);
        }
        self.m_w = self.weights.zeros_like();
        self.v_w = self.weights.zeros_like();
        self.m_b = self.kp.zeros_like();
        self.v_b = self.kp.zeros_like();
        self.opt_step = 0;
        self.boards_learned = 0;
        self.user_exp.clear();
        self.canary_in_last = self.canary_in_base;
        self.canary_ood_last = self.canary_ood_base;
        self.last_loss = 0.0;
        self.last_cos_bw = KpTwins::alignment_cosine(&self.weights, &self.kp);
        self.weights.to_model_weights()
    }

    /// Runs `n_steps` (default 1, hard cap 3) pure-Rust Zero-Backprop Online CLS updates
    /// strictly following `model.md` Section 6 (Exp C2 zero-forgetting contract + Canary guardrail).
    pub fn learn_board(
        &mut self,
        board: &Board,
        tables: &PartitionTables,
        n_steps: usize,
        peak_lr: f32,
    ) -> Result<(LearnReport, ModelWeights), String> {
        if !verify_board(&board.sol, board) {
            return Err("Refused to learn: provided solution violates Kakuro sum/AllDifferent rules.".to_string());
        }
        let t0 = Instant::now();

        // Snapshot pre-step state for auto-rollback Canary guardrail
        let snap_w = self.weights.clone();
        let snap_kp = self.kp.clone();
        let snap_mw = self.m_w.clone();
        let snap_vw = self.v_w.clone();
        let snap_mb = self.m_b.clone();
        let snap_vb = self.v_b.clone();
        let snap_opt = self.opt_step;

        // Measure BEFORE on this board (1-Shot K=64 --early-exit)
        let zf = vec![0u8; board.m];
        let cleg = compute_dynamic_legal(board, &zf, tables);
        let mw_before = self.weights.to_model_weights();
        let ext_before = forward_board_ext(&mw_before, board, &zf, &cleg, tables, 64, true);
        let before_solved = verify_board(&ext_before.preds, board);
        let before_k = ext_before.used;

        let new_syms = augment_board_4x(board);
        let steps_clamped = n_steps.clamp(1, 3);
        let mut last_c = 0.0f32;
        let mut last_r = 0.0f32;

        for _step_i in 0..steps_clamped {
            // Diverse 10-board Online CLS batch (model.md Sec 6.2):
            //   - 1 symmetry of the newest board (10%)
            //   - up to 1 prior distinct session board (10%)
            //   - remaining slots (>= 80%) distinct 5x5-8x8 Hippocampal Replay boards
            let mut owned_batch: Vec<Board> = Vec::with_capacity(10);
            let s0 = self.rng.range(4);
            owned_batch.push(new_syms[s0].clone());

            if !self.user_exp.is_empty() {
                let ui = self.rng.range(self.user_exp.len());
                let usyms = augment_board_4x(&self.user_exp[ui]);
                let pick = self.rng.range(4);
                owned_batch.push(usyms[pick].clone());
            }
            while owned_batch.len() < 10 && !self.replay_base.is_empty() {
                let ri = self.rng.range(self.replay_base.len());
                let rsyms = augment_board_4x(&self.replay_base[ri]);
                let pick = self.rng.range(4);
                owned_batch.push(rsyms[pick].clone());
            }

            // model.md Sec 6.1: deep random recycle in [4..12] keeps K=48-96 fixed point sharp!
            let recycle = 4 + self.rng.range(9);
            let bs = owned_batch.len();
            let w_ref = &self.weights;
            let kp_ref = &self.kp;

            let partials: Vec<(TrainableWeights, KpTwins, f32, f32)> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(bs);
                for b_item in &owned_batch {
                    handles.push(s.spawn(move || {
                        let mut gw = w_ref.zeros_like();
                        let mut gb = kp_ref.zeros_like();
                        let (cl, rl) = accum_board_eprop_grads(
                            w_ref, kp_ref, b_item, tables, 16, recycle, 0.05, 0.4, &mut gw, &mut gb,
                        );
                        (gw, gb, cl, rl)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // Average gradients across diverse batch
            let mut gw_sum = self.weights.zeros_like();
            let mut gb_sum = self.kp.zeros_like();
            let inv_bs = 1.0 / (bs as f32);
            let mut cl_avg = 0.0f32;
            let mut rl_avg = 0.0f32;
            for (gw, gb, cl, rl) in &partials {
                cl_avg += *cl * inv_bs;
                rl_avg += *rl * inv_bs;
                for (dst, src) in gw_sum.mut_slices().into_iter().zip(gw.ref_slices().into_iter()) {
                    for i in 0..dst.len() {
                        dst[i] += src[i] * inv_bs;
                    }
                }
                for (dst, src) in gb_sum.mut_slices().into_iter().zip(gb.ref_slices().into_iter()) {
                    for i in 0..dst.len() {
                        dst[i] += src[i] * inv_bs;
                    }
                }
            }
            last_c = cl_avg;
            last_r = rl_avg;

            // model.md Sec 6.2: Batch-scaled Synaptic L2 Anchor BEFORE clipping (anchor_lambda = 0.05)!
            let anchor_lambda = 0.05f32;
            {
                let mut gws = gw_sum.mut_slices();
                let ws = self.weights.ref_slices();
                let ancs = self.anchor.ref_slices();
                for idx in 0..gws.len() {
                    let g_s = &mut gws[idx];
                    let w_s = ws[idx];
                    let a_s = ancs[idx];
                    for i in 0..g_s.len() {
                        g_s[i] += anchor_lambda * (w_s[i] - a_s[i]);
                    }
                }
            }

            // Global gradient norm clip (max_norm = 0.5 matching Exp C2!)
            let mut norm_sq = 0.0f64;
            for s in gw_sum.ref_slices() {
                for &v in s {
                    norm_sq += (v as f64) * (v as f64);
                }
            }
            for s in gb_sum.ref_slices() {
                for &v in s {
                    norm_sq += (v as f64) * (v as f64);
                }
            }
            let gnorm = norm_sq.sqrt() as f32;
            let clip_scale = if gnorm > 0.5 { 0.5 / (gnorm + 1e-6) } else { 1.0 };

            // AdamW with 6-step linear warmup (peak_lr = 4e-5 matching Exp C2!)
            self.opt_step += 1;
            let t_f = self.opt_step as f32;
            let beta1 = 0.9f32;
            let beta2 = 0.999f32;
            let bc1 = 1.0 - beta1.powf(t_f);
            let bc2 = 1.0 - beta2.powf(t_f);
            let step_lr = peak_lr * (t_f / 6.0).min(1.0);
            let kp_wd = 0.01f32;

            {
                let mut ws = self.weights.mut_slices();
                let gws = gw_sum.ref_slices();
                let mut mws = self.m_w.mut_slices();
                let mut vws = self.v_w.mut_slices();
                for idx in 0..ws.len() {
                    let w_s = &mut ws[idx];
                    let g_s = gws[idx];
                    let m_s = &mut mws[idx];
                    let v_s = &mut vws[idx];
                    for i in 0..w_s.len() {
                        let g = g_s[i] * clip_scale;
                        m_s[i] = beta1 * m_s[i] + (1.0 - beta1) * g;
                        v_s[i] = beta2 * v_s[i] + (1.0 - beta2) * g * g;
                        let mh = m_s[i] / bc1;
                        let vh = v_s[i] / bc2;
                        w_s[i] -= step_lr * (mh / (vh.sqrt() + 1e-8));
                    }
                }
            }
            {
                let mut bs_v = self.kp.mut_slices();
                let gbs = gb_sum.ref_slices();
                let mut mbs = self.m_b.mut_slices();
                let mut vbs = self.v_b.mut_slices();
                for idx in 0..bs_v.len() {
                    let b_s = &mut bs_v[idx];
                    let g_s = gbs[idx];
                    let m_s = &mut mbs[idx];
                    let v_s = &mut vbs[idx];
                    for i in 0..b_s.len() {
                        let g = g_s[i] * clip_scale;
                        m_s[i] = beta1 * m_s[i] + (1.0 - beta1) * g;
                        v_s[i] = beta2 * v_s[i] + (1.0 - beta2) * g * g;
                        let mh = m_s[i] / bc1;
                        let vh = v_s[i] / bc2;
                        b_s[i] -= step_lr * (mh / (vh.sqrt() + 1e-8) + kp_wd * b_s[i]);
                    }
                }
            }

            // Periodic purely local Weight Mirroring maintenance (n_noise=256, eta=0.1)
            if self.opt_step % 5 == 0 {
                KpTwins::weight_mirror_step(&self.weights, &mut self.kp, &mut self.rng, 256, 0.1);
            }
        }

        // Held-Out Unseen Canary Validation Gate + Auto-Rollback Guardrail (model.md Sec 6.2)!
        let mut mw_after = self.weights.to_model_weights();
        let c_in_now = eval_canary_set(&mw_after, &self.canary_in, tables);
        let c_ood_now = eval_canary_set(&mw_after, &self.canary_ood, tables);
        let rolled_back = (!self.canary_in.is_empty() && c_in_now < self.canary_in_base)
            || (!self.canary_ood.is_empty() && c_ood_now + 1 < self.canary_ood_base);

        let (final_c_in, final_c_ood) = if rolled_back {
            self.weights = snap_w;
            self.kp = snap_kp;
            self.m_w = snap_mw;
            self.v_w = snap_vw;
            self.m_b = snap_mb;
            self.v_b = snap_vb;
            self.opt_step = snap_opt;
            mw_after = self.weights.to_model_weights();
            (self.canary_in_last, self.canary_ood_last)
        } else {
            self.boards_learned += 1;
            if self.user_exp.len() >= 64 {
                self.user_exp.remove(0);
            }
            self.user_exp.push(board.clone());
            self.canary_in_last = c_in_now;
            self.canary_ood_last = c_ood_now;
            (c_in_now, c_ood_now)
        };

        let cos_bw = KpTwins::alignment_cosine(&self.weights, &self.kp);
        let ext_after = forward_board_ext(&mw_after, board, &zf, &cleg, tables, 64, true);
        let after_solved = verify_board(&ext_after.preds, board);
        let after_k = ext_after.used;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.last_loss = last_c;
        self.last_ms = ms;
        self.last_cos_bw = cos_bw;

        Ok((
            LearnReport {
                before_solved,
                before_k,
                after_solved,
                after_k,
                cell_loss: last_c,
                run_loss: last_r,
                cos_bw,
                boards_learned: self.boards_learned,
                total_steps: self.opt_step as usize,
                replay_size: self.replay_base.len(),
                user_exp_size: self.user_exp.len(),
                canary_in: final_c_in,
                canary_in_total: self.canary_in.len(),
                canary_in_base: self.canary_in_base,
                canary_ood: final_c_ood,
                canary_ood_total: self.canary_ood.len(),
                canary_ood_base: self.canary_ood_base,
                rolled_back,
                ms,
            },
            mw_after,
        ))
    }
}

/// CLI diagnostic `--verify-train`: computes K=1 local gradients with temporary B=W on board[0]
/// and writes them to a `.safetensors` file so Python can verify exact cosine > 0.9999 vs PyTorch!
#[cfg(not(target_arch = "wasm32"))]
pub fn run_verify_train(ckpt: &str, bench: &str, out_grad_path: &str, steps: usize, recycle: usize) {
    let w = TrainableWeights::load(ckpt, 1.0);
    let kp = KpTwins::copy_from_w(&w);
    let boards = super::load_boards(bench);
    let tables = PartitionTables::build();
    let mut gw = w.zeros_like();
    let mut gb = kp.zeros_like();
    let (cl, rl) = accum_board_eprop_grads(&w, &kp, &boards[0], &tables, steps, recycle, 0.05, 0.4, &mut gw, &mut gb);
    let bytes = gw.save_safetensors(out_grad_path).unwrap();
    println!(
        "VERIFY_TRAIN_OK | K={} rec={} | board0 M={} R={} | c_loss={:.6} r_loss={:.6} | saved {} ({} bytes)",
        steps, recycle, boards[0].m, boards[0].r, cl, rl, out_grad_path, bytes
    );
}

// =====================================================================
// H-KAKURO-9: Learning During Inference — Test-Time Synaptic Plasticity
// (TT-eprop: ZERO labels, ZERO MRV, ZERO .backward(), 0.0% forgetting!)
// Matches `model.md` Section 9 bit-for-bit.
// =====================================================================
#[derive(Clone, Copy)]
pub struct TtEpropConfig {
    pub k_base: usize,
    pub r_tta: usize,
    pub k_burst: usize,
    pub eta_fast: f32,
    pub tau: f32,
    pub alpha_sum: f32,
    pub alpha_dup: f32,
    pub alpha_illeg: f32,
    pub alpha_run: f32,
    pub elastic_lam: f32,
    pub reset_between_bursts: bool,
    pub mimo_head_only: bool,
}

impl Default for TtEpropConfig {
    fn default() -> Self {
        Self {
            k_base: 48,
            r_tta: 10,
            k_burst: 8,
            eta_fast: 2e-3,
            tau: 1.5,
            alpha_sum: 1.0,
            alpha_dup: 2.0,
            alpha_illeg: 1.0,
            alpha_run: 0.25,
            elastic_lam: 0.05,
            reset_between_bursts: false,
            mimo_head_only: false,
        }
    }
}

pub struct TtEpropResult {
    pub solved: bool,
    pub preds: Vec<u8>,
    pub total_steps: usize,
    pub bursts_used: usize,
    pub energy_start: f32,
    pub energy_end: f32,
}

/// 100% LABEL-FREE, 0.0%-FORGETTING Learning-During-Inference solver (`TT-eprop`).
/// `w_slow` and `kp_slow` are immutable references — Rust guarantees zero slow-weight mutation!
/// `b.sol` is NEVER accessed anywhere inside this function!
pub fn solve_tt_eprop(
    w_slow: &TrainableWeights,
    kp_slow: &KpTwins,
    b: &Board,
    fixed: &[u8],
    tables: &PartitionTables,
    cfg: &TtEpropConfig,
) -> TtEpropResult {
    let m = b.m;
    let nr = b.r;
    let cleg = compute_dynamic_legal(b, fixed, tables);

    // Precompute run membership lists (pure puzzle topology — zero labels!)
    let mut run_cells: Vec<Vec<usize>> = vec![Vec::new(); nr];
    for ci in 0..m {
        run_cells[b.h_run[ci]].push(ci);
        run_cells[b.v_run[ci]].push(ci);
    }

    // Static raw feature vectors (independent of weights)
    let mut run_sc_in = vec![[0.0f32; 12]; nr];
    let mut rleg = vec![[0.0f32; 9]; nr];
    let mut init_rset = vec![[0.0f32; 9]; nr];
    for r in 0..nr {
        let t = b.rt[r].min(45);
        let l = b.rl[r].min(9);
        let lf = l.max(1) as f32;
        let rl_arr = tables.union_float[l][t];
        rleg[r] = rl_arr;
        let mut sc = [0.0f32; 12];
        sc[0] = (t as f32) / 45.0;
        sc[1] = (l as f32) / 9.0;
        sc[2] = (t as f32) / (9.0 * lf);
        sc[3..12].copy_from_slice(&rl_arr);
        run_sc_in[r] = sc;
        let rsum: f32 = rl_arr.iter().sum::<f32>().max(1.0);
        let ratio = (lf / rsum).min(1.0);
        for d in 0..9 {
            init_rset[r][d] = rl_arr[d] * ratio;
        }
    }

    let mut cell_sc_in = vec![[0.0f32; 15]; m];
    let mut init_probs = vec![[0.0f32; 9]; m];
    for ci in 0..m {
        let hr = b.h_run[ci];
        let vr = b.v_run[ci];
        let cl = cleg[ci];
        let lcnt: f32 = cl.iter().sum();
        let mut sc = [0.0f32; 15];
        sc[0..9].copy_from_slice(&cl);
        sc[9] = (b.rt[hr] as f32) / 45.0;
        sc[10] = (b.rl[hr] as f32) / 9.0;
        sc[11] = (b.rt[vr] as f32) / 45.0;
        sc[12] = (b.rl[vr] as f32) / 9.0;
        sc[13] = lcnt / 9.0;
        sc[14] = if (lcnt - 1.0).abs() < 0.5 { 1.0 } else { 0.0 };
        cell_sc_in[ci] = sc;
        if fixed[ci] > 0 {
            init_probs[ci][(fixed[ci] as usize) - 1] = 1.0;
        } else if lcnt > 0.5 {
            for d in 0..9 {
                init_probs[ci][d] = cl[d] / lcnt;
            }
        } else {
            init_probs[ci] = [1.0 / 9.0; 9];
        }
    }

    // Helper to compute static embeddings from current W_fast
    let compute_embeds = |w: &TrainableWeights, x_run: &mut [[f32; HR]], x_cell: &mut [[f32; HC]]| {
        for r in 0..nr {
            let t = b.rt[r].min(45);
            let l = b.rl[r].min(9);
            let mut sp = [0.0f32; HR];
            linear_vec(&run_sc_in[r], &w.run_scalar_w, Some(&w.run_scalar_b), &mut sp);
            let te = &w.run_target_emb[t * HR..(t + 1) * HR];
            let le = &w.run_len_emb[l * HR..(l + 1) * HR];
            for i in 0..HR {
                x_run[r][i] = te[i] + le[i] + sp[i];
            }
        }
        for ci in 0..m {
            let mut cp = [0.0f32; HC];
            linear_vec(&cell_sc_in[ci], &w.cell_feat_w, Some(&w.cell_feat_b), &mut cp);
            let fd = (fixed[ci] as usize).min(9);
            let de = &w.digit_emb[fd * HC..(fd + 1) * HC];
            for i in 0..HC {
                x_cell[ci][i] = de[i] + cp[i];
            }
        }
    };

    // Temporary per-puzzle fast weights W_fast <- W_slow (discarded on return!)
    let mut w_fast = w_slow.clone();
    let mut kp_fast = kp_slow.clone();

    let mut x_run = vec![[0.0f32; HR]; nr];
    let mut x_cell = vec![[0.0f32; HC]; m];
    compute_embeds(&w_fast, &mut x_run, &mut x_cell);

    let mut z_r = x_run.clone();
    let mut z_c = x_cell.clone();
    let mut h_r = vec![[0.0f32; NP]; nr];
    let mut h_c = vec![[0.0f32; NP]; m];
    let mut e_x_r = vec![vec![0.0f32; N_STATE * RANK * HR]; nr];
    let mut e_x_c = vec![vec![0.0f32; N_STATE * RANK * HC]; m];
    let mut bbar_r = vec![[0.0f32; NP]; nr];
    let mut bbar_c = vec![[0.0f32; NP]; m];
    let mut nu_r = vec![0.0f32; nr];
    let mut probs = init_probs.clone();
    let mut rset_probs = init_rset.clone();

    // Reusable step buffers
    let mut z_c_norm = vec![[0.0f32; HC]; m];
    let mut zc_unit_msg = vec![[0.0f32; HC]; m];
    let mut zc_inv_msg = vec![0.0f32; m];
    let mut z_r_norm = vec![[0.0f32; HR]; nr];
    let mut zr_unit_msg = vec![[0.0f32; HR]; nr];
    let mut zr_inv_msg = vec![0.0f32; nr];
    let mut z_r_out_norm = vec![[0.0f32; HR]; nr];
    let mut zr_unit_out = vec![[0.0f32; HR]; nr];
    let mut zr_inv_out = vec![0.0f32; nr];
    let mut z_c_out_norm = vec![[0.0f32; HC]; m];
    let mut zc_unit_out = vec![[0.0f32; HC]; m];
    let mut zc_inv_out = vec![0.0f32; m];
    let mut run_feat_buf = vec![[0.0f32; RUN_MSG_IN]; nr];
    let mut pre_rmsg_h = vec![[0.0f32; HR2]; nr];
    let mut rmsg_h = vec![[0.0f32; HR2]; nr];
    let mut run_logits = vec![[0.0f32; 9]; nr];
    let mut cell_feat_buf = vec![[0.0f32; CELL_MSG_IN]; m];
    let mut pre_cmsg_h = vec![[0.0f32; HC2]; m];
    let mut cmsg_h = vec![[0.0f32; HC2]; m];
    let mut cell_logits = vec![[0.0f32; 9]; m];
    let mut pred_probs = vec![[0.0f32; 9]; m];
    let mut preds = vec![1u8; m];

    let cell_denom = (m as f32).max(1.0);
    let run_denom = ((nr * 9) as f32).max(1.0);

    // Helper macro-style closure via explicit step execution
    let mut run_burst = |w: &TrainableWeights,
                         kp: &KpTwins,
                         n_steps: usize,
                         compute_grads: bool,
                         gw: &mut TrainableWeights,
                         gb: &mut KpTwins,
                         x_run: &[[f32; HR]],
                         x_cell: &[[f32; HC]],
                         z_r: &mut [[f32; HR]],
                         z_c: &mut [[f32; HC]],
                         h_r: &mut [[f32; NP]],
                         h_c: &mut [[f32; NP]],
                         e_x_r: &mut [Vec<f32>],
                         e_x_c: &mut [Vec<f32>],
                         bbar_r: &mut [[f32; NP]],
                         bbar_c: &mut [[f32; NP]],
                         nu_r: &mut [f32],
                         probs: &mut [[f32; 9]],
                         rset_probs: &mut [[f32; 9]]|
     -> (bool, usize, f32) {
        let weight_sum: f32 = (0..n_steps)
            .map(|k| ((k + 1) as f32) / (n_steps as f32))
            .sum();
        let mut last_energy = 0.0f32;

        for k in 0..n_steps {
            // 1. Dual signals
            let mut mu = vec![0.0f32; m];
            for ci in 0..m {
                let mut s = 0.0f32;
                for d in 0..9 {
                    s += ((d + 1) as f32) * probs[ci][d];
                }
                mu[ci] = s;
            }
            let mut run_occ = vec![[0.0f32; 9]; nr];
            let mut run_sum = vec![0.0f32; nr];
            let mut run_dup = vec![0.0f32; nr];
            let mut run_err = vec![0.0f32; nr];
            let mut run_err_pc = vec![0.0f32; nr];
            let mut run_sat = vec![0.0f32; nr];
            for r in 0..nr {
                let mut occ = [0.0f32; 9];
                let mut sm = 0.0f32;
                for &ci in &run_cells[r] {
                    for d in 0..9 {
                        occ[d] += probs[ci][d];
                    }
                    sm += mu[ci];
                }
                run_occ[r] = occ;
                run_sum[r] = sm;
                let mut dup = 0.0f32;
                for d in 0..9 {
                    if occ[d] > 1.0 {
                        dup += occ[d] - 1.0;
                    }
                }
                run_dup[r] = dup;
                let raw_e = sm - (b.rt[r] as f32);
                let lf = (b.rl[r].max(1)) as f32;
                run_err[r] = raw_e / 9.0;
                run_err_pc[r] = raw_e / lf;
                nu_r[r] = (0.85 * nu_r[r] + 0.30 * run_err_pc[r]).clamp(-4.0, 4.0);
                run_sat[r] = (-(raw_e.abs() + 2.0 * dup)).exp();
            }

            // 2. Norms & Cell -> Run message
            let mut c2r_cell = vec![[0.0f32; MSG_DIM]; m];
            for ci in 0..m {
                zc_inv_msg[ci] = rmsnorm_parts(
                    &z_c[ci], &w.norm_c_msg, &mut z_c_norm[ci], &mut zc_unit_msg[ci],
                );
                linear_vec(&z_c_norm[ci], &w.w_c2r, None, &mut c2r_cell[ci]);
            }

            // 3. Run Factor Update
            let mut r_caches: Vec<DeltaNetNodeCache> = Vec::with_capacity(nr);
            let mut r_msg = vec![[0.0f32; MSG_DIM]; nr];
            for r in 0..nr {
                zr_inv_msg[r] = rmsnorm_parts(
                    &z_r[r], &w.norm_r_msg, &mut z_r_norm[r], &mut zr_unit_msg[r],
                );
                let mut m_c2r = [0.0f32; MSG_DIM];
                let inv_l = 1.0 / (b.rl[r].max(1) as f32);
                for &ci in &run_cells[r] {
                    for j in 0..MSG_DIM {
                        m_c2r[j] += c2r_cell[ci][j] * inv_l;
                    }
                }
                let rf = &mut run_feat_buf[r];
                rf[0..HR].copy_from_slice(&x_run[r]);
                rf[HR..HR * 2].copy_from_slice(&z_r_norm[r]);
                rf[128..160].copy_from_slice(&m_c2r);
                for d in 0..9 {
                    rf[160 + d] = run_occ[r][d] / 3.0;
                }
                rf[169..178].copy_from_slice(&rleg[r]);
                rf[178..187].copy_from_slice(&rset_probs[r]);
                rf[187] = run_err[r];
                rf[188] = run_err_pc[r];
                rf[189] = run_dup[r];
                rf[190] = nu_r[r];
                rf[191] = run_sat[r];

                linear_vec(rf, &w.run_msg0_w, Some(&w.run_msg0_b), &mut pre_rmsg_h[r]);
                for i in 0..HR2 {
                    rmsg_h[r][i] = silu(pre_rmsg_h[r][i]);
                }
                let mut u_r = [0.0f32; HR];
                linear_vec(&rmsg_h[r], &w.run_msg2_w, Some(&w.run_msg2_b), &mut u_r);
                for i in 0..HR {
                    u_r[i] += z_r_norm[r][i];
                }
                let rc = deltanet_forward_node_traces(
                    &w.run_mimo, &u_r, &mut h_r[r], &mut e_x_r[r], &mut bbar_r[r], &mut z_r[r],
                );
                r_caches.push(rc);

                zr_inv_out[r] = rmsnorm_parts(
                    &z_r[r], &w.norm_r_out, &mut z_r_out_norm[r], &mut zr_unit_out[r],
                );
                linear_vec(&z_r_out_norm[r], &w.run_head_w, Some(&w.run_head_b), &mut run_logits[r]);
                for d in 0..9 {
                    rset_probs[r][d] = sigmoid(run_logits[r][d]);
                }
                linear_vec(&z_r_out_norm[r], &w.w_r2c, None, &mut r_msg[r]);
            }

            // 4. Cell Variable Update
            let mut c_caches: Vec<DeltaNetNodeCache> = Vec::with_capacity(m);
            for ci in 0..m {
                let hr = b.h_run[ci];
                let vr = b.v_run[ci];
                let req_h = (b.rt[hr] as f32) - (run_sum[hr] - mu[ci]);
                let req_v = (b.rt[vr] as f32) - (run_sum[vr] - mu[ci]);

                let cf = &mut cell_feat_buf[ci];
                cf[0..HC].copy_from_slice(&x_cell[ci]);
                cf[HC..HC * 2].copy_from_slice(&z_c_norm[ci]);
                cf[256..288].copy_from_slice(&r_msg[hr]);
                cf[288..320].copy_from_slice(&r_msg[vr]);
                for d in 0..9 {
                    cf[320 + d] = (run_occ[hr][d] - probs[ci][d]) / 3.0;
                    cf[329 + d] = (run_occ[vr][d] - probs[ci][d]) / 3.0;
                    let df = (d + 1) as f32;
                    let ah = (df - req_h) / 1.5;
                    let av = (df - req_v) / 1.5;
                    cf[338 + d] = (-0.5 * ah * ah).exp();
                    cf[347 + d] = (-0.5 * av * av).exp();
                    cf[356 + d] = rset_probs[hr][d];
                    cf[365 + d] = rset_probs[vr][d];
                    cf[374 + d] = probs[ci][d];
                }
                cf[383] = req_h / 9.0;
                cf[384] = req_v / 9.0;
                cf[385] = nu_r[hr];
                cf[386] = nu_r[vr];
                cf[387] = run_err[hr];
                cf[388] = run_err[vr];
                cf[389] = run_sat[hr];
                cf[390] = run_sat[vr];

                linear_vec(cf, &w.cell_msg0_w, Some(&w.cell_msg0_b), &mut pre_cmsg_h[ci]);
                for i in 0..HC2 {
                    cmsg_h[ci][i] = silu(pre_cmsg_h[ci][i]);
                }
                let mut u_c = [0.0f32; HC];
                linear_vec(&cmsg_h[ci], &w.cell_msg2_w, Some(&w.cell_msg2_b), &mut u_c);
                for i in 0..HC {
                    u_c[i] += z_c_norm[ci][i];
                }
                let cc = deltanet_forward_node_traces(
                    &w.cell_mimo, &u_c, &mut h_c[ci], &mut e_x_c[ci], &mut bbar_c[ci], &mut z_c[ci],
                );
                c_caches.push(cc);

                zc_inv_out[ci] = rmsnorm_parts(
                    &z_c[ci], &w.norm_c_out, &mut z_c_out_norm[ci], &mut zc_unit_out[ci],
                );
                linear_vec(&z_c_out_norm[ci], &w.head_w, Some(&w.head_b), &mut cell_logits[ci]);
                softmax9(&cell_logits[ci], &mut pred_probs[ci]);
                if fixed[ci] > 0 {
                    probs[ci] = [0.0f32; 9];
                    probs[ci][(fixed[ci] as usize) - 1] = 1.0;
                    preds[ci] = fixed[ci];
                } else {
                    probs[ci] = pred_probs[ci];
                    let mut bd = 0usize;
                    for d in 1..9 {
                        if cell_logits[ci][d] > cell_logits[ci][bd] {
                            bd = d;
                        }
                    }
                    preds[ci] = (bd + 1) as u8;
                }
            }

            // Sharp argmax exact rules check (100% label-free Kakuro verifier!)
            if verify_board(&preds, b) {
                return (true, k + 1, 0.0);
            }

            if !compute_grads {
                continue;
            }

            // =================================================================
            // EXACT ANALYTICAL LABEL-FREE UNSUPERVISED KAKURO ENERGY GRADIENT!
            // =================================================================
            let w_k = (((k + 1) as f32) / (n_steps as f32)) / weight_sum;
            let inv_tau = 1.0 / cfg.tau;
            let mut q = vec![[0.0f32; 9]; m];
            let mut mu_q = vec![0.0f32; m];
            for ci in 0..m {
                if fixed[ci] > 0 {
                    let fd = (fixed[ci] as usize) - 1;
                    q[ci][fd] = 1.0;
                    mu_q[ci] = (fd + 1) as f32;
                } else {
                    let mx = cell_logits[ci].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sm = 0.0f32;
                    for d in 0..9 {
                        let e = ((cell_logits[ci][d] - mx) * inv_tau).exp();
                        q[ci][d] = e;
                        sm += e;
                    }
                    let inv_s = 1.0 / sm.max(1e-12);
                    let mut mq = 0.0f32;
                    for d in 0..9 {
                        q[ci][d] *= inv_s;
                        mq += ((d + 1) as f32) * q[ci][d];
                    }
                    mu_q[ci] = mq;
                }
            }

            let mut rocc_q = vec![[0.0f32; 9]; nr];
            let mut g_mu_r = vec![0.0f32; nr];
            let mut g_dup_r = vec![[0.0f32; 9]; nr];
            let mut e_sum_val = 0.0f32;
            let mut e_dup_val = 0.0f32;
            for r in 0..nr {
                let mut rs = 0.0f32;
                for &ci in &run_cells[r] {
                    rs += mu_q[ci];
                    for d in 0..9 {
                        rocc_q[r][d] += q[ci][d];
                    }
                }
                let lf = (b.rl[r].max(1)) as f32;
                let err = rs - (b.rt[r] as f32);
                g_mu_r[r] = err / (lf * lf);
                e_sum_val += 0.5 * (err / lf) * (err / lf);
                for d in 0..9 {
                    let dp = (rocc_q[r][d] - 1.0).max(0.0);
                    g_dup_r[r][d] = dp;
                    e_dup_val += 0.5 * dp * dp;
                }
            }

            let mut e_illeg_val = 0.0f32;
            let mut l_rmsg = vec![[0.0f32; MSG_DIM]; nr];
            let scale_c = w_k / (cfg.tau * cell_denom);

            for ci in 0..m {
                let hr = b.h_run[ci];
                let vr = b.v_run[ci];
                let mut e_cl = [0.0f32; 9];
                if fixed[ci] == 0 {
                    let g_mu_c = g_mu_r[hr] + g_mu_r[vr];
                    let mut g_prob = [0.0f32; 9];
                    let mut g_prob_dot = 0.0f32;
                    for d in 0..9 {
                        let g_dup = g_dup_r[hr][d] + g_dup_r[vr][d];
                        let g_ill = 1.0 - cleg[ci][d];
                        e_illeg_val += g_ill * q[ci][d];
                        let gp = cfg.alpha_dup * g_dup + cfg.alpha_illeg * g_ill;
                        g_prob[d] = gp;
                        g_prob_dot += q[ci][d] * gp;
                    }
                    for d in 0..9 {
                        let df = (d + 1) as f32;
                        e_cl[d] = scale_c
                            * (cfg.alpha_sum * g_mu_c * q[ci][d] * (df - mu_q[ci])
                                + q[ci][d] * (g_prob[d] - g_prob_dot));
                    }
                }

                accum_outer(&mut gw.head_w, &e_cl, &z_c_out_norm[ci]);
                accum_bias(&mut gw.head_b, &e_cl);
                accum_outer(&mut gb.b_head, &e_cl, &z_c_out_norm[ci]);

                let mut l_zc_out = [0.0f32; HC];
                linear_t(&e_cl, &kp.b_head, &mut l_zc_out);
                let mut l_zc = [0.0f32; HC];
                rmsnorm_local(
                    &l_zc_out, &zc_unit_out[ci], zc_inv_out[ci], &w.norm_c_out, &mut l_zc, &mut gw.norm_c_out,
                );

                let mut l_uc = [0.0f32; HC];
                deltanet_local_kp_node(
                    &w.cell_mimo, &kp.cell_mimo, &mut gw.cell_mimo, &mut gb.cell_mimo,
                    &l_zc, &e_x_c[ci], &bbar_c[ci], &c_caches[ci], &mut l_uc,
                );

                accum_outer(&mut gw.cell_msg2_w, &l_uc, &cmsg_h[ci]);
                accum_bias(&mut gw.cell_msg2_b, &l_uc);
                accum_outer(&mut gb.b_c_msg2, &l_uc, &cmsg_h[ci]);

                let mut l_cmsg_h = [0.0f32; HC2];
                linear_t(&l_uc, &kp.b_c_msg2, &mut l_cmsg_h);
                for i in 0..HC2 {
                    l_cmsg_h[i] *= silu_deriv(pre_cmsg_h[ci][i]);
                }

                accum_outer(&mut gw.cell_msg0_w, &l_cmsg_h, &cell_feat_buf[ci]);
                accum_bias(&mut gw.cell_msg0_b, &l_cmsg_h);
                accum_outer(&mut gb.b_c_msg0, &l_cmsg_h, &cell_feat_buf[ci]);

                let mut l_cfeat = [0.0f32; CELL_MSG_IN];
                linear_t(&l_cmsg_h, &kp.b_c_msg0, &mut l_cfeat);

                let l_xcell = &l_cfeat[0..HC];
                let mut l_zc_tot = [0.0f32; HC];
                for i in 0..HC {
                    l_zc_tot[i] = l_uc[i] + l_cfeat[HC + i];
                }
                let mut _tmp = [0.0f32; HC];
                rmsnorm_local(
                    &l_zc_tot, &zc_unit_msg[ci], zc_inv_msg[ci], &w.norm_c_msg, &mut _tmp, &mut gw.norm_c_msg,
                );

                accum_outer(&mut gw.cell_feat_w, l_xcell, &cell_sc_in[ci]);
                accum_bias(&mut gw.cell_feat_b, l_xcell);
                let fd = (fixed[ci] as usize).min(9);
                for i in 0..HC {
                    gw.digit_emb[fd * HC + i] += l_xcell[i];
                }

                for j in 0..MSG_DIM {
                    l_rmsg[hr][j] += l_cfeat[256 + j];
                    l_rmsg[vr][j] += l_cfeat[288 + j];
                }
            }

            last_energy = (e_sum_val + e_dup_val + e_illeg_val) / cell_denom;

            let mut l_c2r_cell = vec![[0.0f32; MSG_DIM]; m];
            for r in 0..nr {
                accum_outer(&mut gw.w_r2c, &l_rmsg[r], &z_r_out_norm[r]);
                accum_outer(&mut gb.b_r2c, &l_rmsg[r], &z_r_out_norm[r]);

                let mut l_zr_out = [0.0f32; HR];
                linear_t(&l_rmsg[r], &kp.b_r2c, &mut l_zr_out);

                if cfg.alpha_run > 0.0 {
                    let lf = (b.rl[r].max(1)) as f32;
                    let rl2 = lf * lf;
                    let r_sum: f32 = rset_probs[r].iter().sum();
                    let r_cnt_err = r_sum - lf;
                    let r_scale = w_k * cfg.alpha_run / run_denom;
                    let mut e_rl = [0.0f32; 9];
                    for d in 0..9 {
                        let rs = rset_probs[r][d];
                        let occ_t = rocc_q[r][d].min(1.0);
                        e_rl[d] = r_scale * ((rs - occ_t) + r_cnt_err / rl2) * rs * (1.0 - rs);
                    }
                    accum_outer(&mut gw.run_head_w, &e_rl, &z_r_out_norm[r]);
                    accum_bias(&mut gw.run_head_b, &e_rl);
                    accum_outer(&mut gb.b_run_head, &e_rl, &z_r_out_norm[r]);
                    add_linear_t(&e_rl, &kp.b_run_head, &mut l_zr_out);
                }

                let mut l_zr = [0.0f32; HR];
                rmsnorm_local(
                    &l_zr_out, &zr_unit_out[r], zr_inv_out[r], &w.norm_r_out, &mut l_zr, &mut gw.norm_r_out,
                );

                let mut l_ur = [0.0f32; HR];
                deltanet_local_kp_node(
                    &w.run_mimo, &kp.run_mimo, &mut gw.run_mimo, &mut gb.run_mimo,
                    &l_zr, &e_x_r[r], &bbar_r[r], &r_caches[r], &mut l_ur,
                );

                accum_outer(&mut gw.run_msg2_w, &l_ur, &rmsg_h[r]);
                accum_bias(&mut gw.run_msg2_b, &l_ur);
                accum_outer(&mut gb.b_r_msg2, &l_ur, &rmsg_h[r]);

                let mut l_rmsg_h = [0.0f32; HR2];
                linear_t(&l_ur, &kp.b_r_msg2, &mut l_rmsg_h);
                for i in 0..HR2 {
                    l_rmsg_h[i] *= silu_deriv(pre_rmsg_h[r][i]);
                }

                accum_outer(&mut gw.run_msg0_w, &l_rmsg_h, &run_feat_buf[r]);
                accum_bias(&mut gw.run_msg0_b, &l_rmsg_h);
                accum_outer(&mut gb.b_r_msg0, &l_rmsg_h, &run_feat_buf[r]);

                let mut l_rfeat = [0.0f32; RUN_MSG_IN];
                linear_t(&l_rmsg_h, &kp.b_r_msg0, &mut l_rfeat);

                let l_xrun = &l_rfeat[0..HR];
                let mut l_zr_tot = [0.0f32; HR];
                for i in 0..HR {
                    l_zr_tot[i] = l_ur[i] + l_rfeat[HR + i];
                }
                let mut _tmp = [0.0f32; HR];
                rmsnorm_local(
                    &l_zr_tot, &zr_unit_msg[r], zr_inv_msg[r], &w.norm_r_msg, &mut _tmp, &mut gw.norm_r_msg,
                );

                let inv_l = 1.0 / (b.rl[r].max(1) as f32);
                for &ci in &run_cells[r] {
                    for j in 0..MSG_DIM {
                        l_c2r_cell[ci][j] += l_rfeat[128 + j] * inv_l;
                    }
                }

                accum_outer(&mut gw.run_scalar_w, l_xrun, &run_sc_in[r]);
                accum_bias(&mut gw.run_scalar_b, l_xrun);
                let t = b.rt[r].min(45);
                let l = b.rl[r].min(9);
                for i in 0..HR {
                    gw.run_target_emb[t * HR + i] += l_xrun[i];
                    gw.run_len_emb[l * HR + i] += l_xrun[i];
                }
            }
            for ci in 0..m {
                accum_outer(&mut gw.w_c2r, &l_c2r_cell[ci], &z_c_norm[ci]);
            }
        }
        (false, n_steps, last_energy)
    };

    let mut gw = w_slow.zeros_like();
    let mut gb = kp_slow.zeros_like();

    // Phase 1: Frozen Base Pass (K_base steps, zero weight updates!)
    let (ok0, uk0, _) = run_burst(
        &w_fast, &kp_fast, cfg.k_base, false, &mut gw, &mut gb,
        &x_run, &x_cell, &mut z_r, &mut z_c, &mut h_r, &mut h_c,
        &mut e_x_r, &mut e_x_c, &mut bbar_r, &mut bbar_c, &mut nu_r, &mut probs, &mut rset_probs,
    );
    if ok0 {
        return TtEpropResult {
            solved: true,
            preds,
            total_steps: uk0,
            bursts_used: 0,
            energy_start: 0.0,
            energy_end: 0.0,
        };
    }

    // Compute-matched Frozen Control (eta_fast <= 0.0)!
    if cfg.eta_fast <= 0.0 {
        let (ok1, uk1, en1) = run_burst(
            &w_fast, &kp_fast, cfg.r_tta * cfg.k_burst, false, &mut gw, &mut gb,
            &x_run, &x_cell, &mut z_r, &mut z_c, &mut h_r, &mut h_c,
            &mut e_x_r, &mut e_x_c, &mut bbar_r, &mut bbar_c, &mut nu_r, &mut probs, &mut rset_probs,
        );
        return TtEpropResult {
            solved: ok1,
            preds,
            total_steps: cfg.k_base + uk1,
            bursts_used: 0,
            energy_start: en1,
            energy_end: en1,
        };
    }

    // Phase 2: Per-Puzzle Fast-Weight Test-Time Plasticity (`TT-eprop`)!
    let mut m_w = w_slow.zeros_like();
    let mut v_w = w_slow.zeros_like();
    let mut m_b = kp_slow.zeros_like();
    let mut v_b = kp_slow.zeros_like();
    let mut total_k = cfg.k_base;
    let mut e_start = -1.0f32;
    let mut e_end = 0.0f32;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;

    for burst in 1..=cfg.r_tta {
        gw = w_slow.zeros_like();
        gb = kp_slow.zeros_like();
        if burst > 1 {
            compute_embeds(&w_fast, &mut x_run, &mut x_cell);
            if cfg.reset_between_bursts {
                z_r = x_run.clone();
                z_c = x_cell.clone();
                for x in &mut h_r { *x = [0.0; NP]; }
                for x in &mut h_c { *x = [0.0; NP]; }
                for x in &mut e_x_r { x.fill(0.0); }
                for x in &mut e_x_c { x.fill(0.0); }
                for x in &mut bbar_r { *x = [0.0; NP]; }
                for x in &mut bbar_c { *x = [0.0; NP]; }
                nu_r.fill(0.0);
                probs = init_probs.clone();
                rset_probs = init_rset.clone();
            }
        }

        let (ok, uk, en) = run_burst(
            &w_fast, &kp_fast, cfg.k_burst, true, &mut gw, &mut gb,
            &x_run, &x_cell, &mut z_r, &mut z_c, &mut h_r, &mut h_c,
            &mut e_x_r, &mut e_x_c, &mut bbar_r, &mut bbar_c, &mut nu_r, &mut probs, &mut rset_probs,
        );
        total_k += uk;
        if e_start < 0.0 {
            e_start = en;
        }
        e_end = en;
        if ok {
            return TtEpropResult {
                solved: true,
                preds,
                total_steps: total_k,
                bursts_used: burst,
                energy_start: e_start,
                energy_end: 0.0,
            };
        }

        // Elastic tether toward W_slow + global grad-norm clip (1.0) + per-puzzle Adam!
        let mut norm_sq = 0.0f64;
        {
            let ws_r = w_fast.ref_slices();
            let bs_r = w_slow.ref_slices();
            let mut gws_m = gw.mut_slices();
            for idx in 0..ws_r.len() {
                if cfg.mimo_head_only && !((idx >= 17 && idx < 33) || idx >= 37) {
                    continue;
                }
                for i in 0..ws_r[idx].len() {
                    gws_m[idx][i] += cfg.elastic_lam * (ws_r[idx][i] - bs_r[idx][i]);
                    let g = gws_m[idx][i] as f64;
                    norm_sq += g * g;
                }
            }
            for s in gb.ref_slices() {
                for &g in s {
                    let gf = g as f64;
                    norm_sq += gf * gf;
                }
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        let clip = if gnorm > 1.0 { 1.0 / (gnorm + 1e-6) } else { 1.0 };
        let bc1 = 1.0 - beta1.powi(burst as i32);
        let bc2 = 1.0 - beta2.powi(burst as i32);

        {
            let mut ws_m = w_fast.mut_slices();
            let gws_r = gw.ref_slices();
            let mut mws_m = m_w.mut_slices();
            let mut vws_m = v_w.mut_slices();
            for idx in 0..ws_m.len() {
                if cfg.mimo_head_only && !((idx >= 17 && idx < 33) || idx >= 37) {
                    continue;
                }
                for i in 0..ws_m[idx].len() {
                    let g = gws_r[idx][i] * clip;
                    mws_m[idx][i] = beta1 * mws_m[idx][i] + (1.0 - beta1) * g;
                    vws_m[idx][i] = beta2 * vws_m[idx][i] + (1.0 - beta2) * g * g;
                    let mh = mws_m[idx][i] / bc1;
                    let vh = vws_m[idx][i] / bc2;
                    ws_m[idx][i] -= cfg.eta_fast * (mh / (vh.sqrt() + 1e-8));
                }
            }
        }
        {
            let mut bs_m = kp_fast.mut_slices();
            let gbs_r = gb.ref_slices();
            let mut mbs_m = m_b.mut_slices();
            let mut vbs_m = v_b.mut_slices();
            for idx in 0..bs_m.len() {
                for i in 0..bs_m[idx].len() {
                    let g = gbs_r[idx][i] * clip;
                    mbs_m[idx][i] = beta1 * mbs_m[idx][i] + (1.0 - beta1) * g;
                    vbs_m[idx][i] = beta2 * vbs_m[idx][i] + (1.0 - beta2) * g * g;
                    let mh = mbs_m[idx][i] / bc1;
                    let vh = vbs_m[idx][i] / bc2;
                    bs_m[idx][i] -= cfg.eta_fast * (mh / (vh.sqrt() + 1e-8));
                }
            }
        }
    }

    TtEpropResult {
        solved: false,
        preds,
        total_steps: total_k,
        bursts_used: cfg.r_tta,
        energy_start: e_start.max(0.0),
        energy_end: e_end,
    }
}

/// Native 8-thread AVX2+FMA scientific audit of `H-KAKURO-9` (`TT-eprop`) against
/// the exact compute-matched frozen baseline (`eta_fast = 0`) on ALL boards of `bench`!
#[cfg(not(target_arch = "wasm32"))]
pub fn run_bench_tt_eprop(ckpt: &str, bench: &str, threads: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let w_slow = TrainableWeights::load(ckpt, 1.0);
    let mut rng = TrainRng::new(20261222);
    let mut kp_slow = KpTwins::new_random(&w_slow, &mut rng);
    for _ in 0..35 {
        KpTwins::weight_mirror_step(&w_slow, &mut kp_slow, &mut rng, 512, 0.2);
    }
    let cos_bw = KpTwins::alignment_cosine(&w_slow, &kp_slow);
    let boards = super::load_boards(bench);
    let tables = PartitionTables::build();
    let n = boards.len();
    let nt = threads.max(1).min(n.max(1));
    println!(
        "=== H-KAKURO-9 RUST AVX2 AUDIT ({} boards, {}T) | Pure Local WM cos(B,W)={:+.4} ===",
        n, nt, cos_bw
    );

    // 1. Identify exact stalled@48 set using frozen W_slow (identical start for every method!)
    let mw_slow = w_slow.to_model_weights();
    let solved48_flags: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let next0 = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..nt {
            let nref = &next0;
            let bref = &boards;
            let tref = &tables;
            let wref = &mw_slow;
            let fref = &solved48_flags;
            s.spawn(move || loop {
                let bi = nref.fetch_add(1, Ordering::Relaxed);
                if bi >= bref.len() { break; }
                let b = &bref[bi];
                let zf = vec![0u8; b.m];
                let cleg = compute_dynamic_legal(b, &zf, tref);
                let ext = forward_board_ext(wref, b, &zf, &cleg, tref, 48, true);
                if verify_board(&ext.preds, b) {
                    fref[bi].store(1, Ordering::Relaxed);
                }
            });
        }
    });
    let mut stalled_idx: Vec<usize> = Vec::new();
    let mut base_solved = 0usize;
    for bi in 0..n {
        if solved48_flags[bi].load(Ordering::Relaxed) == 1 {
            base_solved += 1;
        } else {
            stalled_idx.push(bi);
        }
    }
    println!(
        "Base 1-Shot K=48-EE: {}/{} ({:.1}%) | Stalled@48: {} boards (K_total=48+10x8=128, ZERO LABELS)",
        base_solved, n, 100.0 * (base_solved as f64) / (n as f64), stalled_idx.len()
    );

    let configs: Vec<(&str, TtEpropConfig)> = vec![
        ("Control Frozen K=128 (eta=0)", TtEpropConfig { eta_fast: 0.0, ..Default::default() }),
        ("TT-eprop cont (lr=5e-4, tau=1.5)", TtEpropConfig { eta_fast: 5e-4, tau: 1.5, ..Default::default() }),
        ("TT-eprop cont (lr=2e-3, tau=1.5)", TtEpropConfig { eta_fast: 2e-3, tau: 1.5, ..Default::default() }),
        ("TT-eprop cont (lr=5e-3, tau=2.0)", TtEpropConfig { eta_fast: 5e-3, tau: 2.0, ..Default::default() }),
        ("TT-eprop cont (lr=1e-2, tau=2.0)", TtEpropConfig { eta_fast: 1e-2, tau: 2.0, ..Default::default() }),
        ("TT-eprop reset (lr=1e-3, tau=1.5)", TtEpropConfig { eta_fast: 1e-3, tau: 1.5, reset_between_bursts: true, ..Default::default() }),
        ("TT-eprop reset (lr=3e-3, tau=1.5)", TtEpropConfig { eta_fast: 3e-3, tau: 1.5, reset_between_bursts: true, ..Default::default() }),
        ("TT-eprop MIMO+Hd (lr=3e-3, cont)", TtEpropConfig { eta_fast: 3e-3, tau: 1.5, mimo_head_only: true, ..Default::default() }),
        ("TT-eprop MIMO+Hd (lr=8e-3, tau=2)", TtEpropConfig { eta_fast: 8e-3, tau: 2.0, mimo_head_only: true, ..Default::default() }),
    ];

    for (name, cfg) in &configs {
        let t0 = Instant::now();
        let rescued_cnt = AtomicUsize::new(0);
        let e0_bits: Vec<AtomicUsize> = (0..stalled_idx.len()).map(|_| AtomicUsize::new(0)).collect();
        let e1_bits: Vec<AtomicUsize> = (0..stalled_idx.len()).map(|_| AtomicUsize::new(0)).collect();
        let next = AtomicUsize::new(0);
        let ns = stalled_idx.len();

        std::thread::scope(|s| {
            for _ in 0..nt {
                let nref = &next;
                let sref = &stalled_idx;
                let bref = &boards;
                let tref = &tables;
                let wref = &w_slow;
                let kref = &kp_slow;
                let rref = &rescued_cnt;
                let e0r = &e0_bits;
                let e1r = &e1_bits;
                s.spawn(move || loop {
                    let si = nref.fetch_add(1, Ordering::Relaxed);
                    if si >= ns { break; }
                    let b = &bref[sref[si]];
                    let zf = vec![0u8; b.m];
                    let res = solve_tt_eprop(wref, kref, b, &zf, tref, cfg);
                    if res.solved {
                        rref.fetch_add(1, Ordering::Relaxed);
                    }
                    e0r[si].store(res.energy_start.to_bits() as usize, Ordering::Relaxed);
                    e1r[si].store(res.energy_end.to_bits() as usize, Ordering::Relaxed);
                });
            }
        });

        let rescued = rescued_cnt.load(Ordering::Relaxed);
        let tot = base_solved + rescued;
        let mut e0_sum = 0.0f64;
        let mut e1_sum = 0.0f64;
        for si in 0..ns {
            e0_sum += f32::from_bits(e0_bits[si].load(Ordering::Relaxed) as u32) as f64;
            e1_sum += f32::from_bits(e1_bits[si].load(Ordering::Relaxed) as u32) as f64;
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "  {:<34} | Rescued: {:3}/{:<3} ({:5.1}%) | Total: {:3}/{} ({:5.1}%) | E: {:.4}->{:.4} | {:.1}s ({:.0}ms/stalled)",
            name,
            rescued,
            ns,
            100.0 * (rescued as f64) / (ns.max(1) as f64),
            tot,
            n,
            100.0 * (tot as f64) / (n as f64),
            e0_sum / (ns.max(1) as f64),
            e1_sum / (ns.max(1) as f64),
            dt,
            1000.0 * dt / (ns.max(1) as f64),
        );
    }
}
