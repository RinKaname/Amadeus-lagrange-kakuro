//! Zero-Crate WebAssembly (`wasm32-unknown-unknown` + SIMD128) Bridge
//! ==================================================================
//! Exposes the exact same neural & algorithmic Kakuro engine (`1-Shot`, `B=2`,
//! `g=nu Iter`, `RevIter`, `Erase & Retry (10 Tries)`, `TT-eprop (Learn@Infer)`,
//! `Trace k=1..48`, `Pure AC-3`, `Exact MRV`, and 2D puzzle generator) directly
//! to a browser Web Worker for 100% static, $0-cost Vercel hosting!

use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::slice;

use super::eprop_train::{
    solve_tt_eprop, KpTwins, TrainRng, TrainableWeights, TtEpropConfig,
};
use super::game_server::{
    algo_ac3_board, algo_mrv_board, fmt_f32_arr, fmt_u8_arr, forward_board_trace,
    generate_2d_puzzle, json_str, json_u8_array, json_usize, parse_board_from_json,
};
use super::{
    cell_commit_score, compute_dynamic_legal, forward_board_ext, softmax9,
    solve_board_bifurcate, solve_board_iter, solve_board_iter_reversible, solve_board_repair,
    verify_board, ModelWeights, PartitionTables,
};

struct WasmModel {
    weights: ModelWeights,
    raw_bytes: Option<Vec<u8>>, // kept for lazy TT-eprop init on DeltaNet models
    beta_max: f32,
    tt_slow: Option<(TrainableWeights, KpTwins)>,
}

struct WasmState {
    tables: PartitionTables,
    models: HashMap<String, WasmModel>,
    last_resp: Vec<u8>,
}

static mut STATE: Option<WasmState> = None;

fn state_mut() -> &'static mut WasmState {
    unsafe {
        if STATE.is_none() {
            STATE = Some(WasmState {
                tables: PartitionTables::build(),
                models: HashMap::new(),
                last_resp: Vec::new(),
            });
        }
        STATE.as_mut().unwrap()
    }
}

#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 8).unwrap();
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let layout = Layout::from_size_align(len.max(1), 8).unwrap();
    unsafe { dealloc(ptr, layout) }
}

#[no_mangle]
pub extern "C" fn wasm_init() -> i32 {
    let _ = state_mut();
    1
}

#[no_mangle]
pub extern "C" fn wasm_load_model(
    id_ptr: *const u8,
    id_len: usize,
    bytes_ptr: *const u8,
    bytes_len: usize,
    beta_max: f32,
) -> i32 {
    let id = unsafe { std::str::from_utf8_unchecked(slice::from_raw_parts(id_ptr, id_len)) }.to_string();
    let bytes = unsafe { slice::from_raw_parts(bytes_ptr, bytes_len) };
    let weights = ModelWeights::from_bytes(bytes, beta_max);
    let is_deltanet = !weights.cell_mimo.is_gdn2;
    let raw_bytes = if is_deltanet { Some(bytes.to_vec()) } else { None };
    let st = state_mut();
    st.models.insert(
        id,
        WasmModel {
            weights,
            raw_bytes,
            beta_max,
            tt_slow: None,
        },
    );
    if is_deltanet { 2 } else { 1 }
}

#[no_mangle]
pub extern "C" fn wasm_last_len() -> usize {
    state_mut().last_resp.len()
}

fn store_resp(s: String) -> *const u8 {
    let st = state_mut();
    st.last_resp = s.into_bytes();
    st.last_resp.as_ptr()
}

#[no_mangle]
pub extern "C" fn wasm_handle_api(
    path_ptr: *const u8,
    path_len: usize,
    body_ptr: *const u8,
    body_len: usize,
    seed_lo: u32,
    seed_hi: u32,
) -> *const u8 {
    let path = unsafe { std::str::from_utf8_unchecked(slice::from_raw_parts(path_ptr, path_len)) };
    let body = unsafe { std::str::from_utf8_unchecked(slice::from_raw_parts(body_ptr, body_len)) };
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);

    let st = state_mut();
    let out = match path {
        "/api/new" => {
            let size = json_usize(body, "size").unwrap_or(7).clamp(5, 10);
            let diff_req = json_str(body, "diff").unwrap_or("any");
            let td = match diff_req {
                "easy" | "medium" | "hard" => Some(diff_req),
                _ => None,
            };
            let puz = generate_2d_puzzle(size, td, &st.tables, seed);
            let cells_json: Vec<String> = (0..puz.topo.num_cells)
                .map(|i| {
                    let (r, c) = puz.topo.cell_rc[i];
                    format!(
                        "[{},{},{},{},{}]",
                        r, c, puz.topo.cell_h_run[i], puz.topo.cell_v_run[i], puz.sol[i]
                    )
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
            format!(
                "{{\"grid_h\":{},\"grid_w\":{},\"m\":{},\"r\":{},\"difficulty\":\"{}\",\"ac3_passes\":{},\"gen_ms\":0.0,\"cells\":[{}],\"runs\":[{}]}}",
                puz.topo.grid_h,
                puz.topo.grid_w,
                puz.topo.num_cells,
                puz.topo.num_runs,
                puz.diff,
                puz.ac3_passes,
                cells_json.join(","),
                runs_json.join(",")
            )
        }
        "/api/algo" => {
            let b = match parse_board_from_json(body) {
                Some(v) => v,
                None => return store_resp("{\"error\":\"bad board\"}".to_string()),
            };
            let algo = json_str(body, "algo").unwrap_or("mrv");
            let from_blank = json_usize(body, "from_blank").unwrap_or(1) == 1;
            let fixed = if from_blank {
                vec![0u8; b.m]
            } else {
                json_u8_array(body, "fixed").unwrap_or_else(|| vec![0u8; b.m])
            };
            if algo == "ac3" {
                let (preds, resolved, passes, contradiction) = algo_ac3_board(&b, &fixed, &st.tables);
                let solved = !contradiction && resolved == b.m && verify_board(&preds, &b);
                format!(
                    "{{\"algo\":\"ac3\",\"ms\":0.0,\"solved\":{},\"contradiction\":{},\"resolved\":{},\"stalled\":{},\"passes\":{},\"preds\":{}}}",
                    solved, contradiction, resolved, b.m - resolved, passes, fmt_u8_arr(&preds)
                )
            } else {
                let (preds, ok, nodes, backtracks) = algo_mrv_board(&b, &fixed, &st.tables, 200_000);
                let solved = ok && verify_board(&preds, &b);
                format!(
                    "{{\"algo\":\"mrv\",\"ms\":0.0,\"solved\":{},\"nodes\":{},\"backtracks\":{},\"preds\":{}}}",
                    solved, nodes, backtracks, fmt_u8_arr(&preds)
                )
            }
        }
        "/api/hint" => {
            let b = match parse_board_from_json(body) {
                Some(v) => v,
                None => return store_resp("{\"error\":\"bad board\"}".to_string()),
            };
            let model_id = json_str(body, "model").unwrap_or("online_c2_cls");
            let fixed = json_u8_array(body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let steps = json_usize(body, "steps").unwrap_or(32).clamp(4, 96);
            let wm = match st.models.get(model_id) {
                Some(m) => m,
                None => return store_resp(format!("{{\"error\":\"model {} not loaded\"}}", model_id)),
            };
            let cleg = compute_dynamic_legal(&b, &fixed, &st.tables);
            let out = forward_board_ext(&wm.weights, &b, &fixed, &cleg, &st.tables, steps, true);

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
            format!(
                "{{\"model\":\"{}\",\"ms\":0.0,\"used_steps\":{},\"solved\":{},\"energy\":{:.3},\"best_cell\":{},\"best_digit\":{},\"best_conf\":{:.4},\"best_score\":{:.4},\"preds\":{},\"nu_r\":{},\"run_sat\":{},\"top3\":[{}]}}",
                model_id, out.used, solved, out.soft_energy,
                best_i, best_dig, best_conf, if best_i >= 0 { best_score } else { 0.0 },
                fmt_u8_arr(&out.preds), fmt_f32_arr(&out.nu_r), fmt_f32_arr(&out.run_sat),
                top3_all.join(",")
            )
        }
        "/api/trace" => {
            let b = match parse_board_from_json(body) {
                Some(v) => v,
                None => return store_resp("{\"error\":\"bad board\"}".to_string()),
            };
            let model_id = json_str(body, "model").unwrap_or("online_c2_cls");
            let fixed = json_u8_array(body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let steps = json_usize(body, "steps").unwrap_or(48).clamp(8, 64);
            let wm = match st.models.get(model_id) {
                Some(m) => m,
                None => return store_resp(format!("{{\"error\":\"model {} not loaded\"}}", model_id)),
            };
            let cleg = compute_dynamic_legal(&b, &fixed, &st.tables);
            let frames = forward_board_trace(&wm.weights, &b, &fixed, &cleg, &st.tables, steps);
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
            format!("{{\"model\":\"{}\",\"ms\":0.0,\"frames\":[{}]}}", model_id, f_json.join(","))
        }
        "/api/solve" => {
            let b = match parse_board_from_json(body) {
                Some(v) => v,
                None => return store_resp("{\"error\":\"bad board\"}".to_string()),
            };
            let model_id = json_str(body, "model").unwrap_or("online_c2_cls");
            let mode = json_str(body, "mode").unwrap_or("oneshot");
            let fixed = json_u8_array(body, "fixed").unwrap_or_else(|| vec![0u8; b.m]);
            let from_blank = json_usize(body, "from_blank").unwrap_or(0) == 1;
            let wm = match st.models.get_mut(model_id) {
                Some(m) => m,
                None => return store_resp(format!("{{\"error\":\"model {} not loaded\"}}", model_id)),
            };

            if mode == "repair" {
                let use_fixed = if from_blank { vec![0u8; b.m] } else { fixed };
                let max_rounds = json_usize(body, "rounds").unwrap_or(10).clamp(1, 20);
                let (preds, used, rounds_used, nu_r, kept_hist) = solve_board_repair(
                    &wm.weights, &b, &use_fixed, &st.tables, 48, max_rounds, 0.0, true, true,
                );
                let solved = verify_board(&preds, &b);
                let kh_str: Vec<String> = kept_hist.iter().map(|v| v.to_string()).collect();
                format!(
                    "{{\"model\":\"{}\",\"mode\":\"repair\",\"ms\":0.0,\"used_steps\":{},\"rounds_used\":{},\"max_rounds\":{},\"kept_hist\":[{}],\"solved\":{},\"preds\":{},\"nu_r\":{}}}",
                    model_id, used, rounds_used, max_rounds, kh_str.join(","), solved, fmt_u8_arr(&preds), fmt_f32_arr(&nu_r)
                )
            } else if mode == "tt_eprop" {
                // Lazy local Weight Mirroring init on first TT-eprop click (instant page load!)
                if wm.tt_slow.is_none() {
                    if let Some(ref raw) = wm.raw_bytes {
                        let tw = TrainableWeights::from_bytes(raw, wm.beta_max);
                        let mut rng = TrainRng::new(20261222);
                        let mut kp = KpTwins::new_random(&tw, &mut rng);
                        for _ in 0..20 {
                            KpTwins::weight_mirror_step(&tw, &mut kp, &mut rng, 192, 0.25);
                        }
                        wm.tt_slow = Some((tw, kp));
                    }
                }
                if let Some((ref w_slow, ref kp_slow)) = wm.tt_slow {
                    let use_fixed = if from_blank { vec![0u8; b.m] } else { fixed };
                    let cfg = TtEpropConfig {
                        k_base: 48,
                        r_tta: 10,
                        k_burst: 8,
                        eta_fast: 3e-3,
                        tau: 1.5,
                        mimo_head_only: true,
                        reset_between_bursts: false,
                        ..Default::default()
                    };
                    let res = solve_tt_eprop(w_slow, kp_slow, &b, &use_fixed, &st.tables, &cfg);
                    let cleg = compute_dynamic_legal(&b, &res.preds, &st.tables);
                    let ext = forward_board_ext(&wm.weights, &b, &res.preds, &cleg, &st.tables, 1, false);
                    format!(
                        "{{\"model\":\"{}\",\"mode\":\"tt_eprop\",\"ms\":0.0,\"used_steps\":{},\"solved\":{},\"bursts_used\":{},\"energy_start\":{:.4},\"energy_end\":{:.4},\"preds\":{},\"nu_r\":{}}}",
                        model_id, res.total_steps, res.solved, res.bursts_used,
                        res.energy_start, res.energy_end, fmt_u8_arr(&res.preds), fmt_f32_arr(&ext.nu_r)
                    )
                } else {
                    format!(
                        "{{\"model\":\"{}\",\"mode\":\"tt_eprop\",\"tt_unsupported\":true,\"ms\":0.0,\"used_steps\":0,\"solved\":false,\"preds\":{},\"nu_r\":[]}}",
                        model_id, fmt_u8_arr(&vec![0u8; b.m])
                    )
                }
            } else {
                let (preds, used, nu_r) = if from_blank || fixed.iter().all(|&x| x == 0) {
                    match mode {
                        "bifurcate" => {
                            let (pr, u, _) = solve_board_bifurcate(&wm.weights, &b, &st.tables, 48, 32, 2);
                            let cleg = compute_dynamic_legal(&b, &pr, &st.tables);
                            let ext = forward_board_ext(&wm.weights, &b, &pr, &cleg, &st.tables, 1, false);
                            (pr, u, ext.nu_r)
                        }
                        "iter_nu" => {
                            let (pr, u) = solve_board_iter(&wm.weights, &b, &st.tables, 16, true, "1cell", 0.90, "nu", 0.10);
                            let cleg = compute_dynamic_legal(&b, &pr, &st.tables);
                            let ext = forward_board_ext(&wm.weights, &b, &pr, &cleg, &st.tables, 1, false);
                            (pr, u, ext.nu_r)
                        }
                        "reviter" => {
                            let (pr, u, _) = solve_board_iter_reversible(&wm.weights, &b, &st.tables, 16, true, "nu", 0.10, 8, 0.0);
                            let cleg = compute_dynamic_legal(&b, &pr, &st.tables);
                            let ext = forward_board_ext(&wm.weights, &b, &pr, &cleg, &st.tables, 1, false);
                            (pr, u, ext.nu_r)
                        }
                        _ => {
                            let zf = vec![0u8; b.m];
                            let cleg = compute_dynamic_legal(&b, &zf, &st.tables);
                            let ext = forward_board_ext(&wm.weights, &b, &zf, &cleg, &st.tables, 64, true);
                            (ext.preds, ext.used, ext.nu_r)
                        }
                    }
                } else {
                    let cleg = compute_dynamic_legal(&b, &fixed, &st.tables);
                    let ext = forward_board_ext(&wm.weights, &b, &fixed, &cleg, &st.tables, 64, true);
                    (ext.preds, ext.used, ext.nu_r)
                };
                let solved = verify_board(&preds, &b);
                format!(
                    "{{\"model\":\"{}\",\"mode\":\"{}\",\"ms\":0.0,\"used_steps\":{},\"solved\":{},\"preds\":{},\"nu_r\":{}}}",
                    model_id, mode, used, solved, fmt_u8_arr(&preds), fmt_f32_arr(&nu_r)
                )
            }
        }
        _ => "{\"error\":\"unknown endpoint\"}".to_string(),
    };
    store_resp(out)
}
