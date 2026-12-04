// ============================================================================
// Proposal 31 (v2.0): `Ude-Omega-RSI 168B` (`171.36B` Native Pure-Neural RSI Core)
// Safe Rust Engine + 5 Native RSI Self-Recursion Organs + Pure-Neural Decoder!
//
// ZERO Subsystems < 150B · ZERO External Solvers (No SymPy / No CSAT-O2 / No Rules)!
// ZERO Transformer · ZERO Softmax Self-Attention · ZERO KV-Cache · ZERO BPE!
// Peak GPU VRAM: < 6.0 GB (target ~2.2 - 3.6 GB) | Host RAM: <= 1.2 GB!
// ============================================================================
use std::ffi::{c_char, c_void, CString};
use std::path::Path;

use crate::uvocab::{UVocab16K, UVOCAB_SIZE, UV_ASST, UV_BOS, UV_EOS, UV_USER};

pub const O168_L: usize = 36;
pub const O168_D: usize = 4096;
pub const O168_N_BANKS: usize = 36;
pub const O168_M_MAX: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct O168WiringState {
    pub deq_alpha: f32,
    pub deq_eps: f32,
    pub nrt_alpha: f32,
    pub nalu_alpha: f32,
    pub amf_alpha: f32,
    pub ebm_eta: f32,
    pub ebm_thresh: f32,
    pub skip_8_24: f32,
    pub skip_16_32: f32,
    pub skip_24_35: f32,
    pub hyper_alpha: f32,
    pub reserved: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct O168MetaPlastState {
    pub layer_lr: [f32; O168_L],
    pub layer_amf_g: [f32; O168_L],
    pub layer_amf_lam: [f32; O168_L],
    pub organ_lr: [f32; 4],
    pub muon_beta: f32,
    pub meta_steps: f32,
}

impl Default for O168MetaPlastState {
    fn default() -> Self {
        Self {
            layer_lr: [1.0; O168_L],
            layer_amf_g: [1.0; O168_L],
            layer_amf_lam: [1.0; O168_L],
            organ_lr: [1.0; 4],
            muon_beta: 0.5,
            meta_steps: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct O168ForwardStats {
    pub wall_ms: f32,
    pub loss_ce: f32,
    pub deq_res_norm: f32,
    pub deq_iters: i32,
    pub energy_before: f32,
    pub energy_after: f32,
    pub ebm_steps: i32,
    pub nalu_gate_mean: f32,
    pub nrt_norm: f32,
    pub self_diag: [f32; 8],
    pub peak_vram_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct O168AmfStats {
    pub wall_ms: f32,
    pub mse_before: f32,
    pub mse_after: f32,
    pub anchor_drift: f32,
    pub ridge_lambda: f32,
    pub trits_crystallized: u64,
    pub target_layer: i32,
    pub target_bank: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct O168SfoldStats {
    pub wall_ms: f32,
    pub loss_start: f32,
    pub loss_end: f32,
    pub loss_avg: f32,
    pub energy_avg: f32,
    pub deq_iters_avg: f32,
    pub muon_grad_norm: f32,
    pub steps_done: i32,
}

extern "C" {
    fn o168_total_params() -> u64;
    fn o168_active_input_params() -> u64;
    fn o168_active_output_params() -> u64;
    fn o168_create() -> *mut c_void;
    fn o168_destroy(h: *mut c_void);
    fn o168_reset_state(h: *mut c_void);
    fn o168_get_wiring(h: *const c_void, out: *mut O168WiringState);
    fn o168_set_wiring(h: *mut c_void, inp: *const O168WiringState);
    fn o168_get_meta_plast(h: *const c_void, out: *mut O168MetaPlastState);
    fn o168_set_meta_plast(h: *mut c_void, inp: *const O168MetaPlastState);
    fn o168_isomitosis_from_s52(
        h: *mut c_void,
        s52_path: *const c_char,
        u168_out_path: *const c_char,
    ) -> i32;
    fn o168_open_file(h: *mut c_void, u168_path: *const c_char) -> i32;
    fn o168_save_resident(h: *mut c_void) -> i32;
    fn o168_shadow_save(h: *mut c_void) -> f32;
    fn o168_shadow_restore(h: *mut c_void) -> f32;
    fn o168_forward_pure(
        h: *mut c_void,
        h_ids: *const u16,
        h_digit_vals: *const f32,
        h_tgts: *const u16,
        out_logits: *mut f32,
        out_hidden: *mut f32,
        m_toks: i32,
        n_active_banks: i32,
        max_deq_iters: i32,
        update_state: i32,
    ) -> O168ForwardStats;
    fn o168_amf_inf_consolidate(
        h: *mut c_void,
        h_x: *const f32,
        h_y: *const f32,
        n: i32,
        ridge_lambda: f32,
        gamma_blend: f32,
        target_layer: i32,
        target_bank: i32,
        record_as_anchor: i32,
    ) -> O168AmfStats;
    fn o168_benchmark_adamw_steps(
        h: *mut c_void,
        h_x: *const f32,
        h_y: *const f32,
        n: i32,
        n_steps: i32,
        lr: f32,
        ridge_lambda: f32,
        out_wall_ms: *mut f32,
    ) -> f32;
    fn o168_sfold_train_burst(
        h: *mut c_void,
        h_ids_batch: *const u16,
        h_tgts_batch: *const u16,
        h_digit_batch: *const f32,
        k_steps: i32,
        m_toks: i32,
        base_lr: f32,
        wd: f32,
        max_deq_iters: i32,
    ) -> O168SfoldStats;
    fn o168_hyper_mitosis_propose(
        h: *mut c_void,
        h_x: *const f32,
        h_y: *const f32,
        n: i32,
    ) -> f32;
    fn o168_ebm_train_pair(
        h: *mut c_void,
        h_z_pos: *const f32,
        h_z_neg: *const f32,
        h_x0: *const f32,
        m_toks: i32,
        lr: f32,
    ) -> f32;
    fn o168_sanitize_resident(h: *mut c_void) -> i32;
    fn o168_peak_vram_bytes(h: *const c_void) -> u64;
}

pub struct UdeOmega168B {
    raw: *mut c_void,
}

unsafe impl Send for UdeOmega168B {}

impl Drop for UdeOmega168B {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { o168_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl UdeOmega168B {
    pub fn new() -> Self {
        let raw = unsafe { o168_create() };
        assert!(!raw.is_null(), "o168_create failed");
        Self { raw }
    }

    pub fn total_params_b() -> f64 {
        (unsafe { o168_total_params() }) as f64 / 1e9
    }

    pub fn active_input_params_b() -> f64 {
        (unsafe { o168_active_input_params() }) as f64 / 1e9
    }

    pub fn active_output_params_b() -> f64 {
        (unsafe { o168_active_output_params() }) as f64 / 1e9
    }

    pub fn peak_vram_mb(&self) -> f64 {
        (unsafe { o168_peak_vram_bytes(self.raw) }) as f64 / (1024.0 * 1024.0)
    }

    pub fn reset_state(&mut self) {
        unsafe { o168_reset_state(self.raw) };
    }

    pub fn get_wiring(&self) -> O168WiringState {
        let mut out = O168WiringState::default();
        unsafe { o168_get_wiring(self.raw, &mut out) };
        out
    }

    pub fn set_wiring(&mut self, w: &O168WiringState) {
        unsafe { o168_set_wiring(self.raw, w) };
    }

    pub fn get_meta_plast(&self) -> O168MetaPlastState {
        let mut out = O168MetaPlastState::default();
        unsafe { o168_get_meta_plast(self.raw, &mut out) };
        out
    }

    pub fn set_meta_plast(&mut self, mp: &O168MetaPlastState) {
        unsafe { o168_set_meta_plast(self.raw, mp) };
    }

    pub fn isomitosis_from_s52(&mut self, s52_path: &Path, u168_out_path: &Path) -> Result<(), i32> {
        let c_in = CString::new(s52_path.to_string_lossy().as_ref()).map_err(|_| -99)?;
        let c_out = CString::new(u168_out_path.to_string_lossy().as_ref()).map_err(|_| -98)?;
        let rc = unsafe { o168_isomitosis_from_s52(self.raw, c_in.as_ptr(), c_out.as_ptr()) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    pub fn open_file(&mut self, u168_path: &Path) -> Result<(), i32> {
        let c_p = CString::new(u168_path.to_string_lossy().as_ref()).map_err(|_| -99)?;
        let rc = unsafe { o168_open_file(self.raw, c_p.as_ptr()) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    pub fn save_resident(&mut self) -> Result<(), i32> {
        let rc = unsafe { o168_save_resident(self.raw) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    pub fn sanitize_resident(&mut self) -> i32 {
        unsafe { o168_sanitize_resident(self.raw) }
    }

    pub fn shadow_save(&mut self) -> f32 {
        unsafe { o168_shadow_save(self.raw) }
    }

    pub fn shadow_restore(&mut self) -> f32 {
        unsafe { o168_shadow_restore(self.raw) }
    }

    pub fn forward_pure(
        &mut self,
        ids: &[u16],
        digit_vals: Option<&[f32]>,
        tgts: Option<&[u16]>,
        mut out_logits: Option<&mut [f32]>,
        mut out_hidden: Option<&mut [f32]>,
        n_active_banks: i32,
        max_deq_iters: i32,
        update_state: bool,
    ) -> O168ForwardStats {
        let m = ids.len().min(O168_M_MAX);
        assert!(m >= 1);
        let dig_ptr = digit_vals.map_or(std::ptr::null(), |s| s.as_ptr());
        let tgt_ptr = tgts.map_or(std::ptr::null(), |s| s.as_ptr());
        let log_ptr = out_logits
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let hid_ptr = out_hidden
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        unsafe {
            o168_forward_pure(
                self.raw,
                ids.as_ptr(),
                dig_ptr,
                tgt_ptr,
                log_ptr,
                hid_ptr,
                m as i32,
                n_active_banks,
                max_deq_iters,
                if update_state { 1 } else { 0 },
            )
        }
    }

    pub fn amf_inf_consolidate(
        &mut self,
        x_flat: &[f32],
        y_flat: &[f32],
        n: usize,
        ridge_lambda: f32,
        gamma_blend: f32,
        target_layer: i32,
        target_bank: i32,
        record_as_anchor: bool,
    ) -> O168AmfStats {
        assert!(x_flat.len() >= n * O168_D && y_flat.len() >= n * O168_D);
        unsafe {
            o168_amf_inf_consolidate(
                self.raw,
                x_flat.as_ptr(),
                y_flat.as_ptr(),
                n as i32,
                ridge_lambda,
                gamma_blend,
                target_layer,
                target_bank,
                if record_as_anchor { 1 } else { 0 },
            )
        }
    }

    pub fn benchmark_adamw_steps(
        &mut self,
        x_flat: &[f32],
        y_flat: &[f32],
        n: usize,
        n_steps: i32,
        lr: f32,
        ridge_lambda: f32,
    ) -> (f32, f32) {
        let mut wall_ms = 0.0f32;
        let mse = unsafe {
            o168_benchmark_adamw_steps(
                self.raw,
                x_flat.as_ptr(),
                y_flat.as_ptr(),
                n as i32,
                n_steps,
                lr,
                ridge_lambda,
                &mut wall_ms,
            )
        };
        (mse, wall_ms)
    }

    pub fn sfold_train_burst(
        &mut self,
        ids_batch: &[u16],
        tgts_batch: &[u16],
        digit_batch: Option<&[f32]>,
        k_steps: usize,
        m_toks: usize,
        base_lr: f32,
        wd: f32,
        max_deq_iters: i32,
    ) -> O168SfoldStats {
        assert!(ids_batch.len() >= k_steps * m_toks && tgts_batch.len() >= k_steps * m_toks);
        let dig_ptr = digit_batch.map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe {
            o168_sfold_train_burst(
                self.raw,
                ids_batch.as_ptr(),
                tgts_batch.as_ptr(),
                dig_ptr,
                k_steps as i32,
                m_toks as i32,
                base_lr,
                wd,
                max_deq_iters,
            )
        }
    }

    pub fn hyper_mitosis_propose(&mut self, x_flat: &[f32], y_flat: &[f32], n: usize) -> f32 {
        unsafe { o168_hyper_mitosis_propose(self.raw, x_flat.as_ptr(), y_flat.as_ptr(), n as i32) }
    }

    pub fn ebm_train_pair(
        &mut self,
        z_pos: &[f32],
        z_neg: &[f32],
        x0: &[f32],
        m_toks: usize,
        lr: f32,
    ) -> f32 {
        unsafe {
            o168_ebm_train_pair(
                self.raw,
                z_pos.as_ptr(),
                z_neg.as_ptr(),
                x0.as_ptr(),
                m_toks as i32,
                lr,
            )
        }
    }

    /// Evaluate exact sequence cross-entropy strictly on raw UVocab-16K token IDs (ZERO <150B sidecar!).
    pub fn eval_sequence_ce(
        &mut self,
        tokens: &[u16],
        n_active_banks: i32,
        max_deq_iters: i32,
    ) -> (f64, O168ForwardStats) {
        if tokens.len() < 2 {
            return (0.0, O168ForwardStats::default());
        }
        self.reset_state();
        let mut total_loss = 0.0f64;
        let mut total_n = 0usize;
        let mut last_st = O168ForwardStats::default();
        let mut pos = 0usize;
        while pos + 1 < tokens.len() {
            let chunk = (tokens.len() - 1 - pos).min(O168_M_MAX);
            let ids = &tokens[pos..pos + chunk];
            let tgts = &tokens[pos + 1..pos + 1 + chunk];
            let st = self.forward_pure(
                ids,
                None,
                Some(tgts),
                None,
                None,
                n_active_banks,
                max_deq_iters,
                true,
            );
            total_loss += (st.loss_ce as f64) * (chunk as f64);
            total_n += chunk;
            last_st = st;
            pos += chunk;
        }
        (total_loss / (total_n.max(1) as f64), last_st)
    }

    /// Pure-Neural 171.36B Option Scorer (ZERO external solver / ZERO <150B model!):
    /// Scores each MCQ option strictly via PMI conditional log-likelihood
    /// `(-ce(opt | Q) + 0.60 * ce(opt | "Answer: ")) - 0.05 * E_ebm` purely on 171.36B!
    pub fn score_mcq_pure_neural(
        &mut self,
        vocab: &UVocab16K,
        question: &str,
        options: &[String],
        n_active_banks: i32,
        max_deq_iters: i32,
    ) -> (usize, Vec<f64>) {
        let mut scores = Vec::with_capacity(options.len());
        let q_prefix = format!("Question: {}\nAnswer: ", question.trim());
        let mut q_toks = vec![UV_BOS, UV_USER];
        q_toks.extend(vocab.encode(&q_prefix));
        q_toks.push(UV_ASST);
        if q_toks.len() > 128 {
            q_toks = q_toks[q_toks.len() - 128..].to_vec();
        }
        let q_len = q_toks.len();

        let mut prior_prefix = vec![UV_BOS, UV_USER];
        prior_prefix.extend(vocab.encode("Answer: "));
        prior_prefix.push(UV_ASST);
        let p_len = prior_prefix.len();

        let score_suffix = |model: &mut UdeOmega168B, prefix: &[u16], opt_toks: &[u16], deq_k: i32| -> (f64, f64) {
            let plen = prefix.len();
            let mut full = prefix.to_vec();
            full.extend_from_slice(opt_toks);
            model.reset_state();
            let mut pos = 0usize;
            while pos < plen - 1 {
                let ch = (plen - 1 - pos).min(O168_M_MAX);
                model.forward_pure(&full[pos..pos + ch], None, None, None, None, n_active_banks, 1, true);
                pos += ch;
            }
            let mut opt_ce = 0.0f64;
            let mut opt_n = 0usize;
            let mut e_acc = 0.0f64;
            let mut e_cnt = 0usize;
            while pos + 1 < full.len() {
                let ch = (full.len() - 1 - pos).min(O168_M_MAX);
                let st = model.forward_pure(
                    &full[pos..pos + ch],
                    None,
                    Some(&full[pos + 1..pos + 1 + ch]),
                    None,
                    None,
                    n_active_banks,
                    deq_k,
                    true,
                );
                opt_ce += (st.loss_ce as f64) * (ch as f64);
                opt_n += ch;
                e_acc += st.energy_after as f64;
                e_cnt += 1;
                pos += ch;
            }
            (opt_ce / (opt_n.max(1) as f64), e_acc / (e_cnt.max(1) as f64))
        };

        let _ = (q_len, p_len);
        for opt in options {
            let opt_toks = vocab.encode(opt.trim());
            if opt_toks.is_empty() {
                scores.push(-1e9);
                continue;
            }
            let (cond_ce, mean_e) = score_suffix(self, &q_toks, &opt_toks, max_deq_iters);
            let (prior_ce, _) = score_suffix(self, &prior_prefix, &opt_toks, 1);
            // Pure-Neural PMI score: removes option-frequency/length bias purely via 171B logits!
            scores.push(-cond_ce + 0.60 * prior_ce - 0.05 * mean_e);
        }
        let mut best_i = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        (best_i, scores)
    }

    /// Pure-Neural 171.36B End-to-End Generative Response (ZERO external solver / ZERO <150B model!).
    pub fn generate_pure_neural(
        &mut self,
        vocab: &UVocab16K,
        prompt: &str,
        max_new_tokens: usize,
        n_active_banks: i32,
        max_deq_iters: i32,
    ) -> (String, O168ForwardStats) {
        let mut toks = vec![UV_BOS, UV_USER];
        toks.extend(vocab.encode(prompt.trim()));
        toks.push(UV_ASST);
        if toks.len() > 192 {
            toks = toks[toks.len() - 192..].to_vec();
        }
        self.reset_state();
        let mut logits = vec![0.0f32; O168_M_MAX * UVOCAB_SIZE];
        let mut last_st = O168ForwardStats::default();

        // Prefill prompt in chunks of M_MAX
        let mut pos = 0usize;
        while pos < toks.len() {
            let ch = (toks.len() - pos).min(O168_M_MAX);
            let is_last = pos + ch == toks.len();
            let digit_vals = parse_token_digits(vocab, &toks[pos..pos + ch]);
            last_st = self.forward_pure(
                &toks[pos..pos + ch],
                Some(&digit_vals),
                None,
                if is_last { Some(&mut logits) } else { None },
                None,
                n_active_banks,
                if is_last { max_deq_iters } else { 1 },
                true,
            );
            pos += ch;
        }

        let mut gen_ids: Vec<u16> = Vec::with_capacity(max_new_tokens);
        let last_ch = ((toks.len() - 1) % O168_M_MAX) + 1;
        let mut cur_row = &logits[(last_ch - 1) * UVOCAB_SIZE..last_ch * UVOCAB_SIZE];

        for step in 0..max_new_tokens {
            // Mild repetition suppression strictly inside pure-neural logit decoding (no rules!)
            let mut best_id = 0u16;
            let mut best_v = f32::NEG_INFINITY;
            for (v, &lv) in cur_row.iter().enumerate() {
                if v < 3 || v == UV_USER as usize || v == UV_ASST as usize || v == UV_BOS as usize {
                    continue;
                }
                let mut adj = lv;
                // Light recency penalty over last 8 generated tokens to prevent infinite 1-token loops
                let back = gen_ids.len().min(8);
                for &prev in &gen_ids[gen_ids.len() - back..] {
                    if prev as usize == v {
                        adj -= 1.25;
                    }
                }
                if adj > best_v {
                    best_v = adj;
                    best_id = v as u16;
                }
            }
            if best_id == UV_EOS && step >= 4 {
                break;
            }
            gen_ids.push(best_id);
            let dig = parse_token_digits(vocab, &[best_id]);
            last_st = self.forward_pure(
                &[best_id],
                Some(&dig),
                None,
                Some(&mut logits),
                None,
                n_active_banks,
                max_deq_iters,
                true,
            );
            cur_row = &logits[0..UVOCAB_SIZE];
        }
        (vocab.decode_clean(&gen_ids), last_st)
    }
}

/// Parses exact numeric value of each UVocab-16K token for the native Digit-Place Embedding.
pub fn parse_token_digits(vocab: &UVocab16K, ids: &[u16]) -> Vec<f32> {
    ids.iter()
        .map(|&id| {
            let s = vocab.decode_clean(&[id]);
            let t = s.trim();
            if let Ok(v) = t.parse::<f32>() {
                if v.is_finite() {
                    return v;
                }
            }
            -1e9f32
        })
        .collect()
}

// ============================================================================
// RSI-2: `AZR-OMEGA` AUTONOMOUS SELF-PLAY PROBLEM PROPOSER & INVERSE VERIFIER
//   100% Zero Benchmark Leakage! Synthesizes verifiable frontier challenges
//   (multi-step arithmetic, linear equations, modular arithmetic, causal syllogisms,
//   strict constraint writing) calibrated directly to `SELF-DIAG` frontier!
// ============================================================================
#[derive(Clone, Debug)]
pub struct AzrTask {
    pub domain: &'static str,
    pub difficulty: u32,
    pub prompt: String,
    pub gold_answer: String,
    pub full_trace: String,
}

pub fn azr_omega_propose_batch(seed: u64, difficulty: u32, n: usize) -> Vec<AzrTask> {
    let mut out = Vec::with_capacity(n);
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    let d_scale = (difficulty.max(1) as i64).min(6);

    for i in 0..n {
        let kind = i % 5;
        match kind {
            0 => {
                // Multi-step exact arithmetic (tests NALU + NRT-64!)
                let a = ((next_u64() >> 32) % (8 * d_scale as u64 + 5)) as i64 + 2;
                let b = ((next_u64() >> 32) % (6 * d_scale as u64 + 4)) as i64 + 2;
                let c = ((next_u64() >> 32) % (5 * d_scale as u64 + 3)) as i64 + 1;
                let ans = a * b + c;
                let prompt = format!("Compute the exact value of {} * {} + {}. Answer:", a, b, c);
                let full_trace = format!("{} {} * {} = {}, {} + {} = {}. Final: {}", prompt, a, b, a * b, a * b, c, ans, ans);
                out.push(AzrTask { domain: "arithmetic", difficulty, prompt, gold_answer: ans.to_string(), full_trace });
            }
            1 => {
                // Reversible Linear Equation (guaranteed exact integer root x via inverse construction!)
                let x = ((next_u64() >> 32) % (7 * d_scale as u64 + 4)) as i64 + 1;
                let a = ((next_u64() >> 32) % 9) as i64 + 2;
                let b = ((next_u64() >> 32) % 25) as i64 + 1;
                let rhs = a * x + b;
                let prompt = format!("Solve for x: {}*x + {} = {}. Answer:", a, b, rhs);
                let full_trace = format!("{} {}*x = {} - {} = {}, x = {} / {} = {}. Final: {}", prompt, a, rhs, b, rhs - b, rhs - b, a, x, x);
                out.push(AzrTask { domain: "algebra", difficulty, prompt, gold_answer: x.to_string(), full_trace });
            }
            2 => {
                // Modular Arithmetic (exact number theory self-play!)
                let base = ((next_u64() >> 32) % 15) as i64 + 3;
                let mult = ((next_u64() >> 32) % (4 * d_scale as u64 + 3)) as i64 + 2;
                let modu = ((next_u64() >> 32) % 9) as i64 + 3;
                let ans = (base * mult) % modu;
                let prompt = format!("Find the remainder when {} * {} is divided by {}. Answer:", base, mult, modu);
                let full_trace = format!("{} {} * {} = {}, {} mod {} = {}. Final: {}", prompt, base, mult, base * mult, base * mult, modu, ans, ans);
                out.push(AzrTask { domain: "number_theory", difficulty, prompt, gold_answer: ans.to_string(), full_trace });
            }
            3 => {
                // Multi-hop Causal Word Logic (tests Delta-Tape + DEQ-Flow!)
                let items = ["apples", "books", "marbles", "coins", "boxes", "tickets"];
                let item = items[(next_u64() as usize) % items.len()];
                let start = ((next_u64() >> 32) % (10 * d_scale as u64 + 10)) as i64 + 5;
                let buy = ((next_u64() >> 32) % (5 * d_scale as u64 + 5)) as i64 + 2;
                let give = ((next_u64() >> 32) % (start as u64)) as i64 + 1;
                let ans = start + buy - give;
                let prompt = format!(
                    "Alex starts with {} {}, buys {} more {}, and gives away {} {}. How many {} remain? Answer:",
                    start, item, buy, item, give, item, item
                );
                let full_trace = format!("{} {} + {} - {} = {}. Final: {}", prompt, start, buy, give, ans, ans);
                out.push(AzrTask { domain: "word_logic", difficulty, prompt, gold_answer: ans.to_string(), full_trace });
            }
            _ => {
                // Strict Constraint Formatting (tests NRT-64 constraint register tracking!)
                let words = ["SIGNAL", "VECTOR", "MATRIX", "ENERGY", "ORBIT", "PHOTON"];
                let kw = words[(next_u64() as usize) % words.len()];
                let prompt = format!(
                    "Write a short answer in ALL CAPITAL LETTERS containing the exact word {}. Answer:",
                    kw
                );
                let ans = format!("THE {} SYSTEM CONVERGES CLEANLY.", kw);
                let full_trace = format!("{} {}", prompt, ans);
                out.push(AzrTask { domain: "constraint", difficulty, prompt, gold_answer: ans, full_trace });
            }
        }
    }
    out
}
