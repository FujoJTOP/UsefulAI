// ============================================================================
// Proposal 20 v4 & Proposal 21 — Safe Rust Engine for `UseQ-FluentCore v8`
//   + Endogenous CoT-Born Causal Generation (ZERO external refusal plugins!)
// ============================================================================
use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::uvocab::{
    PGramPriorV8, UVocab16K, UVOCAB_SIZE, UV_ASST, UV_CJK_START, UV_CTRL_START, UV_EOS, UV_ETHINK,
    UV_MEM_HIGH, UV_MEM_LOW, UV_MORPH_START, UV_THINK, UV_USER,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluentV8Config {
    pub vocab: i32,
    pub layers: i32,
    pub dim: i32,
    pub heads: i32,
    pub d_ff: i32,
    pub batch: i32,
    pub seq: i32,
    pub infer_only: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluentV8StepOut {
    pub loss_ce: f32,
    pub loss_mthp: f32,
    pub active_surprise_frac: f32,
    pub step_ms: f32,
    pub tokens_per_sec: f32,
}

#[repr(C)]
struct FluentV8EngineOpaque {
    _unused: [u8; 0],
}

extern "C" {
    fn fluent_v8_create(cfg: FluentV8Config, seed: u64) -> *mut FluentV8EngineOpaque;
    fn fluent_v8_destroy(e: *mut FluentV8EngineOpaque);
    fn fluent_v8_param_count(e: *const FluentV8EngineOpaque) -> u64;
    fn fluent_v8_load_ppmi_svd(e: *mut FluentV8EngineOpaque, h_f16: *const u16, src_dim: i32) -> i32;
    fn fluent_v8_mitosis_grow(
        src: *const FluentV8EngineOpaque,
        dst: *mut FluentV8EngineOpaque,
        ppmi_f16_1024: *const u16,
    ) -> i32;
    fn fluent_v8_train_step(
        e: *mut FluentV8EngineOpaque,
        h_ids: *const u16,
        h_tgts: *const u16,
        h_tok_weights: *const f32,
        h_mem_scalars: *const f32,
        lr: f32,
        wd: f32,
        surprise_tau: f32,
        mthp_weight: f32,
        use_muon_hyperforge: i32,
    ) -> FluentV8StepOut;
    fn fluent_v8_eval_batch(
        e: *mut FluentV8EngineOpaque,
        h_ids: *const u16,
        h_tgts: *const u16,
    ) -> f32;
    fn fluent_v8_infer_reset(
        e: *mut FluentV8EngineOpaque,
        mem_scalars_4: *const f32,
        relay_1024: *const f32,
    );
    fn fluent_v8_infer_step(e: *mut FluentV8EngineOpaque, tok_id: u16, h_logits_out: *mut f32);
    fn fluent_v8_save(e: *const FluentV8EngineOpaque, path: *const std::os::raw::c_char) -> i32;
    fn fluent_v8_load(e: *mut FluentV8EngineOpaque, path: *const std::os::raw::c_char) -> i32;
}

pub struct FluentCoreV8 {
    raw: *mut FluentV8EngineOpaque,
    pub cfg: FluentV8Config,
}

unsafe impl Send for FluentCoreV8 {}

impl FluentCoreV8 {
    pub fn new(cfg: FluentV8Config, seed: u64) -> Self {
        let raw = unsafe { fluent_v8_create(cfg, seed) };
        assert!(!raw.is_null(), "fluent_v8_create failed");
        Self { raw, cfg }
    }

    pub fn stage_a_seed_cfg(batch: i32, seq: i32) -> FluentV8Config {
        FluentV8Config {
            vocab: UVOCAB_SIZE as i32,
            layers: 8,
            dim: 512,
            heads: 16,
            d_ff: 1408,
            batch,
            seq,
            infer_only: 0,
        }
    }

    pub fn stage_b_full_cfg(batch: i32, seq: i32, infer_only: bool) -> FluentV8Config {
        FluentV8Config {
            vocab: UVOCAB_SIZE as i32,
            layers: 16,
            dim: 1024,
            heads: 32,
            d_ff: 2816,
            batch,
            seq,
            infer_only: if infer_only { 1 } else { 0 },
        }
    }

    pub fn peek_header<P: AsRef<Path>>(path: P) -> Result<FluentV8Config, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open flbf: {}", e))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| format!("read magic: {}", e))?;
        if &magic != b"FLV8" {
            return Err("invalid FLV8 magic".to_string());
        }
        let mut raw = [0u8; std::mem::size_of::<FluentV8Config>()];
        f.read_exact(&mut raw).map_err(|e| format!("read cfg: {}", e))?;
        let cfg: FluentV8Config = unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const FluentV8Config) };
        Ok(cfg)
    }

    pub fn param_count(&self) -> u64 {
        unsafe { fluent_v8_param_count(self.raw) }
    }

    pub fn load_ppmi_svd(&mut self, f16_data: &[u16], src_dim: i32) -> Result<(), String> {
        let rc = unsafe { fluent_v8_load_ppmi_svd(self.raw, f16_data.as_ptr(), src_dim) };
        if rc == 0 { Ok(()) } else { Err(format!("load_ppmi_svd rc={}", rc)) }
    }

    pub fn mitosis_from(&mut self, src: &FluentCoreV8, ppmi_f16_1024: Option<&[u16]>) -> Result<(), String> {
        let p = ppmi_f16_1024.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let rc = unsafe { fluent_v8_mitosis_grow(src.raw, self.raw, p) };
        if rc == 0 { Ok(()) } else { Err(format!("mitosis_grow rc={}", rc)) }
    }

    pub fn train_step(
        &mut self,
        ids: &[u16],
        tgts: &[u16],
        tok_weights: Option<&[f32]>,
        mem_scalars: Option<&[f32]>,
        lr: f32,
        wd: f32,
        surprise_tau: f32,
        mthp_weight: f32,
        use_muon_hyperforge: bool,
    ) -> FluentV8StepOut {
        let tw = tok_weights.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let ms = mem_scalars.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        unsafe {
            fluent_v8_train_step(
                self.raw,
                ids.as_ptr(),
                tgts.as_ptr(),
                tw,
                ms,
                lr,
                wd,
                surprise_tau,
                mthp_weight,
                if use_muon_hyperforge { 1 } else { 0 },
            )
        }
    }

    pub fn eval_batch(&mut self, ids: &[u16], tgts: &[u16]) -> f32 {
        unsafe { fluent_v8_eval_batch(self.raw, ids.as_ptr(), tgts.as_ptr()) }
    }

    pub fn infer_reset(&mut self, mem_scalars_4: Option<&[f32; 4]>, relay_1024: Option<&[f32]>) {
        let ms = mem_scalars_4.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let rv = relay_1024.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        unsafe { fluent_v8_infer_reset(self.raw, ms, rv) }
    }

    pub fn infer_step(&mut self, tok_id: u16, logits_out: Option<&mut [f32]>) {
        let lp = logits_out.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        unsafe { fluent_v8_infer_step(self.raw, tok_id, lp) }
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let cstr = CString::new(path.as_ref().to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let rc = unsafe { fluent_v8_save(self.raw, cstr.as_ptr()) };
        if rc == 0 { Ok(()) } else { Err(format!("save rc={}", rc)) }
    }

    pub fn load<P: AsRef<Path>>(&mut self, path: P) -> Result<(), String> {
        let cstr = CString::new(path.as_ref().to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let rc = unsafe { fluent_v8_load(self.raw, cstr.as_ptr()) };
        if rc == 0 { Ok(()) } else { Err(format!("load rc={}", rc)) }
    }

    /// Endogenous CoT-Born Causal Generation (ZERO external refusal plugins!):
    /// Feeds `<USER> prompt <THINK>` with continuous `<MEM_SIG>` proprioception and
    /// autoregressively samples `<think> ... </THINK><ASSISTANT> ... <EOS>` purely from
    /// `UseQ-FluentCore v8` + `P_gram` residual gate + `UVocab-16K` structural zero-garble mask!
    pub fn generate_endogenous_cot(
        &mut self,
        vocab: &UVocab16K,
        pgram: Option<&PGramPriorV8>,
        prompt: &str,
        mem_scalars: [f32; 4],
        relay_1024: Option<&[f32]>,
        max_new_tokens: usize,
        temp: f32,
        pgram_scale: f32,
        english_only: bool,
    ) -> (String, String, Vec<u16>, f32) {
        let t0 = std::time::Instant::now();
        self.infer_reset(Some(&mem_scalars), relay_1024);

        let mut prefix = Vec::with_capacity(prompt.len() + 6);
        prefix.push(UV_USER);
        prefix.push(if mem_scalars[1] <= 0.25 { UV_MEM_HIGH } else { UV_MEM_LOW });
        prefix.extend(vocab.encode(prompt));
        prefix.push(UV_THINK);

        let mut logits = vec![0.0f32; UVOCAB_SIZE];
        for (idx, &tid) in prefix.iter().enumerate() {
            let need_logits = idx + 1 == prefix.len();
            self.infer_step(tid, if need_logits { Some(&mut logits) } else { None });
        }

        let mut gen_ids: Vec<u16> = Vec::with_capacity(max_new_tokens);
        let mut prev2 = if prefix.len() >= 2 { prefix[prefix.len() - 2] } else { UV_USER };
        let mut prev1 = *prefix.last().unwrap_or(&UV_THINK);
        let mut seen_ethink = false;
        let mut seen_asst = false;
        let mut rng_state: u64 = 0x9E3779B97F4A7C15u64 ^ (prompt.len() as u64 * 1315423911);

        for step in 0..max_new_tokens {
            // 1) Residual P_gram contextual syntax fusion (when inside prose, not control transition)
            if let Some(pg) = pgram {
                if pgram_scale > 0.0 && prev1 >= UV_CJK_START {
                    pg.add_prior_to_logits(&mut logits, prev2, prev1, pgram_scale);
                }
            }

            // 2) Structural Zero-Garble `UVocab-16K` Mask:
            //    NEVER emit raw unescaped bytes [0..256) or reserved non-dialogue control IDs!
            for b in 0..256usize {
                logits[b] = -1e30;
            }
            for c in (UV_CTRL_START as usize)..(UV_CJK_START as usize) {
                let cid = c as u16;
                let allow = cid == UV_EOS
                    || (!seen_ethink && cid == UV_ETHINK)
                    || (seen_ethink && !seen_asst && cid == UV_ASST);
                if !allow {
                    logits[c] = -1e30;
                }
            }
            // Enforce script channel purity for pure English queries (zero CJK leak!)
            if english_only {
                for c in (UV_CJK_START as usize)..(UV_MORPH_START as usize) {
                    logits[c] = -1e30;
                }
            }
            // Encourage clean transition out of <THINK> if think exceeded half budget
            if !seen_ethink && step >= max_new_tokens / 2 {
                logits[UV_ETHINK as usize] += 4.5;
            }
            if seen_ethink && !seen_asst {
                // Immediately emit <ASSISTANT> right after </THINK>
                let next_id = UV_ASST;
                seen_asst = true;
                gen_ids.push(next_id);
                prev2 = prev1;
                prev1 = next_id;
                self.infer_step(next_id, Some(&mut logits));
                continue;
            }

            // 3) Repetition penalty on recent 48-token window (eliminates degenerate loops!)
            let win_st = gen_ids.len().saturating_sub(48);
            for &past in &gen_ids[win_st..] {
                let pi = past as usize;
                if pi >= UV_CJK_START as usize {
                    if logits[pi] > 0.0 {
                        logits[pi] /= 1.14;
                    } else {
                        logits[pi] *= 1.14;
                    }
                }
            }

            // 4) Min-P / Top-K clean sampling (or greedy when temp <= 0.05)
            let next_id: u16 = if temp <= 0.05 {
                let mut best_i = UV_EOS as usize;
                let mut best_v = -1e30f32;
                for (i, &v) in logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                best_i as u16
            } else {
                let mut cands: Vec<(usize, f32)> = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v > -1e20)
                    .map(|(i, &v)| (i, v / temp))
                    .collect();
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                cands.truncate(32);
                let mx = cands.first().map(|x| x.1).unwrap_or(0.0);
                let mut probs: Vec<(usize, f32)> = cands
                    .into_iter()
                    .map(|(i, v)| (i, (v - mx).exp()))
                    .collect();
                let sum_p: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-9);
                let max_p = probs[0].1 / sum_p;
                let min_p_cut = max_p * 0.08 * sum_p;
                probs.retain(|x| x.1 >= min_p_cut);
                let sum2: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-9);
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng_state >> 33) as f32 / (u32::MAX as f32 / 2.0)).clamp(0.0, 0.9999) * sum2;
                let mut acc = 0.0f32;
                let mut pick = probs[0].0;
                for (i, p) in probs {
                    acc += p;
                    if acc >= u {
                        pick = i;
                        break;
                    }
                }
                pick as u16
            };

            if next_id == UV_EOS {
                if seen_asst {
                    break;
                } else if !seen_ethink {
                    seen_ethink = true;
                    gen_ids.push(UV_ETHINK);
                    prev2 = prev1;
                    prev1 = UV_ETHINK;
                    self.infer_step(UV_ETHINK, Some(&mut logits));
                    continue;
                }
            }
            if next_id == UV_ETHINK {
                seen_ethink = true;
            }
            gen_ids.push(next_id);
            prev2 = prev1;
            prev1 = next_id;
            self.infer_step(next_id, Some(&mut logits));
        }

        // Split generated token stream cleanly into `<THINK>` and `<ASSISTANT>` segments!
        let mut think_ids = Vec::new();
        let mut ans_ids = Vec::new();
        let mut in_ans = false;
        for &id in &gen_ids {
            if id == UV_ETHINK || id == UV_ASST {
                in_ans = true;
                continue;
            }
            if id == UV_EOS {
                break;
            }
            if in_ans {
                ans_ids.push(id);
            } else {
                think_ids.push(id);
            }
        }
        let think_str = vocab.decode_clean(&think_ids).trim().to_string();
        let ans_str = vocab.decode_clean(&ans_ids).trim().to_string();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        (think_str, ans_str, gen_ids, ms)
    }
}

impl Drop for FluentCoreV8 {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { fluent_v8_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}
