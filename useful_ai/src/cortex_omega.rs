use std::ffi::CString;
use std::path::Path;

use serde::Serialize;

use crate::model::Rng;

pub const CX_P_BYTES: usize = 384;
pub const CX_C_BYTES: usize = 384; // 16 frames x 24 bytes = 192 legacy eq-tok holographic canvas!
pub const CX_TOK_END: u16 = 256;
pub const CX_TOK_MASK: u16 = 257;
pub const CX_TOK_CONT: u16 = 258; // HSRC Infinite Multi-Canvas Relay continuation control byte!
pub const CX_BASE_COLS: usize = 288; // 10.33B default (E=320): [0..240) Fact + [240..288) 24 CCOA Op Pairs + [288..320) ExoRSI!

pub const CX_TIER1_COLS: usize = 384;

/// Returns `(fact_cols, op_begin, plastic_begin)` matching `cx_brain_regions` in `cortex_omega.cu`.
pub fn cx_brain_regions(n_cols: usize) -> (usize, usize, usize) {
    if n_cols >= 1024 {
        (288, 288, 336) // Useful AI Preview DEV O1 (300.39B HTBA): [0..200) Core + [200..288) Mid + [288..336) CCOA + [336..384) O1-Plastic + [384..E) Tier-2 1.58b!
    } else if n_cols >= 480 {
        (368, 368, 416)
    } else if n_cols >= 320 {
        (240, 240, 288)
    } else {
        (n_cols, n_cols, n_cols)
    }
}

pub const OP_THINK_PLAN: i32 = 0;
pub const OP_DEDUCE: i32 = 1;
pub const OP_CODE_SYNTH: i32 = 2;
pub const OP_TRACE_DEBUG: i32 = 3;
pub const OP_COMPARE_SYNTH: i32 = 4;
pub const OP_VERIFY_CRITIC: i32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CortexConfig {
    pub layers: i32,
    pub n_cols: i32,     // 320 = 10.33B (UsefulAGI Default) | 480 = 15.36B | 1600 = 50.61B (<5 GB VRAM!)
    pub batch: i32,      // 64 spine train | 16 plastic/VON | 1 infer
    pub infer_only: i32, // 0 = full spine train | 1 = infer (~2.0 GB) | 2 = Mode-2 VON/ExoRSI (~1.5 GB!)
}

impl Default for CortexConfig {
    fn default() -> Self {
        Self {
            layers: 16,
            n_cols: 320,
            batch: 64,
            infer_only: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CortexMemInfo {
    pub total_params: u64,
    pub active_params: u64,
    pub engine_vram_bytes: u64,
    pub atlas_disk_bytes: u64,
    pub active_in_params: u64,
    pub active_out_params: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CortexCrystallizeOutRaw {
    frames: [[u8; CX_C_BYTES]; 4],
    frame_lens: [u16; 4],
    frame_energies: [f32; 4],
    gpu_ttc_ms: f32,
    hot_cache_hits: i32,
    hot_cache_misses: i32,
    want_continue: i32,
}

extern "C" {
    fn cortex_create(cfg: CortexConfig, seed: u64) -> *mut std::ffi::c_void;
    fn cortex_destroy(ptr: *mut std::ffi::c_void);
    fn cortex_mem_info(ptr: *mut std::ffi::c_void) -> CortexMemInfo;
    fn cortex_bind_atlas(ptr: *mut std::ffi::c_void, path: *const i8, create_new: i32) -> i32;
    fn cortex_save_spine(ptr: *mut std::ffi::c_void, path: *const i8) -> i32;
    fn cortex_load_spine(ptr: *mut std::ffi::c_void, path: *const i8) -> i32;
    fn cortex_calibrate_pholo_mean(ptr: *mut std::ffi::c_void, h_p_prompts: *const u16, n_prompts: i32);
    fn cortex_train_spine_step(
        ptr: *mut std::ffi::c_void,
        h_p_bytes: *const u16,
        h_c_bytes: *const u16,
        h_tgt_bytes: *const u16,
        h_byte_w: *const f32,
        h_step_ids: *const i32,
        opt_step: i32,
        lr: f32,
        wd: f32,
    ) -> f32;
    fn cortex_plastic_pair_init(ptr: *mut std::ffi::c_void, seed: u64);
    fn cortex_train_plastic_pair_step(
        ptr: *mut std::ffi::c_void,
        h_p_bytes: *const u16,
        h_c_bytes: *const u16,
        h_tgt_bytes: *const u16,
        h_byte_w: *const f32,
        h_step_ids: *const i32,
        opt_step: i32,
        lr: f32,
        wd: f32,
    ) -> f32;
    fn cortex_commit_plastic_pair(
        ptr: *mut std::ffi::c_void,
        col0: i32,
        col1: i32,
        h_proto0: *const u16,
        n_proto0: i32,
        h_proto1: *const u16,
        n_proto1: i32,
        seed: u64,
    ) -> i32;
    fn cortex_commit_voronoi_pair(
        ptr: *mut std::ffi::c_void,
        col0: i32,
        col1: i32,
        h_centroid_f32: *const f32,
        seed: u64,
    ) -> i32;
    fn cortex_extract_centered_pholos(
        ptr: *mut std::ffi::c_void,
        h_p_prompts: *const u16,
        n_prompts: i32,
        h_out_f32: *mut f32,
    );
    fn cortex_eval_groundtruth_ce(
        ptr: *mut std::ffi::c_void,
        h_p_bytes: *const u16,
        h_tgt_bytes: *const u16,
        tgt_len: i32,
        use_atlas: i32,
    ) -> f32;
    fn cortex_zero_atlas_range(
        ptr: *mut std::ffi::c_void,
        layer_idx: i32,
        col_begin: i32,
        col_end: i32,
    ) -> i32;
    fn cortex_hyper_abc_crystallize_range(
        ptr: *mut std::ffi::c_void,
        layer_idx: i32,
        col_begin: i32,
        col_end: i32,
        h_p_batches: *const u16,
        h_c_batches: *const u16,
        n_batches: i32,
        ridge: f32,
        tgt_scale: f32,
        seed: u64,
    ) -> i32;
    fn cortex_hyper_abc_crystallize_layer(
        ptr: *mut std::ffi::c_void,
        layer_idx: i32,
        h_p_batches: *const u16,
        h_c_batches: *const u16,
        n_batches: i32,
        ridge: f32,
        tgt_scale: f32,
        seed: u64,
    ) -> i32;
    fn cortex_infer_crystallize(
        ptr: *mut std::ffi::c_void,
        h_p_bytes: *const u16,
        use_atlas: i32,
        out: *mut CortexCrystallizeOutRaw,
    );
    fn cortex_relay_reset(ptr: *mut std::ffi::c_void);
    fn cortex_absorb_evidence(
        ptr: *mut std::ffi::c_void,
        h_ev_bytes: *const u16,
        weight: f32,
    ) -> f32;
    fn cortex_infer_crystallize_relay(
        ptr: *mut std::ffi::c_void,
        h_p_bytes: *const u16,
        use_atlas: i32,
        op_id: i32,
        keep_state: i32,
        out: *mut CortexCrystallizeOutRaw,
    );
    fn cortex_relay_snapshot(ptr: *mut std::ffi::c_void, h_out_f32: *mut f32) -> i32;
    fn cortex_relay_restore(ptr: *mut std::ffi::c_void, h_in_f32: *const f32, active_flag: i32);
    fn cortex_get_last_byte_nlls(ptr: *mut std::ffi::c_void, h_out_384: *mut f32);
    fn cortex_extract_layer_deltas(
        ptr: *mut std::ffi::c_void,
        h_p_all: *const u16,
        h_c_all: *const u16,
        n_samples: i32,
        h_xn2_bf16_out: *mut u16,
        h_yd_bf16_out: *mut u16,
    );
    fn cortex_forge_tier2_t158_batch(
        ptr: *mut std::ffi::c_void,
        col_start: i32,
        n_pairs: i32,
        h_centroids_f32: *const f32,
        h_xn2_bf16: *const u16,
        h_yd_bf16: *const u16,
        ridge: f32,
        seed: u64,
    ) -> i32;
    fn cortex_forge_tier2_t158_rank16_batch(
        ptr: *mut std::ffi::c_void,
        col_start: i32,
        n_pairs: i32,
        rank_r: i32,
        h_centroids_f32: *const f32,
        h_xn2_bf16: *const u16,
        h_yd_bf16: *const u16,
        ridge: f32,
        seed: u64,
    ) -> i32;
}

#[derive(Clone, Debug, Serialize)]
pub struct CrystallizeResult {
    pub frames: Vec<String>,
    pub final_text: String,
    pub energies: [f32; 4],
    pub ttc_ms: f32,
    pub output_bytes: usize,
    pub kb_per_sec: f32,
    pub h_bits_per_sec: f32,
    pub eq_tok_per_sec: f32,
    pub hot_cache_hits: i32,
    pub hot_cache_misses: i32,
    pub want_continue: bool,
}

pub struct CortexModel {
    raw: *mut std::ffi::c_void,
    pub cfg: CortexConfig,
}

unsafe impl Send for CortexModel {}

impl CortexModel {
    pub fn new(cfg: CortexConfig, seed: u64) -> Self {
        let raw = unsafe { cortex_create(cfg, seed) };
        assert!(!raw.is_null(), "cortex_create failed");
        Self { raw, cfg }
    }

    pub fn mem_info(&self) -> CortexMemInfo {
        unsafe { cortex_mem_info(self.raw) }
    }

    pub fn bind_atlas(&mut self, path: &Path, create_new: bool) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let cs = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let rc = unsafe { cortex_bind_atlas(self.raw, cs.as_ptr(), if create_new { 1 } else { 0 }) };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("cortex_bind_atlas rc={}", rc)));
        }
        Ok(())
    }

    pub fn bind_atlas_rw(&mut self, path: &Path) -> std::io::Result<()> {
        let cs = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let rc = unsafe { cortex_bind_atlas(self.raw, cs.as_ptr(), 2) };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("cortex_bind_atlas_rw rc={}", rc)));
        }
        Ok(())
    }

    pub fn save_spine(&self, path: &Path) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let cs = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let rc = unsafe { cortex_save_spine(self.raw, cs.as_ptr()) };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("cortex_save_spine rc={}", rc)));
        }
        Ok(())
    }

    pub fn load_spine(&mut self, path: &Path) -> std::io::Result<()> {
        let cs = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let rc = unsafe { cortex_load_spine(self.raw, cs.as_ptr()) };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("cortex_load_spine rc={}", rc)));
        }
        Ok(())
    }

    pub fn peek_spine_header(path: &Path) -> std::io::Result<CortexConfig> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut buf = [0u8; 32];
        f.read_exact(&mut buf)?;
        let u32_at = |i: usize| u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if u32_at(0) != 0x43584F4D || u32_at(4) != 6 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad CXOM v6 (Useful AI Preview DEV O1 HTBA) magic/version",
            ));
        }
        Ok(CortexConfig {
            layers: u32_at(8) as i32,
            n_cols: u32_at(12) as i32,
            batch: 1,
            infer_only: 1,
        })
    }

    pub fn calibrate_pholo_mean(&mut self, prompts: &[String]) {
        let mut buf = vec![CX_TOK_END; prompts.len() * CX_P_BYTES];
        for (i, p) in prompts.iter().enumerate() {
            let pb = encode_raw_prompt_bytes(p);
            buf[i * CX_P_BYTES..(i + 1) * CX_P_BYTES].copy_from_slice(&pb);
        }
        unsafe {
            cortex_calibrate_pholo_mean(self.raw, buf.as_ptr(), prompts.len() as i32);
        }
    }

    pub fn train_spine_step(
        &mut self,
        p_bytes: &[u16],
        c_bytes: &[u16],
        tgt_bytes: &[u16],
        byte_w: &[f32],
        step_ids: &[i32],
        opt_step: i32,
        lr: f32,
        wd: f32,
    ) -> f32 {
        unsafe {
            cortex_train_spine_step(
                self.raw,
                p_bytes.as_ptr(),
                c_bytes.as_ptr(),
                tgt_bytes.as_ptr(),
                byte_w.as_ptr(),
                step_ids.as_ptr(),
                opt_step,
                lr,
                wd,
            )
        }
    }

    pub fn plastic_pair_init(&mut self, seed: u64) {
        unsafe { cortex_plastic_pair_init(self.raw, seed) };
    }

    pub fn train_plastic_pair_step(
        &mut self,
        p_bytes: &[u16],
        c_bytes: &[u16],
        tgt_bytes: &[u16],
        byte_w: &[f32],
        step_ids: &[i32],
        opt_step: i32,
        lr: f32,
        wd: f32,
    ) -> f32 {
        unsafe {
            cortex_train_plastic_pair_step(
                self.raw,
                p_bytes.as_ptr(),
                c_bytes.as_ptr(),
                tgt_bytes.as_ptr(),
                byte_w.as_ptr(),
                step_ids.as_ptr(),
                opt_step,
                lr,
                wd,
            )
        }
    }

    pub fn commit_plastic_pair(
        &mut self,
        col0: usize,
        col1: usize,
        proto0_prompts: &[String],
        proto1_prompts: &[String],
        seed: u64,
    ) -> std::io::Result<()> {
        let pack = |ps: &[String]| -> Vec<u16> {
            let mut buf = vec![CX_TOK_END; ps.len().max(1) * CX_P_BYTES];
            for (i, p) in ps.iter().enumerate() {
                let pb = encode_raw_prompt_bytes(p);
                buf[i * CX_P_BYTES..(i + 1) * CX_P_BYTES].copy_from_slice(&pb);
            }
            buf
        };
        let b0 = pack(proto0_prompts);
        let b1 = pack(proto1_prompts);
        let rc = unsafe {
            cortex_commit_plastic_pair(
                self.raw,
                col0 as i32,
                col1 as i32,
                b0.as_ptr(),
                proto0_prompts.len() as i32,
                b1.as_ptr(),
                proto1_prompts.len() as i32,
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("commit_plastic_pair rc={}", rc),
            ));
        }
        Ok(())
    }

    pub fn extract_centered_pholos(&mut self, prompts: &[String]) -> Vec<f32> {
        let n = prompts.len();
        let mut buf = vec![CX_TOK_END; n * CX_P_BYTES];
        for (i, p) in prompts.iter().enumerate() {
            let pb = encode_raw_prompt_bytes(p);
            buf[i * CX_P_BYTES..(i + 1) * CX_P_BYTES].copy_from_slice(&pb);
        }
        let mut out = vec![0.0f32; n * 1024];
        unsafe {
            cortex_extract_centered_pholos(self.raw, buf.as_ptr(), n as i32, out.as_mut_ptr());
        }
        out
    }

    pub fn commit_voronoi_pair(
        &mut self,
        col0: usize,
        col1: usize,
        centroid_1024: &[f32],
        seed: u64,
    ) -> std::io::Result<()> {
        assert_eq!(centroid_1024.len(), 1024);
        let rc = unsafe {
            cortex_commit_voronoi_pair(
                self.raw,
                col0 as i32,
                col1 as i32,
                centroid_1024.as_ptr(),
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("commit_voronoi_pair rc={}", rc),
            ));
        }
        Ok(())
    }

    pub fn eval_groundtruth_ce(&mut self, prompt: &str, reply: &str, use_atlas: bool) -> f32 {
        let pb = encode_raw_prompt_bytes(prompt);
        let mut tb = [CX_TOK_END; CX_C_BYTES];
        let rb = reply.as_bytes();
        let rlen = rb.len().min(CX_C_BYTES);
        for i in 0..rlen {
            tb[i] = rb[i] as u16;
        }
        unsafe {
            cortex_eval_groundtruth_ce(
                self.raw,
                pb.as_ptr(),
                tb.as_ptr(),
                rlen as i32,
                if use_atlas { 1 } else { 0 },
            )
        }
    }

    pub fn eval_super_ce(&mut self, cr: &SuperCrystal, use_atlas: bool) -> f32 {
        let fp = cr.full_prompt();
        let pb = encode_raw_prompt_bytes(&fp);
        let mut tb = [CX_TOK_END; CX_C_BYTES];
        let rb = cr.reply.as_bytes();
        let max_len = if cr.has_more { CX_C_BYTES - 1 } else { CX_C_BYTES };
        let rlen = rb.len().min(max_len);
        for i in 0..rlen {
            tb[i] = rb[i] as u16;
        }
        if cr.has_more && rlen < CX_C_BYTES {
            tb[rlen] = CX_TOK_CONT;
        }
        unsafe {
            cortex_eval_groundtruth_ce(
                self.raw,
                pb.as_ptr(),
                tb.as_ptr(),
                rlen as i32,
                if use_atlas { 1 } else { 0 },
            )
        }
    }

    pub fn zero_atlas_range(
        &mut self,
        layer_idx: usize,
        col_begin: usize,
        col_end: usize,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            cortex_zero_atlas_range(self.raw, layer_idx as i32, col_begin as i32, col_end as i32)
        };
        if rc != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("zero_atlas_range rc={}", rc),
            ));
        }
        Ok(())
    }

    pub fn hyper_abc_neurogenesis_range(
        &mut self,
        layer_idx: usize,
        col_begin: usize,
        col_end: usize,
        p_batches: &[u16],
        c_batches: &[u16],
        n_batches: usize,
        ridge: f32,
        tgt_scale: f32,
        seed: u64,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            cortex_hyper_abc_crystallize_range(
                self.raw,
                layer_idx as i32,
                col_begin as i32,
                col_end as i32,
                p_batches.as_ptr(),
                c_batches.as_ptr(),
                n_batches as i32,
                ridge,
                tgt_scale,
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("hyper_abc_range rc={}", rc)));
        }
        Ok(())
    }

    pub fn hyper_abc_crystallize_layer(
        &mut self,
        layer_idx: usize,
        p_batches: &[u16],
        c_batches: &[u16],
        n_batches: usize,
        ridge: f32,
        tgt_scale: f32,
        seed: u64,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            cortex_hyper_abc_crystallize_layer(
                self.raw,
                layer_idx as i32,
                p_batches.as_ptr(),
                c_batches.as_ptr(),
                n_batches as i32,
                ridge,
                tgt_scale,
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, format!("hyper_abc rc={}", rc)));
        }
        Ok(())
    }

    /// Reset 2.0 MB persistent HSRC + HEFM 16-layer Bi-Delta-Flow fast-weight working memory!
    pub fn relay_reset(&mut self) {
        unsafe { cortex_relay_reset(self.raw) };
    }

    /// HEFM: Absorb external verified evidence card (<=384B) directly into 16-layer Bi-Delta-Flow
    /// working memory S_relay in ~3.5ms at +0 MB extra VRAM! Returns GPU absorption latency in ms.
    pub fn absorb_evidence(&mut self, evidence_text: &str, weight: f32) -> f32 {
        let eb = encode_raw_prompt_bytes(evidence_text);
        let ms = unsafe { cortex_absorb_evidence(self.raw, eb.as_ptr(), weight) };
        (ms * 100.0).round() / 100.0
    }

    /// Proposal 17 — Stream-Cortex Arbitrary-Length Input Encoder (breaks 384B Retina ceiling!):
    /// Streams prompts up to 16,384+ bytes in 256B UTF-8 chunks through 16-layer Bi-Delta-Flow
    /// fast-weight state S_relay at strictly O(1) VRAM (+0 MB)! Returns `(chunks_streamed, total_ms)`.
    pub fn absorb_long_prompt_stream(&mut self, long_prompt: &str) -> (usize, f32) {
        let bytes = long_prompt.as_bytes();
        if bytes.len() <= CX_P_BYTES {
            return (0, 0.0);
        }
        let max_stream = bytes.len().min(16_384);
        let chunk_sz = 256usize;
        let mut pos = 0usize;
        let mut chunks = 0usize;
        let mut total_ms = 0.0f32;
        while pos < max_stream {
            let mut end = (pos + chunk_sz).min(max_stream);
            while end > pos && !long_prompt.is_char_boundary(end) {
                end -= 1;
            }
            if end == pos {
                break;
            }
            let seg = &long_prompt[pos..end];
            // Gently weight chunks so total norm stays bounded in S_relay
            let w = 0.22f32;
            total_ms += self.absorb_evidence(seg, w);
            chunks += 1;
            pos = end;
        }
        (chunks, (total_ms * 100.0).round() / 100.0)
    }

    /// UsefulAGI Plan v4: 4-Frame Holographic Crystallization with HSRC Canvas-Coordinate State-Relay + CCOA!
    pub fn crystallize_relay(
        &mut self,
        prompt: &str,
        canvas_idx: usize,
        use_atlas: bool,
        op_id: i32,
        keep_state: bool,
    ) -> CrystallizeResult {
        let full_prompt = format_relay_prompt(prompt, canvas_idx);
        let p_buf = encode_raw_prompt_bytes(&full_prompt);
        let mut raw = CortexCrystallizeOutRaw {
            frames: [[0u8; CX_C_BYTES]; 4],
            frame_lens: [0; 4],
            frame_energies: [0.0; 4],
            gpu_ttc_ms: 1.0,
            hot_cache_hits: 0,
            hot_cache_misses: 0,
            want_continue: 0,
        };
        unsafe {
            cortex_infer_crystallize_relay(
                self.raw,
                p_buf.as_ptr(),
                if use_atlas { 1 } else { 0 },
                op_id,
                if keep_state { 1 } else { 0 },
                &mut raw as *mut _,
            );
        }

        let mut frames = Vec::with_capacity(4);
        for f in 0..4 {
            let len = (raw.frame_lens[f] as usize).min(CX_C_BYTES);
            frames.push(decode_clean_utf8(&raw.frames[f][..len]));
        }
        let final_text = frames[3].clone();
        let out_bytes = final_text.len().max(1);
        let ttc_s = (raw.gpu_ttc_ms as f64 / 1000.0).max(1e-4);

        let mut hist = [0usize; 256];
        for &b in final_text.as_bytes() {
            hist[b as usize] += 1;
        }
        let n = final_text.len().max(1) as f64;
        let mut h_per_byte = 0.0f64;
        for &c in &hist {
            if c > 0 {
                let p = c as f64 / n;
                h_per_byte -= p * p.log2();
            }
        }
        let total_h_bits = h_per_byte * n;
        let kb_per_sec = ((out_bytes as f64 / 1024.0) / ttc_s) as f32;
        let h_bits_per_sec = (total_h_bits / ttc_s) as f32;
        let canvas_eq_toks = (CX_C_BYTES as f64) / 2.0; // 384 parallel bytes ≈ 192 legacy tokens
        let eq_tok_per_sec = (canvas_eq_toks / ttc_s) as f32;

        CrystallizeResult {
            frames,
            final_text,
            energies: raw.frame_energies,
            ttc_ms: (raw.gpu_ttc_ms * 100.0).round() / 100.0,
            output_bytes: out_bytes,
            kb_per_sec: (kb_per_sec * 10.0).round() / 10.0,
            h_bits_per_sec: h_bits_per_sec.round(),
            eq_tok_per_sec: eq_tok_per_sec.round(),
            hot_cache_hits: raw.hot_cache_hits,
            hot_cache_misses: raw.hot_cache_misses,
            want_continue: raw.want_continue != 0,
        }
    }

    /// Standard single-canvas 4-Frame Holographic Crystallization (stateless, FactPair + 2:4 Asymmetric Output).
    pub fn crystallize(&mut self, prompt: &str, use_atlas: bool) -> CrystallizeResult {
        self.crystallize_relay(prompt, 0, use_atlas, -1, false)
    }

    /// Useful AI Preview DEV O1: Snapshot GPU S_relay fast-weight working memory (~0.1ms) for V3 FEP-Tree branching!
    pub fn relay_snapshot(&self) -> (Vec<f32>, bool) {
        let tot = (self.cfg.layers as usize) * 32 * 32 * 32;
        let mut buf = vec![0.0f32; tot];
        let active = unsafe { cortex_relay_snapshot(self.raw, buf.as_mut_ptr()) };
        (buf, active > 0)
    }

    /// Useful AI Preview DEV O1: Restore GPU S_relay fast-weight working memory (~0.1ms) for V3 FEP-Tree backtracking!
    pub fn relay_restore(&mut self, state: &[f32], active: bool) {
        let tot = (self.cfg.layers as usize) * 32 * 32 * 32;
        if state.len() == tot {
            unsafe { cortex_relay_restore(self.raw, state.as_ptr(), if active { 1 } else { 0 }) };
        }
    }

    /// Useful AI Preview DEV O1: Export Frame-3 per-byte NLL entropy map [384] for V3 Probe & Anti-Garble Immune System!
    pub fn last_byte_nlls(&self) -> [f32; CX_C_BYTES] {
        let mut out = [0.0f32; CX_C_BYTES];
        unsafe { cortex_get_last_byte_nlls(self.raw, out.as_mut_ptr()) };
        out
    }

    /// Useful AI Preview DEV O1: Extract real Spine per-layer (x_n2, y_delta) pairs in BF16 for Tier-2 287.9B forge!
    pub fn extract_layer_deltas(&mut self, crystals: &[SuperCrystal], sample_indices: &[usize]) -> (Vec<u16>, Vec<u16>) {
        let n = sample_indices.len();
        let l = self.cfg.layers as usize;
        let mut p_all = vec![CX_TOK_END; n * CX_P_BYTES];
        let mut c_all = vec![CX_TOK_END; n * CX_C_BYTES];
        for (i, &idx) in sample_indices.iter().enumerate() {
            let cr = &crystals[idx];
            let pb = encode_raw_prompt_bytes(&cr.full_prompt());
            p_all[i * CX_P_BYTES..(i + 1) * CX_P_BYTES].copy_from_slice(&pb);
            let rb = cr.reply.as_bytes();
            let rlen = rb.len().min(CX_C_BYTES);
            for j in 0..rlen {
                c_all[i * CX_C_BYTES + j] = rb[j] as u16;
            }
        }
        let mut xn2 = vec![0u16; n * l * 1024];
        let mut yd = vec![0u16; n * l * 1024];
        unsafe {
            cortex_extract_layer_deltas(
                self.raw,
                p_all.as_ptr(),
                c_all.as_ptr(),
                n as i32,
                xn2.as_mut_ptr(),
                yd.as_mut_ptr(),
            );
        }
        (xn2, yd)
    }

    /// Useful AI Preview DEV O1: Forge contiguous batch of Tier-2 1.58-bit Ternary-SR Woodbury-Ridge basins!
    pub fn forge_tier2_t158_batch(
        &mut self,
        col_start: usize,
        n_pairs: usize,
        centroids_f32: &[f32],
        xn2_bf16: &[u16],
        yd_bf16: &[u16],
        ridge: f32,
        seed: u64,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            cortex_forge_tier2_t158_batch(
                self.raw,
                col_start as i32,
                n_pairs as i32,
                centroids_f32.as_ptr(),
                xn2_bf16.as_ptr(),
                yd_bf16.as_ptr(),
                ridge,
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("cortex_forge_tier2_t158_batch rc={}", rc),
            ));
        }
        Ok(())
    }

    /// Proposal 19 Phase B (Cortex Omega v7): Forge contiguous Tier-2 1.58-bit Ternary-SR basins
    /// using Rank-R (1 <= R <= 16) Block-Woodbury exact Cholesky inverse in GPU shared memory!
    pub fn forge_tier2_t158_rank16_batch(
        &mut self,
        col_start: usize,
        n_pairs: usize,
        rank_r: usize,
        centroids_f32: &[f32],
        xn2_bf16: &[u16],
        yd_bf16: &[u16],
        ridge: f32,
        seed: u64,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            cortex_forge_tier2_t158_rank16_batch(
                self.raw,
                col_start as i32,
                n_pairs as i32,
                rank_r as i32,
                centroids_f32.as_ptr(),
                xn2_bf16.as_ptr(),
                yd_bf16.as_ptr(),
                ridge,
                seed,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("cortex_forge_tier2_t158_rank16_batch rc={}", rc),
            ));
        }
        Ok(())
    }
}

impl Drop for CortexModel {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { cortex_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub fn encode_raw_prompt_bytes(prompt: &str) -> [u16; CX_P_BYTES] {
    let mut out = [CX_TOK_END; CX_P_BYTES];
    let bytes = prompt.as_bytes();
    let slice = if bytes.len() <= CX_P_BYTES {
        bytes
    } else {
        let mut start = bytes.len() - CX_P_BYTES;
        while start < bytes.len() && (bytes[start] & 0xC0) == 0x80 {
            start += 1;
        }
        &bytes[start..]
    };
    let n = slice.len().min(CX_P_BYTES);
    let offset = CX_P_BYTES - n;
    for i in 0..n {
        out[offset + i] = slice[i] as u16;
    }
    out
}

/// Extract clean trailing UTF-8 seam (<= `max_bytes`, default 64B) for HSRC multi-canvas relay!
pub fn extract_utf8_seam(text: &str, max_bytes: usize) -> String {
    let b = text.as_bytes();
    if b.len() <= max_bytes {
        return text.to_string();
    }
    let mut start = b.len() - max_bytes;
    while start < b.len() && (b[start] & 0xC0) == 0x80 {
        start += 1;
    }
    text[start..].to_string()
}

/// Proposal 16 — Orthogonal Prefix Relay Keys (breaks 0.995 P_holo collision across C1..Ck!):
/// Places a distinct high-entropy multi-byte prefix into Frame 0 so every continuation canvas
/// maps to a clean orthogonal cortical basin with zero cross-canvas typo interference!
const ORTHO_RELAY_KEYS: [&str; 12] = [
    "",
    "«R01|ALPHA|SEG_ONE_CONT|» ",
    "«R02|BETA|SEG_TWO_STRUCT|» ",
    "«R03|GAMMA|SEG_THREE_CORE|» ",
    "«R04|DELTA|SEG_FOUR_MYTH|» ",
    "«R05|EPSILON|SEG_FIVE_EDGE|» ",
    "«R06|ZETA|SEG_SIX_PROOF|» ",
    "«R07|ETA|SEG_SEVEN_CODE|» ",
    "«R08|THETA|SEG_EIGHT_CASE|» ",
    "«R09|IOTA|SEG_NINE_SYNTH|» ",
    "«R10|KAPPA|SEG_TEN_EXT|» ",
    "«R11|LAMBDA|SEG_ELEVEN_END|» ",
];

/// Canonical HSRC Phase-Invariant Orthogonal Canvas-Coordinate Prompt Formatter
/// (IDENTICAL between Proposal 15/16 training & inference!).
pub fn format_relay_prompt(prompt: &str, canvas_idx: usize) -> String {
    if canvas_idx == 0 {
        return prompt.to_string();
    }
    let key = if canvas_idx < ORTHO_RELAY_KEYS.len() {
        ORTHO_RELAY_KEYS[canvas_idx].to_string()
    } else {
        format!("«R{:02}|OMEGA|SEG_{}_CONT|» ", canvas_idx, canvas_idx * 17 + 3)
    };
    let max_body = CX_P_BYTES.saturating_sub(key.len() + 8);
    let p_trim = {
        let pb = prompt.as_bytes();
        if pb.len() <= max_body {
            prompt
        } else {
            let mut end = max_body;
            while end > 0 && !prompt.is_char_boundary(end) {
                end -= 1;
            }
            &prompt[..end]
        }
    };
    format!("{}{} [C{}]", key, p_trim, canvas_idx)
}

#[derive(Clone, Debug)]
pub struct SuperCrystal {
    pub prompt: String,
    pub seam: String,
    pub reply: String,
    pub has_more: bool,
    pub canvas_idx: usize,
    pub op_id: i32,
    pub weight: f32,
}

impl SuperCrystal {
    pub fn full_prompt(&self) -> String {
        format_relay_prompt(&self.prompt, self.canvas_idx)
    }
}

pub fn pack_super_batch(
    crystals: &[SuperCrystal],
    batch: usize,
    rng: &mut Rng,
    sid0_pct: usize,
    explicit_indices: Option<&[usize]>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<f32>, Vec<i32>, usize) {
    let mut p_bytes = vec![CX_TOK_END; batch * CX_P_BYTES];
    let mut c_bytes = vec![CX_TOK_MASK; batch * CX_C_BYTES];
    let mut tgt_bytes = vec![CX_TOK_END; batch * CX_C_BYTES];
    let mut byte_w = vec![0.0f32; batch * CX_C_BYTES];
    let mut step_ids = vec![0i32; batch];
    let mut raw_bytes_total = 0usize;

    let s1_cut = (sid0_pct + (100 - sid0_pct) * 42 / 100).min(95);
    let s2_cut = (sid0_pct + (100 - sid0_pct) * 75 / 100).min(98);

    for b in 0..batch {
        let idx = match explicit_indices {
            Some(ids) => ids[b % ids.len()] % crystals.len(),
            None => (rng.next_u64() as usize) % crystals.len(),
        };
        let cr = &crystals[idx];
        let full_p = cr.full_prompt();
        let pb = encode_raw_prompt_bytes(&full_p);
        p_bytes[b * CX_P_BYTES..(b + 1) * CX_P_BYTES].copy_from_slice(&pb);

        let rb = cr.reply.as_bytes();
        // Reserve at least 1 byte for CX_TOK_CONT when has_more == true so the relay signal is ALWAYS emitted!
        let max_len = if cr.has_more { CX_C_BYTES - 1 } else { CX_C_BYTES };
        let rlen = rb.len().min(max_len);
        raw_bytes_total += full_p.len().min(CX_P_BYTES) + rlen;

        let roll = (rng.next_u64() % 100) as usize;
        let (sid, mask_pct, flip_pct) = if roll < sid0_pct {
            (0i32, 100usize, 0usize)
        } else if roll < s1_cut {
            (1i32, 55usize, 0usize)
        } else if roll < s2_cut {
            (2i32, 24usize, 2usize)
        } else {
            (3i32, 8usize, 5usize)
        };
        step_ids[b] = sid;

        let coff = b * CX_C_BYTES;
        let term_tok = if cr.has_more { CX_TOK_CONT } else { CX_TOK_END };
        let mut i = 0usize;
        while i < CX_C_BYTES {
            if i < rlen {
                let ch_len = if (rb[i] & 0xE0) == 0xC0 && i + 1 < rlen {
                    2
                } else if (rb[i] & 0xF0) == 0xE0 && i + 2 < rlen {
                    3
                } else if (rb[i] & 0xF8) == 0xF0 && i + 3 < rlen {
                    4
                } else {
                    1
                };
                let grp_mask = ((rng.next_u64() % 100) as usize) < mask_pct;
                let char_aligned = (rng.next_u64() & 1) == 0;
                for k in 0..ch_len {
                    let pos = i + k;
                    let t = rb[pos] as u16;
                    tgt_bytes[coff + pos] = t;
                    let is_masked = if char_aligned { grp_mask } else { ((rng.next_u64() % 100) as usize) < mask_pct };
                    if is_masked {
                        c_bytes[coff + pos] = CX_TOK_MASK;
                    } else if flip_pct > 0 && ((rng.next_u64() % 100) as usize) < flip_pct {
                        c_bytes[coff + pos] = ((rng.next_u64() % 95) + 32) as u16;
                    } else {
                        c_bytes[coff + pos] = t;
                    }
                    let base_w = if is_masked { 2.00 } else { 0.65 };
                    byte_w[coff + pos] = base_w * cr.weight;
                }
                i += ch_len;
            } else {
                let tok = if i < rlen + 3 { term_tok } else { CX_TOK_END };
                tgt_bytes[coff + i] = tok;
                let is_masked = ((rng.next_u64() % 100) as usize) < mask_pct;
                c_bytes[coff + i] = if is_masked { CX_TOK_MASK } else { tok };
                let base_w = if i == rlen {
                    if cr.has_more { 2.20 } else { 1.40 }
                } else if i < rlen + 4 {
                    1.00
                } else {
                    0.12
                };
                byte_w[coff + i] = base_w * cr.weight;
                i += 1;
            }
        }
    }

    (p_bytes, c_bytes, tgt_bytes, byte_w, step_ids, raw_bytes_total)
}

pub fn decode_clean_utf8(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    s.replace('\u{FFFD}', "").replace('\0', "")
}

pub fn pack_zero_token_batch(
    engrams: &[(String, String, f32)],
    batch: usize,
    rng: &mut Rng,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<f32>, Vec<i32>, usize) {
    pack_zero_token_batch_ex(engrams, batch, rng, 40, None)
}

pub fn pack_zero_token_batch_ex(
    engrams: &[(String, String, f32)],
    batch: usize,
    rng: &mut Rng,
    sid0_pct: usize,
    explicit_indices: Option<&[usize]>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<f32>, Vec<i32>, usize) {
    let mut p_bytes = vec![CX_TOK_END; batch * CX_P_BYTES];
    let mut c_bytes = vec![CX_TOK_MASK; batch * CX_C_BYTES];
    let mut tgt_bytes = vec![CX_TOK_END; batch * CX_C_BYTES];
    let mut byte_w = vec![0.0f32; batch * CX_C_BYTES];
    let mut step_ids = vec![0i32; batch];
    let mut raw_bytes_total = 0usize;

    let s1_cut = (sid0_pct + (100 - sid0_pct) * 42 / 100).min(95);
    let s2_cut = (sid0_pct + (100 - sid0_pct) * 75 / 100).min(98);

    for b in 0..batch {
        let idx = match explicit_indices {
            Some(ids) => ids[b % ids.len()] % engrams.len(),
            None => (rng.next_u64() as usize) % engrams.len(),
        };
        let (ref pr, ref rep, weight) = engrams[idx];
        let pb = encode_raw_prompt_bytes(pr);
        p_bytes[b * CX_P_BYTES..(b + 1) * CX_P_BYTES].copy_from_slice(&pb);

        let rb = rep.as_bytes();
        let rlen = rb.len().min(CX_C_BYTES);
        raw_bytes_total += pr.len().min(CX_P_BYTES) + rlen;

        let roll = (rng.next_u64() % 100) as usize;
        let (sid, mask_pct, flip_pct) = if roll < sid0_pct {
            (0i32, 100usize, 0usize)
        } else if roll < s1_cut {
            (1i32, 55usize, 0usize)
        } else if roll < s2_cut {
            (2i32, 24usize, 2usize)
        } else {
            (3i32, 8usize, 5usize)
        };
        step_ids[b] = sid;

        let coff = b * CX_C_BYTES;
        let mut i = 0usize;
        while i < CX_C_BYTES {
            if i < rlen {
                let ch_len = if (rb[i] & 0xE0) == 0xC0 && i + 1 < rlen {
                    2
                } else if (rb[i] & 0xF0) == 0xE0 && i + 2 < rlen {
                    3
                } else if (rb[i] & 0xF8) == 0xF0 && i + 3 < rlen {
                    4
                } else {
                    1
                };
                let grp_mask = ((rng.next_u64() % 100) as usize) < mask_pct;
                let char_aligned = (rng.next_u64() & 1) == 0;
                for k in 0..ch_len {
                    let pos = i + k;
                    let t = rb[pos] as u16;
                    tgt_bytes[coff + pos] = t;
                    let is_masked = if char_aligned { grp_mask } else { ((rng.next_u64() % 100) as usize) < mask_pct };
                    if is_masked {
                        c_bytes[coff + pos] = CX_TOK_MASK;
                    } else if flip_pct > 0 && ((rng.next_u64() % 100) as usize) < flip_pct {
                        c_bytes[coff + pos] = ((rng.next_u64() % 95) + 32) as u16;
                    } else {
                        c_bytes[coff + pos] = t;
                    }
                    let base_w = if is_masked { 2.00 } else { 0.65 };
                    byte_w[coff + pos] = base_w * weight;
                }
                i += ch_len;
            } else {
                tgt_bytes[coff + i] = CX_TOK_END;
                let is_masked = ((rng.next_u64() % 100) as usize) < mask_pct;
                c_bytes[coff + i] = if is_masked { CX_TOK_MASK } else { CX_TOK_END };
                let base_w = if i < rlen + 4 { 1.20 } else { 0.12 };
                byte_w[coff + i] = base_w * weight;
                i += 1;
            }
        }
    }

    (p_bytes, c_bytes, tgt_bytes, byte_w, step_ids, raw_bytes_total)
}
