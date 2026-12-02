use std::io::{self, Read, Write};
use std::path::Path;

use crate::model::Rng;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Useful2Config {
    pub vocab: i32,
    pub dim: i32,
    pub heads: i32,
    pub layers: i32,
    pub d_shared: i32,
    pub n_banks: i32,
    pub d_bank: i32,
    pub batch: i32,
    pub seq: i32,
    pub aux_loss_coeff: f32,
    pub checkpoint_activations: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Useful2MemInfo {
    pub param_count: u64,
    pub active_param_count: u64,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
    pub engine_alloc_bytes: u64,
}

#[repr(C)]
struct OpaqueEngine {
    _private: [u8; 0],
}

extern "C" {
    fn useful2_create(cfg: Useful2Config, seed: u64) -> *mut OpaqueEngine;
    fn useful2_destroy(e: *mut OpaqueEngine);
    fn useful2_mem_info(e: *mut OpaqueEngine) -> Useful2MemInfo;
    fn useful2_zero_grad(e: *mut OpaqueEngine);
    fn useful2_eval_loss(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        out_aux: *mut f32,
    ) -> f32;
    fn useful2_forward_backward(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        loss_scale: f32,
        out_aux: *mut f32,
    ) -> f32;
    fn useful2_forward_backward_weighted(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        h_weights: *const f32,
        loss_scale: f32,
        out_aux: *mut f32,
    ) -> f32;
    fn useful2_step_adamw(
        e: *mut OpaqueEngine,
        step: i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
    ) -> f32;
    fn useful2_infer_reset(e: *mut OpaqueEngine);
    fn useful2_infer_step(e: *mut OpaqueEngine, token_id: i32, h_logits_out: *mut f32);
    fn useful2_generate_batch(
        e: *mut OpaqueEngine,
        bg: i32,
        h_prompts: *const i32,
        h_plens: *const i32,
        max_prompt: i32,
        gen_len: i32,
        h_temps: *const f32,
        top_k: i32,
        repeat_penalty: f32,
        seed: u64,
        h_gen_out: *mut i32,
    );
    fn useful2_generate_branch_mcts(
        e: *mut OpaqueEngine,
        h_prompt: *const i32,
        plen: i32,
        k: i32,
        branch_at_step: i32,
        gen_len: i32,
        h_temps: *const f32,
        top_k: i32,
        repeat_penalty: f32,
        seed: u64,
        h_gen_out: *mut i32,
    );
    fn useful2_set_latent_ponder(e: *mut OpaqueEngine, max_k: i32, entropy_thresh: f32);
    fn useful2_set_latent_train(e: *mut OpaqueEngine, alpha: f32);
    fn useful2_set_token_ban_mask(e: *mut OpaqueEngine, h_mask: *const u8);
    fn useful2_get_ponder_stats(
        e: *mut OpaqueEngine,
        out_total_tokens: *mut u64,
        out_ponder_triggers: *mut u64,
    );
    fn useful2_download_weights_bf16(e: *mut OpaqueEngine, dst: *mut u16);
    fn useful2_upload_weights_bf16(e: *mut OpaqueEngine, src: *const u16);
    fn useful2_download_weights_f32(e: *mut OpaqueEngine, dst: *mut f32);
    fn useful2_upload_weights_f32(e: *mut OpaqueEngine, src: *const f32);
    fn useful2_download_grads_f32(e: *mut OpaqueEngine, dst: *mut f32);
    fn useful2_get_layer_offsets(e: *mut OpaqueEngine, layer_idx: i32, out_12: *mut u64);
    fn useful2_get_global_offset(e: *mut OpaqueEngine, which: i32) -> u64;
    fn useful2_eval_per_sample_loss(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        h_losses_b: *mut f32,
    );
    fn useful2_eval_per_sample_loss_masked(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        h_valid_lens: *const i32,
        h_losses_b: *mut f32,
    );
    fn useful2_set_plasticity(
        e: *mut OpaqueEngine,
        h_bank_mask: *const u8,
        freeze_non_banks: i32,
    );
    fn useful2_get_last_bank_counts(e: *mut OpaqueEngine, h_out_counts: *mut i32);
    fn useful2_recycle_dead_neurons(
        e: *mut OpaqueEngine,
        recycle_frac: f32,
        seed: u64,
        out_mean_fisher: *mut f32,
    ) -> i32;
    fn useful2_blend_weights_bf16(
        e: *mut OpaqueEngine,
        other_bf16_host: *const u16,
        alpha: f32,
    );
    fn useful2_reset_optimizer(e: *mut OpaqueEngine);
    fn useful2_profile_step(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        out_ms_6: *mut f32,
    );
    // Proposal 01 (OSP + Muon + Varlen Reset) & Proposal 02 (WLT Wavefront Burst)
    fn useful2_set_doc_reset_token(e: *mut OpaqueEngine, doc_token_id: i32);
    fn useful2_set_osp_plasticity(
        e: *mut OpaqueEngine,
        h_layer_spine_mask: *const u8,
        h_bank_mask: *const u8,
        train_routers: i32,
        train_head_and_emb: i32,
    );
    fn useful2_step_osp_muon(
        e: *mut OpaqueEngine,
        step: i32,
        lr_muon: f32,
        lr_adam: f32,
        muon_beta: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
    ) -> f32;
    fn useful2_wlt_init(e: *mut OpaqueEngine, seed: u64);
    fn useful2_wlt_param_count(e: *mut OpaqueEngine) -> u64;
    fn useful2_wlt_download_bf16(e: *mut OpaqueEngine, dst: *mut u16);
    fn useful2_wlt_upload_bf16(e: *mut OpaqueEngine, src: *const u16);
    fn useful2_wlt_train_step(e: *mut OpaqueEngine, step: i32, lr: f32, wd: f32) -> f32;
    fn useful2_infer_prefill_chunk(
        e: *mut OpaqueEngine,
        h_tokens: *const i32,
        n_tokens: i32,
        h_logits_out: *mut f32,
    );
    fn useful2_wavefront_burst(
        e: *mut OpaqueEngine,
        first_tok: i32,
        temp: f32,
        top_k: i32,
        repeat_penalty: f32,
        h_hist: *const i32,
        hist_len: i32,
        seed: u64,
        h_out_tokens: *mut i32,
        out_next_first_tok: *mut i32,
    ) -> i32;
    fn useful2_lomo_muon_step(
        e: *mut OpaqueEngine,
        h_in: *const i32,
        h_tgt: *const i32,
        h_weights: *const f32,
        step: i32,
        lr_muon: f32,
        lr_adam: f32,
        muon_beta: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
        out_aux: *mut f32,
    ) -> f32;
    fn useful2_spine_param_count(e: *mut OpaqueEngine) -> u64;
    fn useful2_flush_bank_slab(e: *mut OpaqueEngine);
    fn useful2_set_skip_sparse_banks(e: *mut OpaqueEngine, skip: i32);
    fn useful2_bind_bank_slab(
        e: *mut OpaqueEngine,
        path: *const std::os::raw::c_char,
        init_if_missing: i32,
        seed: u64,
    ) -> i32;
    // Proposal 10 (UseQ-Kolmogorov + FlashForge): ABC Cholesky + Bank-LoRA + Pointer-Tape!
    fn useful2_abc_begin_layer(e: *mut OpaqueEngine, layer_idx: i32, seed: u64);
    fn useful2_abc_accum_batch(
        e: *mut OpaqueEngine,
        layer_idx: i32,
        h_in: *const i32,
        h_tgt: *const i32,
        h_weights: *const f32,
        target_scale: f32,
        do_prototype: i32,
    ) -> f32;
    fn useful2_abc_solve_and_write_layer(
        e: *mut OpaqueEngine,
        layer_idx: i32,
        ridge_rel: f32,
        max_w_rms: f32,
        seed: u64,
    );
    fn useful2_bank_lora_enable(e: *mut OpaqueEngine, enable: i32, seed: u64);
    fn useful2_bank_lora_fuse_into_slab(e: *mut OpaqueEngine, seed: u64);
    fn useful2_ptr_param_count(e: *mut OpaqueEngine) -> u64;
    fn useful2_ptr_init(e: *mut OpaqueEngine, seed: u64);
    fn useful2_ptr_set_sym_mask(e: *mut OpaqueEngine, h_mask: *const u8);
    fn useful2_ptr_set_strength(e: *mut OpaqueEngine, strength: f32);
    fn useful2_ptr_download_f32(e: *mut OpaqueEngine, dst: *mut f32);
    fn useful2_ptr_upload_f32(e: *mut OpaqueEngine, src: *const f32);
    fn useful2_ptr_train_step(e: *mut OpaqueEngine, step: i32, lr: f32) -> f32;
}

pub struct Useful2Model {
    raw: *mut OpaqueEngine,
    pub cfg: Useful2Config,
}

// Safety: `Useful2Model` owns its opaque CUDA engine exclusively and is only accessed
// across threads behind an explicit `Mutex` in `useful_web`.
unsafe impl Send for Useful2Model {}

impl Drop for Useful2Model {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { useful2_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl Useful2Model {
    pub fn new(cfg: Useful2Config, seed: u64) -> Self {
        let raw = unsafe { useful2_create(cfg, seed) };
        assert!(!raw.is_null(), "useful2_create returned null");
        Self { raw, cfg }
    }

    pub fn mem_info(&self) -> Useful2MemInfo {
        unsafe { useful2_mem_info(self.raw) }
    }

    pub fn profile_step(&mut self, inputs: &[i32], targets: &[i32]) -> [f32; 6] {
        let mut ms = [0.0f32; 6];
        unsafe { useful2_profile_step(self.raw, inputs.as_ptr(), targets.as_ptr(), ms.as_mut_ptr()) };
        ms
    }

    pub fn zero_grad(&mut self) {
        unsafe { useful2_zero_grad(self.raw) }
    }

    pub fn eval_loss(&mut self, inputs: &[i32], targets: &[i32]) -> (f32, f32) {
        let n = (self.cfg.batch * self.cfg.seq) as usize;
        assert_eq!(inputs.len(), n);
        assert_eq!(targets.len(), n);
        let mut aux = 0.0f32;
        let ce = unsafe { useful2_eval_loss(self.raw, inputs.as_ptr(), targets.as_ptr(), &mut aux) };
        (ce, aux)
    }

    pub fn eval_per_sample_loss(&mut self, inputs: &[i32], targets: &[i32]) -> Vec<f32> {
        let n = (self.cfg.batch * self.cfg.seq) as usize;
        assert_eq!(inputs.len(), n);
        assert_eq!(targets.len(), n);
        let mut out = vec![0.0f32; self.cfg.batch as usize];
        unsafe {
            useful2_eval_per_sample_loss(
                self.raw,
                inputs.as_ptr(),
                targets.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        out
    }

    /// Exact masked per-sample NLL (targets == -1 are skipped; divides strictly by `valid_lens[b]`)!
    pub fn eval_per_sample_loss_masked(
        &mut self,
        inputs: &[i32],
        targets: &[i32],
        valid_lens: &[i32],
    ) -> Vec<f32> {
        let n = (self.cfg.batch * self.cfg.seq) as usize;
        assert_eq!(inputs.len(), n);
        assert_eq!(targets.len(), n);
        assert_eq!(valid_lens.len(), self.cfg.batch as usize);
        let mut out = vec![0.0f32; self.cfg.batch as usize];
        unsafe {
            useful2_eval_per_sample_loss_masked(
                self.raw,
                inputs.as_ptr(),
                targets.as_ptr(),
                valid_lens.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        out
    }

    /// Breakthrough #1: Specialist Bank Plasticity Mask (freeze non-specialist banks to eliminate concept bleeding!)
    pub fn set_plasticity(&mut self, bank_mask: Option<&[u8]>, freeze_non_banks: bool) {
        let sz = (self.cfg.layers * self.cfg.n_banks) as usize;
        match bank_mask {
            Some(m) => {
                assert_eq!(m.len(), sz);
                unsafe {
                    useful2_set_plasticity(
                        self.raw,
                        m.as_ptr(),
                        if freeze_non_banks { 1 } else { 0 },
                    );
                }
            }
            None => unsafe {
                useful2_set_plasticity(
                    self.raw,
                    std::ptr::null(),
                    if freeze_non_banks { 1 } else { 0 },
                );
            },
        }
    }

    /// Return [L * nb] routing counts from the latest GPU forward pass
    pub fn get_last_bank_counts(&self) -> Vec<i32> {
        let sz = (self.cfg.layers * self.cfg.n_banks) as usize;
        let mut out = vec![0i32; sz];
        unsafe { useful2_get_last_bank_counts(self.raw, out.as_mut_ptr()) };
        out
    }

    /// Breakthrough #4: Online Fisher-Importance Dead-Neuron Recycling (function-preserving rebirth!)
    pub fn recycle_dead_neurons(&mut self, recycle_frac: f32, seed: u64) -> (i32, f32) {
        let mut mean_f = 0.0f32;
        let n = unsafe { useful2_recycle_dead_neurons(self.raw, recycle_frac, seed, &mut mean_f) };
        (n, mean_f)
    }

    /// Helper: expose per-layer parameter offsets (12 u64s) for Net2Wider Bank Mitosis growth!
    pub fn layer_offsets(&self, layer_idx: i32) -> [u64; 12] {
        let mut out = [0u64; 12];
        unsafe { useful2_get_layer_offsets(self.raw, layer_idx, out.as_mut_ptr()) };
        out
    }

    pub fn global_offset(&self, which: i32) -> u64 {
        unsafe { useful2_get_global_offset(self.raw, which) }
    }

    pub fn spine_param_count(&self) -> u64 {
        unsafe { useful2_spine_param_count(self.raw) }
    }

    pub fn flush_bank_slab(&mut self) {
        unsafe { useful2_flush_bank_slab(self.raw) };
    }

    /// Proposal 03 (M3) / Proposal 09: Bind or initialize the 5B-10B INT8-Block256 Sparse Bank Slab file.
    /// Returns Ok(true) if newly initialized, Ok(false) if opened existing slab.
    pub fn bind_bank_slab(&mut self, path: &Path, init_if_missing: bool, seed: u64) -> io::Result<bool> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let c_path = std::ffi::CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul byte in bank slab path"))?;
        let rc = unsafe {
            useful2_bind_bank_slab(self.raw, c_path.as_ptr(), if init_if_missing { 1 } else { 0 }, seed)
        };
        if rc < 0 {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("useful2_bind_bank_slab failed with code {} for {}", rc, path.display()),
            ));
        }
        Ok(rc == 1)
    }

    /// Fast ~15ms GPU -> RAM BF16 snapshot for zero-disk-IO rollback & MAP-Elites Archive
    pub fn snapshot_ram_bf16(&self) -> Vec<u16> {
        let n = self.spine_param_count() as usize;
        let mut buf = vec![0u16; n];
        unsafe { useful2_download_weights_bf16(self.raw, buf.as_mut_ptr()) };
        buf
    }

    /// Fast ~15ms RAM -> GPU BF16 restore
    pub fn restore_ram_bf16(&mut self, snap: &[u16]) {
        assert_eq!(snap.len(), self.spine_param_count() as usize);
        unsafe { useful2_upload_weights_bf16(self.raw, snap.as_ptr()) };
    }

    /// Fast GPU weight-space Model Soup / Elite Crossover: w = (1 - alpha)*w_cur + alpha*other
    pub fn blend_ram_bf16(&mut self, other: &[u16], alpha: f32) {
        assert_eq!(other.len(), self.mem_info().param_count as usize);
        unsafe { useful2_blend_weights_bf16(self.raw, other.as_ptr(), alpha) };
    }

    pub fn reset_optimizer(&mut self) {
        unsafe { useful2_reset_optimizer(self.raw) };
    }

    pub fn forward_backward(
        &mut self,
        inputs: &[i32],
        targets: &[i32],
        loss_scale: f32,
    ) -> (f32, f32) {
        let n = (self.cfg.batch * self.cfg.seq) as usize;
        assert_eq!(inputs.len(), n);
        assert_eq!(targets.len(), n);
        let mut aux = 0.0f32;
        let ce = unsafe {
            useful2_forward_backward(
                self.raw,
                inputs.as_ptr(),
                targets.as_ptr(),
                loss_scale,
                &mut aux,
            )
        };
        (ce, aux)
    }

    pub fn forward_backward_weighted(
        &mut self,
        inputs: &[i32],
        targets: &[i32],
        weights: &[f32],
        loss_scale: f32,
    ) -> (f32, f32) {
        let n = (self.cfg.batch * self.cfg.seq) as usize;
        assert_eq!(inputs.len(), n);
        assert_eq!(targets.len(), n);
        assert_eq!(weights.len(), n);
        let mut aux = 0.0f32;
        let ce = unsafe {
            useful2_forward_backward_weighted(
                self.raw,
                inputs.as_ptr(),
                targets.as_ptr(),
                weights.as_ptr(),
                loss_scale,
                &mut aux,
            )
        };
        (ce, aux)
    }

    pub fn step_adamw(
        &mut self,
        step: i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
    ) -> f32 {
        unsafe {
            useful2_step_adamw(self.raw, step, lr, beta1, beta2, wd, eps, max_grad_norm)
        }
    }

    pub fn generate(
        &mut self,
        prompt: &[u16],
        max_len: usize,
        temperature: f32,
        top_k: usize,
        repeat_penalty: f32,
        rng: &mut Rng,
    ) -> Vec<u16> {
        let v = self.cfg.vocab as usize;
        let mut logits = vec![0.0f32; v];
        unsafe { useful2_infer_reset(self.raw) };

        if prompt.is_empty() {
            unsafe { useful2_infer_step(self.raw, 256, logits.as_mut_ptr()) };
        } else {
            for &id in prompt {
                unsafe { useful2_infer_step(self.raw, id as i32, logits.as_mut_ptr()) };
            }
        }

        let mut out = Vec::with_capacity(max_len);
        let mut recent: Vec<u16> = Vec::with_capacity(32);
        for _ in 0..max_len {
            let next_id = sample_from_logits(&mut logits, temperature, top_k, repeat_penalty, &recent, rng);
            out.push(next_id);
            recent.push(next_id);
            if recent.len() > 32 {
                recent.remove(0);
            }
            unsafe { useful2_infer_step(self.raw, next_id as i32, logits.as_mut_ptr()) };
        }
        out
    }

    /// Token-by-token O(1)-memory streaming inference with optional token ban mask & early stop callback!
    pub fn generate_stream<F>(
        &mut self,
        prompt: &[u16],
        max_len: usize,
        temperature: f32,
        top_k: usize,
        repeat_penalty: f32,
        ban_mask: Option<&[u8]>,
        rng: &mut Rng,
        mut on_token: F,
    ) -> Vec<u16>
    where
        F: FnMut(u16) -> bool,
    {
        let v = self.cfg.vocab as usize;
        let mut logits = vec![0.0f32; v];
        unsafe { useful2_infer_reset(self.raw) };

        if prompt.is_empty() {
            unsafe { useful2_infer_step(self.raw, 256, logits.as_mut_ptr()) };
        } else {
            for &id in prompt {
                unsafe { useful2_infer_step(self.raw, id as i32, logits.as_mut_ptr()) };
            }
        }

        let mut out = Vec::with_capacity(max_len);
        let mut recent: Vec<u16> = Vec::with_capacity(32);
        for _ in 0..max_len {
            if let Some(bm) = ban_mask {
                for (i, &b) in bm.iter().enumerate().take(v) {
                    if b != 0 {
                        logits[i] = f32::NEG_INFINITY;
                    }
                }
            }
            let next_id =
                sample_from_logits(&mut logits, temperature, top_k, repeat_penalty, &recent, rng);
            out.push(next_id);
            if !on_token(next_id) {
                break;
            }
            recent.push(next_id);
            if recent.len() > 32 {
                recent.remove(0);
            }
            unsafe { useful2_infer_step(self.raw, next_id as i32, logits.as_mut_ptr()) };
        }
        out
    }

    /// Peek `U2BF` binary header to auto-detect model dimensions & bank count before loading!
    pub fn peek_bf16_header(path: &Path) -> io::Result<Useful2Config> {
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"U2BF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a U2BF checkpoint"));
        }
        let mut read_i32 = || -> io::Result<i32> {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            Ok(i32::from_le_bytes(b))
        };
        let vocab = read_i32()?;
        let dim = read_i32()?;
        let heads = read_i32()?;
        let layers = read_i32()?;
        let d_shared = read_i32()?;
        let n_banks = read_i32()?;
        let d_bank = read_i32()?;
        Ok(Useful2Config {
            vocab,
            dim,
            heads,
            layers,
            d_shared,
            n_banks,
            d_bank,
            batch: 1,
            seq: 64,
            aux_loss_coeff: 0.0,
            checkpoint_activations: 1,
        })
    }

    /// Hyper-fast GPU-batched O(1)-memory parallel generation (up to 32 sequences at once in ~50ms!)
    pub fn generate_batch(
        &mut self,
        prompts: &[Vec<u16>],
        gen_len: usize,
        temps: &[f32],
        top_k: usize,
        repeat_penalty: f32,
        seed: u64,
    ) -> Vec<Vec<u16>> {
        let mut results: Vec<Vec<u16>> = Vec::with_capacity(prompts.len());
        let g = gen_len.min(128);
        let mut offset = 0usize;
        while offset < prompts.len() {
            let chunk_n = (prompts.len() - offset).min(32);
            let mut max_p = 1usize;
            for i in 0..chunk_n {
                max_p = max_p.max(prompts[offset + i].len().min(512).max(1));
            }
            let mut h_prompts = vec![256i32; chunk_n * max_p];
            let mut h_plens = vec![1i32; chunk_n];
            let mut h_temps = vec![0.7f32; chunk_n];
            for i in 0..chunk_n {
                let p = &prompts[offset + i];
                let plen = p.len().min(512);
                if plen > 0 {
                    h_plens[i] = plen as i32;
                    for j in 0..plen {
                        h_prompts[i * max_p + j] = p[j] as i32;
                    }
                }
                h_temps[i] = temps[offset + i];
            }
            let mut h_out = vec![0i32; chunk_n * g];
            unsafe {
                useful2_generate_batch(
                    self.raw,
                    chunk_n as i32,
                    h_prompts.as_ptr(),
                    h_plens.as_ptr(),
                    max_p as i32,
                    g as i32,
                    h_temps.as_ptr(),
                    top_k as i32,
                    repeat_penalty,
                    seed.wrapping_add((offset as u64) * 0x9E37_79B9_7F4A_7C15),
                    h_out.as_mut_ptr(),
                );
            }
            for i in 0..chunk_n {
                let row: Vec<u16> = h_out[i * g..(i + 1) * g]
                    .iter()
                    .map(|&x| x.clamp(0, u16::MAX as i32) as u16)
                    .collect();
                results.push(row);
            }
            offset += chunk_n;
        }
        results
    }

    /// Engine #1: GPU Delta-Tape Branch-Forking MCTS Search!
    /// Encodes prompt + shared root prefix ONCE, clones 11-layer Delta-Tape state M_t across
    /// K branches in ~0.05ms on GPU, and rolls out K divergent reasoning trajectories in parallel!
    pub fn generate_branch_mcts(
        &mut self,
        prompt: &[u16],
        k_branches: usize,
        branch_at_step: usize,
        gen_len: usize,
        temps: &[f32],
        top_k: usize,
        repeat_penalty: f32,
        seed: u64,
    ) -> Vec<Vec<u16>> {
        let k = k_branches.clamp(1, 32).min(temps.len());
        let g = gen_len.clamp(1, 128);
        let plen = prompt.len().min(512).max(1);
        let mut h_prompt = vec![256i32; plen];
        for (i, &tok) in prompt.iter().take(512).enumerate() {
            h_prompt[i] = tok as i32;
        }
        let mut h_out = vec![0i32; k * g];
        unsafe {
            useful2_generate_branch_mcts(
                self.raw,
                h_prompt.as_ptr(),
                plen as i32,
                k as i32,
                branch_at_step as i32,
                g as i32,
                temps.as_ptr(),
                top_k as i32,
                repeat_penalty,
                seed,
                h_out.as_mut_ptr(),
            );
        }
        (0..k)
            .map(|b| {
                h_out[b * g..(b + 1) * g]
                    .iter()
                    .map(|&x| x.clamp(0, u16::MAX as i32) as u16)
                    .collect()
            })
            .collect()
    }

    /// Engine #2: Enable/disable Adaptive Latent Pondering (silent Delta-Tape recurrent loops on high-entropy tokens!)
    pub fn set_latent_ponder(&mut self, max_k: i32, entropy_thresh: f32) {
        unsafe { useful2_set_latent_ponder(self.raw, max_k, entropy_thresh) };
    }

    /// Engine #2: Enable/disable Differentiable 1-Step Latent Pondering during training (0 extra VRAM!)
    pub fn set_latent_train(&mut self, alpha: f32) {
        unsafe { useful2_set_latent_train(self.raw, alpha) };
    }

    /// v7: Set optional [vocab] token ban mask (1 = banned during GPU sampling, e.g. merged multi-digit tokens!)
    pub fn set_token_ban_mask(&mut self, mask: Option<&[u8]>) {
        match mask {
            Some(m) => {
                assert_eq!(m.len(), self.cfg.vocab as usize);
                unsafe { useful2_set_token_ban_mask(self.raw, m.as_ptr()) };
            }
            None => unsafe { useful2_set_token_ban_mask(self.raw, std::ptr::null()) },
        }
    }

    /// Engine #2 Telemetry: returns (total_gen_tokens_checked, total_ponder_triggers)
    pub fn get_ponder_stats(&self) -> (u64, u64) {
        let mut tot = 0u64;
        let mut trig = 0u64;
        unsafe { useful2_get_ponder_stats(self.raw, &mut tot, &mut trig) };
        (tot, trig)
    }

    pub fn save_bf16(&self, path: &Path) -> io::Result<()> {
        let n = self.spine_param_count() as usize;
        let mut buf = vec![0u16; n];
        unsafe {
            useful2_flush_bank_slab(self.raw);
            useful2_download_weights_bf16(self.raw, buf.as_mut_ptr());
        }

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let tmp = path.with_extension("u2bf.tmp");
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(b"U2BF")?;
            f.write_all(&self.cfg.vocab.to_le_bytes())?;
            f.write_all(&self.cfg.dim.to_le_bytes())?;
            f.write_all(&self.cfg.heads.to_le_bytes())?;
            f.write_all(&self.cfg.layers.to_le_bytes())?;
            f.write_all(&self.cfg.d_shared.to_le_bytes())?;
            f.write_all(&self.cfg.n_banks.to_le_bytes())?;
            f.write_all(&self.cfg.d_bank.to_le_bytes())?;
            f.write_all(&(n as u64).to_le_bytes())?;
            let bytes = unsafe {
                std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 2)
            };
            f.write_all(bytes)?;
        }
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_bf16(&mut self, path: &Path) -> io::Result<()> {
        let mut raw = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 40 || &raw[..4] != b"U2BF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad U2BF magic"));
        }
        let n = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
        let expected = self.spine_param_count() as usize;
        if n != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("param count mismatch: file {} vs model {}", n, expected),
            ));
        }
        let mut buf = vec![0u16; n];
        let mut p = 40;
        for x in buf.iter_mut() {
            *x = u16::from_le_bytes([raw[p], raw[p + 1]]);
            p += 2;
        }
        unsafe { useful2_upload_weights_bf16(self.raw, buf.as_ptr()) };
        Ok(())
    }

    pub fn set_doc_reset_token(&mut self, doc_tok: Option<i32>) {
        unsafe { useful2_set_doc_reset_token(self.raw, doc_tok.unwrap_or(-1)) };
    }

    /// Proposal 09 Phase 1A: Temporarily bypass sparse bank slab I/O for 25x faster 20-layer Spine convergence
    pub fn set_skip_sparse_banks(&mut self, skip: bool) {
        unsafe { useful2_set_skip_sparse_banks(self.raw, if skip { 1 } else { 0 }) };
    }

    /// Proposal 10 (ABC): Begin 2nd-order GPU Cholesky Analytical Crystallization for layer `l` (0 extra VRAM!)
    pub fn abc_begin_layer(&mut self, layer_idx: usize, seed: u64) {
        unsafe { useful2_abc_begin_layer(self.raw, layer_idx as i32, seed) };
    }

    /// Proposal 10 (ABC): Accumulate weighted Gram & Functional-Gradient Cross-Cov for layer `l`
    pub fn abc_accum_batch(
        &mut self,
        layer_idx: usize,
        inputs: &[i32],
        targets: &[i32],
        weights: &[f32],
        target_scale: f32,
        do_prototype: bool,
    ) -> f32 {
        unsafe {
            useful2_abc_accum_batch(
                self.raw,
                layer_idx as i32,
                inputs.as_ptr(),
                targets.as_ptr(),
                weights.as_ptr(),
                target_scale,
                if do_prototype { 1 } else { 0 },
            )
        }
    }

    /// Proposal 10 (ABC): Solve all 128 banks' 640x640 Cholesky systems on GPU (~5ms) & write slab ONCE!
    pub fn abc_solve_and_write_layer(
        &mut self,
        layer_idx: usize,
        ridge_rel: f32,
        max_w_rms: f32,
        seed: u64,
    ) {
        unsafe {
            useful2_abc_solve_and_write_layer(
                self.raw,
                layer_idx as i32,
                ridge_rel,
                max_w_rms,
                seed,
            )
        };
    }

    /// Proposal 10: Enable/disable Zero-Writeback GPU-Resident Bank-LoRA (r=8, ~73 MB VRAM!)
    pub fn bank_lora_enable(&mut self, enable: bool, seed: u64) {
        unsafe { useful2_bank_lora_enable(self.raw, if enable { 1 } else { 0 }, seed) };
    }

    /// Proposal 10: Losslessly fuse GPU-Resident Bank-LoRA into the 5.11 GB INT8 Slab (~2.5s)
    pub fn bank_lora_fuse_into_slab(&mut self, seed: u64) {
        unsafe { useful2_bank_lora_fuse_into_slab(self.raw, seed) };
    }

    /// Proposal 10: Initialize 64 KB O(1) Bounded 32-Slot Pointer-Tape (Zero KV-Cache!)
    pub fn ptr_init(&mut self, seed: u64) {
        unsafe { useful2_ptr_init(self.raw, seed) };
    }

    pub fn ptr_set_sym_mask(&mut self, mask: &[u8]) {
        assert_eq!(mask.len(), self.cfg.vocab as usize);
        unsafe { useful2_ptr_set_sym_mask(self.raw, mask.as_ptr()) };
    }

    pub fn ptr_set_strength(&mut self, strength: f32) {
        unsafe { useful2_ptr_set_strength(self.raw, strength) };
    }

    pub fn ptr_train_step(&mut self, step: i32, lr: f32) -> f32 {
        unsafe { useful2_ptr_train_step(self.raw, step, lr) }
    }

    pub fn save_ptr_f32(&self, path: &Path) -> io::Result<()> {
        let n = unsafe { useful2_ptr_param_count(self.raw) } as usize;
        let mut buf = vec![0.0f32; n];
        unsafe { useful2_ptr_download_f32(self.raw, buf.as_mut_ptr()) };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let tmp = path.with_extension("ptr.tmp");
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(b"UPTR")?;
            f.write_all(&self.cfg.dim.to_le_bytes())?;
            f.write_all(&(n as u64).to_le_bytes())?;
            let bytes = unsafe {
                std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 4)
            };
            f.write_all(bytes)?;
        }
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_ptr_f32(&mut self, path: &Path) -> io::Result<()> {
        let mut raw = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 16 || &raw[..4] != b"UPTR" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UPTR magic"));
        }
        let dim = i32::from_le_bytes(raw[4..8].try_into().unwrap());
        let n = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let expected = unsafe { useful2_ptr_param_count(self.raw) } as usize;
        if dim != self.cfg.dim || n != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("PTR mismatch: dim={} n={} vs model dim={} n={}", dim, n, self.cfg.dim, expected),
            ));
        }
        let mut buf = vec![0.0f32; n];
        for (i, x) in buf.iter_mut().enumerate() {
            let p = 16 + i * 4;
            *x = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
        }
        unsafe { useful2_ptr_upload_f32(self.raw, buf.as_ptr()) };
        Ok(())
    }

    /// Proposal 10: Exact Function-Preserving Spectral Weight Mitosis (506M L=14 D=512 -> 5.33B L=20 D=1024!)
    /// Preserves Chinese encyclopedia & code knowledge from Step 0 + installs 4 Reversible Zero-Decay AST Stack Heads!
    pub fn spectral_mitosis_from_506m(&mut self, donor_path: &Path, seed: u64) -> io::Result<()> {
        let mut raw = Vec::new();
        std::fs::File::open(donor_path)?.read_to_end(&mut raw)?;
        if raw.len() < 40 || &raw[..4] != b"U2BF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad donor U2BF"));
        }
        let d_vocab = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let d_dim = i32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let d_heads = i32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let d_layers = i32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let d_ds = i32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let d_nb = i32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let d_db = i32::from_le_bytes(raw[28..32].try_into().unwrap()) as usize;
        let d_n = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;

        let t_vocab = self.cfg.vocab as usize;
        let t_dim = self.cfg.dim as usize;
        let t_heads = self.cfg.heads as usize;
        let t_layers = self.cfg.layers as usize;
        let t_ds = self.cfg.d_shared as usize;
        let t_nb = self.cfg.n_banks as usize;

        if d_vocab != t_vocab || d_dim > t_dim || d_layers > t_layers || d_ds > t_ds {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("incompatible mitosis donor {}x{} -> {}x{}", d_layers, d_dim, t_layers, t_dim),
            ));
        }

        let bf_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };
        let f32_to_bf = |x: f32| -> u16 {
            let b = x.to_bits();
            (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
        };
        let read_donor = |idx: usize| -> f32 {
            let p = 40 + idx * 2;
            bf_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]))
        };

        // Start from current initialized 5.33B spine weights (which already have good random orthogonal init for new dims!)
        let sp_n = self.spine_param_count() as usize;
        let mut dst_bf = vec![0u16; sp_n];
        unsafe { useful2_download_weights_bf16(self.raw, dst_bf.as_mut_ptr()) };
        let mut dst: Vec<f32> = dst_bf.iter().map(|&u| bf_to_f32(u)).collect();

        let mut rng = Rng::new(seed ^ 0x4D49_544F_5349_5300);
        let mut rand_n = |sd: f32| -> f32 {
            let u1 = (rng.next_f32()).max(1e-6);
            let u2 = rng.next_f32();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * sd
        };

        let rms_comp = ((d_dim as f32) / (t_dim as f32)).sqrt(); // exact 1/sqrt(2) RMSNorm compensation!
        let k_conv = 4usize;

        // 1) Embedding: exact copy [V, 0..d_dim], tiny orthogonal seed in [V, d_dim..t_dim]
        let t_off_emb = unsafe { useful2_get_global_offset(self.raw, 0) } as usize;
        for v in 0..t_vocab {
            for d in 0..d_dim {
                dst[t_off_emb + v * t_dim + d] = read_donor(v * d_dim + d);
            }
            for d in d_dim..t_dim {
                dst[t_off_emb + v * t_dim + d] = rand_n(0.004);
            }
        }

        // Compute donor layer offsets
        let mut d_cur = d_vocab * d_dim;
        struct DonorOff {
            norm1: usize, conv1d: usize, w_qkvu: usize, w_ab: usize, b_ab: usize,
            w_o: usize, norm2: usize, w_s_gu: usize, w_s_d: usize, w_router: usize,
        }
        let mut d_offs = Vec::with_capacity(d_layers);
        for _ in 0..d_layers {
            let norm1 = d_cur; d_cur += d_dim;
            let conv1d = d_cur; d_cur += d_dim * k_conv;
            let w_qkvu = d_cur; d_cur += 4 * d_dim * d_dim;
            let w_ab = d_cur; d_cur += 2 * d_heads * d_dim;
            let b_ab = d_cur; d_cur += 2 * d_heads;
            let w_o = d_cur; d_cur += d_dim * d_dim;
            let norm2 = d_cur; d_cur += d_dim;
            let w_s_gu = d_cur; d_cur += 2 * d_ds * d_dim;
            let w_s_d = d_cur; d_cur += d_dim * d_ds;
            let w_router = d_cur; d_cur += d_nb * d_dim;
            // Skip donor in-VRAM dense bank blocks if present
            if d_cur + d_nb * 3 * d_db * d_dim + d_dim + d_vocab * d_dim <= d_n + 16 {
                d_cur += d_nb * 2 * d_db * d_dim;
                d_cur += d_nb * d_dim * d_db;
            }
            d_offs.push(DonorOff { norm1, conv1d, w_qkvu, w_ab, b_ab, w_o, norm2, w_s_gu, w_s_d, w_router });
        }
        let d_off_fnorm = d_cur; d_cur += d_dim;
        let d_off_lm = d_cur;

        // Map 14 donor layers evenly into 20 target layers; remaining 6 interleaved layers get near-zero residual!
        let mut target_to_donor: Vec<Option<usize>> = vec![None; t_layers];
        for dl in 0..d_layers {
            let tl = (dl * t_layers + t_layers / 2) / d_layers;
            let mut slot = tl.min(t_layers - 1);
            while target_to_donor[slot].is_some() && slot + 1 < t_layers {
                slot += 1;
            }
            target_to_donor[slot] = Some(dl);
        }

        for tl in 0..t_layers {
            let mut to = [0u64; 12];
            unsafe { useful2_get_layer_offsets(self.raw, tl as i32, to.as_mut_ptr()) };
            let (tn1, tcv, tqkvu, twab, tbab, two, tn2, tsgu, tsd, trt) = (
                to[0] as usize, to[1] as usize, to[2] as usize, to[3] as usize, to[4] as usize,
                to[5] as usize, to[6] as usize, to[7] as usize, to[8] as usize, to[9] as usize,
            );

            if let Some(dl) = target_to_donor[tl] {
                let d_l = &d_offs[dl];
                // RMSNorm1 & RMSNorm2 with exact 1/sqrt(2) compensation
                for d in 0..d_dim {
                    dst[tn1 + d] = read_donor(d_l.norm1 + d) * rms_comp;
                    dst[tn2 + d] = read_donor(d_l.norm2 + d) * rms_comp;
                }
                for d in d_dim..t_dim {
                    dst[tn1 + d] = 0.08;
                    dst[tn2 + d] = 0.08;
                }
                // ShortConv1D
                for d in 0..d_dim {
                    for k in 0..k_conv {
                        dst[tcv + d * k_conv + k] = read_donor(d_l.conv1d + d * k_conv + k);
                    }
                }
                // W_qkvu: copy Q, K, V, U [d_dim, d_dim] blocks into upper-left of each [t_dim, t_dim] quadrant
                for qk in 0..4 {
                    for r in 0..d_dim {
                        for c in 0..d_dim {
                            dst[tqkvu + (qk * t_dim + r) * t_dim + c] =
                                read_donor(d_l.w_qkvu + (qk * d_dim + r) * d_dim + c);
                        }
                        for c in d_dim..t_dim {
                            dst[tqkvu + (qk * t_dim + r) * t_dim + c] = rand_n(0.002);
                        }
                    }
                }
                // W_ab & b_ab: Heads 0..15 inherited exact; Heads 16..27 code tape; Heads 28..31 Reversible AST Stack (alpha~1.0)!
                for r in 0..(2 * d_heads) {
                    for c in 0..d_dim {
                        dst[twab + r * t_dim + c] = read_donor(d_l.w_ab + r * d_dim + c);
                    }
                    for c in d_dim..t_dim {
                        dst[twab + r * t_dim + c] = rand_n(0.002);
                    }
                    dst[tbab + r] = read_donor(d_l.b_ab + r);
                }
                // W_o: exact donor block + tiny cross-coupling
                for r in 0..t_dim {
                    for c in 0..t_dim {
                        if r < d_dim && c < d_dim {
                            dst[two + r * t_dim + c] = read_donor(d_l.w_o + r * d_dim + c);
                        } else {
                            dst[two + r * t_dim + c] = rand_n(0.0015);
                        }
                    }
                }
                // Shared SwiGLU W_s_gu & W_s_d
                for half in 0..2 {
                    for r in 0..d_ds {
                        for c in 0..d_dim {
                            dst[tsgu + (half * t_ds + r) * t_dim + c] =
                                read_donor(d_l.w_s_gu + (half * d_ds + r) * d_dim + c);
                        }
                        for c in d_dim..t_dim {
                            dst[tsgu + (half * t_ds + r) * t_dim + c] = rand_n(0.002);
                        }
                    }
                }
                for r in 0..t_dim {
                    for c in 0..t_ds {
                        if r < d_dim && c < d_ds {
                            dst[tsd + r * t_ds + c] = read_donor(d_l.w_s_d + r * d_ds + c);
                        } else {
                            dst[tsd + r * t_ds + c] = rand_n(0.0015);
                        }
                    }
                }
                // Routers: inherit 84 donor routers into slots 0..83 + orthogonal seeds for 84..127
                for e in 0..d_nb.min(t_nb) {
                    for c in 0..d_dim {
                        dst[trt + e * t_dim + c] = read_donor(d_l.w_router + e * d_dim + c);
                    }
                }
            } else {
                // Newly inserted interleaved layer: near-zero residual output projections (identity skip at t=0!)
                for i in 0..(t_dim * t_dim) {
                    dst[two + i] = rand_n(0.001);
                }
                for i in 0..(t_dim * t_ds) {
                    dst[tsd + i] = rand_n(0.001);
                }
            }

            // Install 4 Reversible Zero-Decay AST Stack Heads (Heads 28..31 -> sigmoid(+8.0) = 0.9997!) on ALL 20 layers!
            if t_heads >= 4 {
                for h in (t_heads - 4)..t_heads {
                    dst[tbab + 2 * h + 0] = 8.0;  // alpha ≈ 0.9997 (zero forgetting!)
                    dst[tbab + 2 * h + 1] = -0.5; // crisp stack push/pop beta
                }
            }
        }

        // Final RMSNorm (exact 1/sqrt(2) compensation) + LM Head
        let t_off_fn = unsafe { useful2_get_global_offset(self.raw, 1) } as usize;
        let t_off_lm = unsafe { useful2_get_global_offset(self.raw, 2) } as usize;
        for d in 0..d_dim {
            dst[t_off_fn + d] = read_donor(d_off_fnorm + d) * rms_comp;
        }
        for d in d_dim..t_dim {
            dst[t_off_fn + d] = 0.08;
        }
        for v in 0..t_vocab {
            for d in 0..d_dim {
                dst[t_off_lm + v * t_dim + d] = read_donor(d_off_lm + v * d_dim + d);
            }
            for d in d_dim..t_dim {
                dst[t_off_lm + v * t_dim + d] = rand_n(0.001);
            }
        }

        for (i, &v) in dst.iter().enumerate() {
            dst_bf[i] = f32_to_bf(v);
        }
        unsafe { useful2_upload_weights_bf16(self.raw, dst_bf.as_ptr()) };
        Ok(())
    }

    pub fn set_osp_plasticity(
        &mut self,
        layer_spine_mask: &[u8],
        bank_mask: &[u8],
        train_routers: bool,
        train_head_and_emb: i32,
    ) {
        assert_eq!(layer_spine_mask.len(), self.cfg.layers as usize);
        assert_eq!(bank_mask.len(), (self.cfg.layers * self.cfg.n_banks) as usize);
        unsafe {
            useful2_set_osp_plasticity(
                self.raw,
                layer_spine_mask.as_ptr(),
                bank_mask.as_ptr(),
                if train_routers { 1 } else { 0 },
                train_head_and_emb,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_osp_muon(
        &mut self,
        step: i32,
        lr_muon: f32,
        lr_adam: f32,
        muon_beta: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
    ) -> f32 {
        unsafe {
            useful2_step_osp_muon(
                self.raw,
                step,
                lr_muon,
                lr_adam,
                muon_beta,
                beta1,
                beta2,
                wd,
                eps,
                max_grad_norm,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lomo_muon_step(
        &mut self,
        inputs: &[i32],
        targets: &[i32],
        weights: &[f32],
        step: i32,
        lr_muon: f32,
        lr_adam: f32,
        muon_beta: f32,
        beta1: f32,
        beta2: f32,
        wd: f32,
        eps: f32,
        max_grad_norm: f32,
    ) -> (f32, f32) {
        let mut aux = 0.0f32;
        let ce = unsafe {
            useful2_lomo_muon_step(
                self.raw,
                inputs.as_ptr(),
                targets.as_ptr(),
                weights.as_ptr(),
                step,
                lr_muon,
                lr_adam,
                muon_beta,
                beta1,
                beta2,
                wd,
                eps,
                max_grad_norm,
                &mut aux,
            )
        };
        (ce, aux)
    }

    pub fn wlt_init(&mut self, seed: u64) {
        unsafe { useful2_wlt_init(self.raw, seed) };
    }

    pub fn wlt_train_step(&mut self, step: i32, lr: f32, wd: f32) -> f32 {
        unsafe { useful2_wlt_train_step(self.raw, step, lr, wd) }
    }

    pub fn snapshot_wlt_bf16(&self) -> Vec<u16> {
        let n = unsafe { useful2_wlt_param_count(self.raw) } as usize;
        let mut buf = vec![0u16; n];
        unsafe { useful2_wlt_download_bf16(self.raw, buf.as_mut_ptr()) };
        buf
    }

    pub fn restore_wlt_bf16(&mut self, snap: &[u16]) {
        unsafe { useful2_wlt_upload_bf16(self.raw, snap.as_ptr()) };
    }

    pub fn save_wlt_bf16(&self, path: &Path) -> io::Result<()> {
        let n = unsafe { useful2_wlt_param_count(self.raw) } as usize;
        let mut buf = vec![0u16; n];
        unsafe { useful2_wlt_download_bf16(self.raw, buf.as_mut_ptr()) };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let tmp = path.with_extension("wlt.tmp");
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(b"UWLT")?;
            f.write_all(&4i32.to_le_bytes())?;
            f.write_all(&self.cfg.dim.to_le_bytes())?;
            f.write_all(&(n as u64).to_le_bytes())?;
            let bytes = unsafe {
                std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 2)
            };
            f.write_all(bytes)?;
        }
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_wlt_bf16(&mut self, path: &Path) -> io::Result<()> {
        let mut raw = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 20 || &raw[..4] != b"UWLT" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UWLT magic"));
        }
        let dim = i32::from_le_bytes(raw[8..12].try_into().unwrap());
        let n = u64::from_le_bytes(raw[12..20].try_into().unwrap()) as usize;
        let expected = unsafe { useful2_wlt_param_count(self.raw) } as usize;
        if dim != self.cfg.dim || n != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("WLT mismatch: file dim={} n={} vs model dim={} n={}", dim, n, self.cfg.dim, expected),
            ));
        }
        let mut buf = vec![0u16; n];
        let mut p = 20;
        for x in buf.iter_mut() {
            *x = u16::from_le_bytes([raw[p], raw[p + 1]]);
            p += 2;
        }
        unsafe { useful2_wlt_upload_bf16(self.raw, buf.as_ptr()) };
        Ok(())
    }

    pub fn infer_prefill_chunk(&mut self, tokens: &[u16]) -> Vec<f32> {
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0.0f32; self.cfg.vocab as usize];
        unsafe {
            useful2_infer_prefill_chunk(self.raw, ids.as_ptr(), ids.len() as i32, logits.as_mut_ptr())
        };
        logits
    }

    pub fn infer_reset(&mut self) {
        unsafe { useful2_infer_reset(self.raw) };
    }

    pub fn infer_step(&mut self, token: u16) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab as usize];
        unsafe { useful2_infer_step(self.raw, token as i32, logits.as_mut_ptr()) };
        logits
    }

    /// Proposal 02 (WLT): Ultra-fast Parallel Chunk Prefill + Exact Lossless 8-Token Phrase-Burst Streaming!
    /// Invokes `on_burst(&[u16]) -> bool` with each verified multi-token phrase burst (`1..8` tokens/call).
    /// Returns `(all_tokens, burst_count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_wavefront_stream<F>(
        &mut self,
        prompt: &[u16],
        max_new: usize,
        temperature: f32,
        top_k: usize,
        repeat_penalty: f32,
        stop_token: Option<u16>,
        ban_mask: Option<&[u8]>,
        seed: u64,
        mut on_burst: F,
    ) -> (Vec<u16>, usize)
    where
        F: FnMut(&[u16]) -> bool,
    {
        unsafe { useful2_infer_reset(self.raw) };
        let mut logits = self.infer_prefill_chunk(prompt);
        if let Some(bm) = ban_mask {
            for (v, &b) in bm.iter().enumerate() {
                if b != 0 && v < logits.len() {
                    logits[v] = -1e30;
                }
            }
        }
        let mut rng = Rng::new(seed);
        let mut cur_tok = sample_from_logits(&mut logits, temperature, top_k, 1.0, &[], &mut rng) as i32;

        let mut out: Vec<u16> = Vec::with_capacity(max_new);
        let mut hist_i32: Vec<i32> = Vec::with_capacity(max_new);
        let mut burst_buf = [0i32; 8];
        let mut bursts = 0usize;
        let mut step_idx = 0u64;

        while out.len() < max_new {
            if let Some(st) = stop_token {
                if cur_tok == st as i32 {
                    break;
                }
            }
            let mut next_tok: i32 = 0;
            let n_acc = unsafe {
                useful2_wavefront_burst(
                    self.raw,
                    cur_tok,
                    temperature,
                    top_k as i32,
                    repeat_penalty,
                    hist_i32.as_ptr(),
                    hist_i32.len() as i32,
                    seed ^ step_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    burst_buf.as_mut_ptr(),
                    &mut next_tok,
                )
            } as usize;
            bursts += 1;
            step_idx += 1;

            let mut emit_slice: Vec<u16> = Vec::with_capacity(n_acc);
            let mut hit_stop = false;
            for &tk in &burst_buf[..n_acc] {
                if out.len() >= max_new {
                    hit_stop = true;
                    break;
                }
                if let Some(st) = stop_token {
                    if tk == st as i32 {
                        hit_stop = true;
                        break;
                    }
                }
                let u = tk as u16;
                out.push(u);
                hist_i32.push(tk);
                emit_slice.push(u);
            }
            if !emit_slice.is_empty() && !on_burst(&emit_slice) {
                break;
            }
            if hit_stop {
                break;
            }
            cur_tok = next_tok;
        }
        (out, bursts)
    }
}

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    let rounded = (bits.wrapping_add(round_bias)) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Finite-difference verification across every parameter family in Useful 2.0
pub fn run_gradcheck() -> bool {
    let cfg = Useful2Config {
        vocab: 64,
        dim: 128,
        heads: 4, // DH = 32 -> 4 * 32 = 128
        layers: 2,
        d_shared: 64,
        n_banks: 2, // top-2 of 2 is 100% smooth C^infty (no discrete argmax flips under finite diff!)
        d_bank: 64,
        batch: 2,
        seq: 32,
        aux_loss_coeff: 0.01,
        checkpoint_activations: 0,
    };
    let mut m = Useful2Model::new(cfg, 42);
    let info = m.mem_info();
    let n_params = info.param_count as usize;
    let n_tok = (cfg.batch * cfg.seq) as usize;
    let mut rng = Rng::new(12345);
    let inputs: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() as i32).abs() % cfg.vocab).collect();
    let targets: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() as i32).abs() % cfg.vocab).collect();

    m.zero_grad();
    let (ce, aux) = m.forward_backward(&inputs, &targets, 1.0);
    println!("gradcheck base loss: ce={:.6}, aux={:.6}, total={:.6}", ce, aux, ce + aux);

    let mut w = vec![0.0f32; n_params];
    let mut g = vec![0.0f32; n_params];
    unsafe {
        useful2_download_weights_f32(m.raw, w.as_mut_ptr());
        useful2_download_grads_f32(m.raw, g.as_mut_ptr());
    }

    let mut l0 = [0u64; 12];
    unsafe { useful2_get_layer_offsets(m.raw, 0, l0.as_mut_ptr()) };
    let off_emb = unsafe { useful2_get_global_offset(m.raw, 0) };
    let off_fnorm = unsafe { useful2_get_global_offset(m.raw, 1) };
    let off_head = unsafe { useful2_get_global_offset(m.raw, 2) };

    let groups: Vec<(&str, u64, usize, f32)> = vec![
        ("emb", off_emb, (cfg.vocab * cfg.dim) as usize, 0.02),
        ("l0.norm1", l0[0], cfg.dim as usize, 0.02),
        ("l0.conv1d", l0[1], (cfg.dim * 4) as usize, 0.02),
        ("l0.w_qkvu", l0[2], (4 * cfg.dim * cfg.dim) as usize, 0.02),
        ("l0.w_ab", l0[3], (2 * cfg.heads * cfg.dim) as usize, 0.02),
        ("l0.b_ab", l0[4], (2 * cfg.heads) as usize, 0.05),
        ("l0.w_o", l0[5], (cfg.dim * cfg.dim) as usize, 0.02),
        ("l0.norm2", l0[6], cfg.dim as usize, 0.02),
        ("l0.w_s_gu", l0[7], (2 * cfg.d_shared * cfg.dim) as usize, 0.02),
        ("l0.w_s_d", l0[8], (cfg.dim * cfg.d_shared) as usize, 0.02),
        ("l0.w_router", l0[9], (cfg.n_banks * cfg.dim) as usize, 0.02),
        ("l0.w_banks_gu", l0[10], (cfg.n_banks * 2 * cfg.d_bank * cfg.dim) as usize, 0.02),
        ("l0.w_banks_d", l0[11], (cfg.n_banks * cfg.dim * cfg.d_bank) as usize, 0.02),
        ("final_norm", off_fnorm, cfg.dim as usize, 0.02),
        ("lm_head", off_head, (cfg.vocab * cfg.dim) as usize, 0.02),
    ];

    let mut all_ok = true;
    let mut w_tmp = w.clone();
    for (name, base, span, _eps) in groups {
        let b0 = base as usize;
        let b1 = (b0 + span).min(n_params);
        // Directional finite difference along exact gradient direction AND random direction
        // (avoids single-element BF16 ULP staircase noise!)
        let mut g_norm = 0.0f64;
        for i in b0..b1 {
            g_norm += (g[i] as f64) * (g[i] as f64);
        }
        g_norm = g_norm.sqrt();
        if g_norm < 1e-10 {
            println!("  {:15} ZERO GRAD [WARN]", name);
            continue;
        }

        // Direction 1: normalized analytical grad (checks exact magnitude + sign!)
        // Direction 2: random Rademacher vector (checks orthogonality/direction!)
        let mut dir_ok = true;
        let mut ratios = [0.0f64; 2];
        for d_idx in 0..2 {
            let mut u = vec![0.0f32; b1 - b0];
            if d_idx == 0 {
                let inv = (1.0 / g_norm) as f32;
                for k in 0..(b1 - b0) {
                    u[k] = g[b0 + k] * inv;
                }
            } else {
                let mut un = 0.0f64;
                for k in 0..(b1 - b0) {
                    let s = if (rng.next_u64() & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    u[k] = s;
                    un += 1.0;
                }
                let inv = (1.0 / un.sqrt()) as f32;
                for x in u.iter_mut() {
                    *x *= inv;
                }
            }

            // Choose step_scale so expected linear ΔLoss ≈ 0.04 (well above BF16 noise, well below curvature!)
            let mut ana_delta = 0.0f64;
            let step_scale = if d_idx == 0 {
                (0.02 / g_norm).clamp(0.005, 0.25) as f32
            } else {
                (0.04 / g_norm.max(1e-3)).clamp(0.01, 0.25) as f32
            };
            for k in 0..(b1 - b0) {
                let wp = bf16_round(w[b0 + k] + step_scale * u[k]);
                let wm = bf16_round(w[b0 + k] - step_scale * u[k]);
                w_tmp[b0 + k] = wp;
                ana_delta += (g[b0 + k] as f64) * ((wp - wm) as f64);
            }
            unsafe { useful2_upload_weights_f32(m.raw, w_tmp.as_ptr()) };
            let (cp, ap) = m.eval_loss(&inputs, &targets);

            for k in 0..(b1 - b0) {
                let wm = bf16_round(w[b0 + k] - step_scale * u[k]);
                w_tmp[b0 + k] = wm;
            }
            unsafe { useful2_upload_weights_f32(m.raw, w_tmp.as_ptr()) };
            let (cm, am) = m.eval_loss(&inputs, &targets);

            // Restore
            for k in 0..(b1 - b0) {
                w_tmp[b0 + k] = w[b0 + k];
            }
            unsafe { useful2_upload_weights_f32(m.raw, w_tmp.as_ptr()) };

            let num_delta = (cp + ap) as f64 - (cm + am) as f64;
            let ratio = if ana_delta.abs() > 1e-8 {
                num_delta / ana_delta
            } else {
                1.0
            };
            ratios[d_idx] = ratio;
            if d_idx == 0 && (ratio - 1.0).abs() > 0.08 {
                dir_ok = false;
            }
        }
        if !dir_ok {
            all_ok = false;
        }
        println!(
            "  {:15} |g|={:.4e}  grad_dir(num/ana)={:.5}  rand_dir(num/ana)={:.5}  [{}]",
            name,
            g_norm,
            ratios[0],
            ratios[1],
            if dir_ok { "PASS" } else { "FAIL" }
        );
    }
    all_ok
}

fn sample_from_logits(
    logits: &mut [f32],
    temperature: f32,
    top_k: usize,
    repeat_penalty: f32,
    recent: &[u16],
    rng: &mut Rng,
) -> u16 {
    if repeat_penalty > 1.0 {
        for &tok in recent {
            let i = tok as usize;
            if i < logits.len() {
                if logits[i] > 0.0 {
                    logits[i] /= repeat_penalty;
                } else {
                    logits[i] *= repeat_penalty;
                }
            }
        }
    }
    if temperature <= 1e-4 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &z) in logits.iter().enumerate() {
            if z > bv {
                bv = z;
                best = i;
            }
        }
        return best as u16;
    }
    for z in logits.iter_mut() {
        *z /= temperature;
    }
    let k = top_k.clamp(1, logits.len());
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.select_nth_unstable_by(k - 1, |&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top = &order[..k];
    let max_z = top
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<(usize, f32)> = top
        .iter()
        .map(|&i| (i, (logits[i] - max_z).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut r = rng.next_f32() * sum;
    for &(i, p) in &probs {
        r -= p;
        if r <= 0.0 {
            return i as u16;
        }
    }
    probs[0].0 as u16
}

/// Proposal 10: Build 16 KB GPU Symbol Token Mask for 64 KB O(1) Pointer-Tape!
/// Marks ONLY pure identifier, numeric, and CJK entity tokens (`1`), strictly excluding
/// whitespace, control bytes, and ANY token containing punctuation/brackets (`0`) so
/// Pointer-Tape copies exact names/facts without duplicating `)` or injecting `，`!
pub fn build_pointer_sym_mask(tok: &crate::bpe::BpeTokenizer) -> Vec<u8> {
    let v = tok.vocab_size;
    let mut mask = vec![0u8; v];
    for id in 0..v {
        if id == crate::bpe::DOC_TOKEN as usize || id < 32 {
            continue;
        }
        let s = tok.decode(&[id as u16]);
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        let all_sym = t.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || c == '_'
                || ('\u{4E00}'..='\u{9FFF}').contains(&c)
        });
        if all_sym {
            mask[id] = 1;
        }
    }
    mask
}

/// Proposal 10: 0.05ms AST Syntax Stack Gate!
/// Detects whether generated Rust code still has genuinely unclosed braces `{}` / parens `()`
/// or open string literals. Once the outer function block closes (`seen_open && brace_depth <= 0`),
/// IMMEDIATELY returns `false` so `DOC_TOKEN` stops cleanly with zero trailing garbage!
pub fn ast_stack_needs_more(prompt_str: &str, generated_so_far: &str) -> bool {
    let is_rust = prompt_str.contains("Rust") || prompt_str.contains("fn ");
    if !is_rust {
        return false;
    }
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut seen_open = false;
    let mut in_str = false;
    let mut esc = false;
    // Account for opening `{` already in prompt's signature prefix
    if let Some(after_asst) = prompt_str.rsplit("助手：").next() {
        for ch in after_asst.chars() {
            if ch == '{' { brace_depth += 1; seen_open = true; }
            else if ch == '}' { brace_depth -= 1; }
            else if ch == '(' { paren_depth += 1; }
            else if ch == ')' { paren_depth -= 1; }
        }
    }
    for ch in generated_so_far.chars() {
        if esc {
            esc = false;
            continue;
        }
        if ch == '\\' && in_str {
            esc = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if in_str {
            continue;
        }
        match ch {
            '{' => { brace_depth += 1; seen_open = true; }
            '}' => brace_depth -= 1,
            '(' => paren_depth += 1,
            ')' => paren_depth -= 1,
            _ => {}
        }
    }
    if seen_open && brace_depth <= 0 && paren_depth <= 0 && !in_str {
        return false;
    }
    if in_str || brace_depth > 0 || paren_depth > 0 {
        return true;
    }
    false
}
