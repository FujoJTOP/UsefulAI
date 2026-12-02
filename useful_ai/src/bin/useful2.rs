use std::path::Path;
use std::time::Instant;

use useful_ai::bpe::BinaryCorpus;
use useful_ai::model::Rng;
use useful_ai::useful2::{run_gradcheck, Useful2Config, Useful2Model};

fn arg(args: &[String], name: &str, default: &str) -> String {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return args[i + 1].clone();
        }
        i += 1;
    }
    default.to_string()
}

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    arg(args, name, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn arg_f32(args: &[String], name: &str, default: f32) -> f32 {
    arg(args, name, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn sample_batch(
    tokens: &[u16],
    b: usize,
    t: usize,
    rng: &mut Rng,
    inp: &mut [i32],
    tgt: &mut [i32],
) {
    let max_start = tokens.len() - t - 1;
    for bi in 0..b {
        let start = (rng.next_u64() as usize) % max_start;
        let base = bi * t;
        for ti in 0..t {
            inp[base + ti] = tokens[start + ti] as i32;
            tgt[base + ti] = tokens[start + ti + 1] as i32;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--gradcheck") {
        println!("=== Useful 2.0 CUDA Finite-Difference GradCheck ===");
        let ok = run_gradcheck();
        println!("OVERALL GRADCHECK: {}", if ok { "ALL PASS" } else { "FAILED" });
        if !ok {
            std::process::exit(1);
        }
        return;
    }

    let text_path = arg(&args, "--text", "data/zhwiki/zhwiki_100m.txt");
    let cache_dir = arg(&args, "--cache-dir", "data/zhwiki/bpe_cache");
    let vocab_size = arg_usize(&args, "--vocab", 16384);
    let bpe_train_bytes = arg_usize(&args, "--bpe-train-bytes", 8_000_000);

    let dim = arg_usize(&args, "--dim", 512);
    let heads = arg_usize(&args, "--heads", dim / 32);
    let layers = arg_usize(&args, "--layers", 11);
    let d_shared = arg_usize(&args, "--d-shared", 384);
    let n_banks = arg_usize(&args, "--n-banks", 16);
    let d_bank = arg_usize(&args, "--d-bank", 256);
    let batch = arg_usize(&args, "--batch", 32);
    let seq = arg_usize(&args, "--seq", 256);
    let accum = arg_usize(&args, "--accum", 1).max(1);
    let aux_coeff = arg_f32(&args, "--aux-coeff", 0.01);
    let ckpt_act = args.iter().any(|a| a == "--checkpoint");

    let steps = arg_usize(&args, "--steps", 100_000);
    let seconds = arg_f32(&args, "--seconds", 600.0);
    let lr = arg_f32(&args, "--lr", 0.0025);
    let lr_min = arg_f32(&args, "--lr-min", 0.00025);
    let warmup = arg_usize(&args, "--warmup", 120);
    let wd = arg_f32(&args, "--wd", 0.01);
    let grad_clip = arg_f32(&args, "--grad-clip", 1.0);
    let val_every = arg_usize(&args, "--val-every", 200);
    let sample_every = arg_usize(&args, "--sample-every", 400);
    let save_path = arg(&args, "--save", "checkpoints/useful2_100m.u2bf");
    let load_path = arg(&args, "--load", "");
    let bench_mode = args.iter().any(|a| a == "--bench");
    let gen_mode = args.iter().any(|a| a == "--generate");

    let cfg = Useful2Config {
        vocab: vocab_size as i32,
        dim: dim as i32,
        heads: heads as i32,
        layers: layers as i32,
        d_shared: d_shared as i32,
        n_banks: n_banks as i32,
        d_bank: d_bank as i32,
        batch: batch as i32,
        seq: seq as i32,
        aux_loss_coeff: aux_coeff,
        checkpoint_activations: if ckpt_act { 1 } else { 0 },
    };

    if bench_mode {
        println!("=== Useful 2.0 Native CUDA BF16 Benchmark ===");
        let mut model = Useful2Model::new(cfg, 0xC0FF_EE02);
        let mem = model.mem_info();
        let vram_used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
        let engine_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "params: {:.2}M total ({:.2}M active/tok) | layers={} dim={} ({}x32) banks={}x{} shared={} ckpt={}",
            mem.param_count as f64 / 1e6,
            mem.active_param_count as f64 / 1e6,
            layers,
            dim,
            heads,
            n_banks,
            d_bank,
            d_shared,
            ckpt_act
        );
        println!(
            "VRAM: engine_alloc={:.2} GB | total_used={:.2} GB / {:.2} GB (limit < 10.00 GB: {})",
            engine_gb,
            vram_used_gb,
            mem.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if vram_used_gb < 10.0 { "PASS" } else { "FAIL" }
        );

        let n_tok = batch * seq;
        let mut rng = Rng::new(777);
        let inp: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() as i32).abs() % (vocab_size as i32)).collect();
        let tgt: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() as i32).abs() % (vocab_size as i32)).collect();

        // Warmup 5 steps
        for s in 1..=5 {
            model.forward_backward(&inp, &tgt, 1.0);
            model.step_adamw(s, lr, 0.9, 0.95, wd, 1e-8, grad_clip);
        }
        let bench_steps = 40;
        let t0 = Instant::now();
        let mut last_loss = 0.0f32;
        for s in 6..(6 + bench_steps) {
            let (ce, _) = model.forward_backward(&inp, &tgt, 1.0);
            model.step_adamw(s, lr, 0.9, 0.95, wd, 1e-8, grad_clip);
            last_loss = ce;
        }
        let dt = t0.elapsed().as_secs_f64();
        let toks = (bench_steps as usize * n_tok) as f64;
        let tok_s = toks / dt;
        let est_tflops = (6.0 * mem.active_param_count as f64 * tok_s) / 1e12;
        let mem2 = model.mem_info();
        let peak_gb = (mem2.vram_total_bytes - mem2.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
        let pms = model.profile_step(&inp, &tgt);
        println!(
            "profile (ms): fwd={:.2}  ce={:.2}  bwd={:.2}  adamw={:.2} | isolated: 11x_tape_fwd={:.2}  11x_tape_bwd={:.2}",
            pms[0], pms[1], pms[2], pms[3], pms[4], pms[5]
        );
        println!(
            "throughput: {:.0} tok/s | step={:.2}ms | est_effective={:.1} TFLOPS | peak_vram={:.2} GB | loss={:.4}",
            tok_s,
            dt * 1000.0 / bench_steps as f64,
            est_tflops,
            peak_gb,
            last_loss
        );
        println!(
            "10-min projection: {:.1}M BPE tokens (~{:.0}M Chinese chars equivalent)",
            tok_s * 600.0 / 1e6,
            tok_s * 600.0 * 1.9 / 1e6
        );
        return;
    }

    // Load or build BPE corpus
    let t_load = Instant::now();
    let corpus = BinaryCorpus::load_or_build(&text_path, vocab_size, &cache_dir, bpe_train_bytes)
        .expect("failed to load/build BPE corpus");
    let bytes_per_tok = corpus.raw_utf8_bytes as f64 / corpus.tokens.len().max(1) as f64;
    let chars_per_tok_est = bytes_per_tok / 2.75; // zhwiki UTF-8 ~2.75 bytes/char avg
    println!(
        "BPE corpus: {} tokens ({:.1} MB UTF-8, {:.2} bytes/tok, ~{:.2} chars/tok, vocab {}, UNK=0.00%) loaded in {:.2?}",
        corpus.tokens.len(),
        corpus.raw_utf8_bytes as f64 / 1e6,
        bytes_per_tok,
        chars_per_tok_est,
        corpus.tokenizer.vocab_size,
        t_load.elapsed()
    );

    let mut cfg = cfg;
    cfg.vocab = corpus.tokenizer.vocab_size as i32;

    let mut model = Useful2Model::new(cfg, 0xC0FF_EE02);
    if !load_path.is_empty() && Path::new(&load_path).exists() {
        model.load_bf16(Path::new(&load_path)).expect("load checkpoint");
        println!("loaded checkpoint: {}", load_path);
    }

    let mem = model.mem_info();
    let vram_used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Useful-2.0: {:.2}M total params ({:.2}M active/tok) | L={} D={} ({}x32) banks={}x{}+shared={} | batch={}x{}x{} ({} tok/step)",
        mem.param_count as f64 / 1e6,
        mem.active_param_count as f64 / 1e6,
        layers,
        dim,
        heads,
        n_banks,
        d_bank,
        d_shared,
        batch,
        seq,
        accum,
        batch * seq * accum
    );
    println!(
        "VRAM: engine_alloc={:.2} GB | GPU_used={:.2} GB / {:.2} GB",
        mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_used_gb,
        mem.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    if gen_mode {
        let prompt_str = arg(&args, "--prompt", "中国");
        let gen_len = arg_usize(&args, "--gen-len", 160);
        let temp = arg_f32(&args, "--temp", 0.75);
        let top_k = arg_usize(&args, "--top-k", 40);
        let rep = arg_f32(&args, "--rep", 1.12);
        let mut rng = Rng::new(0x1234_5678);
        let prompt_ids = corpus.tokenizer.encode(&prompt_str);
        let t0 = Instant::now();
        let out_ids = model.generate(&prompt_ids, gen_len, temp, top_k, rep, &mut rng);
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "\n--- prompt: {} ({:.0} tok/s, O(1) tape mem) ---\n{}{}",
            prompt_str,
            gen_len as f64 / dt.max(1e-6),
            prompt_str,
            corpus.tokenizer.decode(&out_ids)
        );
        return;
    }

    // Train/val split (98% / 2%)
    let split = corpus.tokens.len() * 98 / 100;
    let train_toks = &corpus.tokens[..split];
    let val_toks = &corpus.tokens[split..];

    // Precompute exact bytes/token on val slice for honest BPB
    let val_sample_len = val_toks.len().min(500_000);
    let val_bytes: usize = val_toks[..val_sample_len]
        .iter()
        .map(|&id| corpus.tokenizer.token_byte_len(id))
        .sum();
    let val_bytes_per_tok = val_bytes as f64 / val_sample_len.max(1) as f64;

    let n_tok = batch * seq;
    let mut inp = vec![0i32; n_tok];
    let mut tgt = vec![0i32; n_tok];

    // Fixed validation batches for low-variance apples-to-apples BPB tracking
    let n_val_batches = 8usize;
    let mut val_batches: Vec<(Vec<i32>, Vec<i32>)> = Vec::with_capacity(n_val_batches);
    let mut vrng = Rng::new(0xBEEF_0001);
    for _ in 0..n_val_batches {
        let mut vi = vec![0i32; n_tok];
        let mut vt = vec![0i32; n_tok];
        sample_batch(val_toks, batch, seq, &mut vrng, &mut vi, &mut vt);
        val_batches.push((vi, vt));
    }

    let prompts = ["中国", "人工智能", "数学是"];
    let prompt_ids: Vec<Vec<u16>> = prompts.iter().map(|p| corpus.tokenizer.encode(p)).collect();

    let mut rng = Rng::new(0xC0FF_EE09);
    let start = Instant::now();
    let mut seen_tokens: u64 = 0;
    let mut best_val_bpb = f64::INFINITY;
    let mut final_step = 0usize;

    // Estimate total steps for cosine schedule when running by --seconds
    let est_steps_by_time = if seconds > 0.0 {
        ((seconds as f64) * 18.0) as usize // refined dynamically below
    } else {
        steps
    };
    let mut total_sched_steps = if seconds > 0.0 {
        est_steps_by_time.min(steps).max(warmup + 100)
    } else {
        steps.max(warmup + 1)
    };

    for step in 1..=steps {
        let elapsed = start.elapsed().as_secs_f64();
        if seconds > 0.0 && elapsed >= seconds as f64 {
            break;
        }
        // Progress based on wall-clock when --seconds > 0 (gives exact full cosine decay by minute 10!)
        let lr_t = if step <= warmup {
            lr * (step as f32 / warmup.max(1) as f32)
        } else if seconds > 0.0 {
            let warm_frac = (elapsed / seconds as f64).clamp(0.0, 1.0);
            // WSD-Cosine: hold peak until 55% of time, then smooth cosine decay to lr_min
            let decay_p = if warm_frac < 0.55 {
                0.0
            } else {
                (warm_frac - 0.55) / 0.45
            };
            lr_min + 0.5 * (lr - lr_min) * (1.0 + (std::f64::consts::PI * decay_p).cos() as f32)
        } else {
            let p = ((step - warmup) as f64 / (total_sched_steps - warmup).max(1) as f64).min(1.0);
            lr_min + 0.5 * (lr - lr_min) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
        };

        let mut ce_sum = 0.0f32;
        let mut aux_sum = 0.0f32;
        let inv_accum = 1.0 / accum as f32;
        for _ in 0..accum {
            sample_batch(train_toks, batch, seq, &mut rng, &mut inp, &mut tgt);
            let (ce, aux) = model.forward_backward(&inp, &tgt, inv_accum);
            ce_sum += ce * inv_accum;
            aux_sum += aux * inv_accum;
            seen_tokens += n_tok as u64;
        }
        let gnorm = model.step_adamw(step as i32, lr_t, 0.9, 0.95, wd, 1e-8, grad_clip);
        final_step = step;

        if step == 1 || step % 25 == 0 {
            let dt = start.elapsed().as_secs_f64();
            let tok_s = seen_tokens as f64 / dt.max(1e-6);
            let bpb = (ce_sum as f64) / (val_bytes_per_tok * std::f64::consts::LN_2);
            if step == 50 && seconds > 0.0 {
                total_sched_steps = ((seconds as f64) * (step as f64 / dt)).max(100.0) as usize;
            }
            println!(
                "step {:5} | ce {:.4} (bpb {:.3}) aux {:.4} | gnorm {:.2} lr {:.5} | {:5.1}s | {:7.0} tok/s",
                step, ce_sum, bpb, aux_sum, gnorm, lr_t, dt, tok_s
            );
        }

        if val_every > 0 && step % val_every == 0 {
            let mut v_ce = 0.0f64;
            for (vi, vt) in &val_batches {
                let (c, _) = model.eval_loss(vi, vt);
                v_ce += c as f64;
            }
            v_ce /= n_val_batches as f64;
            let v_bpb = v_ce / (val_bytes_per_tok * std::f64::consts::LN_2);
            let mem_now = model.mem_info();
            let used_gb = (mem_now.vram_total_bytes - mem_now.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  [VAL step {:5}] val_ce={:.4}  val_bpb={:.4}  vram={:.2}GB  seen={:.2}M tok",
                step,
                v_ce,
                v_bpb,
                used_gb,
                seen_tokens as f64 / 1e6
            );
            if v_bpb < best_val_bpb {
                best_val_bpb = v_bpb;
                model.save_bf16(Path::new(&save_path)).expect("save best");
            }
        }

        if sample_every > 0 && step % sample_every == 0 {
            let mut srng = Rng::new(0x5A00 + step as u64);
            let out_ids = model.generate(&prompt_ids[0], 64, 0.75, 40, 1.12, &mut srng);
            println!(
                "  [SAMPLE step {:5}] {}{}",
                step,
                prompts[0],
                corpus.tokenizer.decode(&out_ids).replace('\n', " ")
            );
        }
    }

    // Final validation & save
    let total_dt = start.elapsed().as_secs_f64();
    let mut v_ce = 0.0f64;
    for (vi, vt) in &val_batches {
        let (c, _) = model.eval_loss(vi, vt);
        v_ce += c as f64;
    }
    v_ce /= n_val_batches as f64;
    let v_bpb = v_ce / (val_bytes_per_tok * std::f64::consts::LN_2);
    let mem_end = model.mem_info();
    let used_gb = (mem_end.vram_total_bytes - mem_end.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);

    model.save_bf16(Path::new(&save_path)).expect("save final");
    println!("\n=== Useful 2.0 Training Complete ===");
    println!(
        "steps={} | time={:.2}s | tokens={:.2}M ({:.0} BPE tok/s, ~{:.0} chars/s)",
        final_step,
        total_dt,
        seen_tokens as f64 / 1e6,
        seen_tokens as f64 / total_dt.max(1e-6),
        (seen_tokens as f64 * chars_per_tok_est) / total_dt.max(1e-6)
    );
    println!(
        "final val_ce={:.4} | final val_bpb={:.4} | best val_bpb={:.4} | VRAM={:.2} GB / {:.2} GB",
        v_ce,
        v_bpb,
        best_val_bpb.min(v_bpb),
        used_gb,
        mem_end.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("saved checkpoint: {}", save_path);

    let mut srng = Rng::new(0x9999);
    for (p_str, p_ids) in prompts.iter().zip(prompt_ids.iter()) {
        let out = model.generate(p_ids, 120, 0.75, 40, 1.12, &mut srng);
        println!("\n--- prompt: {} ---\n{}{}", p_str, p_str, corpus.tokenizer.decode(&out));
    }
}
