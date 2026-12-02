use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use serde::Deserialize;
use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::elastic_brain::grow_checkpoint_osp_500m;
use useful_ai::model::Rng;
use useful_ai::useful2::{Useful2Config, Useful2Model};

#[derive(Deserialize)]
struct TurnRec {
    u: String,
    a: String,
}

#[derive(Deserialize)]
struct DialogRec {
    #[allow(dead_code)]
    source: Option<String>,
    turns: Vec<TurnRec>,
}

struct PackedSeq {
    inp: Vec<i32>,
    tgt: Vec<i32>,
    w: Vec<f32>,
}

fn load_and_pack_dialogues(
    path: &PathBuf,
    tok: &BpeTokenizer,
    seq_len: usize,
    max_dialogs: usize,
) -> (Vec<PackedSeq>, usize, usize) {
    let f = File::open(path).expect("failed to open chat jsonl");
    let reader = BufReader::new(f);

    let mut cur_toks: Vec<i32> = Vec::with_capacity(seq_len + 64);
    let mut cur_w: Vec<f32> = Vec::with_capacity(seq_len + 64);
    let mut packed: Vec<PackedSeq> = Vec::new();
    let mut n_dialogs = 0usize;
    let mut n_assist_toks = 0usize;

    let flush_full_blocks = |toks: &mut Vec<i32>, ws: &mut Vec<f32>, out: &mut Vec<PackedSeq>| {
        while toks.len() >= seq_len + 1 {
            let inp = toks[0..seq_len].to_vec();
            let tgt = toks[1..seq_len + 1].to_vec();
            // Target weight for position t is the weight of token (t + 1)!
            let mut w = ws[1..seq_len + 1].to_vec();
            // Never compute loss predicting the first token of a new doc directly from DOC_TOKEN
            for i in 0..seq_len {
                if inp[i] == DOC_TOKEN as i32 {
                    w[i] = 0.0;
                }
            }
            out.push(PackedSeq { inp, tgt, w });
            toks.drain(0..seq_len);
            ws.drain(0..seq_len);
        }
    };

    for line_res in reader.lines() {
        if n_dialogs >= max_dialogs {
            break;
        }
        let Ok(line) = line_res else { continue };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<DialogRec>(line) else {
            continue;
        };
        if rec.turns.is_empty() {
            continue;
        }

        let mut d_toks: Vec<i32> = Vec::new();
        let mut d_ws: Vec<f32> = Vec::new();

        for (ti, tr) in rec.turns.iter().enumerate() {
            if ti > 0 {
                // Crisp end-of-turn newline boundary inside multi-turn conversation (NO DOC_TOKEN reset!)
                let nl = tok.encode("\n");
                for &id in &nl {
                    d_toks.push(id as i32);
                    d_ws.push(1.0);
                    n_assist_toks += 1;
                }
            }
            let u_str = format!("用户：{}\n助手：", tr.u.trim());
            let u_ids = tok.encode(&u_str);
            for &id in &u_ids {
                d_toks.push(id as i32);
                d_ws.push(0.0); // Assistant-only loss mask: NEVER train to parrot user prompts!
            }

            let a_ids = tok.encode(tr.a.trim());
            for &id in &a_ids {
                d_toks.push(id as i32);
                d_ws.push(1.0);
                n_assist_toks += 1;
            }
        }
        // End of full conversation -> crisp DOC_TOKEN stop signal (triggers O(1) Varlen state reset!)
        d_toks.push(DOC_TOKEN as i32);
        d_ws.push(1.5);
        n_assist_toks += 1;

        if d_toks.len() > seq_len - 4 {
            d_toks.truncate(seq_len - 4);
            d_ws.truncate(seq_len - 4);
            d_toks.push(DOC_TOKEN as i32);
            d_ws.push(1.5);
        }

        // High-signal balancing: upweight COIG-CQIA human Q&A (3x) and everyday greeting/identity anchors (4x)
        let reps = match rec.source.as_deref() {
            Some("anchor") => 4usize,
            Some("coig") => 3usize,
            _ => 1usize,
        };
        for _ in 0..reps {
            cur_toks.extend_from_slice(&d_toks);
            cur_w.extend_from_slice(&d_ws);
            flush_full_blocks(&mut cur_toks, &mut cur_w, &mut packed);
        }
        n_dialogs += 1;
    }

    (packed, n_dialogs, n_assist_toks)
}

fn eval_chat_val_ce(model: &mut Useful2Model, val_seqs: &[PackedSeq], batch: usize, seq_len: usize) -> f32 {
    let n_batches = (val_seqs.len() / batch).min(12);
    if n_batches == 0 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    let mut h_in = vec![0i32; batch * seq_len];
    let mut h_tgt = vec![0i32; batch * seq_len];
    let mut h_vlens = vec![0i32; batch];

    for bi in 0..n_batches {
        for b in 0..batch {
            let s = &val_seqs[bi * batch + b];
            let mut vlen = 0i32;
            for t in 0..seq_len {
                h_in[b * seq_len + t] = s.inp[t];
                if s.w[t] > 0.0 {
                    h_tgt[b * seq_len + t] = s.tgt[t];
                    vlen += 1;
                } else {
                    h_tgt[b * seq_len + t] = -1;
                }
            }
            h_vlens[b] = vlen;
        }
        let losses = model.eval_per_sample_loss_masked(&h_in, &h_tgt, &h_vlens);
        let mean_b: f32 = losses.iter().sum::<f32>() / (losses.len().max(1) as f32);
        sum += mean_b;
    }
    sum / (n_batches as f32)
}

fn clean_reply(raw: &str) -> String {
    let cut = if let Some(p) = raw.find("\n用户：") {
        &raw[..p]
    } else if let Some(p) = raw.find("用户：") {
        &raw[..p]
    } else {
        raw
    };
    cut.trim().to_string()
}

fn run_chat_probes(model: &mut Useful2Model, tok: &BpeTokenizer, use_wlt: bool) {
    let probes = [
        ("单轮问候", "用户：你好\n助手："),
        ("身份认知", "用户：你是谁？\n助手："),
        ("情绪安抚", "用户：我今天有点累\n助手："),
        ("常识问答", "用户：为什么天空是蓝色的？\n助手："),
        ("百科保留", "用户：什么是信息论？\n助手："),
        (
            "多轮记忆",
            "用户：我叫小明，最喜欢吃火锅。\n助手：你好小明！火锅确实很美味。\n用户：请问我叫什么名字，喜欢吃什么？\n助手：",
        ),
    ];

    let mut total_toks = 0usize;
    let mut total_bursts = 0usize;
    let t_all = Instant::now();

    for (label, prompt) in probes {
        let pids = tok.encode(prompt);
        let t0 = Instant::now();
        let (out_ids, bursts) = if use_wlt {
            model.generate_wavefront_stream(
                &pids,
                96,
                0.0,
                1,
                1.12,
                Some(DOC_TOKEN),
                None,
                0x2026_1201,
                |_| true,
            )
        } else {
            let mut prng = Rng::new(0x2026_1201);
            let g = model.generate_stream(
                &pids,
                96,
                0.0,
                1,
                1.12,
                None,
                &mut prng,
                |tk| tk != DOC_TOKEN,
            );
            (g, 1)
        };
        let dt = t0.elapsed().as_secs_f64();
        let txt = clean_reply(&tok.decode(&out_ids));
        total_toks += out_ids.len();
        total_bursts += bursts;
        let tps = out_ids.len() as f64 / dt.max(1e-6);
        if use_wlt {
            let avg_b = out_ids.len() as f64 / bursts.max(1) as f64;
            println!(
                "  [WLT {:<4}] ({:2} tok / {:2} bursts = {:.2} tok/burst | {:6.1} tok/s): {}",
                label,
                out_ids.len(),
                bursts,
                avg_b,
                tps,
                txt.replace('\n', " / ")
            );
        } else {
            println!(
                "  [STD {:<4}] ({:2} tok | {:6.1} tok/s): {}",
                label,
                out_ids.len(),
                tps,
                txt.replace('\n', " / ")
            );
        }
    }
    if use_wlt && total_bursts > 0 {
        let dt_all = t_all.elapsed().as_secs_f64();
        println!(
            "  => WLT Aggregate: {} toks in {} bursts (avg {:.2} tok/burst) | {:.1} tok/s end-to-end!",
            total_toks,
            total_bursts,
            total_toks as f64 / total_bursts as f64,
            total_toks as f64 / dt_all.max(1e-6)
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };

    let parent_ckpt = PathBuf::from(get_arg("--parent", "checkpoints/useful2_176m_v65_r2.u2bf"));
    let grown_init = PathBuf::from(get_arg("--grown-init", "checkpoints/useful2_500m_osp_init.u2bf"));
    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful2_500m_osp_chat.u2bf"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let train_jsonl = PathBuf::from(get_arg("--train", "data/chat/human_chat_train.jsonl"));
    let val_jsonl = PathBuf::from(get_arg("--val", "data/chat/human_chat_val.jsonl"));
    let target_layers: i32 = get_arg("--layers", "14").parse().unwrap_or(14);
    let target_banks: i32 = get_arg("--banks", "84").parse().unwrap_or(84);
    let batch: usize = get_arg("--batch", "16").parse().unwrap_or(16);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let max_minutes: f64 = get_arg("--max-minutes", "8.2").parse().unwrap_or(8.2);
    let max_dialogs: usize = get_arg("--max-dialogs", "260000").parse().unwrap_or(260000);
    let lr_muon_peak: f32 = get_arg("--lr-muon", "0.0018").parse().unwrap_or(0.0018);
    let lr_adam_peak: f32 = get_arg("--lr-adam", "0.0006").parse().unwrap_or(0.0006);
    let lr_wlt_peak: f32 = get_arg("--lr-wlt", "0.0022").parse().unwrap_or(0.0022);
    let ckpt_act: i32 = get_arg("--checkpoint", "0").parse().unwrap_or(0);
    let seed: u64 = get_arg("--seed", "20261201").parse().unwrap_or(20261201);

    let t_global = Instant::now();
    println!("==========================================================================");
    println!(" Useful-2.5 500M OSP + Muon + Varlen + WLT Wavefront HyperTrain Engine");
    println!(" Proposals: 01-OSP正交外科生长训练 (APPROVED) + 02-WLT思维波前整块直出 (APPROVED)");
    println!(" Rules: ZERO Arithmetic | Pure Human Multi-Turn Chinese Chat | < 10 min");
    println!("==========================================================================");

    // 1. Load BPE tokenizer (Standard BPE — clean natural Chinese!)
    let tok = BpeTokenizer::load(&bpe_path).expect("failed to load BPE tokenizer");
    println!("[1/5] Loaded BPE tokenizer: vocab={}", tok.vocab_size);

    // 2. Load & Varlen-Pack Real Human Chinese Dialogue Corpus (ZERO padding!)
    let t_data = Instant::now();
    let (train_seqs, n_tr_dlg, n_tr_asst) = load_and_pack_dialogues(&train_jsonl, &tok, seq_len, max_dialogs);
    let (val_seqs, n_va_dlg, _) = load_and_pack_dialogues(&val_jsonl, &tok, seq_len, 2500);
    println!(
        "[2/5] Varlen-Packed Chat Corpus in {:.2}s | train={} dialogs -> {} packed seqs (T={}, {:.2}M tokens, {:.2}M assistant tokens) | val={} dialogs -> {} seqs",
        t_data.elapsed().as_secs_f64(),
        n_tr_dlg,
        train_seqs.len(),
        seq_len,
        (train_seqs.len() * seq_len) as f64 / 1e6,
        n_tr_asst as f64 / 1e6,
        n_va_dlg,
        val_seqs.len()
    );
    assert!(train_seqs.len() >= batch * 4, "not enough packed chat sequences!");

    // 3. Function-Preserving OSP Growth: 176M (L=11, E=32) -> 503.9M (L=14, E=82)
    let t_grow = Instant::now();
    let (old_cfg, grown_cfg_base, old_n, new_n) =
        grow_checkpoint_osp_500m(&parent_ckpt, &grown_init, target_layers, target_banks)
            .expect("OSP 500M growth failed");
    println!(
        "[3/5] OSP Function-Preserving Growth in {:.2}s: L={} E={} ({:.2}M) -> L={} E={} ({:.2}M)",
        t_grow.elapsed().as_secs_f64(),
        old_cfg.layers,
        old_cfg.n_banks,
        old_n as f64 / 1e6,
        grown_cfg_base.layers,
        grown_cfg_base.n_banks,
        new_n as f64 / 1e6
    );

    // 4. Boot 504M Useful-2.5 GPU Engine with OSP Surgical Plasticity + Varlen DOC Reset + WLT Head
    let cfg = Useful2Config {
        vocab: grown_cfg_base.vocab,
        dim: grown_cfg_base.dim,
        heads: grown_cfg_base.heads,
        layers: grown_cfg_base.layers,
        d_shared: grown_cfg_base.d_shared,
        n_banks: grown_cfg_base.n_banks,
        d_bank: grown_cfg_base.d_bank,
        batch: batch as i32,
        seq: seq_len as i32,
        aux_loss_coeff: 0.015,
        checkpoint_activations: ckpt_act,
    };
    let mut model = Useful2Model::new(cfg, seed);
    model.load_bf16(&grown_init).expect("failed to load grown 500M init");
    model.set_doc_reset_token(Some(DOC_TOKEN as i32));
    model.wlt_init(seed ^ 0x574C_5432);

    // Configure Proposal 01 OSP Surgical Plasticity Mask:
    // - Layers 0..old_layers: Core Spine FROZEN (0), Old Banks 0..old_banks FROZEN (0), New Dialogue Banks plastic (1)!
    // - Layers old_layers..new_layers: Brand-new Dialogue Neocortex ALL PLASTIC (1)!
    // - All Routers: PLASTIC (1), final_norm + lm_head: PLASTIC (1), emb: FROZEN (keeps spine coordinates intact!)
    let l_old = old_cfg.layers as usize;
    let l_new = cfg.layers as usize;
    let nb_old = old_cfg.n_banks as usize;
    let nb_new = cfg.n_banks as usize;
    let mut layer_spine_mask = vec![0u8; l_new];
    let mut bank_mask = vec![0u8; l_new * nb_new];
    for l in 0..l_new {
        if l < l_old {
            layer_spine_mask[l] = 0; // Crystallized Chinese Spine!
            for e in 0..nb_new {
                bank_mask[l * nb_new + e] = if e < nb_old { 0 } else { 1 };
            }
        } else {
            layer_spine_mask[l] = 1; // New Dialogue Neocortex Layers!
            for e in 0..nb_new {
                bank_mask[l * nb_new + e] = 1;
            }
        }
    }
    model.set_osp_plasticity(&layer_spine_mask, &bank_mask, true, 1);

    let mem = model.mem_info();
    let vram_used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
    let eng_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[4/5] 504M OSP+WLT Engine LIVE | total={:.2}M active={:.2}M | engine_vram={:.2} GB | gpu_used={:.2}/{:.2} GB",
        mem.param_count as f64 / 1e6,
        mem.active_param_count as f64 / 1e6,
        eng_gb,
        vram_used_gb,
        mem.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let val_ce_init = eval_chat_val_ce(&mut model, &val_seqs, batch, seq_len);
    println!("[Step 0000] Initial Held-Out Chat Assistant CE = {:.4}", val_ce_init);
    println!("--- Step 0 Baseline Probes (Before Chat Training) ---");
    run_chat_probes(&mut model, &tok, false);

    // 5. Wall-Clock Budgeted OSP + Muon + WLT Joint Training (< 10 minutes!)
    let budget_secs = max_minutes * 60.0;
    let t_train = Instant::now();
    let mut rng = Rng::new(seed ^ 0xCAFE_BABE);
    let mut order: Vec<usize> = (0..train_seqs.len()).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        order.swap(i, j);
    }

    let mut cursor = 0usize;
    let mut step = 0i32;
    let mut wlt_step = 0i32;
    let mut best_val_ce = val_ce_init;
    let mut h_in = vec![0i32; batch * seq_len];
    let mut h_tgt = vec![0i32; batch * seq_len];
    let mut h_w = vec![0.0f32; batch * seq_len];
    let mut ema_ce = val_ce_init;
    let mut ema_wlt = 0.0f32;
    let mut tokens_seen: u64 = 0;

    println!("[5/5] Starting OSP + Muon + WLT Joint Training (budget = {:.1} min)...", max_minutes);

    loop {
        let elapsed = t_train.elapsed().as_secs_f64();
        if elapsed >= budget_secs {
            break;
        }
        step += 1;
        let prog = (elapsed / budget_secs).clamp(0.0, 1.0) as f32;

        // Warmup (first 30 steps) + Smooth Cosine Decay
        let lr_mult = if step <= 30 {
            (step as f32) / 30.0
        } else {
            let p = ((prog - 0.04).max(0.0) / 0.96).clamp(0.0, 1.0);
            0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
        };
        let lr_muon = lr_muon_peak * lr_mult;
        let lr_adam = lr_adam_peak * lr_mult;
        let lr_wlt = lr_wlt_peak * lr_mult;

        // Gather batch of Varlen-packed human conversations
        if cursor + batch > order.len() {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            cursor = 0;
        }
        for b in 0..batch {
            let s = &train_seqs[order[cursor + b]];
            let off = b * seq_len;
            h_in[off..off + seq_len].copy_from_slice(&s.inp);
            h_tgt[off..off + seq_len].copy_from_slice(&s.tgt);
            h_w[off..off + seq_len].copy_from_slice(&s.w);
        }
        cursor += batch;

        let (ce, aux, gnorm) = if ckpt_act == 3 {
            // Proposal 03 M2: SR-BF16 + LOMO-Muon Layer-Fused In-Place Training (< 3GB VRAM for 506.68M!)
            let (c, a) = model.lomo_muon_step(
                &h_in, &h_tgt, &h_w, step, lr_muon, lr_adam, 0.92, 0.9, 0.95, 0.01, 1e-8, 1.0,
            );
            (c, a, 0.0f32)
        } else {
            model.zero_grad();
            let (c, a) = model.forward_backward_weighted(&h_in, &h_tgt, &h_w, 1.0);
            let g = model.step_osp_muon(step, lr_muon, lr_adam, 0.92, 0.9, 0.95, 0.01, 1e-8, 1.0);
            (c, a, g)
        };

        // Joint WLT Wavefront K=5 Unroller training EVERY step (~15ms/step -> super sharp phrase burst acceptance!)
        wlt_step += 1;
        let wl = model.wlt_train_step(wlt_step, lr_wlt, 0.005);
        if ema_wlt == 0.0 {
            ema_wlt = wl;
        } else {
            ema_wlt = 0.9 * ema_wlt + 0.1 * wl;
        }

        ema_ce = 0.92 * ema_ce + 0.08 * ce;
        tokens_seen += (batch * seq_len) as u64;

        if step == 1 || step % 50 == 0 {
            let dt = t_train.elapsed().as_secs_f64();
            let tps = tokens_seen as f64 / dt.max(1e-6);
            println!(
                "  step {:4} | t={:5.1}s/{:.0}s | ce={:.4} (ema={:.4}) aux={:.4} wlt_ce={:.4} | |g|={:.2} lr_m={:.5} | {:7.0} tok/s ({:.2}M tok)",
                step, dt, budget_secs, ce, ema_ce, aux, ema_wlt, gnorm, lr_muon, tps, tokens_seen as f64 / 1e6
            );
        }

        if step % 200 == 0 {
            let vce = eval_chat_val_ce(&mut model, &val_seqs, batch, seq_len);
            let improved = vce < best_val_ce;
            if improved {
                best_val_ce = vce;
            }
            println!(
                "  >>> [VAL @ step {:4}] held-out chat CE = {:.4} (best={:.4}{})",
                step,
                vce,
                best_val_ce,
                if improved { " *NEW BEST*" } else { "" }
            );
            if step % 400 == 0 {
                run_chat_probes(&mut model, &tok, true);
            }
        }
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    let final_val_ce = eval_chat_val_ce(&mut model, &val_seqs, batch, seq_len);
    let wlt_path = out_ckpt.with_extension("wlt");
    model.save_bf16(&out_ckpt).expect("failed to save 500M OSP chat checkpoint");
    model.save_wlt_bf16(&wlt_path).expect("failed to save WLT Wavefront head");

    println!("==========================================================================");
    println!(
        " DONE! Useful-2.5 504M OSP-Chat + WLT trained in {:.2}s ({:.2} min) | steps={} | tokens={:.2}M ({:.0} tok/s)",
        train_secs,
        train_secs / 60.0,
        step,
        tokens_seen as f64 / 1e6,
        tokens_seen as f64 / train_secs.max(1e-6)
    );
    println!(
        " Held-Out Human Chat CE: {:.4} -> {:.4} (delta = {:+.4})",
        val_ce_init,
        final_val_ce,
        final_val_ce - val_ce_init
    );
    println!(" Saved Model: {}", out_ckpt.display());
    println!(" Saved WLT:   {}", wlt_path.display());
    println!(" Total Wall Time (incl. data pack + growth + save): {:.2}s", t_global.elapsed().as_secs_f64());
    println!("==========================================================================");

    println!("\n--- Final Probes: Standard 1-by-1 vs Proposal 02 WLT Wavefront K=8 Burst ---");
    run_chat_probes(&mut model, &tok, false);
    println!();
    run_chat_probes(&mut model, &tok, true);
}
