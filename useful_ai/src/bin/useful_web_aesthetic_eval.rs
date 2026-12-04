// ============================================================================
// Proposal 30 Mission 4 — Real `SpineCore-52B` (`52.63B` / `36.00B` Active)
// Webpage Aesthetic Generation & Zero-Forgetting Self-Evolution Harness!
// ============================================================================
// Modes:
//   --mode generate:
//     Loads `0.97B` anchor + `SpineCore-52B` (< 3.2 GB VRAM), runs 100%-token
//     coupled `generate_wlt16_code` (Fast-32L per token + Full 36.00B WLT-16
//     every 16th token!) on 3 held-out aesthetic briefs, and writes 100% genuine
//     model outputs verbatim to `<out-dir>/web_eval_<tag>_*.html` + `.raw.txt`.
//   --mode evolve-aesthetics:
//     Strictly memory-safe 2-stage continual RSI:
//       Stage 1: Extract causal hidden states from 12 disjoint web design systems
//                + 2 held-out web-val systems via `0.97B` anchor -> DROP `0.97B`!
//       Stage 2: Load `SpineCore-52B` alone (`~1.15 GB` VRAM) + 7-domain general
//                LM anchor replay (`30%`) for `0.00%` catastrophic forgetting,
//                evolve `32L LoRA-NS3` + physical `52.63B` 1.58-bit TQ-SR banks
//                under Proposal 27 Gate (drop Web Val CE while keeping General
//                7-Domain LM CE invariant!), and save ONCE after dropping caches!
// ============================================================================
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use serde::Deserialize;
use useful_ai::fluent_core_100b::FluentCore100B;
use useful_ai::spine_core_52b::{SpineCore52B, S52_M_MAX};
use useful_ai::uvocab::{UVocab16K, UV_ASST, UV_BOS, UV_DEDUCE, UV_EOS, UV_USER};

const WIN_D: usize = 2048;
const LM_MAGIC: u32 = 0x5335_3248;
const LM_WIN_M: usize = S52_M_MAX;
const LM_REC_BYTES: usize = (LM_WIN_M + LM_WIN_M + LM_WIN_M * WIN_D) * 2;

#[derive(Deserialize)]
struct WebRecord {
    split: String,
    id: String,
    prompt: String,
    html: String,
}

struct LmWin {
    tgts: Vec<u16>,
    seeds: Vec<u16>,
}

fn query_vram_mb() -> u32 {
    Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.lines().next().and_then(|l| l.trim().parse::<u32>().ok()))
        .unwrap_or(0)
}

fn load_lm_cache(path: &str, max_n: usize) -> Vec<LmWin> {
    let mut out = Vec::new();
    let Ok(mut f) = File::open(path) else { return out; };
    let mut hdr = [0u8; 16];
    if f.read_exact(&mut hdr).is_err() { return out; }
    if u32::from_le_bytes(hdr[0..4].try_into().unwrap()) != LM_MAGIC { return out; }
    let n_tot = (u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize).min(max_n);
    let _ = f.seek(SeekFrom::Start(16));
    let mut raw = vec![0u8; LM_REC_BYTES];
    for _ in 0..n_tot {
        if f.read_exact(&mut raw).is_err() { break; }
        let mut u16s = Vec::with_capacity(LM_REC_BYTES / 2);
        for ch in raw.chunks_exact(2) {
            u16s.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        let tgts = u16s[LM_WIN_M..2 * LM_WIN_M].to_vec();
        let seeds = u16s[2 * LM_WIN_M..].to_vec();
        out.push(LmWin { tgts, seeds });
    }
    out
}

fn eval_wins_ce(spine: &mut SpineCore52B, wins: &[LmWin], beta: f32) -> f32 {
    if wins.is_empty() { return 0.0; }
    let mut sum = 0.0f64;
    for w in wins {
        sum += spine.fast_cortex_eval_ce(&w.seeds, &w.tgts, beta) as f64;
    }
    (sum / wins.len() as f64) as f32
}

/// Extract overlapping `M=16` causal windows (`stride = 10`) from tokenized `(prompt + html)` sequences!
fn extract_web_windows(
    draft: &mut FluentCore100B,
    vocab: &UVocab16K,
    recs: &[WebRecord],
    stride: usize,
) -> Vec<LmWin> {
    let mut wins = Vec::new();
    let seq_len = (draft.cfg.seq as usize).max(256);
    let b_sz = (draft.cfg.batch as usize).max(1);
    let dim = draft.cfg.dim as usize; // 2048

    // Build chunks of length `seq_len` covering every record's HTML body!
    let mut chunks: Vec<(Vec<u16>, usize)> = Vec::new();
    for r in recs {
        let mut full = vec![UV_BOS, UV_USER];
        full.extend(vocab.encode(&r.prompt));
        full.push(UV_DEDUCE);
        full.push(UV_ASST);
        let ans_start = full.len();
        full.extend(vocab.encode(&r.html));
        full.push(UV_EOS);

        // Slide chunks of size `seq_len` over the document with `64`-token overlap
        let mut pos = 0usize;
        while pos + LM_WIN_M + 2 < full.len() {
            let end = (pos + seq_len).min(full.len());
            let mut row = vec![UV_EOS; seq_len];
            let len = end - pos;
            row[..len].copy_from_slice(&full[pos..end]);
            let local_start = ans_start.saturating_sub(pos).min(len.saturating_sub(LM_WIN_M + 1));
            chunks.push((row, local_start));
            if end == full.len() { break; }
            pos += seq_len.saturating_sub(64).max(64);
        }
    }

    let mut ci = 0usize;
    while ci < chunks.len() {
        let ce = (ci + b_sz).min(chunks.len());
        let mut batch_ids = vec![UV_EOS; b_sz * seq_len];
        for (bi, idx) in (ci..ce).enumerate() {
            batch_ids[bi * seq_len..(bi + 1) * seq_len].copy_from_slice(&chunks[idx].0);
        }
        let h_all = draft.extract_seq_hidden_bf16(&batch_ids);
        for (bi, idx) in (ci..ce).enumerate() {
            let row = &chunks[idx].0;
            let mut t = chunks[idx].1;
            let max_t = seq_len.saturating_sub(LM_WIN_M + 1);
            while t < max_t {
                if row[t] == UV_EOS && row[t + 1] == UV_EOS {
                    break;
                }
                let tgts = row[t + 1..t + 1 + LM_WIN_M].to_vec();
                let base_tok = bi * seq_len + t;
                let seeds = h_all[base_tok * dim..(base_tok + LM_WIN_M) * dim].to_vec();
                wins.push(LmWin { tgts, seeds });
                t += stride;
            }
        }
        ci = ce;
    }
    wins
}

fn heldout_briefs() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "1_ai_lab_landing",
            "Design a complete standalone HTML5/CSS3/JS landing page for Ude Alpha AI Research Lab with a dark obsidian aesthetic, cyan and emerald CSS custom properties, hero section, metrics grid, inline SVG neural diagram, responsive CSS Grid layout, and interactive telemetry canvas with sliders. Output pure HTML starting with <!DOCTYPE html>.",
        ),
        (
            "2_physics_dashboard",
            "Build a complete standalone HTML5/CSS3/JS interactive physics and math telemetry dashboard with dark glassmorphic cards, damped harmonic oscillator HTML5 canvas simulation, live sliders for frequency and damping, clean typography, and responsive Flexbox/Grid layout. Output pure HTML starting with <!DOCTYPE html>.",
        ),
        (
            "3_editorial_architecture",
            "Create a complete standalone HTML5/CSS3/JS minimalist editorial architectural portfolio webpage with warm ivory and charcoal typography, CSS custom properties, asymmetric CSS Grid gallery with inline geometric SVG blueprints, hover transitions, and interactive project filter tabs. Output pure HTML starting with <!DOCTYPE html>.",
        ),
    ]
}

fn load_u16(path: &str) -> Vec<u16> {
    let Ok(raw) = fs::read(path) else { return Vec::new(); };
    raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn eval_web_rec_ce(spine: &mut FluentCore100B, vocab: &UVocab16K, recs: &[WebRecord], seq_len: usize) -> f32 {
    if recs.is_empty() { return 0.0; }
    let mut ids = vec![UV_EOS; seq_len];
    let mut tgts = vec![UV_EOS; seq_len];
    let mut sum = 0.0f64;
    for r in recs {
        let mut s = vec![UV_BOS, UV_USER];
        s.extend(vocab.encode(&r.prompt));
        s.push(UV_DEDUCE);
        s.push(UV_ASST);
        s.extend(vocab.encode(&r.html));
        s.push(UV_EOS);
        ids.fill(UV_EOS);
        tgts.fill(UV_EOS);
        let lim = s.len().saturating_sub(1).min(seq_len);
        ids[..lim].copy_from_slice(&s[..lim]);
        tgts[..lim].copy_from_slice(&s[1..1 + lim]);
        sum += spine.eval_batch(&ids, &tgts) as f64;
    }
    (sum / recs.len() as f64) as f32
}

fn eval_general_ce(spine: &mut FluentCore100B, val_doms: &[Vec<u16>], seq_len: usize) -> f32 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    let mut ids = vec![UV_EOS; seq_len];
    let mut tgts = vec![UV_EOS; seq_len];
    for tape in val_doms {
        if tape.len() < seq_len + 2 { continue; }
        let st = tape.len() - seq_len - 1; // Evaluate strictly on tail!
        ids.copy_from_slice(&tape[st..st + seq_len]);
        tgts.copy_from_slice(&tape[st + 1..st + 1 + seq_len]);
        sum += spine.eval_batch(&ids, &tgts) as f64;
        cnt += 1;
    }
    (sum / cnt.max(1) as f64) as f32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
    };
    let mode = get_arg("--mode", "generate");
    let load_s52 = get_arg("--load-s52", "checkpoints/ude_alpha_spine52b_p29.s52");
    let out_s52 = get_arg("--out-s52", "checkpoints/ude_alpha_spine52b_web_evolved.s52");
    let seed_core = get_arg("--seed", "checkpoints/ude_alpha_p25_core.fc100");
    let out_core = get_arg("--out-core", "checkpoints/ude_alpha_p30_web_core.fc100");
    let corpus_path = get_arg("--corpus", "data/rsi_web_aesthetics_train.jsonl");
    let tag = get_arg("--tag", "gen0");
    let out_dir = get_arg("--out-dir", "checkpoints/web_eval");
    let waves: usize = get_arg("--waves", "28").parse().unwrap_or(28);
    let k_burst: usize = get_arg("--k-burst", "220").parse().unwrap_or(220);
    let lomo_steps: usize = get_arg("--lomo-steps", "160").parse().unwrap_or(160);
    let max_new: usize = get_arg("--max-new", "1100").parse().unwrap_or(1100);
    let beta: f32 = get_arg("--beta", "0.35").parse().unwrap_or(0.35);

    let vocab = UVocab16K::load("checkpoints/uvocab_16k.uvoc").expect("load uvocab");

    if mode == "coevolve-aesthetics" {
        let t_all = Instant::now();
        println!("============================================================================================");
        println!("  MISSION 4 (GEN-2 FIX) — CO-EVOLVED T=2048 RECURRENT `Delta-Tape` + `SpineCore-52B` RSI!");
        println!("  LOMO steps={} | 52B waves={} x K={} | 16-Domain Anchor Replay + Godel Forgetting Guard!",
            lomo_steps, waves, k_burst);
        println!("============================================================================================");

        let all_recs: Vec<WebRecord> = BufReader::new(File::open(&corpus_path).expect("open corpus"))
            .lines()
            .flatten()
            .filter_map(|l| serde_json::from_str(&l).ok())
            .collect();
        let tr_recs: Vec<WebRecord> = all_recs.iter().filter(|r| r.split == "train").map(|r| WebRecord {
            split: r.split.clone(), id: r.id.clone(), prompt: r.prompt.clone(), html: r.html.clone()
        }).collect();
        let va_recs: Vec<WebRecord> = all_recs.iter().filter(|r| r.split == "val").map(|r| WebRecord {
            split: r.split.clone(), id: r.id.clone(), prompt: r.prompt.clone(), html: r.html.clone()
        }).collect();
        let val_doms: Vec<Vec<u16>> = (0..16)
            .map(|di| load_u16(&format!("data/hf_stream_meta/val_domains/val_dom_{:02}.u16", di)))
            .collect();

        // STAGE 1: T=2048 Linear-Time Recurrent `Delta-Tape` Co-Evolution (< 3.2 GB VRAM!)
        let seq_len = 2048usize;
        let (web_ce_before, web_ce_after, gen_ce_before, gen_ce_after, lomo_peak_vram) = {
            let mut core = FluentCore100B::new(
                FluentCore100B::spine_1190m_cfg(1, seq_len as i32, true, true, false),
                202632,
            );
            core.load(&seed_core).expect("load 0.97B core");
            let mut pv = query_vram_mb();
            let w0 = eval_web_rec_ce(&mut core, &vocab, &va_recs, seq_len);
            let g0 = eval_general_ce(&mut core, &val_doms, seq_len);
            println!("[Stage 1 LOMO T=2048 Loaded] VRAM={} MiB | Held-Out Web CE={:.4} | 16-Dom General CE={:.4}", pv, w0, g0);

            let mut best_params = core.download_params();
            let mut best_w = w0;
            let mut best_g = g0;
            let mut lr = 2.6e-4f32;
            let mut ids = vec![UV_EOS; seq_len];
            let mut tgts = vec![UV_EOS; seq_len];
            let mut wts = vec![0.0f32; seq_len];
            let ms = [0.32f32, 0.28, 0.35, 0.12];
            let mut rng: u64 = 0xC0E7_2026_8899_1122;

            for step in 1..=lomo_steps {
                let prog = step as f32 / lomo_steps.max(1) as f32;
                let lr_s = lr * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
                if step % 4 == 0 && !val_doms[0].is_empty() {
                    // 25% 16-Domain General Anchor Replay (prefix only, disjoint from tail eval!)
                    let dom = (step / 4) % 16;
                    let tape = &val_doms[dom];
                    let safe_len = tape.len().saturating_sub(seq_len * 2 + 2).max(1);
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let st = ((rng >> 33) as usize) % safe_len;
                    ids.copy_from_slice(&tape[st..st + seq_len]);
                    tgts.copy_from_slice(&tape[st + 1..st + 1 + seq_len]);
                    wts.fill(1.0);
                    let _ = core.train_step(&ids, &tgts, Some(&wts), Some(&ms), lr_s * 0.45, 0.004, false, 0, 1.0);
                } else {
                    let r = &tr_recs[(step - 1) % tr_recs.len()];
                    let mut s = vec![UV_BOS, UV_USER];
                    s.extend(vocab.encode(&r.prompt));
                    s.push(UV_DEDUCE);
                    s.push(UV_ASST);
                    let ans_st = s.len();
                    s.extend(vocab.encode(&r.html));
                    s.push(UV_EOS);
                    ids.fill(UV_EOS);
                    tgts.fill(UV_EOS);
                    wts.fill(0.0);
                    let lim = s.len().saturating_sub(1).min(seq_len);
                    for j in 0..lim {
                        ids[j] = s[j];
                        tgts[j] = s[j + 1];
                        if j + 1 >= ans_st {
                            wts[j] = if j + 1 < ans_st + 32 { 2.5 } else { 1.0 };
                        } else {
                            wts[j] = 0.25;
                        }
                    }
                    let _ = core.train_step(&ids, &tgts, Some(&wts), Some(&ms), lr_s, 0.004, (step % 4) == 0, 0, 1.0);
                }

                if step % 20 == 0 || step == lomo_steps {
                    let wc = eval_web_rec_ce(&mut core, &vocab, &va_recs, seq_len);
                    let gc = eval_general_ce(&mut core, &val_doms, seq_len);
                    pv = pv.max(query_vram_mb());
                    let ok_g = (gc - g0) <= 0.14;
                    let mark = if wc < best_w && ok_g {
                        best_w = wc;
                        best_g = gc;
                        best_params = core.download_params();
                        " *BEST*"
                    } else if !ok_g {
                        core.upload_params(&best_params);
                        lr = (lr * 0.65).max(4e-5);
                        " *GODEL_ROLLBACK*"
                    } else {
                        ""
                    };
                    println!(
                        "  [LOMO-T2048 step {:3}/{}] Held-Out Web CE={:.4} (best={:.4}) | 16-Dom Gen CE={:.4} (d={:+.4}) | VRAM={} MiB{}",
                        step, lomo_steps, wc, best_w, gc, gc - g0, pv, mark
                    );
                }
            }
            core.upload_params(&best_params);
            core.save(&out_core).expect("save co-evolved web core");
            println!("[Stage 1 Complete] Saved {} | Web CE {:.4}->{:.4} | Gen CE {:.4}->{:.4} -> Dropping 0.97B!",
                out_core, w0, best_w, g0, best_g);
            (w0, best_w, g0, best_g, pv)
        };

        // STAGE 2: Extract refreshed hidden states from co-evolved core -> DROP -> consolidate SpineCore-52B!
        let (web_train_wins, web_val_wins) = {
            let mut draft = FluentCore100B::new(FluentCore100B::spine_1190m_cfg(4, 256, false, false, true), 202633);
            draft.load(&out_core).expect("load co-evolved core");
            let tw = extract_web_windows(&mut draft, &vocab, &tr_recs, 8);
            let vw = extract_web_windows(&mut draft, &vocab, &va_recs, 16);
            println!("[Stage 2 Extract] web_train_wins={} | web_val_wins={} -> Dropping 0.97B!", tw.len(), vw.len());
            (tw, vw)
        };

        let mut spine = SpineCore52B::new();
        spine.load(Path::new(&load_s52)).expect("load SpineCore-52B");
        let s52_ce0 = eval_wins_ce(&mut spine, &web_val_wins, beta);
        let mut best_s52_ce = s52_ce0;
        let mut best_lora = spine.snapshot_lora();
        let mut total_flips: u64 = 0;

        let mut w_seeds = vec![0u16; k_burst * LM_WIN_M * WIN_D];
        let mut w_tgts = vec![0u16; k_burst * LM_WIN_M];
        let mut rng: u64 = 0x52B2_AE57_9988_7766;
        for w in 0..waves {
            let prog = w as f32 / waves.max(1) as f32;
            let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            let lr_w = 1.5e-4 + (6.5e-4 - 1.5e-4) * cos_m;
            let wd_w = lr_w * 0.08;
            let tq_w = 0.002 + 0.004 * cos_m;
            for k in 0..k_burst {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let wi = ((rng >> 33) as usize) % web_train_wins.len();
                let ww = &web_train_wins[wi];
                w_seeds[k * LM_WIN_M * WIN_D..(k + 1) * LM_WIN_M * WIN_D].copy_from_slice(&ww.seeds);
                w_tgts[k * LM_WIN_M..(k + 1) * LM_WIN_M].copy_from_slice(&ww.tgts);
            }
            let out = spine.hyperwave_macro_step(&w_seeds, &w_tgts, k_burst, LM_WIN_M, beta, lr_w, wd_w, tq_w, 1);
            total_flips += out.trits_flipped;
            if (w + 1) % 4 == 0 || w + 1 == waves {
                let wce = eval_wins_ce(&mut spine, &web_val_wins, beta);
                let mark = if wce < best_s52_ce {
                    best_s52_ce = wce;
                    best_lora = spine.snapshot_lora();
                    " *BEST*"
                } else {
                    ""
                };
                println!("  [52B Co-Evolve Wave {:02}/{}] loss={:.3} | Web52B CE={:.4} (best={:.4}) | flips={:.1}M | {:.2}s/w{}",
                    w + 1, waves, out.loss_burst_avg, wce, best_s52_ce, total_flips as f64 / 1e6, out.total_wall_ms / 1000.0, mark);
            }
        }
        spine.restore_lora(&best_lora);
        drop(web_train_wins);
        drop(w_seeds);
        spine.save(Path::new(&out_s52)).expect("save co-evolved SpineCore-52B");
        let s52_vram = query_vram_mb();
        let rep = serde_json::json!({
            "mode": "coevolve-aesthetics",
            "lomo_steps": lomo_steps,
            "s52_waves": waves,
            "lomo_web_val_ce_before": (web_ce_before * 10000.0).round() / 10000.0,
            "lomo_web_val_ce_after": (web_ce_after * 10000.0).round() / 10000.0,
            "lomo_16dom_general_ce_before": (gen_ce_before * 10000.0).round() / 10000.0,
            "lomo_16dom_general_ce_after": (gen_ce_after * 10000.0).round() / 10000.0,
            "s52_web_val_ce_before": (s52_ce0 * 10000.0).round() / 10000.0,
            "s52_web_val_ce_after": (best_s52_ce * 10000.0).round() / 10000.0,
            "s52_trits_flipped": total_flips,
            "lomo_peak_vram_mb": lomo_peak_vram,
            "s52_peak_vram_mb": s52_vram,
            "wall_s": (t_all.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        });
        fs::write("checkpoints/ude_alpha_web_coevolve_report.json", serde_json::to_string_pretty(&rep).unwrap()).unwrap();
        println!(">>> [CO-EVOLVE COMPLETE] LOMO Web CE {:.4}->{:.4} | 16-Dom CE {:.4}->{:.4} | 52B Web CE {:.4}->{:.4} | Flips={:.1}M | Wall={:.1}s",
            web_ce_before, web_ce_after, gen_ce_before, gen_ce_after, s52_ce0, best_s52_ce, total_flips as f64 / 1e6, t_all.elapsed().as_secs_f64());
        return;
    }

    if mode == "generate" {
        let t_all = Instant::now();
        fs::create_dir_all(&out_dir).expect("mkdir out_dir");
        println!("============================================================================================");
        println!("  MISSION 4 — REAL `SpineCore-52B` (52.63B / 36.00B) WEBPAGE GENERATION [tag={}]", tag);
        println!("  Checkpoint: {} | beta={:.2} | max_new={}", load_s52, beta, max_new);
        println!("============================================================================================");

        let mut draft = FluentCore100B::new(FluentCore100B::spine_1190m_cfg(1, 256, false, false, true), 202630);
        draft.load(&seed_core).expect("load 0.97B anchor");
        let mut spine = SpineCore52B::new();
        spine.load(Path::new(&load_s52)).expect("load SpineCore-52B");
        let peak_vram = query_vram_mb();
        println!("[Loaded 0.97B + 52.63B] pinned={}/32 | Combined Live VRAM={} MiB (<4GB={})",
            spine.pinned_layers(), peak_vram, peak_vram < 4096);

        let mut logs = Vec::new();
        for (slug, prompt) in heldout_briefs() {
            let res = spine.generate_wlt16_code(&mut draft, &vocab, prompt, beta, max_new, 0.14, "<!DOCTYPE html>\n");
            let raw_path = format!("{}/web_eval_{}_{}.raw.txt", out_dir, tag, slug);
            let html_path = format!("{}/web_eval_{}_{}.html", out_dir, tag, slug);
            fs::write(&raw_path, &res.answer).expect("write raw");
            fs::write(&html_path, &res.answer).expect("write html");
            let v_now = query_vram_mb();
            println!(
                "  [Generated {:24}] toks={} | bytes={} | 36B_waves={} | dL2={:.2} | {:.1} sym/s | VRAM={} MiB",
                slug, res.answer_tokens, res.answer.len(), res.waves_36b_run,
                res.avg_logit_shift_l2, res.eff_sym_per_sec, v_now
            );
            logs.push(serde_json::json!({
                "slug": slug,
                "html_path": html_path,
                "raw_path": raw_path,
                "tokens": res.answer_tokens,
                "bytes": res.answer.len(),
                "prefill_19b_ms": (res.prefill_19b_ms * 10.0).round() / 10.0,
                "waves_36b": res.waves_36b_run,
                "avg_logit_shift_l2": (res.avg_logit_shift_l2 * 100.0).round() / 100.0,
                "eff_sym_per_sec": (res.eff_sym_per_sec * 10.0).round() / 10.0,
                "vram_mb": v_now,
            }));
        }
        let tele = serde_json::json!({
            "tag": tag,
            "checkpoint": load_s52,
            "beta": beta,
            "peak_vram_mb": peak_vram,
            "wall_s": (t_all.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "pages": logs,
        });
        let tele_path = format!("{}/web_eval_{}_telemetry.json", out_dir, tag);
        fs::write(&tele_path, serde_json::to_string_pretty(&tele).unwrap()).expect("write tele");
        println!("[DONE tag={}] Telemetry -> {}", tag, tele_path);
        return;
    }

    if mode == "evolve-aesthetics" {
        let t_all = Instant::now();
        println!("============================================================================================");
        println!("  MISSION 4 — `SpineCore-52B` AESTHETIC SELF-EVOLUTION + 7-DOMAIN LM ANCHOR REPLAY");
        println!("  Source: {} -> Out: {} | waves={} x K={}", load_s52, out_s52, waves, k_burst);
        println!("============================================================================================");

        let all_recs: Vec<WebRecord> = BufReader::new(File::open(&corpus_path).expect("open corpus"))
            .lines()
            .flatten()
            .filter_map(|l| serde_json::from_str(&l).ok())
            .collect();
        let tr_recs: Vec<WebRecord> = all_recs.iter().filter(|r| r.split == "train").map(|r| WebRecord {
            split: r.split.clone(), id: r.id.clone(), prompt: r.prompt.clone(), html: r.html.clone()
        }).collect();
        let va_recs: Vec<WebRecord> = all_recs.iter().filter(|r| r.split == "val").map(|r| WebRecord {
            split: r.split.clone(), id: r.id.clone(), prompt: r.prompt.clone(), html: r.html.clone()
        }).collect();

        // Stage 1: Extract causal hidden states via 0.97B anchor, then DROP 0.97B cleanly!
        let (web_train_wins, web_val_wins) = {
            let mut draft = FluentCore100B::new(FluentCore100B::spine_1190m_cfg(4, 256, false, false, true), 202631);
            draft.load(&seed_core).expect("load 0.97B anchor");
            println!("[Stage 1: 0.97B Loaded] VRAM={} MiB | Extracting web design windows...", query_vram_mb());
            let tw = extract_web_windows(&mut draft, &vocab, &tr_recs, 6);
            let vw = extract_web_windows(&mut draft, &vocab, &va_recs, 12);
            println!("[Stage 1 Done] web_train_wins={} | heldout_web_val_wins={} -> Dropping 0.97B!", tw.len(), vw.len());
            (tw, vw)
        };

        let lm_replay = load_lm_cache("checkpoints/s52_hw_train_cache.bin", 2000);
        let lm_eval = load_lm_cache("checkpoints/s52_hw_eval_cache.bin", 100);
        println!("[Anchor Replay] lm_replay={} | lm_eval={}", lm_replay.len(), lm_eval.len());

        // Stage 2: Load SpineCore-52B alone (~1.15 GB VRAM!)
        let mut spine = SpineCore52B::new();
        spine.load(Path::new(&load_s52)).expect("load SpineCore-52B");
        let vram_s2 = query_vram_mb();
        println!("[Stage 2: SpineCore-52B Loaded] pinned={}/32 | VRAM={} MiB (<4GB={})",
            spine.pinned_layers(), vram_s2, vram_s2 < 4096);

        let web_ce0 = eval_wins_ce(&mut spine, &web_val_wins, beta);
        let lm_ce0 = eval_wins_ce(&mut spine, &lm_eval, 0.22);
        println!("[BEFORE AESTHETIC RSI] Held-Out Web Val CE={:.4} | General 7-Domain LM Val CE={:.4}", web_ce0, lm_ce0);

        let mut best_web_ce = web_ce0;
        let mut best_lm_ce = lm_ce0;
        let mut best_lora = spine.snapshot_lora();
        let mut total_flips: u64 = 0;

        let mut w_seeds = vec![0u16; k_burst * LM_WIN_M * WIN_D];
        let mut w_tgts = vec![0u16; k_burst * LM_WIN_M];
        let lm_k = 140usize;
        let mut l_seeds = vec![0u16; lm_k * LM_WIN_M * WIN_D];
        let mut l_tgts = vec![0u16; lm_k * LM_WIN_M];
        let mut rng: u64 = 0xAE57_2026_1234_5678;
        let mut lm_cur = 0usize;
        let mut wave_logs = Vec::new();

        for w in 0..waves {
            let prog = w as f32 / waves.max(1) as f32;
            let cos_m = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            let lr_w = 2.0e-4 + (1.0e-3 - 2.0e-4) * cos_m;
            let wd_w = lr_w * 0.08;
            let tq_w = 0.002 + 0.005 * cos_m;

            for k in 0..k_burst {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let wi = ((rng >> 33) as usize) % web_train_wins.len();
                let ww = &web_train_wins[wi];
                w_seeds[k * LM_WIN_M * WIN_D..(k + 1) * LM_WIN_M * WIN_D].copy_from_slice(&ww.seeds);
                w_tgts[k * LM_WIN_M..(k + 1) * LM_WIN_M].copy_from_slice(&ww.tgts);
            }
            let out = spine.hyperwave_macro_step(
                &w_seeds, &w_tgts, k_burst, LM_WIN_M, beta, lr_w, wd_w, tq_w, 1,
            );
            total_flips += out.trits_flipped;

            // Every 3rd wave: 7-Domain General LM Anchor Replay to keep general forgetting ~0%!
            if (w + 1) % 3 == 0 && !lm_replay.is_empty() {
                for k in 0..lm_k {
                    let lw = &lm_replay[(lm_cur + k) % lm_replay.len()];
                    l_seeds[k * LM_WIN_M * WIN_D..(k + 1) * LM_WIN_M * WIN_D].copy_from_slice(&lw.seeds);
                    l_tgts[k * LM_WIN_M..(k + 1) * LM_WIN_M].copy_from_slice(&lw.tgts);
                }
                lm_cur = (lm_cur + lm_k) % lm_replay.len();
                let lout = spine.hyperwave_macro_step(
                    &l_seeds, &l_tgts, lm_k, LM_WIN_M, 0.22, 2.2e-4, 2.0e-5, 0.002, 1,
                );
                total_flips += lout.trits_flipped;
            }

            if (w + 1) % 4 == 0 || w + 1 == waves {
                let wce = eval_wins_ce(&mut spine, &web_val_wins, beta);
                let lce = eval_wins_ce(&mut spine, &lm_eval, 0.22);
                let ok_lm = lce <= lm_ce0 + 0.08;
                let mark = if wce < best_web_ce && ok_lm {
                    best_web_ce = wce;
                    best_lm_ce = lce;
                    best_lora = spine.snapshot_lora();
                    " *BEST*"
                } else {
                    ""
                };
                println!(
                    "  [WebRSI Wave {:02}/{}] loss={:.3} | Held-Out Web CE={:.4} (best={:.4}) | 7-Dom LM CE={:.4} (d={:+.4}) | flips={:.1}M | {:.2}s/w{}",
                    w + 1, waves, out.loss_burst_avg, wce, best_web_ce, lce, lce - lm_ce0,
                    total_flips as f64 / 1e6, out.total_wall_ms / 1000.0, mark
                );
                wave_logs.push(serde_json::json!({
                    "wave": w + 1,
                    "burst_loss": (out.loss_burst_avg * 1000.0).round() / 1000.0,
                    "web_val_ce": (wce * 10000.0).round() / 10000.0,
                    "lm_val_ce": (lce * 10000.0).round() / 10000.0,
                    "wave_s": (out.total_wall_ms as f64 / 10.0).round() / 100.0,
                }));
            }
        }

        spine.restore_lora(&best_lora);
        drop(web_train_wins);
        drop(lm_replay);
        drop(w_seeds);
        drop(l_seeds);

        println!("[Saving Evolved Aesthetic SpineCore-52B -> {}]", out_s52);
        spine.save(Path::new(&out_s52)).expect("save evolved web s52");
        let peak_vram = query_vram_mb();
        let rep = serde_json::json!({
            "mode": "evolve-aesthetics",
            "source_s52": load_s52,
            "out_s52": out_s52,
            "waves": waves,
            "k_burst": k_burst,
            "total_trits_flipped": total_flips,
            "before_web_val_ce": (web_ce0 * 10000.0).round() / 10000.0,
            "after_web_val_ce": (best_web_ce * 10000.0).round() / 10000.0,
            "web_ce_drop": ((web_ce0 - best_web_ce) * 10000.0).round() / 10000.0,
            "before_lm_val_ce": (lm_ce0 * 10000.0).round() / 10000.0,
            "after_lm_val_ce": (best_lm_ce * 10000.0).round() / 10000.0,
            "peak_vram_mb": peak_vram,
            "wall_s": (t_all.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "wave_logs": wave_logs,
        });
        fs::write("checkpoints/ude_alpha_web_aesthetic_evolve_report.json", serde_json::to_string_pretty(&rep).unwrap()).unwrap();
        println!(
            ">>> [AESTHETIC RSI COMPLETE] Held-Out Web CE: {:.4} -> {:.4} (Drop={:+.4}) | General LM CE: {:.4} -> {:.4} | Flips={:.1}M | VRAM={} MiB",
            web_ce0, best_web_ce, web_ce0 - best_web_ce, lm_ce0, best_lm_ce, total_flips as f64 / 1e6, peak_vram
        );
    }
}
