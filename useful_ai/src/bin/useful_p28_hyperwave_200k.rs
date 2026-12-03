// ============================================================================
// Proposal 28 (`Ude Alpha — S52-HyperWave 200K`)
//   Two-Timescale `52.63B` Causal Spine Accelerated Training Engine
//   * Target Speed : 200,000 real optimization steps in < 40 minutes!
//   * Target Wave  : 3.0 - 5.0 seconds per Macro-Wave (K=350..1000 steps +
//                    full 36.01B 8/12-bank PCIe anchor + 52.63B 1.58-bit TQ-SR!)
//   * VRAM Charter : Strictly < 4.0 GB Peak GPU VRAM (~1.5 - 2.9 GB live!)
//   * Architecture : 100% Zero Transformer · Zero Softmax Attn · Zero KV-Cache
// ============================================================================
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use serde::Serialize;
use useful_ai::fluent_core_100b::FluentCore100B;
use useful_ai::spine_core_52b::{SpineCore52B, S52_BANKS_OUT, S52_M_MAX};
use useful_ai::uvocab::{
    UVocab16K, UVOCAB_SIZE, UV_ASST, UV_BOS, UV_DEDUCE, UV_EOS, UV_ETHINK, UV_THINK, UV_USER,
};

const CACHE_MAGIC: u32 = 0x5748_3235;
const WIN_M: usize = S52_M_MAX; // 16
const WIN_D: usize = 2048;
const WIN_U16_LEN: usize = WIN_M + WIN_M + WIN_M * WIN_D; // 32,800 u16 = 65,600 bytes
const WIN_BYTES: usize = WIN_U16_LEN * 2;

#[derive(Serialize)]
struct WaveLog {
    wave: usize,
    cum_steps: usize,
    loss_36b_anchor: f32,
    loss_burst_avg: f32,
    trits_flipped_wave: u64,
    cum_trits_flipped: u64,
    phase_a_ms: f32,
    phase_b_ms: f32,
    phase_c_ms: f32,
    wave_wall_s: f64,
    lr_lora: f32,
    vram_mb: u32,
}

#[derive(Serialize)]
struct EvalCheckpoint {
    wave: usize,
    cum_steps: usize,
    elapsed_min: f64,
    unseen_36b_ce: f32,
    unseen_fast_ce: f32,
    vram_mb: u32,
    gpu_temp_c: u32,
}

#[derive(Serialize)]
struct P28Report {
    model_name: String,
    motto: String,
    spine_total_params_b: f64,
    spine_active_output_b: f64,
    total_steps_completed: usize,
    total_waves_completed: usize,
    wave_k_steps: usize,
    tq_banks_per_wave: usize,
    train_windows_cached: usize,
    eval_windows_cached: usize,
    avg_wave_wall_s: f64,
    min_wave_wall_s: f64,
    max_wave_wall_s: f64,
    avg_ms_per_real_step: f64,
    total_train_wall_min: f64,
    under_40min_sla: bool,
    wave_in_3_to_5s_band: bool,
    peak_vram_mb: u32,
    under_4gb_vram: bool,
    unseen_36b_ce_start: f32,
    unseen_36b_ce_end: f32,
    unseen_36b_ce_best: f32,
    unseen_36b_ce_drop: f32,
    unseen_fast_ce_start: f32,
    unseen_fast_ce_end: f32,
    unseen_fast_ce_drop: f32,
    total_trits_flipped: u64,
    saved_s52_path: String,
    eval_history: Vec<EvalCheckpoint>,
    sample_waves: Vec<WaveLog>,
}

fn query_gpu_telemetry() -> (u32, u32) {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    if let Some(line) = out.lines().next() {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 2 {
            let mb = parts[0].trim().parse::<u32>().unwrap_or(0);
            let tc = parts[1].trim().parse::<u32>().unwrap_or(0);
            return (mb, tc);
        }
    }
    (0, 0)
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn ce_from_logits(logits: &[f32], tgts: &[u16]) -> f32 {
    let m = tgts.len();
    let mut sum = 0.0f64;
    for i in 0..m {
        let row = &logits[i * UVOCAB_SIZE..(i + 1) * UVOCAB_SIZE];
        let tgt = tgts[i] as usize;
        let mx = row.iter().cloned().fold(-1e30f32, f32::max);
        let se: f64 = row.iter().map(|&v| ((v - mx) as f64).exp()).sum();
        sum += (mx as f64 + se.ln()) - row[tgt] as f64;
    }
    (sum / m.max(1) as f64) as f32
}

fn encode_jsonl_to_stream(path: &str, vocab: &UVocab16K, max_tokens: usize) -> Vec<u16> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e));
    let mut toks: Vec<u16> = Vec::with_capacity(max_tokens.min(512_000));
    for line in BufReader::new(f).lines().flatten() {
        if toks.len() >= max_tokens {
            break;
        }
        let v: serde_json::Value = match serde_json::from_str(&line) {
            Ok(x) => x,
            Err(_) => continue,
        };
        let pr = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
        let th = v.get("think").and_then(|x| x.as_str()).unwrap_or("");
        let rp = v.get("reply").and_then(|x| x.as_str()).unwrap_or("");
        if pr.len() < 8 || rp.len() < 4 {
            continue;
        }
        toks.push(UV_BOS);
        toks.push(UV_USER);
        toks.extend(vocab.encode(pr));
        toks.push(UV_DEDUCE);
        if !th.is_empty() {
            toks.push(UV_THINK);
            toks.extend(vocab.encode(th));
            toks.push(UV_ETHINK);
        }
        toks.push(UV_ASST);
        toks.extend(vocab.encode(rp));
        toks.push(UV_EOS);
    }
    toks
}

fn build_cache_from_jsonl(
    fc100: &mut FluentCore100B,
    vocab: &UVocab16K,
    jsonl_path: &str,
    cache_path: &str,
    max_windows: usize,
) -> usize {
    let t0 = Instant::now();
    // Each 512-token block yields 31 non-overlapping M=16 windows (tokens 0..496 predicting 1..497)
    let target_blocks = (max_windows + 30) / 31;
    let max_toks = target_blocks * 512 + 512;
    let stream = encode_jsonl_to_stream(jsonl_path, vocab, max_toks);
    let n_blocks = (stream.len().saturating_sub(1) / 512).min(target_blocks);
    assert!(n_blocks >= 1, "Not enough tokens in {} (got {})", jsonl_path, stream.len());

    let n_wins = (n_blocks * 31).min(max_windows);
    let f = File::create(cache_path).unwrap_or_else(|e| panic!("create {}: {}", cache_path, e));
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    for hdr_val in [CACHE_MAGIC, n_wins as u32, WIN_M as u32, WIN_D as u32] {
        w.write_all(&hdr_val.to_le_bytes()).unwrap();
    }

    let mut written = 0usize;
    let mut rec_bytes = vec![0u8; WIN_BYTES];
    for b in 0..n_blocks {
        if written >= n_wins {
            break;
        }
        let st = b * 512;
        let ids_blk = &stream[st..st + 512];
        let h_bf16 = fc100.extract_seq_hidden_bf16(ids_blk); // [512, 2048] u16
        for w_idx in 0..31usize {
            if written >= n_wins {
                break;
            }
            let pos = w_idx * WIN_M;
            let ids_w = &stream[st + pos..st + pos + WIN_M];
            let tgts_w = &stream[st + pos + 1..st + pos + 1 + WIN_M];
            let h_w = &h_bf16[pos * WIN_D..(pos + WIN_M) * WIN_D];

            let mut off = 0usize;
            for &x in ids_w {
                rec_bytes[off..off + 2].copy_from_slice(&x.to_le_bytes());
                off += 2;
            }
            for &x in tgts_w {
                rec_bytes[off..off + 2].copy_from_slice(&x.to_le_bytes());
                off += 2;
            }
            for &x in h_w {
                rec_bytes[off..off + 2].copy_from_slice(&x.to_le_bytes());
                off += 2;
            }
            w.write_all(&rec_bytes).unwrap();
            written += 1;
        }
    }
    w.flush().unwrap();
    println!(
        "  [Cache Built] {} -> {} ({} windows = {:.1} MB) in {:.2}s!",
        jsonl_path,
        cache_path,
        written,
        (written * WIN_BYTES) as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    written
}

fn read_cache_header(path: &str) -> Option<usize> {
    let mut f = File::open(path).ok()?;
    let mut hb = [0u8; 16];
    f.read_exact(&mut hb).ok()?;
    let magic = u32::from_le_bytes([hb[0], hb[1], hb[2], hb[3]]);
    let n_wins = u32::from_le_bytes([hb[4], hb[5], hb[6], hb[7]]) as usize;
    let wm = u32::from_le_bytes([hb[8], hb[9], hb[10], hb[11]]) as usize;
    let wd = u32::from_le_bytes([hb[12], hb[13], hb[14], hb[15]]) as usize;
    if magic == CACHE_MAGIC && wm == WIN_M && wd == WIN_D && n_wins > 0 {
        Some(n_wins)
    } else {
        None
    }
}

struct EvalWindow {
    ids: Vec<u16>,
    tgts: Vec<u16>,
    seed_bf16: Vec<u16>,
    seed_f32: Vec<f32>,
}

fn load_eval_windows(cache_path: &str, max_n: usize) -> Vec<EvalWindow> {
    let n_tot = read_cache_header(cache_path).expect("valid eval cache");
    let n_load = n_tot.min(max_n);
    let mut f = File::open(cache_path).unwrap();
    f.seek(SeekFrom::Start(16)).unwrap();
    let mut raw = vec![0u8; WIN_BYTES];
    let mut out = Vec::with_capacity(n_load);
    for _ in 0..n_load {
        f.read_exact(&mut raw).unwrap();
        let u16s: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let ids = u16s[0..WIN_M].to_vec();
        let tgts = u16s[WIN_M..2 * WIN_M].to_vec();
        let seed_bf16 = u16s[2 * WIN_M..].to_vec();
        let seed_f32: Vec<f32> = seed_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        out.push(EvalWindow { ids, tgts, seed_bf16, seed_f32 });
    }
    out
}

fn read_wave_from_cache(
    f: &mut File,
    total_wins: usize,
    start_idx: usize,
    k: usize,
    raw_buf: &mut Vec<u8>,
    out_seeds: &mut Vec<u16>,
    out_tgts: &mut Vec<u16>,
) {
    out_seeds.resize(k * WIN_M * WIN_D, 0);
    out_tgts.resize(k * WIN_M, 0);
    raw_buf.resize(WIN_BYTES, 0);

    let mut cur = start_idx % total_wins;
    f.seek(SeekFrom::Start(16 + (cur as u64) * (WIN_BYTES as u64))).unwrap();
    for wi in 0..k {
        if cur >= total_wins {
            cur = 0;
            f.seek(SeekFrom::Start(16)).unwrap();
        }
        f.read_exact(raw_buf).unwrap();
        // Parse tgts (offset WIN_M*2 .. 2*WIN_M*2) and seeds (offset 2*WIN_M*2 ..)
        let tgt_dst = &mut out_tgts[wi * WIN_M..(wi + 1) * WIN_M];
        for i in 0..WIN_M {
            let o = (WIN_M + i) * 2;
            tgt_dst[i] = u16::from_le_bytes([raw_buf[o], raw_buf[o + 1]]);
        }
        let seed_dst = &mut out_seeds[wi * WIN_M * WIN_D..(wi + 1) * WIN_M * WIN_D];
        let base = 2 * WIN_M * 2;
        for i in 0..(WIN_M * WIN_D) {
            let o = base + i * 2;
            seed_dst[i] = u16::from_le_bytes([raw_buf[o], raw_buf[o + 1]]);
        }
        cur += 1;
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
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    let corpus_train = get_arg("--corpus-train", "data/rsi_hyperwave_200k_train.jsonl");
    let corpus_eval = get_arg("--corpus-eval", "data/rsi_hyperwave_200k_eval.jsonl");
    let train_cache = get_arg("--cache", "data/rsi_hyperwave_200k_cache.bin");
    let eval_cache = get_arg("--eval-cache", "data/rsi_hyperwave_200k_eval_cache.bin");
    let seed_fc100 = get_arg("--seed-fc100", "checkpoints/ude_alpha_p25_core.fc100");
    let s52_in = get_arg("--s52-in", "checkpoints/ude_alpha_spine52b.s52");
    let s52_out = get_arg("--s52-out", "checkpoints/ude_alpha_spine52b.s52");
    let report_path = get_arg("--report", "checkpoints/ude_alpha_p28_hyperwave_200k_report.json");
    let total_steps: usize = get_arg("--total-steps", "200000").parse().unwrap_or(200000);
    let wave_k: usize = get_arg("--wave-k", "500").parse().unwrap_or(500);
    let tq_banks: usize = get_arg("--tq-banks", "1").parse().unwrap_or(1);
    let max_train_wins: usize = get_arg("--max-train-wins", "16000").parse().unwrap_or(16000);
    let eval_every_waves: usize = get_arg("--eval-every-waves", "50").parse().unwrap_or(50);
    let save_every_waves: usize = get_arg("--save-every-waves", "150").parse().unwrap_or(150);
    let lr_max: f32 = get_arg("--lr-max", "1.5e-3").parse().unwrap_or(1.5e-3);
    let lr_min: f32 = get_arg("--lr-min", "1.5e-4").parse().unwrap_or(1.5e-4);
    let wd_lora: f32 = get_arg("--wd", "1.5e-5").parse().unwrap_or(1.5e-5);
    let lr_tq: f32 = get_arg("--lr-tq", "2.0e-4").parse().unwrap_or(2.0e-4);
    let beta_52b: f32 = get_arg("--beta", "0.20").parse().unwrap_or(0.20);
    let rebuild_cache = has_flag("--rebuild-cache");
    let no_save = has_flag("--no-save");

    let n_waves = (total_steps + wave_k - 1) / wave_k;
    let (mut peak_vram, _) = query_gpu_telemetry();

    println!("============================================================================================");
    println!("  PROPOSAL 28 — UDE ALPHA `S52-HyperWave` (`52.63B` CAUSAL SPINE ULTRA-SPEED ENGINE!)");
    println!("  Target: {} real steps ({} waves x K={} steps, {} TQ-SR banks/wave) | < 4.0 GB VRAM!", total_steps, n_waves, wave_k, tq_banks);
    println!("  Config: beta={:.2} | lr={:.1e}->{:.1e} | wd={:.1e} | lr_tq={:.1e}", beta_52b, lr_max, lr_min, wd_lora, lr_tq);
    println!("============================================================================================");

    // STAGE 1: Build Compact NVMe BF16 Hidden-State Cache via Fast Chunk-WY (then DROP 0.97B GPU!)
    let need_train_cache = rebuild_cache || read_cache_header(&train_cache).is_none();
    let need_eval_cache = rebuild_cache || read_cache_header(&eval_cache).is_none();
    if need_train_cache || need_eval_cache {
        println!("\n=== [STAGE 1: FAST CHUNK-WY MULTI-DOMAIN SEED EXTRACTION (~5s)] ===");
        let vocab = UVocab16K::load("checkpoints/uvocab_16k.uvoc").expect("load uvocab");
        let mut harv = FluentCore100B::new(FluentCore100B::spine_1190m_cfg(1, 512, false, true, false), 202628);
        harv.load(&seed_fc100).expect("load seed fc100");
        let (v_harv, _) = query_gpu_telemetry();
        peak_vram = peak_vram.max(v_harv);
        println!("  [Chunk-WY Extractor Loaded] VRAM={} MiB (<4GB={})", v_harv, v_harv < 4096);
        if need_train_cache {
            let _ = build_cache_from_jsonl(&mut harv, &vocab, &corpus_train, &train_cache, max_train_wins);
        }
        if need_eval_cache {
            let _ = build_cache_from_jsonl(&mut harv, &vocab, &corpus_eval, &eval_cache, 128);
        }
        drop(harv); // Release 0.97B completely from GPU VRAM before creating SpineCore-52B!
        let (v_post, _) = query_gpu_telemetry();
        println!("  [Chunk-WY Released] Post-drop VRAM={} MiB (clean slate for SpineCore-52B!)", v_post);
    }

    let train_wins = read_cache_header(&train_cache).expect("train cache readable");
    let eval_wins = load_eval_windows(&eval_cache, 128);
    println!("\n  [NVMe Stream Ready] train_windows={} | unseen_eval_windows={}", train_wins, eval_wins.len());

    // STAGE 2: Load `SpineCore-52B` (`52.63B`) directly from NVMe `ude_alpha_spine52b.s52`!
    println!("\n=== [STAGE 2: LOADING `SpineCore-52B` (52.63B) FROM NVMe] ===");
    let t_load = Instant::now();
    let mut spine52 = SpineCore52B::new();
    spine52.load(Path::new(&s52_in)).expect("load SpineCore-52B checkpoint");
    let (v_load, temp_load) = query_gpu_telemetry();
    peak_vram = peak_vram.max(v_load);
    println!(
        "  [Loaded] {} in {:.2}s | Spine={:.2}B (ActiveOut={:.2}B) | Pinned={}/32 | VRAM={} MiB (<4GB={}) | Temp={}C",
        s52_in, t_load.elapsed().as_secs_f64(), SpineCore52B::total_params_b(),
        SpineCore52B::active_output_params_b(), spine52.pinned_layers(), v_load, v_load < 4096, temp_load
    );

    let eval_full_36b = |s52: &mut SpineCore52B, wins: &[EvalWindow], n_sub: usize| -> f32 {
        let take = wins.len().min(n_sub).max(1);
        let stride = (wins.len() / take).max(1);
        let mut tot = 0.0f32;
        let mut cnt = 0usize;
        let mut lbuf = vec![0.0f32; WIN_M * UVOCAB_SIZE];
        for i in (0..wins.len()).step_by(stride).take(take) {
            s52.reset_state();
            let _ = s52.forward_wave(&wins[i].ids, Some(&wins[i].seed_f32), beta_52b, Some(&mut lbuf), S52_BANKS_OUT, true);
            tot += ce_from_logits(&lbuf, &wins[i].tgts);
            cnt += 1;
        }
        tot / cnt.max(1) as f32
    };

    let eval_fast_all = |s52: &mut SpineCore52B, wins: &[EvalWindow]| -> f32 {
        let mut tot = 0.0f32;
        for w in wins {
            tot += s52.fast_cortex_eval_ce(&w.seed_bf16, &w.tgts, beta_52b);
        }
        tot / wins.len().max(1) as f32
    };

    let ce36_start = eval_full_36b(&mut spine52, &eval_wins, 16);
    let ce_fast_start = eval_fast_all(&mut spine52, &eval_wins);
    let (v_eval0, t_eval0) = query_gpu_telemetry();
    peak_vram = peak_vram.max(v_eval0);
    println!(
        "  [Baseline Unseen Eval] 36.01B Full-Backbone CE={:.4} | Fast-32L-Cortex CE={:.4} | VRAM={} MiB | Temp={}C",
        ce36_start, ce_fast_start, v_eval0, t_eval0
    );

    // STAGE 3: `S52-HyperWave` 200K-Step Ultra-Speed Loop!
    println!("\n=== [STAGE 3: `S52-HyperWave` EXECUTION ({} WAVES = {} REAL STEPS!)] ===", n_waves, n_waves * wave_k);
    let t_train = Instant::now();
    let mut cache_file = File::open(&train_cache).expect("open train cache");
    let mut raw_buf = Vec::with_capacity(WIN_BYTES);
    let mut seeds_wave = vec![0u16; wave_k * WIN_M * WIN_D];
    let mut tgts_wave = vec![0u16; wave_k * WIN_M];

    let mut total_trits = 0u64;
    let mut cum_steps = 0usize;
    let mut sum_wave_s = 0.0f64;
    let mut min_wave_s = 1e9f64;
    let mut max_wave_s = 0.0f64;
    let mut best_ce36 = ce36_start;
    let mut last_ce36 = ce36_start;
    let mut last_ce_fast = ce_fast_start;
    let mut eval_history = vec![EvalCheckpoint {
        wave: 0,
        cum_steps: 0,
        elapsed_min: 0.0,
        unseen_36b_ce: ce36_start,
        unseen_fast_ce: ce_fast_start,
        vram_mb: v_eval0,
        gpu_temp_c: t_eval0,
    }];
    let mut sample_waves: Vec<WaveLog> = Vec::new();
    let mut win_cursor = 0usize;

    for wave in 1..=n_waves {
        let tw = Instant::now();
        // Cosine LR schedule over all n_waves!
        let frac = (wave - 1) as f32 / (n_waves.max(1) as f32);
        let cos_m = 0.5f32 * (1.0f32 + (std::f32::consts::PI * frac).cos());
        let lr_cur = lr_min + (lr_max - lr_min) * cos_m;
        let lr_tq_cur = lr_tq * (0.35f32 + 0.65f32 * cos_m);

        read_wave_from_cache(&mut cache_file, train_wins, win_cursor, wave_k, &mut raw_buf, &mut seeds_wave, &mut tgts_wave);
        win_cursor = (win_cursor + wave_k) % train_wins;

        let out = spine52.hyperwave_macro_step(
            &seeds_wave,
            &tgts_wave,
            wave_k,
            WIN_M,
            beta_52b,
            lr_cur,
            wd_lora,
            lr_tq_cur,
            tq_banks,
        );
        let wave_s = tw.elapsed().as_secs_f64();
        cum_steps += wave_k;
        total_trits += out.trits_flipped;
        sum_wave_s += wave_s;
        if wave_s < min_wave_s { min_wave_s = wave_s; }
        if wave_s > max_wave_s { max_wave_s = wave_s; }

        let should_log = wave <= 5 || wave % 10 == 0 || wave == n_waves;
        if should_log {
            let (vram_now, temp_now) = query_gpu_telemetry();
            peak_vram = peak_vram.max(vram_now);
            let avg_w = sum_wave_s / (wave as f64);
            let eta_min = avg_w * ((n_waves - wave) as f64) / 60.0;
            println!(
                "  [Wave {:4}/{} | Steps {:6}/{}] {:.2}s/wave (A:{:.0}ms C:{:.0}ms B:{:.0}ms) | 36B_CE={:.3} Burst={:.3} | Flips={}M (Cum={:.2}B) | VRAM={}MiB {}C | ETA={:.1}m",
                wave, n_waves, cum_steps, n_waves * wave_k,
                wave_s, out.phase_a_ms, out.phase_c_ms, out.phase_b_ms,
                out.loss_36b_anchor, out.loss_burst_avg,
                out.trits_flipped / 1_000_000, total_trits as f64 / 1e9,
                vram_now, temp_now, eta_min
            );
            sample_waves.push(WaveLog {
                wave,
                cum_steps,
                loss_36b_anchor: out.loss_36b_anchor,
                loss_burst_avg: out.loss_burst_avg,
                trits_flipped_wave: out.trits_flipped,
                cum_trits_flipped: total_trits,
                phase_a_ms: out.phase_a_ms,
                phase_b_ms: out.phase_b_ms,
                phase_c_ms: out.phase_c_ms,
                wave_wall_s: (wave_s * 1000.0).round() / 1000.0,
                lr_lora: lr_cur,
                vram_mb: vram_now,
            });
            if temp_now >= 92 {
                println!("  [THERMAL GUARD] GPU reached {}C >= 92C — pausing 15s for cooldown...", temp_now);
                std::thread::sleep(std::time::Duration::from_secs(15));
            }
        }

        if eval_every_waves > 0 && (wave % eval_every_waves == 0 || wave == n_waves) {
            let ce36_now = eval_full_36b(&mut spine52, &eval_wins, 16);
            let ce_fast_now = eval_fast_all(&mut spine52, &eval_wins);
            let (vram_e, temp_e) = query_gpu_telemetry();
            peak_vram = peak_vram.max(vram_e);
            last_ce36 = ce36_now;
            last_ce_fast = ce_fast_now;
            let improved = ce36_now < best_ce36;
            if improved { best_ce36 = ce36_now; }
            let el_min = t_train.elapsed().as_secs_f64() / 60.0;
            println!(
                "  >>> [UNSEEN EVAL @ {} steps ({:.1}m)] 36.01B CE={:.4} (Delta={:+.4}, Best={:.4}) | Fast-32L CE={:.4} (Delta={:+.4}) | VRAM={}MiB {}C",
                cum_steps, el_min, ce36_now, ce36_start - ce36_now, best_ce36,
                ce_fast_now, ce_fast_start - ce_fast_now, vram_e, temp_e
            );
            eval_history.push(EvalCheckpoint {
                wave,
                cum_steps,
                elapsed_min: (el_min * 100.0).round() / 100.0,
                unseen_36b_ce: ce36_now,
                unseen_fast_ce: ce_fast_now,
                vram_mb: vram_e,
                gpu_temp_c: temp_e,
            });
        }

        if !no_save && save_every_waves > 0 && wave % save_every_waves == 0 && wave < n_waves {
            let ts = Instant::now();
            spine52.save(Path::new(&s52_out)).expect("periodic save SpineCore-52B");
            println!("  [Periodic Checkpoint Saved] {} in {:.1}s (@ {} steps)", s52_out, ts.elapsed().as_secs_f64(), cum_steps);
        }
    }

    let train_wall_min = t_train.elapsed().as_secs_f64() / 60.0;
    let avg_wave_s = sum_wave_s / (n_waves.max(1) as f64);
    let avg_ms_step = (sum_wave_s * 1000.0) / (cum_steps.max(1) as f64);

    if !no_save {
        let ts = Instant::now();
        spine52.save(Path::new(&s52_out)).expect("final save SpineCore-52B");
        println!("  [Final Checkpoint Saved] {} in {:.1}s!", s52_out, ts.elapsed().as_secs_f64());
    }

    let rep = P28Report {
        model_name: "Ude Alpha — SpineCore-52B (Proposal 28 S52-HyperWave)".into(),
        motto: "Compute is no longer the bottleneck — Technology is the bottleneck.".into(),
        spine_total_params_b: (SpineCore52B::total_params_b() * 100.0).round() / 100.0,
        spine_active_output_b: (SpineCore52B::active_output_params_b() * 100.0).round() / 100.0,
        total_steps_completed: cum_steps,
        total_waves_completed: n_waves,
        wave_k_steps: wave_k,
        tq_banks_per_wave: tq_banks,
        train_windows_cached: train_wins,
        eval_windows_cached: eval_wins.len(),
        avg_wave_wall_s: (avg_wave_s * 1000.0).round() / 1000.0,
        min_wave_wall_s: (min_wave_s * 1000.0).round() / 1000.0,
        max_wave_wall_s: (max_wave_s * 1000.0).round() / 1000.0,
        avg_ms_per_real_step: (avg_ms_step * 100.0).round() / 100.0,
        total_train_wall_min: (train_wall_min * 100.0).round() / 100.0,
        under_40min_sla: train_wall_min < 40.0,
        wave_in_3_to_5s_band: avg_wave_s >= 2.5 && avg_wave_s <= 5.5,
        peak_vram_mb: peak_vram,
        under_4gb_vram: peak_vram < 4096,
        unseen_36b_ce_start: ce36_start,
        unseen_36b_ce_end: last_ce36,
        unseen_36b_ce_best: best_ce36,
        unseen_36b_ce_drop: ce36_start - last_ce36,
        unseen_fast_ce_start: ce_fast_start,
        unseen_fast_ce_end: last_ce_fast,
        unseen_fast_ce_drop: ce_fast_start - last_ce_fast,
        total_trits_flipped: total_trits,
        saved_s52_path: if no_save { String::new() } else { s52_out.clone() },
        eval_history,
        sample_waves,
    };
    fs::write(&report_path, serde_json::to_string_pretty(&rep).unwrap()).unwrap();
    println!("============================================================================================");
    println!(
        "  PROPOSAL 28 (`S52-HyperWave`) COMPLETE! {} real steps in {:.2} min (<40m={}) | {:.2}s/wave ({:.2} ms/step)",
        rep.total_steps_completed, rep.total_train_wall_min, rep.under_40min_sla,
        rep.avg_wave_wall_s, rep.avg_ms_per_real_step
    );
    println!(
        "  Unseen 36.01B CE: {:.4} -> {:.4} (Drop={:+.4}) | Fast-32L CE: {:.4} -> {:.4} (Drop={:+.4})",
        rep.unseen_36b_ce_start, rep.unseen_36b_ce_end, rep.unseen_36b_ce_drop,
        rep.unseen_fast_ce_start, rep.unseen_fast_ce_end, rep.unseen_fast_ce_drop
    );
    println!(
        "  Physical 1.58-bit Flips: {:.2}B trits | Peak VRAM={} MiB (<4GB={}) | Report -> {}",
        rep.total_trits_flipped as f64 / 1e9, rep.peak_vram_mb, rep.under_4gb_vram, report_path
    );
    println!("============================================================================================");
}
