// ============================================================================
// Proposal 28 — Disjoint Validation of `SpineCore-52B` (200K-Trained) Live
// PMI Candidate Reranking (`ARC-Easy`, `OpenBookQA`, `MedQA` — ZERO test leak!)
// ============================================================================
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use useful_ai::fluent_core_100b::FluentCore100B;
use useful_ai::spine_core_52b::SpineCore52B;
use useful_ai::uvocab::UVocab16K;

fn query_vram_mb() -> u32 {
    Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.lines().next().and_then(|l| l.trim().parse::<u32>().ok()))
        .unwrap_or(0)
}

struct Item {
    src: String,
    q: String,
    opts: Vec<String>,
    gold: usize,
}

fn load_disjoint_items() -> Vec<Item> {
    let mut out = Vec::new();
    // 1. ARC-Easy disjoint train slice [0..80]
    if let Ok(f) = File::open("data/o2_disjoint_train/arc_easy_train.jsonl") {
        for line in BufReader::new(f).lines().flatten().take(80) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                let q = v["question"].as_str().unwrap_or("").to_string();
                let ak = v["answerKey"].as_str().unwrap_or("");
                let labels: Vec<String> = v["choices"]["label"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                let texts: Vec<String> = v["choices"]["text"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                if let Some(gi) = labels.iter().position(|l| l == ak) {
                    if !q.is_empty() && texts.len() >= 3 {
                        out.push(Item { src: "arc_easy".into(), q, opts: texts, gold: gi });
                    }
                }
            }
        }
    }
    // 2. OpenBookQA disjoint train slice [0..80]
    if let Ok(f) = File::open("data/o2_disjoint_train/openbookqa_train.jsonl") {
        for line in BufReader::new(f).lines().flatten().take(80) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                let q = v["question_stem"].as_str().unwrap_or("").to_string();
                let ak = v["answerKey"].as_str().unwrap_or("");
                let labels: Vec<String> = v["choices"]["label"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                let texts: Vec<String> = v["choices"]["text"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                if let Some(gi) = labels.iter().position(|l| l == ak) {
                    if !q.is_empty() && texts.len() >= 3 {
                        out.push(Item { src: "openbookqa".into(), q, opts: texts, gold: gi });
                    }
                }
            }
        }
    }
    // 3. MedQA disjoint train slice [0..80]
    if let Ok(f) = File::open("data/o2_disjoint_train/medqa_train.jsonl") {
        for line in BufReader::new(f).lines().flatten().take(80) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                let q = v["question"].as_str().unwrap_or("").to_string();
                let ai = v["answer_idx"].as_str().unwrap_or("");
                if let Some(omap) = v["options"].as_object() {
                    let mut keys: Vec<String> = omap.keys().cloned().collect();
                    keys.sort();
                    let texts: Vec<String> = keys.iter().filter_map(|k| omap.get(k).and_then(|x| x.as_str()).map(|s| s.to_string())).collect();
                    if let Some(gi) = keys.iter().position(|k| k == ai) {
                        if !q.is_empty() && texts.len() >= 3 {
                            out.push(Item { src: "medqa".into(), q, opts: texts, gold: gi });
                        }
                    }
                }
            }
        }
    }
    out
}

fn main() {
    let t0 = Instant::now();
    let vocab = UVocab16K::load("checkpoints/uvocab_16k.uvoc").expect("load uvocab");
    let mut spine52 = SpineCore52B::new();
    spine52.load(Path::new("checkpoints/ude_alpha_spine52b.s52")).expect("load 200K SpineCore-52B");
    let mut draft = FluentCore100B::new(FluentCore100B::spine_1190m_cfg(4, 256, false, false, true), 202628);
    draft.load("checkpoints/ude_alpha_p25_core.fc100").expect("load 0.97B anchor");
    let vram = query_vram_mb();
    println!("[SpineCore-52B + 0.97B Loaded in {:.1}s] Peak VRAM = {} MiB (<4GB={})", t0.elapsed().as_secs_f64(), vram, vram < 4096);

    let items = load_disjoint_items();
    println!("[Disjoint Validation Set] {} items (ARC-Easy + OBQA + MedQA)", items.len());

    let t_sc = Instant::now();
    let mut all_scores: Vec<(String, usize, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(items.len());
    for (idx, it) in items.iter().enumerate() {
        let verify_k = if idx < 12 { 3 } else { 0 }; // Verify 36.00B live wave on first 12, fast-32L on all 240!
        let (cond, prior, c36) = spine52.score_mcq_options_pmi(&mut draft, &vocab, &it.q, &it.opts, 0.22, verify_k);
        if idx < 4 {
            println!("  [DBG {} {}] gold={} cond={:?} prior={:?} c36={:?}", idx, it.src, it.gold, cond, prior, c36);
        }
        all_scores.push((it.src.clone(), it.gold, cond, prior, c36));
    }
    let dt = t_sc.elapsed().as_secs_f64();
    let vram2 = query_vram_mb();
    println!("[Scored {} items in {:.2}s ({:.1} ms/item)] Live VRAM = {} MiB (<4GB={})",
        items.len(), dt, dt * 1000.0 / items.len().max(1) as f64, vram2, vram2 < 4096);

    // Check 36.00B WLT-16-Direct accuracy vs Fast-32L on the first 12 verified items
    let mut ok_fast12 = 0usize;
    let mut ok_36b12 = 0usize;
    for (_, gold, cond, prior, c36) in all_scores.iter().take(12) {
        let pf = (0..cond.len()).min_by(|&a, &b| (cond[a] - 0.65 * prior[a]).partial_cmp(&(cond[b] - 0.65 * prior[b])).unwrap()).unwrap_or(0);
        let p36 = (0..c36.len()).min_by(|&a, &b| (c36[a] - 0.65 * prior[a]).partial_cmp(&(c36[b] - 0.65 * prior[b])).unwrap()).unwrap_or(0);
        if pf == *gold { ok_fast12 += 1; }
        if p36 == *gold { ok_36b12 += 1; }
    }
    println!("  [First-12 36.00B WLT-16-Direct Audit] Fast-32L={}/12 | True-36.00B={}/12", ok_fast12, ok_36b12);

    for gamma in [0.0f32, 0.35, 0.55, 0.70, 0.85, 1.0] {
        let mut by_src: std::collections::BTreeMap<String, (usize, usize)> = std::collections::BTreeMap::new();
        let mut tot_ok = 0usize;
        for (src, gold, cond, prior, _) in &all_scores {
            let pick = (0..cond.len())
                .min_by(|&a, &b| (cond[a] - gamma * prior[a]).partial_cmp(&(cond[b] - gamma * prior[b])).unwrap())
                .unwrap_or(0);
            let e = by_src.entry(src.clone()).or_insert((0, 0));
            e.1 += 1;
            if pick == *gold {
                e.0 += 1;
                tot_ok += 1;
            }
        }
        let parts: Vec<String> = by_src.iter().map(|(k, (h, n))| format!("{}={:.1}%", k, 100.0 * *h as f32 / (*n).max(1) as f32)).collect();
        println!("  [gamma={:.2}] Overall={:3}/{} ({:5.1}%) | {}", gamma, tot_ok, all_scores.len(), 100.0 * tot_ok as f32 / all_scores.len().max(1) as f32, parts.join(" | "));
    }
}
