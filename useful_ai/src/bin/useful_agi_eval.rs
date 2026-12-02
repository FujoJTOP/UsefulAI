// ============================================================================
// Proposal 14 & 15 Deep Reasoning, Multi-Canvas Brain-CoT, HEFM & LPES Eval
//   1. Tests Deep Multi-Canvas Depth (>384B ceiling broken!) across 3 languages
//   2. Tests Anti-Bloat Discipline on simple prompts (concise, zero filler!)
//   3. Tests Real Runnable Python Code + LPES Sandbox Execution Verification
//   4. Tests Multi-Source HEFM Evidence Absorption (~3.5ms/card) & Synthesis
//   5. Enforces 100% Trilingual Zero-Interference on BOTH <think> and <answer>
//   6. Saves full verifiable JSON audit to checkpoints/usefulagi_eval_report.json
// ============================================================================
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;

use useful_ai::agi_plan::{
    reason_and_answer, AgiPlanReply, AGI_MAX_ANSWER_CHARS, AGI_MAX_THINK_BYTES,
};
use useful_ai::cortex_omega::{CortexConfig, CortexModel};
use useful_ai::world_engine::WorldEngine;

#[derive(Serialize)]
struct EvalCaseAudit {
    category: String,
    prompt: String,
    passed: bool,
    check_note: String,
    reply: AgiPlanReply,
}

#[derive(Serialize)]
struct UsefulAgiEvalReport {
    model_file: String,
    total_params_b: f64,
    think_ceiling_bytes: usize,
    answer_ceiling_chars: usize,
    cases_passed: usize,
    cases_total: usize,
    pass_rate_pct: f32,
    deep_max_answer_bytes: usize,
    simple_max_answer_bytes: usize,
    anti_bloat_verified: bool,
    multi_canvas_ceiling_broken: bool,
    lpes_code_ran: usize,
    lpes_code_passed: usize,
    hefm_cards_absorbed: usize,
    hefm_avg_ms_per_card: f32,
    trilingual_pure_cnt: usize,
    avg_canvas_ttc_ms: f32,
    avg_canvas_eq_tok_s: f32,
    total_eval_wall_s: f64,
    cases: Vec<EvalCaseAudit>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };

    let model_path = PathBuf::from(get_arg("--model", "checkpoints/useful_o1_300b.cxbf"));
    let atlas_path = model_path.with_extension("atlas_i4");
    let report_path = PathBuf::from(get_arg("--report", "checkpoints/usefulagi_eval_report.json"));
    let allow_web: bool = get_arg("--live-web", "true") == "true";

    let t0 = Instant::now();
    let base_cfg = CortexModel::peek_spine_header(&model_path).expect("peek Useful O1 v6 header");
    let icfg = CortexConfig {
        layers: base_cfg.layers,
        n_cols: base_cfg.n_cols,
        batch: 1,
        infer_only: 1,
    };
    let mut model = CortexModel::new(icfg, 20261801);
    model.load_spine(&model_path).expect("load spine");
    model.bind_atlas(&atlas_path, false).expect("bind atlas");
    let mem = model.mem_info();
    let total_b = (mem.total_params as f64 / 1e9 * 100.0).round() / 100.0;

    let mut we = WorldEngine::load(Path::new("checkpoints"));

    // Warmup hot column cache once
    let _ = model.crystallize("黑洞里面是什么？", true);

    let suite: &[(&str, &str)] = &[
        // 1) Deep Multi-Canvas DeepThink Brain-CoT + Zero-Garble Core (SimpZh / TradZh / EN)
        ("deep_multicanvas", "什么是基督教？"),
        ("deep_multicanvas", "什么是超导体的迈斯纳效应？"),
        ("deep_multicanvas", "黑洞里面是什么？"),
        ("deep_multicanvas", "什么是电脑"),
        ("deep_multicanvas", "什麼是電腦？"),
        ("deep_multicanvas", "What is the Fourier Transform and why is it so important?"),
        // 1B) Proposal 18 Anti-Garble Unseen OOD -> V3 FEP-Tree + Live Web Self-Learning!
        ("anti_garble_ood", "什么是琐罗亚斯德教？"),
        // 1C) Proposal 18 PC Computer Access Agent Tool Execution!
        ("pc_agent", "查看我电脑当前的显卡和硬盘状态"),
        // 2) Anti-Bloat Discipline & Epistemic Boundary (concise, zero filler, zero false entity match!)
        ("anti_bloat_simple", "计算 37 * 89"),
        ("anti_bloat_simple", "Solve 2x + 9 = 25"),
        ("anti_bloat_simple", "你好"),
        ("epistemic_self", "我是谁"),
        // 2B) Proposal 17/18 Higher Mathematics Live Check
        ("higher_math", "计算定积分 `x^2 * exp(x)` 在区间 [0, 1] 上的精确值。"),
        // 3) Real Runnable Code + LPES Sandbox Verification
        ("lpes_code", "写一个你觉得有意思的python程序"),
        ("lpes_code", "Write an interesting Python program."),
        // 4) Cross-Concept HEFM Evidence Absorption + Synthesis (NOT raw Wiki dump!)
        ("hefm_synthesis", "对比布隆过滤器与红黑树的适用场景"),
        ("hefm_synthesis", "对比计算机与量子力学的核心原理差异"),
        ("hefm_synthesis", "Compare DNA and photosynthesis"),
    ];

    println!("============================================================================================");
    println!(
        "  USEFULAGI PLAN (P14+P15) BLIND DEEP REASONING & ANTI-BLOAT EVAL ({:.2}B)",
        total_b
    );
    println!(
        "  Ceilings: Brain-CoT <= {}B | Output <= {} chars (Anti-Truncation Only, Anti-Bloat Active!)",
        AGI_MAX_THINK_BYTES, AGI_MAX_ANSWER_CHARS
    );
    println!("============================================================================================");

    let mut audits = Vec::new();
    let mut passed_cnt = 0usize;
    let mut pure_cnt = 0usize;
    let mut deep_max_bytes = 0usize;
    let mut simple_max_bytes = 0usize;
    let mut lpes_ran = 0usize;
    let mut lpes_passed = 0usize;
    let mut hefm_cards_tot = 0usize;
    let mut hefm_ms_tot = 0.0f32;
    let mut sum_ttc = 0.0f32;
    let mut sum_eq = 0.0f32;

    for &(cat, prompt) in suite {
        let rep = reason_and_answer(&mut model, &mut we, prompt, allow_web, |_| {});
        let ans_bytes = rep.final_text.len();
        if rep.script_pure {
            pure_cnt += 1;
        }
        if rep.lpes.ran {
            lpes_ran += 1;
            if rep.lpes.passed {
                lpes_passed += 1;
            }
        }
        hefm_cards_tot += rep.hefm_cards.len();
        hefm_ms_tot += rep.hefm_total_ms;
        sum_ttc += rep.avg_canvas_ttc_ms;
        sum_eq += rep.avg_eq_tok_per_sec;

        let (ok, note) = match cat {
            "deep_multicanvas" => {
                if ans_bytes > deep_max_bytes {
                    deep_max_bytes = ans_bytes;
                }
                let no_garble = !rep.final_text.contains('\u{FFFD}')
                    && !rep.final_text.contains('紨')
                    && !rep.final_text.contains('绹')
                    && !rep.final_text.contains("zball");
                let no_plumbing_leak = !rep.think_text.contains("HEFM")
                    && !rep.think_text.contains("OP_THINK_PLAN")
                    && !rep.think_text.contains("图谱节点");
                let ok = !rep.think_text.is_empty() && ans_bytes > 400 && rep.script_pure && no_garble && no_plumbing_leak;
                (
                    ok,
                    format!(
                        "think={}c/{}B, ans={}c/{}B, pure={}, clean_utf8={}, clean_cot={}",
                        rep.think_canvases, rep.think_bytes, rep.answer_canvases, ans_bytes, rep.script_pure, no_garble, no_plumbing_leak
                    ),
                )
            }
            "anti_garble_ood" => {
                let no_garble = !rep.final_text.contains('\u{FFFD}')
                    && !rep.final_text.contains('紨')
                    && !rep.final_text.contains('绹');
                let has_meaning = rep.final_text.contains("琐罗亚斯德")
                    || rep.final_text.contains("祆教")
                    || rep.final_text.contains("波斯")
                    || rep.final_text.contains("拜火教")
                    || rep.final_text.contains("阿胡拉");
                let ok = no_garble && has_meaning && !rep.think_text.is_empty() && rep.script_pure;
                (
                    ok,
                    format!(
                        "garble_intercepted={} tools={} v3_nodes={} no_garble={} ans={}B",
                        rep.garble_intercepted, rep.agent_tools.len(), rep.thought_nodes.len(), no_garble, ans_bytes
                    ),
                )
            }
            "pc_agent" => {
                let has_tool = !rep.agent_tools.is_empty();
                let has_hw = rep.final_text.contains("RTX")
                    || rep.final_text.contains("GPU")
                    || rep.final_text.contains("GB")
                    || rep.final_text.contains("MiB");
                let ok = has_tool && has_hw && rep.script_pure;
                (
                    ok,
                    format!(
                        "agent_tools={} has_hw={} route={} ans={}B",
                        rep.agent_tools.len(), has_hw, rep.route, ans_bytes
                    ),
                )
            }
            "higher_math" => {
                let ok = (rep.final_text.contains("e - 2") || rep.final_text.contains("0.71828"))
                    && !rep.think_text.contains("HEFM")
                    && rep.script_pure;
                (
                    ok,
                    format!("route={} think={}B ans={}B", rep.route, rep.think_bytes, ans_bytes),
                )
            }
            "epistemic_self" => {
                let no_code_leak = !rep.final_text.contains("Mandelbrot")
                    && !rep.final_text.contains("for y in range")
                    && !rep.final_text.contains("def ");
                let honest = rep.final_text.contains("不知道") || rep.final_text.contains("隐私");
                let ok = no_code_leak && honest && rep.script_pure && ans_bytes <= 500;
                (
                    ok,
                    format!("honest={} no_code_leak={} route={} ans={}B", honest, no_code_leak, rep.route, ans_bytes),
                )
            }
            "anti_bloat_simple" => {
                if ans_bytes > simple_max_bytes {
                    simple_max_bytes = ans_bytes;
                }
                let math_ok = if prompt.contains("37 * 89") {
                    rep.final_text.contains("3293")
                } else if prompt.contains("2x + 9 = 25") {
                    rep.final_text.contains('8')
                } else {
                    !rep.final_text.is_empty()
                };
                // Must stay concise (< 500 bytes, <= 2 think canvases) — proves ceiling does NOT cause bloat!
                let ok = math_ok && rep.think_canvases <= 2 && ans_bytes <= 500 && rep.script_pure;
                (
                    ok,
                    format!(
                        "concise_ok={} (think={}c/{}B, ans={}B), math_ok={}",
                        ans_bytes <= 500, rep.think_canvases, rep.think_bytes, ans_bytes, math_ok
                    ),
                )
            }
            "lpes_code" => {
                let ok = rep.lpes.ran && rep.lpes.passed && rep.script_pure;
                (
                    ok,
                    format!(
                        "LPES ran={} passed={} repaired={} out={}",
                        rep.lpes.ran,
                        rep.lpes.passed,
                        rep.lpes.repaired,
                        rep.lpes.stdout_preview.replace('\n', " ").chars().take(48).collect::<String>()
                    ),
                )
            }
            "hefm_synthesis" => {
                let ok = !rep.hefm_cards.is_empty() && ans_bytes >= 160 && rep.script_pure;
                (
                    ok,
                    format!(
                        "HEFM cards={} ({:.2}ms), ans={}B, route={}",
                        rep.hefm_cards.len(), rep.hefm_total_ms, ans_bytes, rep.route
                    ),
                )
            }
            _ => (true, String::new()),
        };

        if ok {
            passed_cnt += 1;
        }
        println!(
            "  [{} | {:<17} | {:<22} | {:.1}ms/c | ≈{:.0} eq-tok/s] Q: {}\n      -> {} | think: {} | ans: {}",
            if ok { "PASS" } else { "FAIL" },
            cat,
            rep.route,
            rep.avg_canvas_ttc_ms,
            rep.avg_eq_tok_per_sec,
            prompt,
            note,
            rep.think_text.replace('\n', " ").chars().take(65).collect::<String>(),
            rep.final_text.replace('\n', " ").chars().take(85).collect::<String>()
        );
        audits.push(EvalCaseAudit {
            category: cat.to_string(),
            prompt: prompt.to_string(),
            passed: ok,
            check_note: note,
            reply: rep,
        });
    }

    let n = suite.len() as f32;
    let pass_pct = (1000.0 * passed_cnt as f32 / n).round() / 10.0;
    let avg_ttc = (sum_ttc / n * 100.0).round() / 100.0;
    let avg_eq = (sum_eq / n).round();
    let avg_hefm = if hefm_cards_tot > 0 {
        (hefm_ms_tot / hefm_cards_tot as f32 * 100.0).round() / 100.0
    } else {
        0.0
    };
    let anti_bloat_ok = simple_max_bytes <= 500 && deep_max_bytes > simple_max_bytes;
    let ceiling_broken = deep_max_bytes > 384;

    println!("\n============================================================================================");
    println!(
        "  USEFULAGI EVAL SUMMARY: {}/{} ({:.1}%) | Trilingual Pure={}/{} | Ceiling Broken (>384B): {} (max={}B)",
        passed_cnt, suite.len(), pass_pct, pure_cnt, suite.len(), ceiling_broken, deep_max_bytes
    );
    println!(
        "  Anti-Bloat Verified: {} (simple max={}B vs deep max={}B) | LPES Code={}/{} | HEFM={} cards ({:.2}ms/card)",
        anti_bloat_ok, simple_max_bytes, deep_max_bytes, lpes_passed, lpes_ran, hefm_cards_tot, avg_hefm
    );
    println!(
        "  Avg GPU Speed: {:.2} ms/canvas | ≈{:.0} eq-tok/s | Wall={:.1}s",
        avg_ttc, avg_eq, t0.elapsed().as_secs_f64()
    );
    println!("============================================================================================");

    let report = UsefulAgiEvalReport {
        model_file: model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("usefulagi_10b.cxbf")
            .to_string(),
        total_params_b: total_b,
        think_ceiling_bytes: AGI_MAX_THINK_BYTES,
        answer_ceiling_chars: AGI_MAX_ANSWER_CHARS,
        cases_passed: passed_cnt,
        cases_total: suite.len(),
        pass_rate_pct: pass_pct,
        deep_max_answer_bytes: deep_max_bytes,
        simple_max_answer_bytes: simple_max_bytes,
        anti_bloat_verified: anti_bloat_ok,
        multi_canvas_ceiling_broken: ceiling_broken,
        lpes_code_ran: lpes_ran,
        lpes_code_passed: lpes_passed,
        hefm_cards_absorbed: hefm_cards_tot,
        hefm_avg_ms_per_card: avg_hefm,
        trilingual_pure_cnt: pure_cnt,
        avg_canvas_ttc_ms: avg_ttc,
        avg_canvas_eq_tok_s: avg_eq,
        total_eval_wall_s: (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        cases: audits,
    };
    if let Ok(js) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, js);
    }
}
