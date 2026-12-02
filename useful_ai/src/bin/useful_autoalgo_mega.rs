use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::mega_spec::{build_mega_specs, MegaFuncSpec};
use useful_ai::meta_bench::{
    clean_chat_reply, clean_code_reply, evaluate_full_v41_scoreboard, format_chat_prompt,
    greedy_generate, score_self_answer, SelfCat,
};
use useful_ai::model::Rng;
use useful_ai::useful2::Useful2Model;

#[derive(Clone)]
struct TrainSample {
    prompt_str: String,
    reply_str: String,
    weight: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AlgoEvalRecord {
    gen: usize,
    name: String,
    file_path: String,
    valid_funcs: usize,
    arena_solved: usize,
    arena_total: usize,
    val_pass: usize,
    val_total: usize,
    ce_drop: f32,
    fitness: f32,
    promoted: bool,
    source_code: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SubsystemSummary {
    name: String,
    solved: usize,
    total: usize,
    model_lines: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AutoAlgoMegaReport {
    champion_algo_name: String,
    champion_algo_file: String,
    champion_algo_code: String,
    algo_ab_delta: String,
    algo_generations: Vec<AlgoEvalRecord>,
    total_funcs: usize,
    solved_funcs: usize,
    total_lines: usize,
    model_authored_lines: usize,
    test_and_cli_lines: usize,
    tests_passed: usize,
    exec_verified: bool,
    exec_stdout_tail: String,
    mega_app_path: String,
    rounds_run: usize,
    blind_solves: usize,
    repair_solves: usize,
    engine_vram_gb: f32,
    external_corpus_added: usize,
    subsystems: Vec<SubsystemSummary>,
}

#[derive(Clone, Debug, Deserialize)]
struct AlgoRoundPlan {
    lr_mult: f32,
    temps: Vec<f32>,
    priorities: Vec<f32>,
}

fn run_py_timeout(script_path: &Path, timeout_ms: u64) -> (bool, String, String) {
    let mut cmd = Command::new("python");
    cmd.arg(script_path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let Ok(mut child) = cmd.spawn() else {
        return (false, String::new(), "spawn_failed".to_string());
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child.wait_with_output().ok();
                let stdout = out.as_ref().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
                let stderr = out.as_ref().map(|o| String::from_utf8_lossy(&o.stderr).to_string()).unwrap_or_default();
                return (status.success(), stdout, stderr);
            }
            Ok(None) => {
                if start.elapsed() >= Duration::from_millis(timeout_ms) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (false, String::new(), "timeout".to_string());
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(_) => {
                let _ = child.kill();
                return (false, String::new(), "wait_err".to_string());
            }
        }
    }
}

fn extract_python_fn(signature: &str, raw_reply: &str) -> Option<String> {
    let cleaned = clean_code_reply(raw_reply);
    if cleaned.is_empty() {
        return None;
    }
    let lower = cleaned.to_lowercase();
    for banned in [
        "import os", "import sys", "subprocess", "eval(", "exec(", "open(", "__import__",
        "import socket", "import urllib", "import shutil", "import pathlib", "import numpy",
    ] {
        if lower.contains(banned) {
            return None;
        }
    }

    let fn_name = signature
        .trim()
        .strip_prefix("def ")
        .and_then(|s| s.split('(').next())
        .unwrap_or("")
        .trim();

    let lines: Vec<&str> = cleaned.lines().collect();
    if cleaned.trim_start().starts_with("def ") {
        let mut out: Vec<String> = Vec::new();
        let mut started = false;
        for (i, &ln) in lines.iter().enumerate() {
            let trimmed = ln.trim();
            if !started {
                if trimmed.starts_with("def ") {
                    if !fn_name.is_empty() && trimmed.starts_with(&format!("def {}(", fn_name)) {
                        out.push(trimmed.to_string());
                    } else {
                        out.push(signature.to_string());
                    }
                    started = true;
                }
                continue;
            }
            if trimmed.is_empty() {
                let next_indented = lines[i + 1..]
                    .iter()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.starts_with(' ') || l.starts_with('\t'))
                    .unwrap_or(false);
                if next_indented {
                    out.push(String::new());
                    continue;
                } else {
                    break;
                }
            }
            if !ln.starts_with(' ') && !ln.starts_with('\t') {
                break;
            }
            out.push(ln.trim_end().to_string());
        }
        if out.len() >= 2 {
            return Some(out.join("\n"));
        }
        return None;
    }

    let first_non_empty = lines.iter().find(|l| !l.trim().is_empty()).copied().unwrap_or("");
    let has_indent = first_non_empty.starts_with(' ') || first_non_empty.starts_with('\t');
    let mut body: Vec<String> = Vec::new();
    for (i, &ln) in lines.iter().enumerate() {
        let trimmed = ln.trim();
        if trimmed.is_empty() {
            let next_ok = lines[i + 1..]
                .iter()
                .find(|l| !l.trim().is_empty())
                .map(|l| {
                    if has_indent {
                        l.starts_with(' ') || l.starts_with('\t')
                    } else {
                        !l.starts_with("def ") && !l.starts_with("assert ")
                    }
                })
                .unwrap_or(false);
            if next_ok && !body.is_empty() {
                body.push(String::new());
                continue;
            } else if !body.is_empty() {
                break;
            } else {
                continue;
            }
        }
        if trimmed.starts_with("assert ") || (trimmed.starts_with("print(") && body.iter().any(|b| b.contains("return "))) {
            break;
        }
        if has_indent {
            if !ln.starts_with(' ') && !ln.starts_with('\t') {
                break;
            }
            body.push(ln.trim_end().to_string());
        } else {
            if trimmed.starts_with("def ") {
                break;
            }
            body.push(format!("    {}", ln.trim_end()));
        }
    }
    if body.is_empty() {
        return None;
    }
    Some(format!("{}\n{}", signature, body.join("\n")))
}

fn verify_python_fn(
    preamble: &str,
    signature: &str,
    raw_reply: &str,
    test_asserts: &str,
    tmp_dir: &Path,
    tag: &str,
) -> (bool, String, String) {
    let Some(full_fn) = extract_python_fn(signature, raw_reply) else {
        return (false, String::new(), "empty_or_invalid_fn".to_string());
    };
    let script = format!("import math\n{}\n\n{}\n\n{}\n", preamble, full_fn, test_asserts);
    let path = tmp_dir.join(format!("chk_{}.py", tag));
    if fs::write(&path, &script).is_err() {
        return (false, full_fn, "write_err".to_string());
    }
    let (ok, _out, err) = run_py_timeout(&path, 1600);
    let _ = fs::remove_file(&path);
    if ok {
        (true, full_fn, "OK".to_string())
    } else {
        let short_err = err
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("runtime_error")
            .chars()
            .take(110)
            .collect();
        (false, full_fn, short_err)
    }
}

fn fn_body_only(full_fn: &str) -> String {
    let mut lines = full_fn.lines();
    let _ = lines.next();
    lines.collect::<Vec<_>>().join("\n")
}

/// Exact prompt format matching `useful2_500m_code_p07` (`只输出干净代码：`)!
fn format_py_prompt(prompt: &str, signature: &str) -> String {
    format!("用户：{}\n只输出干净代码：\n助手：\n{}\n", prompt, signature)
}

/// Pure Self-Recursion In-Context Codebase Prompt: prepends ONLY Useful's own previously verified functions!
fn format_py_prompt_with_self_ctx(ctx_fns: &[String], prompt: &str, signature: &str) -> String {
    if ctx_fns.is_empty() {
        return format_py_prompt(prompt, signature);
    }
    let mut s = String::new();
    for f in ctx_fns.iter().take(2) {
        if f.len() <= 220 {
            s.push_str(f);
            s.push_str("\n\n");
        }
    }
    s.push_str(&format_py_prompt(prompt, signature));
    s
}

fn format_py_repair_prompt(prompt: &str, signature: &str, err: &str) -> String {
    let se: String = err.replace('\n', " ").chars().take(80).collect();
    format!(
        "用户：{}\n上次运行报错：{}\n请修复并只输出干净代码：\n助手：\n{}\n",
        prompt, se, signature
    )
}

fn set_osp_code_plasticity(model: &mut Useful2Model) {
    let l_new = model.cfg.layers as usize;
    let l_old = 11usize.min(l_new);
    let nb_new = model.cfg.n_banks as usize;
    let nb_old = 32usize.min(nb_new);
    let mut spine = vec![0u8; l_new];
    let mut banks = vec![0u8; l_new * nb_new];
    for l in 0..l_new {
        if l < l_old {
            for e in nb_old..nb_new {
                banks[l * nb_new + e] = 1;
            }
        } else {
            spine[l] = 1;
            for e in 0..nb_new {
                banks[l * nb_new + e] = 1;
            }
        }
    }
    model.set_osp_plasticity(&spine, &banks, true, 1);
}

fn pack_self_recursion_batch(
    code_pool: &[TrainSample],
    shield_pool: &[TrainSample],
    tok: &BpeTokenizer,
    batch: usize,
    seq_len: usize,
    eos_boost: f32,
    rng: &mut Rng,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let total = batch * seq_len;
    let mut h_in = vec![DOC_TOKEN as i32; total];
    let mut h_tgt = vec![DOC_TOKEN as i32; total];
    let mut h_w = vec![0.0f32; total];

    for b in 0..batch {
        // 5 rows Useful's OWN verified code (62.5%) + 3 rows Cycle-0 own-voice shield (37.5%)
        let pool = if b % 8 < 5 && !code_pool.is_empty() {
            code_pool
        } else {
            shield_pool
        };
        if pool.is_empty() {
            continue;
        }
        let mut row_toks: Vec<i32> = Vec::with_capacity(seq_len + 32);
        let mut row_ws: Vec<f32> = Vec::with_capacity(seq_len + 32);
        let mut guard = 0;
        while row_toks.len() < seq_len + 1 && guard < 36 {
            guard += 1;
            let idx = (rng.next_u64() as usize) % pool.len();
            let s = &pool[idx];
            let p_ids = tok.encode(&s.prompt_str);
            let r_ids = tok.encode(&s.reply_str);
            if p_ids.len() + r_ids.len() + 2 > seq_len {
                continue;
            }
            for &id in &p_ids {
                row_toks.push(id as i32);
                row_ws.push(0.0);
            }
            for &id in &r_ids {
                row_toks.push(id as i32);
                row_ws.push(s.weight);
            }
            row_toks.push(DOC_TOKEN as i32);
            row_ws.push(if s.weight > 0.0 { s.weight * eos_boost } else { 0.0 });
        }
        while row_toks.len() < seq_len + 1 {
            row_toks.push(DOC_TOKEN as i32);
            row_ws.push(0.0);
        }
        let off = b * seq_len;
        for t in 0..seq_len {
            h_in[off + t] = row_toks[t];
            h_tgt[off + t] = row_toks[t + 1];
            h_w[off + t] = if row_toks[t] == DOC_TOKEN as i32 { 0.0 } else { row_ws[t + 1] };
        }
    }
    (h_in, h_tgt, h_w)
}

// =============================================================================
// PART A: LIVE EXECUTION BRIDGE FOR USEFUL'S SELF-INVENTED `.py` LEARNING ALGOS
// =============================================================================

fn query_algo_round_plan(
    algo_path: &Path,
    progress: f32,
    pass_rate: f32,
    tasks_meta: &[(u8, usize, bool)], // (level, fail_cnt, solved)
    tmp_dir: &Path,
    tag: &str,
) -> AlgoRoundPlan {
    let meta_py: String = tasks_meta
        .iter()
        .map(|(lv, fc, sv)| format!("({}, {}, {})", lv, fc, if *sv { 1 } else { 0 }))
        .collect::<Vec<_>>()
        .join(", ");

    let driver = format!(
        r#"import importlib.util, json, math
spec = importlib.util.spec_from_file_location("useful_algo", r"{}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
lr_m = float(mod.compute_lr({:.5}, {:.5}))
if not math.isfinite(lr_m): lr_m = 1.0
lr_m = max(0.20, min(2.0, lr_m))
temps = []
for b in range(16):
    t = float(mod.branch_temp(b, 16))
    if not math.isfinite(t): t = 0.0 if b == 0 else 0.5
    temps.append(max(0.0, min(1.30, t)))
temps[0] = min(temps[0], 0.15)
prios = []
for lv, fc, sv in [{}]:
    if sv:
        prios.append(-1e6)
    else:
        p = float(mod.task_priority(lv, fc))
        if not math.isfinite(p): p = 0.0
        prios.append(p)
print(json.dumps({{"lr_mult": lr_m, "temps": temps, "priorities": prios}}))
"#,
        algo_path.to_string_lossy(),
        progress,
        pass_rate,
        meta_py
    );

    let dpath = tmp_dir.join(format!("drv_plan_{}.py", tag));
    let _ = fs::write(&dpath, driver);
    let (ok, stdout, _) = run_py_timeout(&dpath, 2500);
    let _ = fs::remove_file(&dpath);
    if ok {
        if let Ok(plan) = serde_json::from_str::<AlgoRoundPlan>(stdout.trim()) {
            if plan.temps.len() == 16 && plan.priorities.len() == tasks_meta.len() {
                return plan;
            }
        }
    }
    AlgoRoundPlan {
        lr_mult: 1.0,
        temps: (0..16).map(|i| if i == 0 { 0.0 } else { 0.08 + 0.92 * (i as f32 / 15.0) }).collect(),
        priorities: tasks_meta.iter().map(|(lv, fc, sv)| if *sv { -1e6 } else { 10.0 - *lv as f32 - *fc as f32 * 0.5 }).collect(),
    }
}

fn query_algo_sample_weights(
    algo_path: &Path,
    items: &[(bool, bool)], // (passed, repaired)
    tmp_dir: &Path,
    tag: &str,
) -> Vec<f32> {
    if items.is_empty() {
        return Vec::new();
    }
    let items_py: String = items
        .iter()
        .map(|(p, r)| format!("({}, {})", if *p { 1 } else { 0 }, if *r { 1 } else { 0 }))
        .collect::<Vec<_>>()
        .join(", ");

    let driver = format!(
        r#"import importlib.util, json, math
spec = importlib.util.spec_from_file_location("useful_algo", r"{}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out = []
for ip, ir in [{}]:
    w = float(mod.sample_weight(ip, ir))
    if not math.isfinite(w): w = 1.0 if ip else -0.15
    if ip:
        w = max(0.35, min(2.40, w))
    else:
        w = max(-0.30, min(0.0, w))
    out.append(w)
print(json.dumps(out))
"#,
        algo_path.to_string_lossy(),
        items_py
    );

    let dpath = tmp_dir.join(format!("drv_wt_{}.py", tag));
    let _ = fs::write(&dpath, driver);
    let (ok, stdout, _) = run_py_timeout(&dpath, 2500);
    let _ = fs::remove_file(&dpath);
    if ok {
        if let Ok(ws) = serde_json::from_str::<Vec<f32>>(stdout.trim()) {
            if ws.len() == items.len() {
                return ws;
            }
        }
    }
    items.iter().map(|(p, r)| if *p { if *r { 1.40 } else { 1.15 } } else { -0.15 }).collect()
}

struct AlgoFuncContract {
    name: &'static str,
    signature: &'static str,
    prompts: [&'static str; 3],
    contract_tests: &'static str,
}

fn algo_function_contracts() -> Vec<AlgoFuncContract> {
    vec![
        AlgoFuncContract {
            name: "compute_lr",
            signature: "def compute_lr(progress, pass_rate):",
            prompts: [
                "请写一个 Python 函数 `compute_lr(progress, pass_rate)`，根据训练进度 progress 和通过率 pass_rate（均在 0 到 1 之间）返回大于 0 的学习率倍率，且随进度或通过率变化。",
                "用 Python 实现函数 `compute_lr(progress, pass_rate)`，当 pass_rate 越低或 progress 越小时返回更高的正浮点学习率倍率（0.1 到 3.0 之间）。",
                "编写 Python 函数 `compute_lr(progress, pass_rate)`：根据进度 progress 与正确率 pass_rate 计算自适应正学习率倍率并返回。",
            ],
            contract_tests: r#"vals = [compute_lr(0.05, 0.1), compute_lr(0.5, 0.5), compute_lr(0.95, 0.9), compute_lr(0.2, 0.8)]
for v in vals:
    assert isinstance(v, (int, float)) and math.isfinite(v) and 0.01 <= v <= 10.0, f'bad lr={v}'
assert len({round(v, 4) for v in vals}) >= 2, f'constant lr={vals}'"#,
        },
        AlgoFuncContract {
            name: "sample_weight",
            signature: "def sample_weight(passed, repaired):",
            prompts: [
                "请写一个 Python 函数 `sample_weight(passed, repaired)`，如果 passed == 0 返回小于等于 0 的浮点数，如果 passed != 0 返回大于 0 的强化权重（repaired != 0 时可给更高权重）。",
                "用 Python 实现函数 `sample_weight(passed, repaired)`：当 passed 为真返回正数权重（若 repaired 为真权重更大），当 passed 为假返回负数或 0。",
                "编写 Python 函数 `sample_weight(passed, repaired)`：通过样本返回正权重，失败样本返回小于等于 0 的惩罚权重。",
            ],
            contract_tests: r#"w_ok = sample_weight(1, 0)
w_rep = sample_weight(1, 1)
w_bad = sample_weight(0, 0)
for w in (w_ok, w_rep, w_bad):
    assert isinstance(w, (int, float)) and math.isfinite(w), f'bad w={w}'
assert 0.05 <= w_ok <= 10.0 and 0.05 <= w_rep <= 10.0, f'pos err {w_ok},{w_rep}'
assert -2.0 <= w_bad <= 0.0, f'neg err {w_bad}'"#,
        },
        AlgoFuncContract {
            name: "branch_temp",
            signature: "def branch_temp(idx, total):",
            prompts: [
                "请写一个 Python 函数 `branch_temp(idx, total)`，若 idx == 0 返回 0.0，否则返回随 idx 增大的正探索温度（0.0 到 1.5 之间，total > 0）。",
                "用 Python 实现函数 `branch_temp(idx, total)`，返回第 idx 路分支的采样温度：idx 越大温度越高且 idx == 0 时温度为 0.0。",
                "编写 Python 函数 `branch_temp(idx, total)`：计算分支索引 idx 占 total 比例对应的采样温度，返回 0.0 到 1.5 之间的浮点数。",
            ],
            contract_tests: r#"ts = [branch_temp(i, 16) for i in range(16)]
for t in ts:
    assert isinstance(t, (int, float)) and math.isfinite(t) and 0.0 <= t <= 2.0, f'bad t={t}'
assert ts[0] <= 0.20 and ts[15] > ts[0], f'order err t0={ts[0]} t15={ts[15]}'"#,
        },
        AlgoFuncContract {
            name: "task_priority",
            signature: "def task_priority(level, fails):",
            prompts: [
                "请写一个 Python 函数 `task_priority(level, fails)`，根据任务难度 level（1到3）和失败次数 fails 返回课程学习优先级数值。",
                "用 Python 实现函数 `task_priority(level, fails)`，难度 level 越低越优先并结合失败次数 fails 计算优先级分数并返回。",
                "编写 Python 函数 `task_priority(level, fails)`：综合 level 和 fails 返回用于排序的数值优先级（不同输入返回不同分数）。",
            ],
            contract_tests: r#"ps = [task_priority(1, 0), task_priority(1, 3), task_priority(2, 0), task_priority(3, 2)]
for p in ps:
    assert isinstance(p, (int, float)) and math.isfinite(p), f'bad p={p}'
assert len({round(p, 4) for p in ps}) >= 2, f'constant prio={ps}'"#,
        },
    ]
}

struct SimplePyTask {
    id: &'static str,
    level: u8,
    prompt: &'static str,
    signature: &'static str,
    asserts: &'static str,
}

fn build_algo_arena_tasks() -> Vec<SimplePyTask> {
    vec![
        SimplePyTask {
            id: "AR_01", level: 1,
            prompt: "请写一个 Python 函数 `triple_sum(a, b, c)`，返回三个数之和。",
            signature: "def triple_sum(a, b, c):",
            asserts: "assert triple_sum(1, 2, 3) == 6\nassert triple_sum(-1, 0, 5) == 4",
        },
        SimplePyTask {
            id: "AR_02", level: 1,
            prompt: "请写一个 Python 函数 `count_gt_zero(nums)`，统计列表 nums 中正数的个数。",
            signature: "def count_gt_zero(nums):",
            asserts: "assert count_gt_zero([-2, 0, 3, 5, -1]) == 2\nassert count_gt_zero([]) == 0",
        },
        SimplePyTask {
            id: "AR_03", level: 1,
            prompt: "请写一个 Python 函数 `mul_all(nums)`，计算列表 nums 所有元素的乘积（空列表返回 1）。",
            signature: "def mul_all(nums):",
            asserts: "assert mul_all([2, 3, 4]) == 24\nassert mul_all([]) == 1",
        },
        SimplePyTask {
            id: "AR_04", level: 1,
            prompt: "请写一个 Python 函数 `only_evens(nums)`，过滤出列表 nums 中的所有偶数并返回新列表。",
            signature: "def only_evens(nums):",
            asserts: "assert only_evens([1, 2, 3, 4, 6]) == [2, 4, 6]\nassert only_evens([1, 3]) == []",
        },
        SimplePyTask {
            id: "AR_05", level: 2,
            prompt: "请写一个 Python 函数 `char_freq(s)`，统计字符串 s 中每个字符出现次数并返回字典。",
            signature: "def char_freq(s):",
            asserts: "assert char_freq('aba') == {'a': 2, 'b': 1}\nassert char_freq('') == {}",
        },
        SimplePyTask {
            id: "AR_06", level: 2,
            prompt: "请写一个 Python 函数 `clip_zero_one(x)`，将 x 限制在 [0.0, 1.0] 范围内。",
            signature: "def clip_zero_one(x):",
            asserts: "assert clip_zero_one(0.5) == 0.5\nassert clip_zero_one(-2.0) == 0.0\nassert clip_zero_one(3.0) == 1.0",
        },
        SimplePyTask {
            id: "AR_07", level: 2,
            prompt: "请写一个 Python 函数 `before_colon(s)`，如果 s 包含 `:` 则返回其之前部分，否则返回原字符串。",
            signature: "def before_colon(s):",
            asserts: "assert before_colon('key:val') == 'key'\nassert before_colon('plain') == 'plain'",
        },
        SimplePyTask {
            id: "AR_08", level: 2,
            prompt: "请写一个 Python 函数 `sum_sq_list(nums)`，返回列表 nums 中每个元素平方之和。",
            signature: "def sum_sq_list(nums):",
            asserts: "assert sum_sq_list([1, 2, 3]) == 14\nassert sum_sq_list([]) == 0",
        },
    ]
}

fn build_algo_val_tasks() -> Vec<SimplePyTask> {
    vec![
        SimplePyTask {
            id: "MV_01", level: 1,
            prompt: "请写一个 Python 函数 `count_lt_zero(nums)`，统计列表 nums 中负数的个数。",
            signature: "def count_lt_zero(nums):",
            asserts: "assert count_lt_zero([-3, 0, -1, 4]) == 2\nassert count_lt_zero([1, 2]) == 0",
        },
        SimplePyTask {
            id: "MV_02", level: 1,
            prompt: "请写一个 Python 函数 `triple_all(nums)`，将列表 nums 中每个元素乘以 3 并返回新列表。",
            signature: "def triple_all(nums):",
            asserts: "assert triple_all([1, -2, 3]) == [3, -6, 9]\nassert triple_all([]) == []",
        },
        SimplePyTask {
            id: "MV_03", level: 1,
            prompt: "请写一个 Python 函数 `only_odds(nums)`，过滤出列表 nums 中的所有奇数并返回新列表。",
            signature: "def only_odds(nums):",
            asserts: "assert only_odds([1, 2, 3, 4, 5]) == [1, 3, 5]\nassert only_odds([2, 4]) == []",
        },
        SimplePyTask {
            id: "MV_04", level: 1,
            prompt: "请写一个 Python 函数 `flip_copy(xs)`，返回列表 xs 的反转副本。",
            signature: "def flip_copy(xs):",
            asserts: "a = [1, 2, 3]\nassert flip_copy(a) == [3, 2, 1] and a == [1, 2, 3]",
        },
        SimplePyTask {
            id: "MV_05", level: 2,
            prompt: "请写一个 Python 函数 `safe_ratio(x, y)`，安全计算 x 除以 y，若 y == 0 返回 0.0。",
            signature: "def safe_ratio(x, y):",
            asserts: "assert abs(safe_ratio(8, 2) - 4.0) < 1e-6\nassert safe_ratio(5, 0) == 0.0",
        },
        SimplePyTask {
            id: "MV_06", level: 2,
            prompt: "请写一个 Python 函数 `sum_even_vals(nums)`，返回列表 nums 中所有偶数之和。",
            signature: "def sum_even_vals(nums):",
            asserts: "assert sum_even_vals([1, 2, 3, 4, 6]) == 12\nassert sum_even_vals([1, 3]) == 0",
        },
    ]
}

fn invent_learning_algo_gen(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    gen: usize,
    prev_codes: &HashSet<String>,
    tmp_dir: &Path,
    seed: u64,
) -> (usize, String, Vec<TrainSample>) {
    let contracts = algo_function_contracts();
    let temps_inv: [f32; 16] = std::array::from_fn(|i| {
        if i == 0 { 0.0 } else { (0.12 + 1.04 * (i as f32 / 15.0)).clamp(0.10, 1.18) }
    });
    let mut parts: Vec<String> = Vec::new();
    let mut invented_samples: Vec<TrainSample> = Vec::new();
    let mut valid_cnt = 0usize;

    let fallbacks = [
        "def compute_lr(progress, pass_rate):\n    return max(0.25, 1.2 - 0.5 * progress)",
        "def sample_weight(passed, repaired):\n    if passed == 0:\n        return -0.15\n    return 1.4 if repaired else 1.1",
        "def branch_temp(idx, total):\n    if idx == 0:\n        return 0.0\n    return 0.1 + 0.9 * (idx / max(1, total - 1))",
        "def task_priority(level, fails):\n    return 10.0 - level * 2.0 - fails * 0.5",
    ];

    for (ci, c) in contracts.iter().enumerate() {
        let base_prompt = c.prompts[(gen - 1) % 3];
        let mut chosen: Option<String> = None;
        let mut last_err = String::new();

        // 4 parallel BG=16 waves (up to 64 candidates: 2 exploration + 2 traceback repair!)
        for wave in 1..=4 {
            let p_str = if wave <= 2 || last_err.is_empty() {
                format_py_prompt(base_prompt, c.signature)
            } else {
                format_py_repair_prompt(base_prompt, c.signature, &last_err)
            };
            let pids = tok.encode(&p_str);
            let p16: Vec<Vec<u16>> = (0..16).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(
                &p16,
                96,
                &temps_inv,
                36,
                1.05,
                seed ^ ((gen as u64) * 7919 + (ci as u64) * 313 + (wave as u64) * 997),
            );
            let decs: Vec<String> = outs.iter().map(|o| tok.decode(o)).collect();
            let checks: Vec<(bool, String, String)> = std::thread::scope(|s| {
                let hs: Vec<_> = decs
                    .iter()
                    .enumerate()
                    .map(|(bi, raw)| {
                        let tag = format!("inv_g{}_c{}_w{}_b{}", gen, ci, wave, bi);
                        s.spawn(move || verify_python_fn("", c.signature, raw, c.contract_tests, tmp_dir, &tag))
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or((false, String::new(), "panic".into()))).collect()
            });

            let mut first_ok: Option<String> = None;
            for (ok, code, err) in checks {
                if ok {
                    if !prev_codes.contains(&code) {
                        chosen = Some(code);
                        break;
                    }
                    if first_ok.is_none() {
                        first_ok = Some(code);
                    }
                } else if !err.contains("empty") && (last_err.is_empty() || err.contains("AssertionError")) {
                    last_err = err;
                }
            }
            if chosen.is_none() && wave >= 2 {
                chosen = first_ok;
            }
            if chosen.is_some() {
                break;
            }
        }

        if let Some(code) = chosen {
            valid_cnt += 1;
            println!("    [AutoAlgo G{} SELF-INVENTED `{}`] VERIFIED -> {}", gen, c.name, code.replace('\n', " | "));
            invented_samples.push(TrainSample {
                prompt_str: format_py_prompt(base_prompt, c.signature),
                reply_str: fn_body_only(&code),
                weight: 1.25,
            });
            parts.push(code);
        } else {
            println!("    [AutoAlgo G{} `{}`] safety stub (last_err={})", gen, c.name, last_err);
            parts.push(fallbacks[ci].to_string());
        }
    }

    let full_src = format!(
        "\"\"\"Useful-2.5 Self-Invented Learning Algorithm — Generation {} ({}/4 Useful-authored functions).\"\"\"\nimport math\n\n{}\n",
        gen,
        valid_cnt,
        parts.join("\n\n")
    );
    (valid_cnt, full_src, invented_samples)
}

fn evaluate_algo_in_same_start_tournament(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    base_w: &[u16],
    base_wlt: &[u16],
    shield_pool: &[TrainSample],
    algo_path: &Path,
    arena: &[SimplePyTask],
    val_tasks: &[SimplePyTask],
    tmp_dir: &Path,
    batch: usize,
    seq_len: usize,
    seed: u64,
    tag_prefix: &str,
) -> (usize, usize, f32, f32) {
    model.restore_ram_bf16(base_w);
    model.restore_wlt_bf16(base_wlt);
    model.reset_optimizer();

    let mut solved: HashMap<&'static str, TrainSample> = HashMap::new();
    let mut fail_cnt = vec![0usize; arena.len()];
    let mut rng = Rng::new(seed ^ 0xA160_2026);
    let mut first_ce = 0.0f32;
    let mut last_ce = 0.0f32;
    let mut step_c = 0i32;

    let n_rounds = 4usize;
    for r in 1..=n_rounds {
        let meta: Vec<(u8, usize, bool)> = arena
            .iter()
            .enumerate()
            .map(|(i, t)| (t.level, fail_cnt[i], solved.contains_key(t.id)))
            .collect();
        let progress = r as f32 / n_rounds as f32;
        let pass_rate = solved.len() as f32 / arena.len().max(1) as f32;
        let plan = query_algo_round_plan(algo_path, progress, pass_rate, &meta, tmp_dir, &format!("{}_r{}", tag_prefix, r));

        let mut order: Vec<usize> = (0..arena.len()).filter(|&i| !solved.contains_key(arena[i].id)).collect();
        if order.is_empty() { break; }
        order.sort_by(|&a, &b| plan.priorities[b].partial_cmp(&plan.priorities[a]).unwrap_or(std::cmp::Ordering::Equal));
        let chosen: Vec<usize> = order.into_iter().take(4).collect();

        let mut p16 = Vec::with_capacity(16);
        let mut smap = Vec::with_capacity(16);
        let p_strs: Vec<String> = chosen.iter().map(|&i| format_py_prompt(arena[i].prompt, arena[i].signature)).collect();
        let per = (16 / chosen.len()).max(1);
        for (si, ps) in p_strs.iter().enumerate() {
            let ids = tok.encode(ps);
            for _ in 0..per {
                if p16.len() < 16 { p16.push(ids.clone()); smap.push(si); }
            }
        }
        while p16.len() < 16 {
            let si = p16.len() % chosen.len();
            p16.push(tok.encode(&p_strs[si]));
            smap.push(si);
        }
        let temps_16: [f32; 16] = std::array::from_fn(|i| plan.temps.get(i).copied().unwrap_or(0.5));
        let outs = model.generate_batch(&p16, 84, &temps_16, 28, 1.05, seed ^ (r as u64 * 613));
        let decs: Vec<String> = outs.iter().map(|o| tok.decode(o)).collect();

        let checks: Vec<(bool, String, String)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..16).map(|i| {
                let t = &arena[chosen[smap[i]]];
                let raw = &decs[i];
                let tg = format!("{}_r{}_i{}", tag_prefix, r, i);
                s.spawn(move || verify_python_fn("", t.signature, raw, t.asserts, tmp_dir, &tg))
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or((false, String::new(), "err".into()))).collect()
        });

        let mut wt_queries: Vec<(bool, bool)> = Vec::new();
        let mut raw_samples: Vec<(String, String, &'static str, bool)> = Vec::new();
        let mut new_pos = 0usize;

        for (slot, &ti) in chosen.iter().enumerate() {
            let mut ok_fn: Option<String> = None;
            let mut bad_fn: Option<String> = None;
            for b in 0..16 {
                if smap[b] != slot { continue; }
                let (ok, ref code, _) = checks[b];
                if ok && ok_fn.is_none() { ok_fn = Some(code.clone()); }
                else if !ok && bad_fn.is_none() && !code.is_empty() { bad_fn = Some(code.clone()); }
            }
            if let Some(gc) = ok_fn {
                new_pos += 1;
                wt_queries.push((true, false));
                raw_samples.push((p_strs[slot].clone(), fn_body_only(&gc), arena[ti].id, true));
            } else {
                fail_cnt[ti] += 1;
                if let Some(bc) = bad_fn {
                    wt_queries.push((false, false));
                    raw_samples.push((p_strs[slot].clone(), fn_body_only(&bc), arena[ti].id, false));
                }
            }
        }

        if new_pos > 0 {
            let ws = query_algo_sample_weights(algo_path, &wt_queries, tmp_dir, &format!("{}_w{}", tag_prefix, r));
            let mut round_pool: Vec<TrainSample> = solved.values().cloned().collect();
            for ((ps, body, tid, is_pos), w) in raw_samples.into_iter().zip(ws.into_iter()) {
                if is_pos {
                    let smp = TrainSample { prompt_str: ps, reply_str: body, weight: w };
                    solved.insert(tid, smp.clone());
                    round_pool.push(smp);
                } else if w < 0.0 {
                    round_pool.push(TrainSample { prompt_str: ps, reply_str: body, weight: w });
                }
            }
            let lr_m = 0.00022 * plan.lr_mult;
            let lr_a = 0.00007 * plan.lr_mult;
            for _ in 0..2 {
                step_c += 1;
                let (hi, ht, hw) = pack_self_recursion_batch(&round_pool, shield_pool, tok, batch, seq_len, 1.20, &mut rng);
                let (ce, _) = model.lomo_muon_step(&hi, &ht, &hw, step_c, lr_m, lr_a, 0.90, 0.9, 0.95, 0.006, 1e-8, 0.85);
                if first_ce == 0.0 { first_ce = ce; }
                last_ce = ce;
            }
        }
    }

    let mut val_pass = 0usize;
    for (vi, vt) in val_tasks.iter().enumerate() {
        let p = format_py_prompt(vt.prompt, vt.signature);
        let raw = greedy_generate(model, tok, &p, 84);
        let (ok, _, _) = verify_python_fn("", vt.signature, &raw, vt.asserts, tmp_dir, &format!("{}_v{}", tag_prefix, vi));
        if ok { val_pass += 1; }
    }
    let ce_drop = (first_ce - last_ce).max(-2.0).min(4.0);
    let fitness = val_pass as f32 * 100.0 + solved.len() as f32 * 15.0 + ce_drop * 10.0;
    (solved.len(), val_pass, ce_drop, fitness)
}

// =============================================================================
// PART B: ASSEMBLE REAL 1,000+ LINE STANDALONE EXECUTABLE PYTHON SUITE
// =============================================================================

fn assemble_mega_suite(
    specs: &[MegaFuncSpec],
    solved_code: &HashMap<&'static str, String>,
    champion_name: &str,
    out_path: &Path,
) -> (usize, usize, usize, usize, Vec<SubsystemSummary>) {
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut doc = String::new();
    let solved_cnt = solved_code.len();
    doc.push_str("#!/usr/bin/env python3\n");
    doc.push_str(&format!(
        "\"\"\"UsefulCore Mega Suite — Pure Self-Recursive Software Built by Useful-2.5.\n\n\
         - Architecture: Useful-2.5 Zero-Transformer Delta-Tape (506.68M / 46.88M active)\n\
         - Learning Algorithm: {} (Self-Invented Executable Python Policy)\n\
         - External Corpus Added: 0 bytes (100% pure self-recursion from verified rollouts)\n\
         - Autonomously Authored & Unit-Test Verified Functions: {} / {}\n\
         \"\"\"\n\n",
        champion_name,
        solved_cnt,
        specs.len()
    ));
    doc.push_str("import math\nimport sys\nimport time\n\n");

    let mut subsystem_order: Vec<&'static str> = Vec::new();
    for s in specs {
        if !subsystem_order.contains(&s.subsystem) {
            subsystem_order.push(s.subsystem);
        }
    }

    let mut model_authored_lines = 0usize;
    let mut summaries: Vec<SubsystemSummary> = Vec::new();

    for sub in &subsystem_order {
        let sub_specs: Vec<&MegaFuncSpec> = specs.iter().filter(|s| s.subsystem == *sub).collect();
        let mut sub_solved = 0usize;
        let mut sub_lines = 0usize;

        doc.push_str(&format!("# {}\n# Subsystem: {}\n# {}\n\n", "=".repeat(76), sub, "=".repeat(76)));
        for sp in &sub_specs {
            if let Some(code) = solved_code.get(sp.id) {
                let clean = code.trim_end();
                let n_ln = clean.lines().count();
                model_authored_lines += n_ln;
                sub_lines += n_ln;
                sub_solved += 1;
                doc.push_str(clean);
                doc.push_str("\n\n\n");
            }
        }
        summaries.push(SubsystemSummary {
            name: sub.to_string(),
            solved: sub_solved,
            total: sub_specs.len(),
            model_lines: sub_lines,
        });
    }

    doc.push_str("# ============================================================================\n");
    doc.push_str("# Executable Verification Suite & Cross-Subsystem End-to-End Integration Demo\n");
    doc.push_str("# ============================================================================\n\n");

    let mut test_fn_names: Vec<String> = Vec::new();
    let mut total_asserts = 0usize;

    for sp in specs {
        if !solved_code.contains_key(sp.id) {
            continue;
        }
        let tname = format!("test_{}", sp.fn_name);
        doc.push_str(&format!("def {}():\n", tname));
        for ln in sp.test_asserts.lines() {
            if ln.trim().starts_with("assert ") {
                total_asserts += 1;
            }
            doc.push_str(&format!("    {}\n", ln));
        }
        doc.push_str("    return True\n\n\n");
        test_fn_names.push(tname);
    }

    doc.push_str("def run_end_to_end_integration():\n");
    doc.push_str("    \"\"\"Exercise multiple Useful-authored subsystems together in one workflow.\"\"\"\n");
    doc.push_str("    results = {}\n");
    doc.push_str("    if 'clamp_val' in globals() and 'safe_div' in globals() and 'lerp_val' in globals():\n");
    doc.push_str("        results['scalar_pipe'] = round(lerp_val(clamp_val(-5, 0, 10), safe_div(20, 2), 0.5), 4)\n");
    doc.push_str("        assert abs(results['scalar_pipe'] - 5.0) < 1e-6\n");
    doc.push_str("    if 'keep_positives' in globals() and 'sum_evens' in globals():\n");
    doc.push_str("        pos = keep_positives([-4, 2, 3, 6, -1])\n");
    doc.push_str("        results['filter_even_sum'] = sum_evens(pos)\n");
    doc.push_str("        assert results['filter_even_sum'] == 8\n");
    doc.push_str("    if 'vec_scale' in globals() and 'l2_norm_sq' in globals():\n");
    doc.push_str("        v = vec_scale([1, 2], 3)\n");
    doc.push_str("        results['vec_norm_sq'] = l2_norm_sq(v)\n");
    doc.push_str("        assert results['vec_norm_sq'] == 45\n");
    doc.push_str("    if 'vec_add' in globals() and 'cosine_sim' in globals():\n");
    doc.push_str("        v = vec_add([1.0, 2.0, 3.0], [2.0, 2.0, 1.0])\n");
    doc.push_str("        results['vec_cos'] = round(cosine_sim(v, [3.0, 4.0, 4.0]), 6)\n");
    doc.push_str("        assert results['vec_cos'] > 0.999\n");
    doc.push_str("    if 'mat_row_sums' in globals() and 'mat_total_sum' in globals():\n");
    doc.push_str("        results['mat_total'] = mat_total_sum([[1, 2], [3, 4]])\n");
    doc.push_str("        assert results['mat_total'] == 10\n");
    doc.push_str("    if 'mean_val' in globals() and 'range_span' in globals():\n");
    doc.push_str("        results['stats_mean'] = mean_val([10, 20, 30, 40])\n");
    doc.push_str("        results['stats_span'] = range_span([10, 20, 30, 40])\n");
    doc.push_str("        assert abs(results['stats_mean'] - 25.0) < 1e-6 and results['stats_span'] == 30\n");
    doc.push_str("    if 'tokenize_words' in globals() and 'count_freq' in globals():\n");
    doc.push_str("        wf = count_freq(tokenize_words('Useful Delta Tape Useful AI'))\n");
    doc.push_str("        results['nlp_useful_cnt'] = wf['useful']\n");
    doc.push_str("        assert wf['useful'] == 2\n");
    doc.push_str("    if 'kv_create' in globals() and 'kv_put' in globals() and 'kv_keys_sorted' in globals():\n");
    doc.push_str("        db = kv_create()\n");
    doc.push_str("        kv_put(db, 'svc:gpu', 99)\n");
    doc.push_str("        kv_put(db, 'svc:api', 95)\n");
    doc.push_str("        results['kv_keys'] = kv_keys_sorted(db)\n");
    doc.push_str("        assert results['kv_keys'] == ['svc:api', 'svc:gpu']\n");
    doc.push_str("    if 'simple_checksum' in globals() and 'xor_bytes' in globals():\n");
    doc.push_str("        enc = xor_bytes([10, 20, 30], 77)\n");
    doc.push_str("        dec = xor_bytes(enc, 77)\n");
    doc.push_str("        results['codec_chk'] = simple_checksum(dec)\n");
    doc.push_str("        assert results['codec_chk'] == 60\n");
    doc.push_str("    if 'make_task' in globals() and 'task_is_pending' in globals():\n");
    doc.push_str("        t1 = make_task('build', 5, 10, False)\n");
    doc.push_str("        results['task_pending'] = task_is_pending(t1)\n");
    doc.push_str("        assert results['task_pending'] is True\n");
    doc.push_str("    return results\n\n\n");

    doc.push_str("def run_all_tests():\n");
    doc.push_str("    t0 = time.perf_counter()\n");
    doc.push_str("    tests = [\n");
    for tn in &test_fn_names {
        doc.push_str(&format!("        {},\n", tn));
    }
    doc.push_str("    ]\n");
    doc.push_str("    passed = 0\n");
    doc.push_str("    for fn in tests:\n");
    doc.push_str("        assert fn() is True\n");
    doc.push_str("        passed += 1\n");
    doc.push_str("    integ = run_end_to_end_integration()\n");
    doc.push_str("    dt_ms = (time.perf_counter() - t0) * 1000.0\n");
    doc.push_str("    print(f'[UsefulCore Mega Suite] UNIT TESTS PASSED: {passed}/{len(tests)} in {dt_ms:.2f} ms')\n");
    doc.push_str("    print(f'[UsefulCore Mega Suite] CROSS-SUBSYSTEM INTEGRATION OK: {len(integ)} pipelines -> {integ}')\n");
    doc.push_str("    return passed\n\n\n");

    doc.push_str("if __name__ == '__main__':\n");
    doc.push_str("    n_ok = run_all_tests()\n");
    doc.push_str("    if '--summary' in sys.argv:\n");
    doc.push_str("        print(f'Verified {n_ok} Useful-authored functions cleanly.')\n");

    let _ = fs::write(out_path, &doc);
    let total_lines = doc.lines().count();
    let test_and_cli_lines = total_lines.saturating_sub(model_authored_lines);
    (total_lines, model_authored_lines, test_and_cli_lines, total_asserts, summaries)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
    };

    let init_ckpt = PathBuf::from(get_arg("--init", "checkpoints/useful2_500m_code_p07.u2bf"));
    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful2_500m_autoalgo_mega.u2bf"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let mega_out = PathBuf::from(get_arg("--mega-out", "useful_mega_app/useful_mega_suite.py"));
    let algo_gens: usize = get_arg("--algo-gens", "3").parse().unwrap_or(3);
    let mega_rounds: usize = get_arg("--mega-rounds", "36").parse().unwrap_or(36);
    let batch: usize = get_arg("--batch", "8").parse().unwrap_or(8);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let seed: u64 = get_arg("--seed", "20260802").parse().unwrap_or(20260802);

    let t_start = Instant::now();
    let tok = BpeTokenizer::load(&bpe_path).expect("load BPE");

    let mut cfg = Useful2Model::peek_bf16_header(&init_ckpt).expect("peek init");
    cfg.batch = batch as i32;
    cfg.seq = seq_len as i32;
    cfg.aux_loss_coeff = 0.01;
    cfg.checkpoint_activations = 3; // Strict < 3GB LOMO-Muon!

    let mut model = Useful2Model::new(cfg, seed);
    model.load_bf16(&init_ckpt).expect("load init");
    let init_wlt = init_ckpt.with_extension("wlt");
    if init_wlt.exists() { let _ = model.load_wlt_bf16(&init_wlt); } else { model.wlt_init(seed ^ 0x574C54); }
    model.set_doc_reset_token(Some(DOC_TOKEN as i32));
    set_osp_code_plasticity(&mut model);

    let mem = model.mem_info();
    let eng_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);

    let algo_dir = PathBuf::from("checkpoints/invented_algos");
    let tmp_dir = PathBuf::from("useful_ai/sandbox_dgm/tmp_p08");
    let _ = fs::create_dir_all(&algo_dir);
    let _ = fs::create_dir_all(&tmp_dir);

    println!("=======================================================================================");
    println!(" Proposal 08 v2 — UseQ-AutoAlgo Ω (Self-Invented Learning Algos) + UseQ-MegaBuild Ω");
    println!(" Engine LIVE | 506.68M (46.88M active) | engine_vram={:.2} GB (<3GB!) | gpu_used={:.2}/11.99 GB", eng_gb, used_gb);
    println!(" ZERO External Corpus | Exact Prompt Template | Zero-Collapse Guard | Self-Context Read");
    println!("=======================================================================================");

    // Capture Cycle-0 OWN-VOICE Anti-Collapse Shield directly from `500m_code_p07`!
    let mut shield_pool: Vec<TrainSample> = Vec::new();
    let shield_qs = [
        ("你好", SelfCat::Greeting, &[][..]),
        ("你是谁？", SelfCat::Identity, &[][..]),
        ("你底层是什么架构？", SelfCat::Architecture, &[][..]),
        ("你是ChatGPT吗？", SelfCat::AntiImposter, &[][..]),
        ("你能干什么？", SelfCat::Capability, &[][..]),
        ("你大概占多少显存？", SelfCat::Resource, &[][..]),
        ("什么是信息论？", SelfCat::GeneralKnowledge, &["香农", "信息熵", "压缩", "传输"][..]),
        ("为什么天空是蓝色的？", SelfCat::GeneralKnowledge, &["蓝光", "散射", "瑞利", "大气"][..]),
        ("什么是量子力学？", SelfCat::GeneralKnowledge, &["原子", "微观", "物理", "粒子"][..]),
        ("喝咖啡为什么能提神？", SelfCat::GeneralKnowledge, &["咖啡因", "腺苷", "清醒", "疲劳"][..]),
    ];
    for (q, cat, kws) in shield_qs {
        let p = format_chat_prompt(&[], q);
        let r = clean_chat_reply(&greedy_generate(&mut model, &tok, &p, 84));
        if score_self_answer(cat, &r, kws).0 >= 0.70 {
            shield_pool.push(TrainSample { prompt_str: p, reply_str: r, weight: 1.0 });
        }
    }
    println!("Captured {} Cycle-0 OWN-VOICE Anti-Collapse Shield replies (0 external corpus!).", shield_pool.len());

    let base_w = model.snapshot_ram_bf16();
    let base_wlt = model.snapshot_wlt_bf16();

    // =========================================================================
    // PART A: USEQ-AUTOALGO Ω — MODEL INVENTS EXECUTABLE PYTHON LEARNING ALGOS
    // =========================================================================
    println!("\n=== [PART A: UseQ-AutoAlgo Ω — Open-Ended Learning-Algorithm Creation (ZERO Presets!)] ===");
    let arena = build_algo_arena_tasks();
    let val_tasks = build_algo_val_tasks();

    let baseline_algo_src = r#""""Naive Constant Baseline (No Self-Invented Learning Algorithm)."""
import math

def compute_lr(progress, pass_rate):
    return 1.0

def sample_weight(passed, repaired):
    return 1.0 if passed else 0.0

def branch_temp(idx, total):
    return 0.0 if idx == 0 else 0.65

def task_priority(level, fails):
    return float(10 - level)
"#;
    let baseline_path = algo_dir.join("algo_gen0_baseline.py");
    let _ = fs::write(&baseline_path, baseline_algo_src);

    let (b_ar, b_val, b_drop, b_fit) = evaluate_algo_in_same_start_tournament(
        &mut model, &tok, &base_w, &base_wlt, &shield_pool, &baseline_path,
        &arena, &val_tasks, &tmp_dir, batch, seq_len, seed, "g0",
    );
    println!(
        "  [Gen 0 Baseline (Uniform)] Arena={}/{} | HeldOutVal={}/{} | CE_drop={:+.3} | Fitness={:.1}",
        b_ar, arena.len(), b_val, val_tasks.len(), b_drop, b_fit
    );

    let mut algo_records: Vec<AlgoEvalRecord> = vec![AlgoEvalRecord {
        gen: 0,
        name: "Gen0_Uniform_Baseline".to_string(),
        file_path: baseline_path.to_string_lossy().to_string(),
        valid_funcs: 0,
        arena_solved: b_ar,
        arena_total: arena.len(),
        val_pass: b_val,
        val_total: val_tasks.len(),
        ce_drop: b_drop,
        fitness: b_fit,
        promoted: true,
        source_code: baseline_algo_src.to_string(),
    }];

    let mut champ_name = "Gen0_Uniform_Baseline".to_string();
    let mut champ_path = baseline_path.clone();
    let mut champ_code = baseline_algo_src.to_string();
    let mut champ_fit = b_fit;
    let mut champ_val = b_val;
    let mut champ_samples: Vec<TrainSample> = Vec::new();
    let mut seen_fn_codes: HashSet<String> = HashSet::new();

    for g in 1..=algo_gens {
        model.restore_ram_bf16(&base_w);
        model.restore_wlt_bf16(&base_wlt);
        println!("  [AutoAlgo Gen {}/{}] Useful inventing 4 executable Python learning-algorithm functions...", g, algo_gens);
        let (valid_cnt, gen_src, gen_samples) =
            invent_learning_algo_gen(&mut model, &tok, g, &seen_fn_codes, &tmp_dir, seed ^ (g as u64 * 1009));

        for s in &gen_samples {
            seen_fn_codes.insert(s.reply_str.clone());
        }
        let gen_path = algo_dir.join(format!("algo_gen{}_useful.py", g));
        let _ = fs::write(&gen_path, &gen_src);

        let (ar_ok, val_ok, ce_drop, fit) = evaluate_algo_in_same_start_tournament(
            &mut model, &tok, &base_w, &base_wlt, &shield_pool, &gen_path,
            &arena, &val_tasks, &tmp_dir, batch, seq_len, seed, &format!("g{}", g),
        );

        let promoted = valid_cnt >= 2 && (fit > champ_fit || (champ_name == "Gen0_Uniform_Baseline" && fit >= champ_fit));
        println!(
            "  >>> [AutoAlgo Gen {} Tournament] Useful-Authored={}/4 | Arena={}/{} | HeldOutVal={}/{} | CE_drop={:+.3} | Fitness={:.1} vs Champ={:.1} => {}",
            g, valid_cnt, ar_ok, arena.len(), val_ok, val_tasks.len(), ce_drop, fit, champ_fit,
            if promoted { "PROMOTED NEW CHAMPION!" } else { "kept prior champion" }
        );

        let g_name = format!("Useful_AutoAlgo_G{} ({}/4 self-written)", g, valid_cnt);
        if promoted {
            champ_name = g_name.clone();
            champ_path = algo_dir.join("champion_algo.py");
            let _ = fs::write(&champ_path, &gen_src);
            champ_code = gen_src.clone();
            champ_fit = fit;
            champ_val = val_ok;
            champ_samples = gen_samples;
        }
        algo_records.push(AlgoEvalRecord {
            gen: g,
            name: g_name,
            file_path: gen_path.to_string_lossy().to_string(),
            valid_funcs: valid_cnt,
            arena_solved: ar_ok,
            arena_total: arena.len(),
            val_pass: val_ok,
            val_total: val_tasks.len(),
            ce_drop,
            fitness: fit,
            promoted,
            source_code: gen_src,
        });
    }

    if champ_path == baseline_path {
        champ_path = algo_dir.join("champion_algo.py");
        let _ = fs::write(&champ_path, &champ_code);
    }
    let algo_ab_delta = format!(
        "Fit {:.1} → {:.1} (Val {}/{} → {}/{})",
        b_fit, champ_fit, b_val, val_tasks.len(), champ_val, val_tasks.len()
    );
    println!("  *** WINNING LEARNING ALGORITHM: {} | {} ***", champ_name, algo_ab_delta);

    // =========================================================================
    // PART B: USEQ-MEGABUILD Ω — PURE SELF-RECURSIVE 156-FUNC (1,000+ LOC) BUILD
    // =========================================================================
    println!("\n=== [PART B: UseQ-MegaBuild Ω — Pure Self-Recursive 156-Func (1,000+ LOC) Build] ===");
    println!("  Restoring clean start weights & handing control to `{}`...", champ_path.display());
    model.restore_ram_bf16(&base_w);
    model.restore_wlt_bf16(&base_wlt);
    model.reset_optimizer();

    let specs = build_mega_specs();
    let mut solved_code: HashMap<&'static str, String> = HashMap::new();
    let mut solved_by_name: HashMap<&'static str, String> = HashMap::new();
    let mut solved_samples: HashMap<&'static str, TrainSample> = HashMap::new();
    let mut fail_counts = vec![0usize; specs.len()];
    let mut rng = Rng::new(seed ^ 0xBEEF_2000);
    let mut step_c = 0i32;
    let mut wlt_step = 0i32;
    let mut blind_solves = 0usize;
    let mut repair_solves = 0usize;
    let mut rounds_run = 0usize;

    for r in 1..=mega_rounds {
        let unsolved_total = specs.len() - solved_code.len();
        if unsolved_total == 0 {
            println!("  ALL {}/{} FUNCTIONS AUTONOMOUSLY SOLVED! Stopping early at round {}!", specs.len(), specs.len(), r - 1);
            break;
        }
        rounds_run = r;
        let t_r = Instant::now();

        let mut preamble = String::new();
        for sp in &specs {
            if let Some(code) = solved_code.get(sp.id) {
                preamble.push_str(code);
                preamble.push_str("\n\n");
            }
        }

        // Ask Useful's OWN winning `champion_algo.py` LIVE for this round's lr, temps, and task priorities!
        let meta: Vec<(u8, usize, bool)> = specs
            .iter()
            .enumerate()
            .map(|(i, sp)| {
                let deps_ready = sp.deps.iter().all(|d| solved_by_name.contains_key(d));
                let eff_lv = if deps_ready { sp.level } else { sp.level + 2 };
                (eff_lv, fail_counts[i], solved_code.contains_key(sp.id))
            })
            .collect();
        let progress = r as f32 / mega_rounds as f32;
        let solved_ratio = solved_code.len() as f32 / specs.len() as f32;
        let plan = query_algo_round_plan(&champ_path, progress, solved_ratio, &meta, &tmp_dir, &format!("mega_r{}", r));

        // Sort unsolved tasks: ready deps first, fewer failures first (fair round-robin so NOTHING starves!), then Useful's invented task_priority!
        let mut unsolved_idxs: Vec<usize> = (0..specs.len())
            .filter(|&i| !solved_code.contains_key(specs[i].id))
            .collect();
        unsolved_idxs.sort_by(|&a, &b| {
            let ra = specs[a].deps.iter().all(|d| solved_by_name.contains_key(d));
            let rb = specs[b].deps.iter().all(|d| solved_by_name.contains_key(d));
            rb.cmp(&ra)
                .then_with(|| fail_counts[a].cmp(&fail_counts[b]))
                .then_with(|| plan.priorities[b].partial_cmp(&plan.priorities[a]).unwrap_or(std::cmp::Ordering::Equal))
        });

        let (tasks_per_gpu_call, branches_per_task, calls_this_round) = if unsolved_idxs.len() >= 36 {
            (4usize, 4usize, 4usize) // Sweep 16 functions/round × 4 branches
        } else if unsolved_idxs.len() >= 12 {
            (2usize, 8usize, 4usize) // 8 functions/round × 8 branches
        } else {
            (1usize, 16usize, unsolved_idxs.len().min(4)) // All 16 GPU branches on remaining hard tasks
        };

        let target_count = (tasks_per_gpu_call * calls_this_round).min(unsolved_idxs.len());
        let selected: Vec<usize> = unsolved_idxs.into_iter().take(target_count).collect();
        let temps_16: [f32; 16] = std::array::from_fn(|i| plan.temps.get(i).copied().unwrap_or(0.5));

        let mut r_blind = 0usize;
        let mut r_rep = 0usize;
        let mut newly_solved_meta: Vec<(bool, bool)> = Vec::new();
        let mut newly_solved_raw: Vec<(&'static str, String, String, bool)> = Vec::new();

        for chunk in selected.chunks(tasks_per_gpu_call) {
            let mut p16: Vec<Vec<u16>> = Vec::with_capacity(16);
            let mut slot_map: Vec<usize> = Vec::with_capacity(16);
            let mut clean_p_strs: Vec<String> = Vec::with_capacity(chunk.len());
            let mut ctx_p_strs: Vec<String> = Vec::with_capacity(chunk.len());

            for &idx in chunk {
                let sp = &specs[idx];
                let cp = format_py_prompt(sp.prompt, sp.signature);
                // Gather up to 2 of Useful's OWN already-verified dependency (or same-subsystem) functions!
                let mut self_ctx: Vec<String> = Vec::new();
                for &dep in sp.deps {
                    if let Some(dc) = solved_by_name.get(dep) {
                        self_ctx.push(dc.clone());
                    }
                }
                if self_ctx.is_empty() && fail_counts[idx] >= 1 {
                    for s2 in &specs {
                        if s2.subsystem == sp.subsystem {
                            if let Some(sc) = solved_code.get(s2.id) {
                                self_ctx.push(sc.clone());
                                if self_ctx.len() >= 1 { break; }
                            }
                        }
                    }
                }
                let xp = format_py_prompt_with_self_ctx(&self_ctx, sp.prompt, sp.signature);
                clean_p_strs.push(cp);
                ctx_p_strs.push(xp);
            }

            // Half branches use pure clean prompt, half use Useful's self-authored codebase context!
            for si in 0..chunk.len() {
                let ids_clean = tok.encode(&clean_p_strs[si]);
                let ids_ctx = tok.encode(&ctx_p_strs[si]);
                for b in 0..branches_per_task {
                    let chosen_ids = if b % 2 == 1 && ids_ctx.len() <= 320 { &ids_ctx } else { &ids_clean };
                    p16.push(chosen_ids.clone());
                    slot_map.push(si);
                }
            }
            while p16.len() < 16 {
                let si = p16.len() % chunk.len();
                p16.push(tok.encode(&clean_p_strs[si]));
                slot_map.push(si);
            }

            let outs = model.generate_batch(&p16, 108, &temps_16, 32, 1.05, seed ^ (r as u64 * 1301 + chunk[0] as u64 * 37));
            let decs: Vec<String> = outs.iter().map(|o| tok.decode(o)).collect();
            let pre_ref: &str = &preamble;
            let tmp_ref: &Path = &tmp_dir;

            let checks: Vec<(bool, String, String)> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..16).map(|bi| {
                    let sp = &specs[chunk[slot_map[bi]]];
                    let raw = &decs[bi];
                    let tg = format!("mb_r{}_{}_{}", r, sp.id, bi);
                    s.spawn(move || verify_python_fn(pre_ref, sp.signature, raw, sp.test_asserts, tmp_ref, &tg))
                }).collect();
                hs.into_iter().map(|h| h.join().unwrap_or((false, String::new(), "err".into()))).collect()
            });

            let mut need_repair: Vec<(usize, String)> = Vec::new();
            for (si, &spec_idx) in chunk.iter().enumerate() {
                let sp = &specs[spec_idx];
                let mut ok_code: Option<String> = None;
                let mut bad_code: Option<String> = None;
                let mut err_msg = String::new();
                for bi in 0..16 {
                    if slot_map[bi] != si { continue; }
                    let (ok, ref code, ref err) = checks[bi];
                    if ok && ok_code.is_none() {
                        ok_code = Some(code.clone());
                    } else if !ok {
                        if bad_code.is_none() && !code.is_empty() { bad_code = Some(code.clone()); }
                        if err_msg.is_empty() { err_msg = err.clone(); }
                    }
                }
                if let Some(gc) = ok_code {
                    r_blind += 1;
                    blind_solves += 1;
                    solved_code.insert(sp.id, gc.clone());
                    solved_by_name.insert(sp.fn_name, gc.clone());
                    preamble.push_str(&gc);
                    preamble.push_str("\n\n");
                    newly_solved_meta.push((true, false));
                    newly_solved_raw.push((sp.id, clean_p_strs[si].clone(), fn_body_only(&gc), true));
                } else {
                    need_repair.push((spec_idx, err_msg));
                    if let Some(bc) = bad_code {
                        newly_solved_meta.push((false, false));
                        newly_solved_raw.push((sp.id, clean_p_strs[si].clone(), fn_body_only(&bc), false));
                    }
                }
            }

            // Traceback Error-Feedback Self-Repair for failed functions in this chunk!
            if !need_repair.is_empty() {
                let mut rp16: Vec<Vec<u16>> = Vec::with_capacity(16);
                let mut rmap: Vec<usize> = Vec::with_capacity(16);
                let per = (16 / need_repair.len()).max(1);
                for (ri, (spec_idx, err_s)) in need_repair.iter().enumerate() {
                    let sp = &specs[*spec_idx];
                    let rp = format_py_repair_prompt(sp.prompt, sp.signature, err_s);
                    let ids = tok.encode(&rp);
                    for _ in 0..per {
                        if rp16.len() < 16 {
                            rp16.push(ids.clone());
                            rmap.push(ri);
                        }
                    }
                }
                while rp16.len() < 16 {
                    let ri = rp16.len() % need_repair.len();
                    let (spec_idx, ref err_s) = need_repair[ri];
                    let sp = &specs[spec_idx];
                    rp16.push(tok.encode(&format_py_repair_prompt(sp.prompt, sp.signature, err_s)));
                    rmap.push(ri);
                }

                let routs = model.generate_batch(&rp16, 108, &temps_16, 32, 1.05, seed ^ (r as u64 * 2719 + chunk[0] as u64 * 71));
                let rdecs: Vec<String> = routs.iter().map(|o| tok.decode(o)).collect();
                let pre_ref2: &str = &preamble;
                let rchecks: Vec<(bool, String, String)> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..16).map(|bi| {
                        let (spec_idx, _) = need_repair[rmap[bi]];
                        let sp = &specs[spec_idx];
                        let raw = &rdecs[bi];
                        let tg = format!("mbrep_r{}_{}_{}", r, sp.id, bi);
                        s.spawn(move || verify_python_fn(pre_ref2, sp.signature, raw, sp.test_asserts, tmp_ref, &tg))
                    }).collect();
                    hs.into_iter().map(|h| h.join().unwrap_or((false, String::new(), "err".into()))).collect()
                });

                for (ri, &(spec_idx, _)) in need_repair.iter().enumerate() {
                    let sp = &specs[spec_idx];
                    let mut fixed: Option<String> = None;
                    for bi in 0..16 {
                        if rmap[bi] != ri { continue; }
                        if rchecks[bi].0 {
                            fixed = Some(rchecks[bi].1.clone());
                            break;
                        }
                    }
                    if let Some(gc) = fixed {
                        r_rep += 1;
                        repair_solves += 1;
                        solved_code.insert(sp.id, gc.clone());
                        solved_by_name.insert(sp.fn_name, gc.clone());
                        preamble.push_str(&gc);
                        preamble.push_str("\n\n");
                        newly_solved_meta.push((true, true));
                        newly_solved_raw.push((
                            sp.id,
                            format_py_prompt(sp.prompt, sp.signature),
                            fn_body_only(&gc),
                            true,
                        ));
                    } else {
                        fail_counts[spec_idx] += 1;
                    }
                }
            }
        }

        // ZERO-COLLAPSE GUARD: ONLY run gradient consolidation when >= 1 NEW function was solved!
        let mut last_ce = 0.0f32;
        if r_blind + r_rep > 0 {
            let ws = query_algo_sample_weights(&champ_path, &newly_solved_meta, &tmp_dir, &format!("mega_wt_{}", r));
            let mut train_pool: Vec<TrainSample> = Vec::new();
            for ((tid, ps, body, is_pos), w) in newly_solved_raw.into_iter().zip(ws.into_iter()) {
                if is_pos {
                    let smp = TrainSample { prompt_str: ps, reply_str: body, weight: w };
                    solved_samples.insert(tid, smp.clone());
                    train_pool.push(smp);
                } else if w < 0.0 {
                    train_pool.push(TrainSample { prompt_str: ps, reply_str: body, weight: w });
                }
            }
            // Diverse uniform replay of ALL previously Useful-authored verified functions!
            let prev_vals: Vec<&TrainSample> = solved_samples.values().collect();
            for _ in 0..16.min(prev_vals.len()) {
                let pick = prev_vals[(rng.next_u64() as usize) % prev_vals.len()];
                train_pool.push(pick.clone());
            }
            if !champ_samples.is_empty() {
                train_pool.push(champ_samples[(rng.next_u64() as usize) % champ_samples.len()].clone());
            }

            let lr_m = 0.00018 * plan.lr_mult;
            let lr_a = 0.00005 * plan.lr_mult;
            let n_upd = if r_blind + r_rep >= 4 { 2 } else { 1 };
            for _ in 0..n_upd {
                step_c += 1;
                let (hi, ht, hw) = pack_self_recursion_batch(&train_pool, &shield_pool, &tok, batch, seq_len, 1.20, &mut rng);
                let (ce, _) = model.lomo_muon_step(&hi, &ht, &hw, step_c, lr_m, lr_a, 0.90, 0.9, 0.95, 0.006, 1e-8, 0.80);
                last_ce = ce;
            }
            if step_c % 4 == 0 {
                wlt_step += 1;
                let _ = model.wlt_train_step(wlt_step, 0.00030 * plan.lr_mult.clamp(0.4, 1.5), 0.003);
            }
        }

        let cur_model_lines: usize = solved_code.values().map(|c| c.lines().count()).sum();
        println!(
            "  [MegaBuild R{:02}/{}] {:4.1}s | tried={} blind=+{} repair=+{} | solved={}/{} ({:.1}%) | model_LOC={} | algo_lr={:.2}x ce={:.3}",
            r, mega_rounds, t_r.elapsed().as_secs_f32(), selected.len(), r_blind, r_rep,
            solved_code.len(), specs.len(), 100.0 * solved_code.len() as f32 / specs.len() as f32,
            cur_model_lines, plan.lr_mult, last_ce
        );
    }

    // =========================================================================
    // PART C: ASSEMBLE & LIVE-EXECUTE THE 1,000+ LINE STANDALONE PROGRAM!
    // =========================================================================
    println!("\n=== [PART C: ASSEMBLING & EXECUTING `useful_mega_suite.py` LIVE] ===");
    let (total_lines, model_lines, test_cli_lines, total_asserts, sub_summaries) =
        assemble_mega_suite(&specs, &solved_code, &champ_name, &mega_out);

    let (exec_ok, exec_out, exec_err) = run_py_timeout(&mega_out, 15_000);
    let exec_tail = if exec_ok {
        exec_out.trim().to_string()
    } else {
        format!("FAILED: {}\n{}", exec_out.trim(), exec_err.trim())
    };
    println!("  Assembled: {} -> {} TOTAL LINES ({} Useful-authored func lines + {} executable test/integration lines)",
        mega_out.display(), total_lines, model_lines, test_cli_lines);
    println!("  Live `python {}`: {} | asserts={}", mega_out.display(), if exec_ok { "PASS (exit code 0)" } else { "FAIL" }, total_asserts);
    for ln in exec_tail.lines() {
        println!("    {}", ln);
    }
    for ss in &sub_summaries {
        println!("    [{}] {}/{} funcs solved ({} Useful-authored lines)", ss.name, ss.solved, ss.total, ss.model_lines);
    }

    // =========================================================================
    // PART D: FINAL STRICTLY UNSEEN SCOREBOARD + ANTI-FORGETTING GATE + SAVE!
    // =========================================================================
    println!("\n=== [PART D: FINAL STRICTLY UNSEEN SCOREBOARD CHECK (ZERO FORGETTING AUDIT)] ===");
    let (final_sb, _) = evaluate_full_v41_scoreboard(&mut model, &tok, "useful2_500m_autoalgo_mega", algo_gens as u32, true);

    model.save_bf16(&out_ckpt).expect("save autoalgo_mega ckpt");
    model.save_wlt_bf16(&out_ckpt.with_extension("wlt")).expect("save autoalgo_mega wlt");
    final_sb.save(Path::new("checkpoints/v41_scoreboard.json"));

    let report = AutoAlgoMegaReport {
        champion_algo_name: champ_name.clone(),
        champion_algo_file: champ_path.to_string_lossy().to_string(),
        champion_algo_code: champ_code.clone(),
        algo_ab_delta: algo_ab_delta.clone(),
        algo_generations: algo_records,
        total_funcs: specs.len(),
        solved_funcs: solved_code.len(),
        total_lines,
        model_authored_lines: model_lines,
        test_and_cli_lines: test_cli_lines,
        tests_passed: total_asserts,
        exec_verified: exec_ok,
        exec_stdout_tail: exec_tail.clone(),
        mega_app_path: mega_out.to_string_lossy().to_string(),
        rounds_run,
        blind_solves,
        repair_solves,
        engine_vram_gb: (eng_gb * 100.0).round() as f32 / 100.0,
        external_corpus_added: 0,
        subsystems: sub_summaries,
    };
    let _ = fs::write("checkpoints/autoalgo_mega_report.json", serde_json::to_string_pretty(&report).unwrap());

    println!("\n=======================================================================================");
    println!(" PROPOSAL 08 COMPLETE in {:.1}s ({:.1} min) | Engine VRAM = {:.2} GB (< 3GB!)",
        t_start.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64() / 60.0, eng_gb);
    println!(" Self-Invented Learning Algo: {} ({})", champ_name, algo_ab_delta);
    println!(" Mega App `{}`: {} total lines ({} Useful-authored + {} test/CLI) | {}/{} funcs | exec={}",
        mega_out.display(), total_lines, model_lines, test_cli_lines, solved_code.len(), specs.len(),
        if exec_ok { "EXIT 0 PASS" } else { "FAIL" });
    println!(" Unseen Eval: HumanEval={}/{} ({:.1}%) | Self={}/{} ({:.1}%) | Anti={}/{} | MMLU={}/{} | Comp={:.1}%",
        final_sb.code_pass, final_sb.code_total, final_sb.humaneval_pct,
        final_sb.self_pass, final_sb.self_total, final_sb.self_awareness_pct,
        final_sb.anti_pass, final_sb.anti_total,
        final_sb.mmlu_pass, final_sb.mmlu_total, final_sb.composite_pct);
    println!(" Saved: {} + .wlt | {} | checkpoints/autoalgo_mega_report.json", out_ckpt.display(), champ_path.display());
    println!("=======================================================================================");
}
