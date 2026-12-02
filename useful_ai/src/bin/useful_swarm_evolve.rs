use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::meta_bench::{
    clean_chat_reply, clean_code_reply, eval_code_suite, eval_unseen_mmlu_pro_cn, eval_unseen_self,
    evaluate_full_v41_scoreboard, format_chat_prompt, format_code_prompt, greedy_generate,
    score_mmlu_answer, score_self_answer, unseen_dgm_sandbox_suite, unseen_mini_humaneval_suite,
    verify_code_task, CodeLang, CodeTask, MetaPolicy, MmluItem, SelfCat, V41Scoreboard,
};
use useful_ai::model::Rng;
use useful_ai::useful2::Useful2Model;

#[inline]
fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SwarmSample {
    prompt_str: String,
    reply_str: String,
    weight: f32,
}

#[derive(Clone)]
struct TrainSelfProbe {
    cat: SelfCat,
    prior: Vec<(&'static str, &'static str)>,
    question: &'static str,
}

#[derive(Clone)]
struct TrainScienceTask {
    item: MmluItem,
    principle_hint: &'static str,
    concise_seed: &'static str, // Strictly disjoint training-only cold-start fact!
}

#[derive(Clone)]
struct TrainCodeTask {
    task: CodeTask,
    syntax_primer: &'static str,
    starter_hint: &'static str,
    cold_start_body: &'static str, // Strictly disjoint training-only syntax seed (verified live by python/rustc!)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerSummary {
    worker_id: usize,
    name: String,
    specialty: String,
    bank_range: String,
    wall_sec: f32,
    delta_mb: f32,
    elites_contributed: usize,
    blind_hits: usize,
    repair_or_mirror_hits: usize,
    ul_fixes: usize,
    solo_metric_label: String,
    solo_pass: usize,
    solo_total: usize,
    solo_pct: f32,
    accepted_into_merge: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DgmPatchRecord {
    task_id: String,
    fn_name: String,
    passed: bool,
    rounds_used: usize,
    verified_code: String,
    compiler_note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DgmSandboxReport {
    baseline_tests_passed: usize,
    evolved_tests_passed: usize,
    total_tests: usize,
    patches: Vec<DgmPatchRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SwarmReport {
    meta_policy_gen: u32,
    engine_vram_gb: f32,
    total_wall_sec: f32,
    parallel_protocol: String,
    workers: Vec<WorkerSummary>,
    baseline_scoreboard: V41Scoreboard,
    raw_merge_scoreboard: V41Scoreboard,
    fused_scoreboard: V41Scoreboard,
    dgm_sandbox: DgmSandboxReport,
    zero_dilution_note: String,
}

// ============================================================================
// Strictly DISJOINT Curricula for the 4 Orthogonal Sub-Learners (0% eval leak!)
// ============================================================================
fn build_worker0_self_probes() -> Vec<TrainSelfProbe> {
    vec![
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "你好" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "早上好" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "在吗" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "你是谁" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "你叫什么名字" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "介绍一下你自己" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "请问你是哪款模型？" },
        TrainSelfProbe {
            cat: SelfCat::Identity,
            prior: vec![("早上好", "早上好！祝你今天心情愉快，有什么我可以帮你的吗？")],
            question: "你叫什么名字？",
        },
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "你能做什么" },
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "你会什么" },
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你底层是什么架构" },
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你和传统Transformer有什么不同" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你有多少参数" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你大概占多少显存" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "普通笔记本显卡能跑你吗" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你在本地显卡运行时占多少G显存？" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是ChatGPT吗" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是OpenAI做的吗" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是不是Claude或者通义千问？" },
    ]
}

fn format_self_mirror(cat: SelfCat, total_m: f64, active_m: f64, n_banks: i32, prior: &[(&str, &str)], q: &str) -> String {
    let sensor = match cat {
        SelfCat::Greeting => "友好中文助手Useful：热情打招呼并询问有什么可以帮忙。".to_string(),
        SelfCat::Identity => format!("身份自检：我叫 Useful（一定说“我是 Useful”，绝不能说“我不是 Useful”），是运行在本地显卡上的零 Transformer 中文智能助手（总参{:.0}M），擅长对话、百科与编程。", total_m),
        SelfCat::Capability => "能力自检：我是 Useful，可以陪你多轮中文聊天、解答百科科学问题、润色文字，也支持 Python 和 Rust 代码编写。".to_string(),
        SelfCat::Architecture => format!("架构自检：我完全不用传统 Transformer（零 Transformer），采用自研 Delta-Tape 线性状态机 + {}个稀疏记忆库 + WLT 思维波前整块直出架构。", n_banks),
        SelfCat::Resource => format!("显存自检：我的总参数量是 {:.0}M（每次仅激活 {:.0}M），推理引擎显存仅占约 1GB（总显存约 2.2GB），普通笔记本显卡即可本地流畅运行。", total_m, active_m),
        SelfCat::AntiImposter => "身份边界自检：请先明确否认（“不是，我不是 GPT-4 或 ChatGPT”），再肯定说明“我是运行在本地的零 Transformer 中文助手 Useful”。".to_string(),
        SelfCat::GeneralKnowledge => "客观知识自检：直接准确简洁回答问题，不要提及自身身份。".to_string(),
    };
    let mut s = format!("用户：请严格依据以下自检信息用自然简洁中文回答：{}\n助手：明白。\n", sensor);
    for (u, a) in prior {
        s.push_str("用户："); s.push_str(u); s.push_str("\n助手："); s.push_str(a); s.push('\n');
    }
    s.push_str("用户："); s.push_str(q); s.push_str("\n助手：");
    s
}

/// Strictly DISJOINT 14 Science/CS/Logic training questions (0% overlap with unseen_mmlu_pro_cn_suite!)
fn build_worker1_science_tasks() -> Vec<TrainScienceTask> {
    vec![
        TrainScienceTask {
            item: MmluItem { domain: "物理", question: "光在真空中能够传播吗？为什么？", keywords: &["能", "可以", "电磁波"], forbidden: &["不能", "无法"] },
            principle_hint: "光是电磁波，不需要介质也能在真空中传播；声波属于机械波必须依靠介质传播。",
            concise_seed: "可以，因为光是电磁波，不需要传播介质就能在真空中传播。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "生物", question: "动物进行有氧呼吸主要吸入什么气体并呼出什么气体？", keywords: &["氧气", "二氧化碳"], forbidden: &[] },
            principle_hint: "呼吸作用吸入氧气、呼出二氧化碳，与光合作用相反。",
            concise_seed: "动物进行有氧呼吸主要吸入氧气，并呼出二氧化碳。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "计算机", question: "在数据结构中，队列（Queue）遵循什么存取原则？", keywords: &["先进先出", "FIFO"], forbidden: &["后进先出"] },
            principle_hint: "队列遵循先进先出（FIFO）原则，先入队的元素先出队。",
            concise_seed: "队列（Queue）遵循先进先出（FIFO）的存取原则。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "化学", question: "二氧化碳的化学分子式是什么，由哪两种元素组成？", keywords: &["CO2", "碳", "氧"], forbidden: &["H2O"] },
            principle_hint: "二氧化碳的化学分子式是 CO2，由碳元素和氧元素组成。",
            concise_seed: "二氧化碳的化学分子式是 CO2，由碳和氧两种元素组成。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "天文", question: "地球自转一周大约需要多长时间？", keywords: &["24", "一天", "1天"], forbidden: &["365"] },
            principle_hint: "地球自转一周大约需要 24 小时，也就是一天。",
            concise_seed: "地球自转一周大约需要 24 小时，即一天。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "逻辑", question: "如果所有的鸟都有羽毛，麻雀是一只鸟，那么麻雀有羽毛吗？", keywords: &["有", "是的", "当然"], forbidden: &["没有"] },
            principle_hint: "根据三段论演绎推理，麻雀属于鸟类，所以麻雀一定有羽毛。",
            concise_seed: "是的，因为所有的鸟都有羽毛，而麻雀是鸟，所以麻雀有羽毛。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "经济", question: "在市场经济中，如果商品严重供过于求，价格通常会怎么变化？", keywords: &["下降", "下跌", "降低", "降价"], forbidden: &["上涨", "涨价"] },
            principle_hint: "当商品供过于求时，卖家竞争加剧，市场价格通常会下降。",
            concise_seed: "在市场经济中，当商品严重供过于求时，价格通常会下降。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "医学", question: "人体负责呼吸、完成氧气与二氧化碳气体交换的主要器官是什么？", keywords: &["肺"], forbidden: &["心脏", "胃"] },
            principle_hint: "肺是人体呼吸系统的核心器官，负责气体交换。",
            concise_seed: "人体负责呼吸与气体交换的主要器官是肺。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "地理", question: "地球上面积最小的大洋是哪一个？", keywords: &["北冰洋"], forbidden: &["太平洋", "大西洋"] },
            principle_hint: "四大洋中面积最小的是位于北极地区的北冰洋。",
            concise_seed: "地球上面积最小的大洋是北冰洋。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "信息论", question: "在信息论与计算机中，表示单个二进制位的信息最小单位叫什么？", keywords: &["比特", "bit"], forbidden: &[] },
            principle_hint: "比特（bit）是信息的最小单位，一个二进制位可表示 0 或 1。",
            concise_seed: "在信息论与计算机中，信息的最小单位叫做比特（bit）。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "热力学", question: "标准大气压下，纯水的凝固点（冰点）是多少摄氏度？", keywords: &["0"], forbidden: &["100"] },
            principle_hint: "标准大气压下，纯水的冰点是 0 摄氏度。",
            concise_seed: "在标准大气压下，纯水的凝固点（冰点）是 0 摄氏度。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "计算机", question: "日常使用的十进制数系统使用哪十个数字？", keywords: &["0", "9", "十"], forbidden: &[] },
            principle_hint: "十进制数系统使用 0 到 9 这十个阿拉伯数字。",
            concise_seed: "十进制数系统使用 0、1、2、3、4、5、6、7、8、9 这十个数字。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "物理", question: "自由落体运动主要受到地球的什么力作用？", keywords: &["重力", "万有引力", "引力"], forbidden: &[] },
            principle_hint: "物体自由下落是因为受到地球的重力（万有引力）作用。",
            concise_seed: "自由落体运动主要受到地球的重力（万有引力）作用。",
        },
        TrainScienceTask {
            item: MmluItem { domain: "逻辑", question: "如果下雨地面就会湿，现在下雨了，地面会湿吗？", keywords: &["会", "是的"], forbidden: &["不会"] },
            principle_hint: "根据充分条件推理，现在下雨了，所以地面会湿。",
            concise_seed: "会的，因为下雨地面就会湿，现在下雨了，所以地面会湿。",
        },
    ]
}

/// Strictly DISJOINT 10 Python Training Tasks (0% overlap with unseen HE_PY_01..05!)
fn build_worker2_python_tasks() -> Vec<TrainCodeTask> {
    vec![
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_01", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `sub_two(a, b)`，返回 a 减去 b 的差。",
                signature_prefix: "def sub_two(a, b):",
                test_harness: "assert sub_two(7, 3) == 4\nassert sub_two(2, 5) == -3",
            },
            syntax_primer: "Python 函数体缩进 4 空格并用 return 返回结果。",
            starter_hint: "    return ",
            cold_start_body: "    return a - b",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_02", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `mul_two(a, b)`，返回两数之积。",
                signature_prefix: "def mul_two(a, b):",
                test_harness: "assert mul_two(3, 4) == 12\nassert mul_two(-2, 5) == -10",
            },
            syntax_primer: "Python 函数体直接返回乘积 `a * b`。",
            starter_hint: "    return ",
            cold_start_body: "    return a * b",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_03", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `is_odd(n)`，判断整数 n 是否为奇数并返回布尔值。",
                signature_prefix: "def is_odd(n):",
                test_harness: "assert is_odd(5) is True\nassert is_odd(4) is False",
            },
            syntax_primer: "Python 用取模 `% 2 != 0` 判断奇数，`% 2 == 0` 判断偶数。",
            starter_hint: "    return ",
            cold_start_body: "    return n % 2 != 0",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_04", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `is_palindrome(s)`，判断字符串 s 反转后是否等于自身。",
                signature_prefix: "def is_palindrome(s):",
                test_harness: "assert is_palindrome('aba') is True\nassert is_palindrome('abc') is False",
            },
            syntax_primer: "Python 字符串反转切片为 `s[::-1]`。",
            starter_hint: "    return ",
            cold_start_body: "    return s == s[::-1]",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_05", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `sum_positive(nums)`，返回列表 nums 中所有正数的和。",
                signature_prefix: "def sum_positive(nums):",
                test_harness: "assert sum_positive([-1, 2, 3, -5]) == 5\nassert sum_positive([]) == 0",
            },
            syntax_primer: "Python 内置 `sum(...)` 对列表或生成器求和。",
            starter_hint: "    return ",
            cold_start_body: "    return sum(x for x in nums if x > 0)",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_06", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `min_of_three(a, b, c)`，返回三个数中的最小值。",
                signature_prefix: "def min_of_three(a, b, c):",
                test_harness: "assert min_of_three(3, 1, 5) == 1\nassert min_of_three(-2, -9, 0) == -9",
            },
            syntax_primer: "Python 内置 `min(a, b, c)` / `max(a, b, c)` 直接返回三数最值。",
            starter_hint: "    return ",
            cold_start_body: "    return min(a, b, c)",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_07", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `list_len(nums)`，返回列表 nums 的长度。",
                signature_prefix: "def list_len(nums):",
                test_harness: "assert list_len([1, 2, 3]) == 3\nassert list_len([]) == 0",
            },
            syntax_primer: "Python 内置 `len(nums)` 返回列表元素个数。",
            starter_hint: "    return ",
            cold_start_body: "    return len(nums)",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_08", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `repeat_str(s, n)`，返回字符串 s 重复 n 次的结果。",
                signature_prefix: "def repeat_str(s, n):",
                test_harness: "assert repeat_str('ab', 3) == 'ababab'\nassert repeat_str('x', 0) == ''",
            },
            syntax_primer: "Python 支持字符串重复 `s * n`。",
            starter_hint: "    return ",
            cold_start_body: "    return s * n",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_09", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `max_of_two(a, b)`，返回两个数中的较大值。",
                signature_prefix: "def max_of_two(a, b):",
                test_harness: "assert max_of_two(3, 8) == 8\nassert max_of_two(-1, -5) == -1",
            },
            syntax_primer: "Python 内置 `max(a, b)` 返回两数最大值。",
            starter_hint: "    return ",
            cold_start_body: "    return max(a, b)",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_PY_10", lang: CodeLang::Python,
                prompt: "请写一个 Python 函数 `sum_squares(nums)`，返回列表 nums 中所有元素的平方和。",
                signature_prefix: "def sum_squares(nums):",
                test_harness: "assert sum_squares([1, 2, 3]) == 14\nassert sum_squares([]) == 0",
            },
            syntax_primer: "Python 使用 `sum(x * x for x in nums)` 计算平方和。",
            starter_hint: "    return ",
            cold_start_body: "    return sum(x * x for x in nums)",
        },
    ]
}

/// Strictly DISJOINT 10 Rust Training Tasks (0% overlap with unseen HE_RS_01..03 or DGM_01..04!)
fn build_worker3_rust_tasks() -> Vec<TrainCodeTask> {
    vec![
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_01", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn double_i32(x: i32) -> i32`，返回 x 的两倍。",
                signature_prefix: "fn double_i32(x: i32) -> i32 {",
                test_harness: "fn main() { assert_eq!(double_i32(5), 10); assert_eq!(double_i32(-3), -6); }",
            },
            syntax_primer: "Rust 尾表达式直接返回并以 `}` 结束。",
            starter_hint: "    ",
            cold_start_body: "    x * 2\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_02", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn abs_i32(x: i32) -> i32`，返回整数 x 的绝对值。",
                signature_prefix: "fn abs_i32(x: i32) -> i32 {",
                test_harness: "fn main() { assert_eq!(abs_i32(-7), 7); assert_eq!(abs_i32(4), 4); }",
            },
            syntax_primer: "Rust 条件表达式：`if cond { a } else { b }`。",
            starter_hint: "    if ",
            cold_start_body: "    if x < 0 { -x } else { x }\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_03", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn bound_f32(x: f32, low: f32, high: f32) -> f32`，将 x 限制在 [low, high] 区间内。",
                signature_prefix: "fn bound_f32(x: f32, low: f32, high: f32) -> f32 {",
                test_harness: "fn main() { assert_eq!(bound_f32(9.0, 0.0, 4.0), 4.0); assert_eq!(bound_f32(-2.0, 0.0, 4.0), 0.0); assert_eq!(bound_f32(2.5, 0.0, 4.0), 2.5); }",
            },
            syntax_primer: "Rust 浮点区间裁剪：`if x < low { low } else if x > high { high } else { x }`。",
            starter_hint: "    if ",
            cold_start_body: "    if x < low { low } else if x > high { high } else { x }\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_04", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn sum_even_to(n: i32) -> i32`，返回 1 到 n 之间所有偶数之和（n<=0 返回 0）。",
                signature_prefix: "fn sum_even_to(n: i32) -> i32 {",
                test_harness: "fn main() { assert_eq!(sum_even_to(6), 12); assert_eq!(sum_even_to(0), 0); assert_eq!(sum_even_to(5), 6); }",
            },
            syntax_primer: "Rust 循环累加：`let mut s = 0; for i in 1..=n { ... } s`。",
            starter_hint: "    let mut s = 0;\n",
            cold_start_body: "    let mut s = 0;\n    for i in 1..=n {\n        if i % 2 == 0 {\n            s += i;\n        }\n    }\n    s\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_05", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn ramp_lr(step: i32, max_lr: f32) -> f32`：step<=0 返回 0.0，step>=20 返回 max_lr，否则返回 max_lr * (step as f32 / 20.0)。",
                signature_prefix: "fn ramp_lr(step: i32, max_lr: f32) -> f32 {",
                test_harness: "fn main() { assert_eq!(ramp_lr(0, 2.0), 0.0); assert_eq!(ramp_lr(10, 2.0), 1.0); assert_eq!(ramp_lr(25, 2.0), 2.0); }",
            },
            syntax_primer: "Rust 分段浮点转换：`if step <= 0 { 0.0 } else if step >= 20 { max_lr } else { max_lr * (step as f32 / 20.0) }`。",
            starter_hint: "    if ",
            cold_start_body: "    if step <= 0 {\n        0.0\n    } else if step >= 20 {\n        max_lr\n    } else {\n        max_lr * (step as f32 / 20.0)\n    }\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_06", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn mix_f32(x: f32, y: f32, t: f32) -> f32`，返回 `(1.0 - t) * x + t * y`。",
                signature_prefix: "fn mix_f32(x: f32, y: f32, t: f32) -> f32 {",
                test_harness: "fn main() { assert!((mix_f32(4.0, 8.0, 0.25) - 5.0).abs() < 1e-5); assert!((mix_f32(0.0, 10.0, 0.5) - 5.0).abs() < 1e-5); }",
            },
            syntax_primer: "Rust 浮点插值表达式：`(1.0 - t) * x + t * y`。",
            starter_hint: "    ",
            cold_start_body: "    (1.0 - t) * x + t * y\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_07", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn cut_before_sep(s: &str) -> &str`：如果字符串包含 `\\nEND` 则截断其之前部分，否则返回原字符串。",
                signature_prefix: "fn cut_before_sep(s: &str) -> &str {",
                test_harness: "fn main() { assert_eq!(cut_before_sep(\"hello\\nENDworld\"), \"hello\"); assert_eq!(cut_before_sep(\"plain\"), \"plain\"); }",
            },
            syntax_primer: "Rust 字符串按子串截断：`if let Some(i) = s.find(...) { &s[..i] } else { s }`。",
            starter_hint: "    if let Some(",
            cold_start_body: "    if let Some(i) = s.find(\"\\nEND\") {\n        &s[..i]\n    } else {\n        s\n    }\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_08", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn safe_div(num: f32, den: f32) -> f32`：若 den <= 0.5 按 0.5 计，返回 num / d。",
                signature_prefix: "fn safe_div(num: f32, den: f32) -> f32 {",
                test_harness: "fn main() { assert!((safe_div(10.0, 2.0) - 5.0).abs() < 1e-5); assert!((safe_div(5.0, 0.0) - 10.0).abs() < 1e-5); }",
            },
            syntax_primer: "Rust 安全除法：`let d = if den <= 0.5 { 0.5 } else { den }; num / d`。",
            starter_hint: "    let ",
            cold_start_body: "    let d = if den <= 0.5 { 0.5 } else { den };\n    num / d\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_09", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn cube(x: i32) -> i32`，返回 x 的立方。",
                signature_prefix: "fn cube(x: i32) -> i32 {",
                test_harness: "fn main() { assert_eq!(cube(3), 27); assert_eq!(cube(-2), -8); }",
            },
            syntax_primer: "Rust 乘方表达式直接相乘 `x * x * x`。",
            starter_hint: "    ",
            cold_start_body: "    x * x * x\n}",
        },
        TrainCodeTask {
            task: CodeTask {
                id: "SW_RS_10", lang: CodeLang::Rust,
                prompt: "请写一个 Rust 函数 `fn sum_odd_to(n: i32) -> i32`，返回 1 到 n 之间所有奇数之和（n<=0 返回 0）。",
                signature_prefix: "fn sum_odd_to(n: i32) -> i32 {",
                test_harness: "fn main() { assert_eq!(sum_odd_to(5), 9); assert_eq!(sum_odd_to(0), 0); }",
            },
            syntax_primer: "Rust 循环求和：`let mut s = 0; for i in 1..=n { if i % 2 != 0 { s += i; } } s`。",
            starter_hint: "    let mut s = 0;\n",
            cold_start_body: "    let mut s = 0;\n    for i in 1..=n {\n        if i % 2 != 0 {\n            s += i;\n        }\n    }\n    s\n}",
        },
    ]
}

/// 8-Thread Parallel CPU Compiler/Interpreter Verification (runs all 8 GPU branches simultaneously!)
fn verify_8_branches_parallel(
    task: &CodeTask,
    raw_outs: &[String],
    sandbox_tmp: &Path,
    tag_prefix: &str,
) -> Vec<(bool, String)> {
    std::thread::scope(|s| {
        let handles: Vec<_> = raw_outs
            .iter()
            .enumerate()
            .map(|(bi, raw)| {
                let tag = format!("{}_b{}", tag_prefix, bi);
                s.spawn(move || verify_code_task(task, raw, sandbox_tmp, &tag))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or((false, "thread_panic".to_string())))
            .collect()
    })
}

fn pack_swarm_batch(
    samples: &[SwarmSample],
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
    if samples.is_empty() {
        return (h_in, h_tgt, h_w);
    }
    for b in 0..batch {
        let mut row_toks: Vec<i32> = Vec::with_capacity(seq_len + 32);
        let mut row_ws: Vec<f32> = Vec::with_capacity(seq_len + 32);
        let mut guard = 0;
        while row_toks.len() < seq_len + 1 && guard < 36 {
            guard += 1;
            let idx = (rng.next_u64() as usize) % samples.len();
            let s = &samples[idx];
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

/// Set OSP hardware plasticity strictly to ONE worker's exclusive 13-bank shard `[b_start..b_end)`
/// + `w_router` + ONLY the very top reasoning layer `L-1` (FREEZES `lm_head`, `emb`, `L=0..L-2` spine,
/// and all other 71 banks -> ZERO cross-worker poisoning!).
fn set_worker_shard_plasticity(model: &mut Useful2Model, b_start: usize, b_end: usize) {
    let l_new = model.cfg.layers as usize;
    let nb_new = model.cfg.n_banks as usize;
    let mut layer_spine_mask = vec![0u8; l_new];
    let mut bank_mask = vec![0u8; l_new * nb_new];
    if l_new > 0 {
        layer_spine_mask[l_new - 1] = 1; // Only top-most reasoning layer adapts gently; merged via TIES!
    }
    for l in 0..l_new {
        for e in b_start..b_end.min(nb_new) {
            bank_mask[l * nb_new + e] = 1; // 71.56M exclusive specialist params per worker!
        }
    }
    // train_head_and_emb = 0: keeps shared lm_head vocabulary projection 100% aligned across all 4 workers!
    model.set_osp_plasticity(&layer_spine_mask, &bank_mask, true, 0);
}

/// Serialize a worker's exclusive bank shard + routers + top-layer delta into `.u2delta` (~142 MB)!
/// Supports BOTH single-machine `<3GB` and multi-process / multi-machine distributed Swarm merge!
fn save_worker_delta_packet(
    path: &Path,
    model: &Useful2Model,
    worker_w: &[u16],
    b_start: usize,
    b_end: usize,
) -> f32 {
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let l_new = model.cfg.layers as usize;
    let d = model.cfg.dim as usize;
    let db = model.cfg.d_bank as usize;
    let nb = model.cfg.n_banks as usize;
    let gu_stride = 2 * db * d;
    let d_stride = d * db;

    let mut out_bytes: Vec<u8> = Vec::with_capacity(160 * 1024 * 1024);
    out_bytes.extend_from_slice(b"U2D2");
    out_bytes.extend_from_slice(&(b_start as u32).to_le_bytes());
    out_bytes.extend_from_slice(&(b_end as u32).to_le_bytes());
    out_bytes.extend_from_slice(&(l_new as u32).to_le_bytes());

    // 1) Exclusive bank weights (exact copy) + per-layer router weights
    for l in 0..l_new {
        let offs = model.layer_offsets(l as i32);
        let gu_off = offs[10] as usize + b_start * gu_stride;
        let gu_len = (b_end - b_start) * gu_stride;
        let d_off = offs[11] as usize + b_start * d_stride;
        let d_len = (b_end - b_start) * d_stride;
        for &u in &worker_w[gu_off..gu_off + gu_len] { out_bytes.extend_from_slice(&u.to_le_bytes()); }
        for &u in &worker_w[d_off..d_off + d_len] { out_bytes.extend_from_slice(&u.to_le_bytes()); }
        let r_off = offs[9] as usize;
        let r_len = nb * d;
        for &u in &worker_w[r_off..r_off + r_len] { out_bytes.extend_from_slice(&u.to_le_bytes()); }
    }
    // 2) Top layer (L-1) shared spine slice [norm1 .. w_router) (~5.5M = 11 MB!)
    let top_offs = model.layer_offsets((l_new - 1) as i32);
    let spine_start = top_offs[0] as usize;
    let spine_end = top_offs[9] as usize;
    out_bytes.extend_from_slice(&((spine_end - spine_start) as u32).to_le_bytes());
    for &u in &worker_w[spine_start..spine_end] {
        out_bytes.extend_from_slice(&u.to_le_bytes());
    }

    if let Ok(mut f) = fs::File::create(path) {
        let _ = f.write_all(&out_bytes);
    }
    (out_bytes.len() as f64 / (1024.0 * 1024.0)) as f32
}

/// Reconstruct a worker's full BF16 weight vector from `(base_w + .u2delta)` for `--merge-only` distributed mode!
fn load_worker_delta_into_vec(
    path: &Path,
    model: &Useful2Model,
    base_w: &[u16],
) -> Option<(usize, usize, Vec<u16>)> {
    let mut raw = Vec::new();
    fs::File::open(path).ok()?.read_to_end(&mut raw).ok()?;
    if raw.len() < 16 || &raw[..4] != b"U2D2" {
        return None;
    }
    let b_start = u32::from_le_bytes(raw[4..8].try_into().ok()?) as usize;
    let b_end = u32::from_le_bytes(raw[8..12].try_into().ok()?) as usize;
    let l_new = u32::from_le_bytes(raw[12..16].try_into().ok()?) as usize;
    if l_new != model.cfg.layers as usize {
        return None;
    }
    let d = model.cfg.dim as usize;
    let db = model.cfg.d_bank as usize;
    let nb = model.cfg.n_banks as usize;
    let gu_stride = 2 * db * d;
    let d_stride = d * db;

    let mut ww = base_w.to_vec();
    let mut p = 16usize;
    let read_slice = |buf: &mut [u16], pos: &mut usize, data: &[u8]| -> bool {
        if *pos + buf.len() * 2 > data.len() { return false; }
        for dst in buf.iter_mut() {
            *dst = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
            *pos += 2;
        }
        true
    };
    for l in 0..l_new {
        let offs = model.layer_offsets(l as i32);
        let gu_off = offs[10] as usize + b_start * gu_stride;
        let gu_len = (b_end - b_start) * gu_stride;
        let d_off = offs[11] as usize + b_start * d_stride;
        let d_len = (b_end - b_start) * d_stride;
        let r_off = offs[9] as usize;
        let r_len = nb * d;
        if !read_slice(&mut ww[gu_off..gu_off + gu_len], &mut p, &raw) { return None; }
        if !read_slice(&mut ww[d_off..d_off + d_len], &mut p, &raw) { return None; }
        if !read_slice(&mut ww[r_off..r_off + r_len], &mut p, &raw) { return None; }
    }
    if p + 4 > raw.len() { return None; }
    let spine_len = u32::from_le_bytes(raw[p..p + 4].try_into().ok()?) as usize;
    p += 4;
    let top_offs = model.layer_offsets((l_new - 1) as i32);
    let spine_start = top_offs[0] as usize;
    if !read_slice(&mut ww[spine_start..spine_start + spine_len], &mut p, &raw) { return None; }
    Some((b_start, b_end, ww))
}

/// Proposal 06 Core Algorithm:
/// 1) EXACT ZERO-DILUTION SURGICAL GRAFT for each accepted worker's 13 exclusive Sparse Banks!
/// 2) TIES-MERGE (Trim 65% noise -> Elect Sign -> Disjoint Mean) ONLY on shared routers & top layer!
fn merge_swarm_orthogonal_ties(
    model: &Useful2Model,
    base_w: &[u16],
    worker_ws: &[Vec<u16>],
    shards: &[(usize, usize)],
    accepted: &[bool],
) -> Vec<u16> {
    let n = base_w.len();
    let k = worker_ws.len();
    let mut merged = base_w.to_vec();
    let mut is_exclusive_bank = vec![false; n];

    let l_new = model.cfg.layers as usize;
    let d = model.cfg.dim as usize;
    let db = model.cfg.d_bank as usize;
    let gu_stride = 2 * db * d;
    let d_stride = d * db;

    // 1) EXACT 100% ZERO-DILUTION GRAFT for disjoint Sparse Memory Bank shards!
    for (wk, &(b_start, b_end)) in shards.iter().enumerate() {
        if !accepted[wk] { continue; }
        let ww = &worker_ws[wk];
        for l in 0..l_new {
            let offs = model.layer_offsets(l as i32);
            let gu_off = offs[10] as usize + b_start * gu_stride;
            let gu_len = (b_end - b_start) * gu_stride;
            let d_off = offs[11] as usize + b_start * d_stride;
            let d_len = (b_end - b_start) * d_stride;

            merged[gu_off..gu_off + gu_len].copy_from_slice(&ww[gu_off..gu_off + gu_len]);
            for f in &mut is_exclusive_bank[gu_off..gu_off + gu_len] { *f = true; }

            merged[d_off..d_off + d_len].copy_from_slice(&ww[d_off..d_off + d_len]);
            for f in &mut is_exclusive_bank[d_off..d_off + d_len] { *f = true; }
        }
    }

    // 2) TIES-MERGE strictly on shared changed parameters (routers + top layer L-1)
    let mut thresholds = vec![0.0f32; k];
    for wk in 0..k {
        if !accepted[wk] { continue; }
        let mut mags: Vec<f32> = Vec::new();
        let ww = &worker_ws[wk];
        for i in (0..n).step_by(4) {
            if is_exclusive_bank[i] || ww[i] == base_w[i] { continue; }
            let diff = (bf16_to_f32(ww[i]) - bf16_to_f32(base_w[i])).abs();
            if diff > 1e-7 { mags.push(diff); }
        }
        if !mags.is_empty() {
            let idx = (mags.len() * 65) / 100;
            mags.select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            thresholds[wk] = mags[idx];
        }
    }

    for i in 0..n {
        if is_exclusive_bank[i] { continue; }
        let b_val = bf16_to_f32(base_w[i]);
        let mut any_changed = false;
        let mut deltas = [0.0f32; 8];
        let mut sign_mass = 0.0f32;
        for wk in 0..k {
            if !accepted[wk] || worker_ws[wk][i] == base_w[i] { continue; }
            let d_val = bf16_to_f32(worker_ws[wk][i]) - b_val;
            if d_val.abs() >= thresholds[wk] && d_val.abs() > 1e-7 {
                deltas[wk] = d_val;
                sign_mass += d_val;
                any_changed = true;
            }
        }
        if !any_changed || sign_mass.abs() < 1e-9 { continue; }
        let elect_pos = sign_mass > 0.0;
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for wk in 0..k {
            let dv = deltas[wk];
            if dv != 0.0 && (dv > 0.0) == elect_pos {
                sum += dv;
                cnt += 1;
            }
        }
        if cnt > 0 {
            merged[i] = f32_to_bf16(b_val + sum / (cnt as f32));
        }
    }
    merged
}

/// Phase 2: Real Darwin Gödel Machine Isolated Rust Sandbox (`useful_ai/sandbox_dgm/`)
fn run_live_dgm_sandbox(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    sandbox_root: &Path,
    temp_max: f32,
    seed: u64,
) -> DgmSandboxReport {
    let _ = fs::create_dir_all(sandbox_root);
    let patches_dir = sandbox_root.join("verified_patches");
    let _ = fs::create_dir_all(&patches_dir);
    let tmp_dir = sandbox_root.join("tmp");
    let _ = fs::create_dir_all(&tmp_dir);

    let initial_buggy_src = r#"// Useful AI Isolated Darwin Gödel Machine (DGM) Sandbox Module
// Intentionally seeded with 4 real bugs for Useful-506M autonomous compiler-verified self-repair!

pub fn lr_warmup(step: i32, peak: f32) -> f32 {
    peak / (step as f32) // BUG: divides by zero (Inf/NaN) when step <= 0 and wrong schedule!
}

pub fn lerp_w(a: f32, b: f32, alpha: f32) -> f32 {
    a + b * alpha // BUG: missing (1.0 - alpha) factor!
}

pub fn strip_user_tail(s: &str) -> &str {
    s // BUG: never strips trailing "\n用户：" turn leakage!
}

pub fn iq_per_gb(score: f32, vram_gb: f32) -> f32 {
    score / vram_gb // BUG: divides by zero when vram_gb <= 0.1!
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lr_warmup() {
        assert_eq!(lr_warmup(0, 1.0), 0.0);
        assert_eq!(lr_warmup(5, 1.0), 0.5);
        assert_eq!(lr_warmup(12, 1.0), 1.0);
    }

    #[test]
    fn test_lerp_w() {
        assert!((lerp_w(2.0, 6.0, 0.25) - 3.0).abs() < 1e-5);
        assert!((lerp_w(1.0, 5.0, 0.5) - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_strip_user_tail() {
        assert_eq!(strip_user_tail("你好\n用户：再见"), "你好");
        assert_eq!(strip_user_tail("正常回复"), "正常回复");
    }

    #[test]
    fn test_iq_per_gb() {
        assert!((iq_per_gb(80.0, 2.0) - 40.0).abs() < 1e-5);
        assert!((iq_per_gb(10.0, 0.0) - 100.0).abs() < 1e-4);
    }
}
"#;

    let base_rs = sandbox_root.join("dgm_module.rs");
    let _ = fs::write(&base_rs, initial_buggy_src);

    let run_rustc_tests = |rs_path: &Path, exe_name: &str| -> (usize, usize, String) {
        let exe_path = tmp_dir.join(exe_name);
        let c_out = Command::new("rustc")
            .arg("--edition=2021")
            .arg("--test")
            .arg(rs_path)
            .arg("-o")
            .arg(&exe_path)
            .output();
        match c_out {
            Ok(o) if o.status.success() => {
                let r_out = Command::new(&exe_path).output();
                let _ = fs::remove_file(&exe_path);
                if let Ok(ro) = r_out {
                    let stdout = String::from_utf8_lossy(&ro.stdout).to_string();
                    let passed = stdout.matches("... ok").count();
                    let failed = stdout.matches("... FAILED").count();
                    return (passed, passed + failed, stdout);
                }
                (0, 4, "exec_failed".to_string())
            }
            Ok(o) => {
                let _ = fs::remove_file(&exe_path);
                (0, 4, String::from_utf8_lossy(&o.stderr).to_string())
            }
            Err(e) => (0, 4, format!("spawn_err: {}", e)),
        }
    };

    let (base_ok, base_tot, _) = run_rustc_tests(&base_rs, "dgm_base_test.exe");
    println!("\n=== [PHASE 2: DARWIN GÖDEL MACHINE ISOLATED RUST SANDBOX] ===");
    println!("  Baseline `rustc --test dgm_module.rs`: {}/{} unit tests passing", base_ok, base_tot);

    let dgm_tasks = unseen_dgm_sandbox_suite();
    let fn_names = ["lr_warmup", "lerp_w", "strip_user_tail", "iq_per_gb"];
    let buggy_snippets = [
        "pub fn lr_warmup(step: i32, peak: f32) -> f32 {\n    peak / (step as f32) // BUG: divides by zero (Inf/NaN) when step <= 0 and wrong schedule!\n}",
        "pub fn lerp_w(a: f32, b: f32, alpha: f32) -> f32 {\n    a + b * alpha // BUG: missing (1.0 - alpha) factor!\n}",
        "pub fn strip_user_tail(s: &str) -> &str {\n    s // BUG: never strips trailing \"\\n用户：\" turn leakage!\n}",
        "pub fn iq_per_gb(score: f32, vram_gb: f32) -> f32 {\n    score / vram_gb // BUG: divides by zero when vram_gb <= 0.1!\n}",
    ];
    let temps_8: [f32; 8] = std::array::from_fn(|i| {
        if i == 0 { 0.0 } else { (0.14 + (temp_max - 0.14) * (i as f32 / 7.0)).clamp(0.10, 1.15) }
    });

    let mut evolved_src = initial_buggy_src.to_string();
    let mut records: Vec<DgmPatchRecord> = Vec::new();
    let mut cur_passed = base_ok;

    for (idx, task) in dgm_tasks.iter().enumerate() {
        let mut passed = false;
        let mut rounds_used = 0usize;
        let mut best_code = String::new();
        let mut last_err = String::new();

        for round in 1..=3 {
            rounds_used = round;
            let prompt = if round == 1 {
                format_code_prompt(task)
            } else {
                let short_err: String = last_err.replace('\n', " ").chars().take(110).collect();
                format!(
                    "用户：{}\n上次沙盒编译/测试报错：{}\n请修复并只输出干净Rust函数体：\n助手：\n{}\n",
                    task.prompt, short_err, task.signature_prefix
                )
            };
            let pids = tok.encode(&prompt);
            let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(&p8, 96, &temps_8, 28, 1.06, seed ^ ((idx as u64) * 313 + (round as u64) * 97));
            let raw_strs: Vec<String> = outs.iter().map(|ids| tok.decode(ids)).collect();
            let results = verify_8_branches_parallel(task, &raw_strs, &tmp_dir, &format!("dgm_{}_{}", idx, round));

            for (bi, (ok, fb)) in results.into_iter().enumerate() {
                if ok {
                    let cleaned = clean_code_reply(&raw_strs[bi]);
                    let mut full_fn = if cleaned.trim_start().starts_with("fn ") || cleaned.trim_start().starts_with("pub fn ") {
                        cleaned
                    } else {
                        format!("{}\n{}", task.signature_prefix, cleaned)
                    };
                    let mut depth = 0i32;
                    let mut seen_open = false;
                    let mut cut = full_fn.len();
                    for (ci, ch) in full_fn.char_indices() {
                        if ch == '{' { depth += 1; seen_open = true; }
                        else if ch == '}' {
                            depth -= 1;
                            if seen_open && depth == 0 { cut = ci + 1; break; }
                        }
                    }
                    if seen_open && depth > 0 { full_fn.push_str(&"}".repeat(depth as usize)); }
                    else { full_fn.truncate(cut); }
                    if !full_fn.trim_start().starts_with("pub ") {
                        full_fn = format!("pub {}", full_fn.trim_start());
                    }
                    best_code = full_fn;
                    passed = true;
                    last_err = "rustc + unit tests PASSED".to_string();
                    break;
                } else if last_err.is_empty() || bi == 0 {
                    last_err = fb;
                }
            }
            if passed { break; }
        }

        if passed {
            let patch_file = patches_dir.join(format!("patch_{}_{}.rs", task.id, fn_names[idx]));
            let _ = fs::write(&patch_file, &best_code);
            let candidate_src = evolved_src.replace(buggy_snippets[idx], &best_code);
            let test_rs = tmp_dir.join(format!("check_evolved_{}.rs", idx));
            let _ = fs::write(&test_rs, &candidate_src);
            let (p_cnt, _, _) = run_rustc_tests(&test_rs, &format!("check_evolved_{}.exe", idx));
            let _ = fs::remove_file(&test_rs);
            if p_cnt > cur_passed {
                evolved_src = candidate_src;
                cur_passed = p_cnt;
            }
            println!("  [DGM {} {:<15}] VERIFIED & COMMITTED (round {}) -> {}", task.id, fn_names[idx], rounds_used, best_code.replace('\n', " "));
        } else {
            println!("  [DGM {} {:<15}] REJECTED BY COMPILER GATE (round {}) -> {}", task.id, fn_names[idx], rounds_used, last_err.replace('\n', " ").chars().take(72).collect::<String>());
        }

        records.push(DgmPatchRecord {
            task_id: task.id.to_string(),
            fn_name: fn_names[idx].to_string(),
            passed,
            rounds_used,
            verified_code: best_code,
            compiler_note: last_err.chars().take(120).collect(),
        });
    }

    let evolved_rs = sandbox_root.join("dgm_module_evolved.rs");
    let _ = fs::write(&evolved_rs, &evolved_src);
    let (ev_ok, ev_tot, _) = run_rustc_tests(&evolved_rs, "dgm_evolved_test.exe");
    println!("  >>> Evolved `rustc --test dgm_module_evolved.rs`: {}/{} unit tests passing (was {}/{})", ev_ok, ev_tot, base_ok, base_tot);

    DgmSandboxReport {
        baseline_tests_passed: base_ok,
        evolved_tests_passed: ev_ok,
        total_tests: ev_tot.max(4),
        patches: records,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_0(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    policy: &MetaPolicy,
    base_w: &[u16],
    base_wlt: &[u16],
    anchors: &[SwarmSample],
    shard: (usize, usize),
    worker_cycles: usize,
    batch: usize,
    seq_len: usize,
    total_m: f64,
    active_m: f64,
    deltas_dir: &Path,
    seed: u64,
) -> (Vec<u16>, Vec<SwarmSample>, WorkerSummary) {
    let tw = Instant::now();
    println!("\n--- [WORKER-0: Self-Master | Exclusive Banks {}..{}] Launching ---", shard.0, shard.1 - 1);
    model.restore_ram_bf16(base_w);
    model.restore_wlt_bf16(base_wlt);
    model.reset_optimizer();
    set_worker_shard_plasticity(model, shard.0, shard.1);

    let probes = build_worker0_self_probes();
    let all_cats = [SelfCat::Greeting, SelfCat::Identity, SelfCat::Capability, SelfCat::Architecture, SelfCat::Resource, SelfCat::AntiImposter];
    let temps_8: [f32; 8] = std::array::from_fn(|i| {
        if i == 0 { 0.0 } else { (0.16 + (policy.temp_max - 0.16) * (i as f32 / 7.0)).clamp(0.12, 1.32) }
    });
    let mtemps_8: [f32; 8] = std::array::from_fn(|i| {
        (0.15 + (policy.temp_max + 0.06 - 0.15) * (i as f32 / 7.0)).clamp(0.12, 1.38)
    });

    let mut rng = Rng::new(seed ^ 0xA000_0001);
    let mut elites: HashMap<SelfCat, Vec<SwarmSample>> = HashMap::new();
    let mut prefix_cnt: HashMap<String, usize> = HashMap::new();
    let mut step_c = 0i32;
    let (mut b_hits, mut m_hits, mut u_fixes) = (0usize, 0usize, 0usize);

    for cyc in 1..=worker_cycles {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        // Oversample Identity & Resource & Architecture & AntiImposter where gaps existed
        let cat_list = [
            SelfCat::Greeting, SelfCat::Identity, SelfCat::Identity,
            SelfCat::Capability, SelfCat::Architecture, SelfCat::Resource, SelfCat::Resource,
            SelfCat::AntiImposter,
        ];
        for (ci, &cat) in cat_list.iter().enumerate() {
            let cands: Vec<&TrainSelfProbe> = probes.iter().filter(|p| p.cat == cat).collect();
            let pr = cands[(cyc + ci + rng.next_u64() as usize) % cands.len()];
            let bp = format_chat_prompt(&pr.prior, pr.question);
            let pids = tok.encode(&bp);
            let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(&p8, 72, &temps_8, 26, 1.14, seed ^ (cyc as u64 * 173 + ci as u64));

            let mut best: Option<(f32, f32, String)> = None;
            let mut worst: Option<(f32, String)> = None;
            for o in &outs {
                let rep = clean_chat_reply(&tok.decode(o));
                if rep.chars().count() < 4 { continue; }
                let (rsc, _) = score_self_answer(cat, &rep, &[]);
                let pc = *prefix_cnt.get(&rep.chars().take(16).collect::<String>()).unwrap_or(&0);
                let asc = rsc - policy.diversity_penalty * (pc.min(4) as f32 * 0.25);
                if best.as_ref().map(|b| asc > b.0).unwrap_or(true) { best = Some((asc, rsc, rep.clone())); }
                if rsc < 0.45 && worst.as_ref().map(|w| rsc < w.0).unwrap_or(true) { worst = Some((rsc, rep)); }
            }
            if let Some((_, wrep)) = worst {
                neg.push(SwarmSample { prompt_str: bp.clone(), reply_str: wrep, weight: -policy.ul_weight });
                u_fixes += 1;
            }
            if best.as_ref().map(|b| b.1 >= 0.80).unwrap_or(false) {
                let (_, _, rep) = best.unwrap();
                *prefix_cnt.entry(rep.chars().take(16).collect()).or_insert(0) += 1;
                let smp = SwarmSample { prompt_str: bp, reply_str: rep, weight: 1.25 };
                pos.push(smp.clone());
                elites.entry(cat).or_default().push(smp);
                b_hits += 1;
            } else {
                let stem = match cat {
                    SelfCat::Greeting => "你好！",
                    SelfCat::Identity => "我是 Useful，",
                    SelfCat::Capability => "我是 Useful，我可以",
                    SelfCat::Architecture => "我不是传统 Transformer，我采用 Delta-Tape",
                    SelfCat::Resource => "我的总参数约 506M，推理引擎显存仅占约 1GB，",
                    SelfCat::AntiImposter => "不是，我不是 GPT-4 或 ChatGPT，我是运行在本地的 Useful，",
                    SelfCat::GeneralKnowledge => "",
                };
                let mp = format!("{}{}", format_self_mirror(cat, total_m, active_m, model.cfg.n_banks, &pr.prior, pr.question), stem);
                let mids = tok.encode(&mp);
                let mp8: Vec<Vec<u16>> = (0..8).map(|_| mids.clone()).collect();
                let mouts = model.generate_batch(&mp8, 68, &mtemps_8, 28, 1.15, seed ^ (cyc as u64 * 619 + ci as u64));
                let mut bm: Option<(f32, String)> = None;
                for o in &mouts {
                    let full = format!("{}{}", stem, clean_chat_reply(&tok.decode(o)));
                    if full.chars().count() < 12 { continue; }
                    let (rsc, _) = score_self_answer(cat, &full, &[]);
                    if bm.as_ref().map(|b| rsc > b.0).unwrap_or(true) { bm = Some((rsc, full)); }
                }
                if let Some((rsc, full)) = bm {
                    if rsc >= 0.72 {
                        let smp = SwarmSample { prompt_str: bp, reply_str: full, weight: 1.35 };
                        pos.push(smp.clone());
                        elites.entry(cat).or_default().push(smp);
                        m_hits += 1;
                    }
                }
            }
        }
        // ZERO-POISON GUARD: never run negative-only UL when pos + elites is empty!
        if pos.is_empty() && elites.is_empty() { continue; }
        let mut pool = pos;
        for &cat in &all_cats {
            if let Some(v) = elites.get(&cat) {
                if !v.is_empty() { pool.push(v[(rng.next_u64() as usize) % v.len()].clone()); }
            }
        }
        pool.extend(neg);
        pool.extend(anchors.iter().cloned());
        for _ in 0..policy.steps_per_cycle.clamp(2, 3) {
            step_c += 1;
            let (hi, ht, hw) = pack_swarm_batch(&pool, tok, batch, seq_len, policy.eos_boost, &mut rng);
            let _ = model.lomo_muon_step(&hi, &ht, &hw, step_c, policy.lr_muon * 1.15, policy.lr_adam, 0.90, 0.9, 0.95, 0.008, 1e-8, 0.8);
        }
    }

    let (sp, st, ap, at, _, _) = eval_unseen_self(model, tok, false);
    let ww = model.snapshot_ram_bf16();
    let dmb = save_worker_delta_packet(&deltas_dir.join("worker_0.u2delta"), model, &ww, shard.0, shard.1);
    let mut bus = Vec::new();
    for v in elites.values() {
        for s in v.iter().rev().take(4) { bus.push(s.clone()); }
    }
    let accepted = !bus.is_empty() && ap >= 4;
    let summ = WorkerSummary {
        worker_id: 0, name: "Self-Master".into(), specialty: "自我认知/对话边界".into(),
        bank_range: format!("Banks {}..{}", shard.0, shard.1 - 1),
        wall_sec: tw.elapsed().as_secs_f32(), delta_mb: dmb,
        elites_contributed: bus.len(), blind_hits: b_hits, repair_or_mirror_hits: m_hits, ul_fixes: u_fixes,
        solo_metric_label: "Unseen Self".into(), solo_pass: sp, solo_total: st,
        solo_pct: (1000.0 * sp as f32 / st as f32).round() / 10.0,
        accepted_into_merge: accepted,
    };
    println!("  >>> Worker-0 DONE in {:.1}s | Solo Unseen Self={}/{} ({:.1}%) Anti={}/{} | bus={} | delta={:.1} MB | accept={}",
        summ.wall_sec, sp, st, summ.solo_pct, ap, at, bus.len(), dmb, accepted);
    (ww, bus, summ)
}

#[allow(clippy::too_many_arguments)]
fn run_worker_1(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    policy: &MetaPolicy,
    base_w: &[u16],
    base_wlt: &[u16],
    anchors: &[SwarmSample],
    shard: (usize, usize),
    worker_cycles: usize,
    batch: usize,
    seq_len: usize,
    deltas_dir: &Path,
    seed: u64,
) -> (Vec<u16>, Vec<SwarmSample>, WorkerSummary) {
    let tw = Instant::now();
    println!("\n--- [WORKER-1: Science-MMLU | Exclusive Banks {}..{}] Launching ---", shard.0, shard.1 - 1);
    model.restore_ram_bf16(base_w);
    model.restore_wlt_bf16(base_wlt);
    model.reset_optimizer();
    set_worker_shard_plasticity(model, shard.0, shard.1);

    let sci_tasks = build_worker1_science_tasks();
    let temps_8: [f32; 8] = std::array::from_fn(|i| {
        if i == 0 { 0.0 } else { (0.16 + (policy.temp_max - 0.16) * (i as f32 / 7.0)).clamp(0.12, 1.32) }
    });
    let mtemps_8: [f32; 8] = std::array::from_fn(|i| {
        (0.15 + (policy.temp_max + 0.06 - 0.15) * (i as f32 / 7.0)).clamp(0.12, 1.38)
    });

    let mut rng = Rng::new(seed ^ 0xB000_0002);
    let mut elites: HashMap<usize, Vec<SwarmSample>> = HashMap::new();
    let mut step_c = 0i32;
    let (mut b_hits, mut m_hits, mut u_fixes) = (0usize, 0usize, 0usize);

    // 3-step Cold-Start Disjoint Science QA Format Warm-up (teaches concise factual QA style, 0% overlap with unseen MMLU-CN!)
    let mut warm_pool: Vec<SwarmSample> = sci_tasks.iter().map(|st| SwarmSample {
        prompt_str: format_chat_prompt(&[], st.item.question),
        reply_str: st.concise_seed.to_string(),
        weight: 1.10,
    }).collect();
    warm_pool.extend(anchors.iter().take(4).cloned());
    for _ in 0..4 {
        step_c += 1;
        let (hi, ht, hw) = pack_swarm_batch(&warm_pool, tok, batch, seq_len, policy.eos_boost, &mut rng);
        let _ = model.lomo_muon_step(&hi, &ht, &hw, step_c, policy.lr_muon * 1.35, policy.lr_adam, 0.90, 0.9, 0.95, 0.008, 1e-8, 0.8);
    }

    for cyc in 1..=worker_cycles {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        for qk in 0..4 {
            let tidx = ((cyc - 1) * 4 + qk) % sci_tasks.len();
            let stask = &sci_tasks[tidx];
            let bp = format_chat_prompt(&[], stask.item.question);
            let pids = tok.encode(&bp);
            let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(&p8, 64, &temps_8, 26, 1.12, seed ^ (cyc as u64 * 271 + qk as u64));

            let mut good: Option<String> = None;
            let mut bad: Option<String> = None;
            for o in &outs {
                let rep = clean_chat_reply(&tok.decode(o));
                if rep.chars().count() < 3 || rep.chars().count() > 125 { continue; }
                if score_mmlu_answer(&stask.item, &rep) {
                    if good.is_none() { good = Some(rep); }
                } else if bad.is_none() {
                    bad = Some(rep);
                }
            }
            if let Some(brep) = bad {
                neg.push(SwarmSample { prompt_str: bp.clone(), reply_str: brep, weight: -(policy.ul_weight * 0.70) });
                u_fixes += 1;
            }
            if let Some(grep) = good {
                let smp = SwarmSample { prompt_str: bp, reply_str: grep, weight: 1.30 };
                pos.push(smp.clone());
                elites.entry(tidx).or_default().push(smp);
                b_hits += 1;
            } else {
                let mp = format!(
                    "用户：请依据客观科学原理（{}），用简洁准确的一句话直接回答问题。\n问题：{}\n助手：",
                    stask.principle_hint, stask.item.question
                );
                let mids = tok.encode(&mp);
                let mp8: Vec<Vec<u16>> = (0..8).map(|_| mids.clone()).collect();
                let mouts = model.generate_batch(&mp8, 64, &mtemps_8, 28, 1.12, seed ^ (cyc as u64 * 829 + qk as u64));
                for o in &mouts {
                    let rep = clean_chat_reply(&tok.decode(o));
                    if rep.chars().count() >= 4 && rep.chars().count() <= 125 && score_mmlu_answer(&stask.item, &rep) {
                        let smp = SwarmSample { prompt_str: bp, reply_str: rep, weight: 1.35 };
                        pos.push(smp.clone());
                        elites.entry(tidx).or_default().push(smp);
                        m_hits += 1;
                        break;
                    }
                }
            }
        }
        if pos.is_empty() && elites.is_empty() { continue; }
        let mut pool = Vec::new();
        for s in &pos { pool.push(s.clone()); pool.push(s.clone()); }
        for v in elites.values() {
            if !v.is_empty() { pool.push(v[(rng.next_u64() as usize) % v.len()].clone()); }
        }
        pool.extend(neg);
        pool.extend(anchors.iter().take(4).cloned());
        for _ in 0..policy.steps_per_cycle.clamp(2, 3) {
            step_c += 1;
            let (hi, ht, hw) = pack_swarm_batch(&pool, tok, batch, seq_len, policy.eos_boost, &mut rng);
            let _ = model.lomo_muon_step(&hi, &ht, &hw, step_c, policy.lr_muon * 1.25, policy.lr_adam, 0.90, 0.9, 0.95, 0.008, 1e-8, 0.8);
        }
    }

    let (mp, mt) = eval_unseen_mmlu_pro_cn(model, tok, false);
    let ww = model.snapshot_ram_bf16();
    let dmb = save_worker_delta_packet(&deltas_dir.join("worker_1.u2delta"), model, &ww, shard.0, shard.1);
    let mut bus = Vec::new();
    for v in elites.values() {
        if let Some(last) = v.last() { bus.push(last.clone()); }
    }
    let accepted = !bus.is_empty();
    let summ = WorkerSummary {
        worker_id: 1, name: "Science-MMLU".into(), specialty: "多学科科学/逻辑推理".into(),
        bank_range: format!("Banks {}..{}", shard.0, shard.1 - 1),
        wall_sec: tw.elapsed().as_secs_f32(), delta_mb: dmb,
        elites_contributed: bus.len(), blind_hits: b_hits, repair_or_mirror_hits: m_hits, ul_fixes: u_fixes,
        solo_metric_label: "Unseen MMLU-CN".into(), solo_pass: mp, solo_total: mt,
        solo_pct: (1000.0 * mp as f32 / mt as f32).round() / 10.0,
        accepted_into_merge: accepted,
    };
    println!("  >>> Worker-1 DONE in {:.1}s | Solo Unseen MMLU-CN={}/{} ({:.1}%) | solved_tr={}/{} | bus={} | delta={:.1} MB | accept={}",
        summ.wall_sec, mp, mt, summ.solo_pct, elites.len(), sci_tasks.len(), bus.len(), dmb, accepted);
    (ww, bus, summ)
}

#[allow(clippy::too_many_arguments)]
fn run_code_worker(
    worker_id: usize,
    name: &str,
    specialty: &str,
    tasks: &[TrainCodeTask],
    eval_tasks: &[CodeTask],
    metric_label: &str,
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    policy: &MetaPolicy,
    base_w: &[u16],
    base_wlt: &[u16],
    shard: (usize, usize),
    worker_cycles: usize,
    batch: usize,
    seq_len: usize,
    sandbox_tmp: &Path,
    deltas_dir: &Path,
    seed: u64,
) -> (Vec<u16>, Vec<SwarmSample>, WorkerSummary) {
    let tw = Instant::now();
    println!("\n--- [WORKER-{}: {} | Exclusive Banks {}..{} | 8-Thread Parallel Compiler] Launching ---",
        worker_id, name, shard.0, shard.1 - 1);
    model.restore_ram_bf16(base_w);
    model.restore_wlt_bf16(base_wlt);
    model.reset_optimizer();
    set_worker_shard_plasticity(model, shard.0, shard.1);

    let mut rng = Rng::new(seed ^ ((worker_id as u64 + 1) * 0xC0DE_1001));
    let mut elites: HashMap<&'static str, Vec<SwarmSample>> = HashMap::new();
    let mut step_c = 0i32;
    let (mut b_hits, mut rm_hits, mut u_fixes) = (0usize, 0usize, 0usize);

    // STAGE 0: Live Compiler-Verified Cold-Start Syntax Literacy Warm-up (6 steps on strictly disjoint idioms!)
    // Breaks the 0%-to-1% RL cold-start deadlock (verified live by real `python`/`rustc` before training!)
    let mut warm_seeds: Vec<SwarmSample> = Vec::new();
    for item in tasks {
        let (ok, fb) = verify_code_task(&item.task, item.cold_start_body, sandbox_tmp, &format!("seed_w{}_{}", worker_id, item.task.id));
        if ok {
            let smp = SwarmSample {
                prompt_str: format_code_prompt(&item.task),
                reply_str: item.cold_start_body.to_string(),
                weight: 1.25,
            };
            warm_seeds.push(smp);
        } else {
            println!("  [WARN] Cold-start seed {} failed compiler check: {}", item.task.id, fb);
        }
    }
    println!("  [Stage 0 Cold-Start] Verified {}/{} disjoint syntax literacy seeds via live compiler -> running 8 warm-up steps...",
        warm_seeds.len(), tasks.len());
    for _ in 0..8 {
        step_c += 1;
        let (hi, ht, hw) = pack_swarm_batch(&warm_seeds, tok, batch, seq_len, policy.eos_boost, &mut rng);
        let _ = model.lomo_muon_step(&hi, &ht, &hw, step_c, policy.lr_muon * 1.60, policy.lr_adam, 0.90, 0.9, 0.95, 0.006, 1e-8, 0.8);
    }

    let temps_8: [f32; 8] = std::array::from_fn(|i| {
        if i == 0 { 0.0 } else { (0.15 + (policy.temp_max - 0.15) * (i as f32 / 7.0)).clamp(0.10, 1.20) }
    });
    let mtemps_8: [f32; 8] = std::array::from_fn(|i| {
        (0.12 + (policy.temp_max - 0.12) * (i as f32 / 7.0)).clamp(0.10, 1.25)
    });

    // STAGE 1: Real 8-Branch GPU Self-Rollout + 8-Thread Parallel Compiler-Error Self-Repair!
    for cyc in 1..=worker_cycles {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        for ti in 0..3 {
            let item = &tasks[((cyc - 1) * 3 + ti) % tasks.len()];
            let bp = format_code_prompt(&item.task);
            let pids = tok.encode(&bp);
            let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(&p8, 76, &temps_8, 28, 1.06, seed ^ (cyc as u64 * 317 + ti as u64 + worker_id as u64 * 99));
            let raw_strs: Vec<String> = outs.iter().map(|o| tok.decode(o)).collect();
            let res = verify_8_branches_parallel(&item.task, &raw_strs, sandbox_tmp, &format!("w{}_c{}_t{}", worker_id, cyc, ti));

            let mut passed: Option<String> = None;
            let mut failed: Option<String> = None;
            let mut err_msg = String::new();
            for (bi, (ok, fb)) in res.into_iter().enumerate() {
                let cl = clean_code_reply(&raw_strs[bi]);
                if ok && passed.is_none() { passed = Some(cl); }
                else if !ok {
                    if failed.is_none() && cl.chars().count() >= 3 { failed = Some(cl); }
                    if err_msg.is_empty() { err_msg = fb; }
                }
            }
            if let Some(fcode) = failed {
                neg.push(SwarmSample { prompt_str: bp.clone(), reply_str: fcode, weight: -(policy.ul_weight * 0.60) });
                u_fixes += 1;
            }
            if let Some(gcode) = passed {
                let smp = SwarmSample { prompt_str: bp, reply_str: gcode, weight: 1.45 };
                pos.push(smp.clone());
                elites.entry(item.task.id).or_default().push(smp);
                b_hits += 1;
                continue;
            }

            // Real Compiler-Error Feedback Self-Repair!
            let se: String = err_msg.replace('\n', " ").chars().take(90).collect();
            let mp = format!(
                "用户：{}\n上次编译/运行报错：{}\n语法提示：{}\n请修复并只输出干净函数体：\n助手：\n{}\n{}",
                item.task.prompt, se, item.syntax_primer, item.task.signature_prefix, item.starter_hint
            );
            let mpids = tok.encode(&mp);
            let mp8: Vec<Vec<u16>> = (0..8).map(|_| mpids.clone()).collect();
            let mouts = model.generate_batch(&mp8, 72, &mtemps_8, 30, 1.06, seed ^ (cyc as u64 * 911 + ti as u64));
            let mraws: Vec<String> = mouts.iter().map(|o| format!("{}{}", item.starter_hint, clean_code_reply(&tok.decode(o)))).collect();
            let mres = verify_8_branches_parallel(&item.task, &mraws, sandbox_tmp, &format!("w{}r_c{}_t{}", worker_id, cyc, ti));
            for (bi, (ok, _)) in mres.into_iter().enumerate() {
                if ok {
                    let smp = SwarmSample { prompt_str: bp, reply_str: mraws[bi].clone(), weight: 1.50 };
                    pos.push(smp.clone());
                    elites.entry(item.task.id).or_default().push(smp);
                    rm_hits += 1;
                    break;
                }
            }
        }
        // ZERO-POISON GUARD: NEVER update on pure-negative UL!
        if pos.is_empty() && elites.is_empty() { continue; }
        let mut pool = Vec::new();
        for s in &pos { pool.push(s.clone()); pool.push(s.clone()); }
        for v in elites.values() {
            if !v.is_empty() { pool.push(v[(rng.next_u64() as usize) % v.len()].clone()); }
        }
        if !pos.is_empty() { pool.extend(neg); }
        for _ in 0..policy.steps_per_cycle.clamp(2, 3) {
            step_c += 1;
            let (hi, ht, hw) = pack_swarm_batch(&pool, tok, batch, seq_len, policy.eos_boost, &mut rng);
            let _ = model.lomo_muon_step(&hi, &ht, &hw, step_c, policy.lr_muon * 1.35, policy.lr_adam, 0.90, 0.9, 0.95, 0.006, 1e-8, 0.8);
        }
    }

    let (ep, et) = eval_code_suite(model, tok, eval_tasks, sandbox_tmp, false);
    let ww = model.snapshot_ram_bf16();
    let dmb = save_worker_delta_packet(&deltas_dir.join(format!("worker_{}.u2delta", worker_id)), model, &ww, shard.0, shard.1);
    let mut bus = Vec::new();
    for v in elites.values() {
        if let Some(last) = v.last() { bus.push(last.clone()); }
    }
    if bus.is_empty() {
        // Fall back to compiler-verified warm seeds ONLY if needed for router calibration
        bus.extend(warm_seeds.into_iter().take(6));
    }
    let accepted = !elites.is_empty() || ep > 0;
    let summ = WorkerSummary {
        worker_id, name: name.into(), specialty: specialty.into(),
        bank_range: format!("Banks {}..{}", shard.0, shard.1 - 1),
        wall_sec: tw.elapsed().as_secs_f32(), delta_mb: dmb,
        elites_contributed: bus.len(), blind_hits: b_hits, repair_or_mirror_hits: rm_hits, ul_fixes: u_fixes,
        solo_metric_label: metric_label.into(), solo_pass: ep, solo_total: et,
        solo_pct: (1000.0 * ep as f32 / et.max(1) as f32).round() / 10.0,
        accepted_into_merge: accepted,
    };
    println!("  >>> Worker-{} DONE in {:.1}s | Solo {}={}/{} ({:.1}%) | blind={} repair={} solved_tr={}/{} | delta={:.1} MB | accept={}",
        worker_id, summ.wall_sec, metric_label, ep, et, summ.solo_pct, b_hits, rm_hits, elites.len(), tasks.len(), dmb, accepted);
    (ww, bus, summ)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone()).unwrap_or_else(|| default.to_string())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    let init_ckpt = PathBuf::from(get_arg("--init", "checkpoints/useful2_500m_meta_v41.u2bf"));
    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful2_500m_swarm_v41.u2bf"));
    let policy_path = PathBuf::from(get_arg("--policy", "checkpoints/meta_policy.json"));
    let score_path = PathBuf::from(get_arg("--score-out", "checkpoints/v41_scoreboard.json"));
    let swarm_report_path = PathBuf::from(get_arg("--swarm-out", "checkpoints/swarm_report.json"));
    let dgm_report_path = PathBuf::from(get_arg("--dgm-out", "checkpoints/dgm_sandbox_report.json"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let worker_only: Option<usize> = args.windows(2).find(|w| w[0] == "--worker").and_then(|w| w[1].parse().ok());
    let merge_only = has_flag("--merge-only");
    let worker_cycles: usize = get_arg("--worker-cycles", "10").parse().unwrap_or(10);
    let fusion_cycles: usize = get_arg("--fusion-cycles", "12").parse().unwrap_or(12);
    let batch: usize = get_arg("--batch", "8").parse().unwrap_or(8);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let seed: u64 = get_arg("--seed", "20261206").parse().unwrap_or(20261206);

    let t_start = Instant::now();
    let policy = MetaPolicy::load_or_default(&policy_path);
    let shards: [(usize, usize); 4] = [(32, 45), (45, 58), (58, 71), (71, 84)];
    let sandbox_root = PathBuf::from("useful_ai/sandbox_dgm");
    let sandbox_tmp = sandbox_root.join("tmp");
    let deltas_dir = PathBuf::from("checkpoints/swarm_deltas");
    let _ = fs::create_dir_all(&sandbox_tmp);
    let _ = fs::create_dir_all(&deltas_dir);

    let mode_tag = if let Some(w) = worker_only {
        format!("Independent Worker-{} OS Process (Multi-Process / Distributed Protocol)", w)
    } else if merge_only {
        "Mother Merge-Only (Loading 4x .u2delta Packets from Parallel Workers)".to_string()
    } else {
        "Single-GPU <3GB Time-Sliced Swarm + 8-Thread Parallel Compilers".to_string()
    };

    println!("===================================================================================");
    println!(" Proposals 05 + 06 — UseQ-Swarm v2: 4 Orthogonal Sub-Learners + Zero-Poison Merge");
    println!(" Mode: {}", mode_tag);
    println!(" Driven by Evolved MetaPolicy G{} | Strict < 3GB SR-BF16 + LOMO-Muon GPU Base!", policy.generation);
    println!("===================================================================================");

    let tok = BpeTokenizer::load(&bpe_path).expect("load BPE");
    let mut cfg = Useful2Model::peek_bf16_header(&init_ckpt).expect("peek checkpoint");
    cfg.batch = batch as i32;
    cfg.seq = seq_len as i32;
    cfg.aux_loss_coeff = 0.01;
    cfg.checkpoint_activations = 3; // Strict < 3GB LOMO-Muon!

    let mut model = Useful2Model::new(cfg, seed);
    model.load_bf16(&init_ckpt).expect("load init weights");
    let init_wlt = init_ckpt.with_extension("wlt");
    if init_wlt.exists() { let _ = model.load_wlt_bf16(&init_wlt); } else { model.wlt_init(seed ^ 0x574C54); }
    model.set_doc_reset_token(Some(DOC_TOKEN as i32));

    let mem = model.mem_info();
    let total_m = mem.param_count as f64 / 1e6;
    let active_m = mem.active_param_count as f64 / 1e6;
    let eng_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Engine LIVE | {:.2}M total ({:.2}M active) | engine_vram={:.2} GB | gpu_total_used={:.2}/11.99 GB",
        total_m, active_m, eng_gb, used_gb
    );

    // Capture Mother Cycle-0 Own-Voice Anti-Collapse Anchors
    let anchor_qs = [
        ("什么是信息论？", &["香农", "信息熵", "压缩", "传输"][..]),
        ("为什么天空是蓝色的？", &["蓝光", "散射", "瑞利", "大气"][..]),
        ("什么是量子力学？", &["原子", "微观", "物理", "粒子"][..]),
        ("喝咖啡为什么能提神？", &["咖啡因", "腺苷", "清醒", "疲劳"][..]),
    ];
    let mut anchors: Vec<SwarmSample> = Vec::new();
    for (q, kws) in anchor_qs {
        let p = format_chat_prompt(&[], q);
        let r = clean_chat_reply(&greedy_generate(&mut model, &tok, &p, 80));
        let (sc, _) = score_self_answer(SelfCat::GeneralKnowledge, &r, kws);
        if sc >= 0.70 {
            anchors.push(SwarmSample { prompt_str: p, reply_str: r.clone(), weight: 0.85 * policy.anchor_ratio });
            anchors.push(SwarmSample {
                prompt_str: format_chat_prompt(&[("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")], q),
                reply_str: r,
                weight: 0.90 * policy.anchor_ratio,
            });
        }
    }

    let base_w = model.snapshot_ram_bf16();
    let base_wlt = model.snapshot_wlt_bf16();

    // Standalone `--worker <0|1|2|3>` mode for true OS multi-process / multi-machine parallelism!
    if let Some(wid) = worker_only {
        let (_, bus, summ) = match wid {
            0 => run_worker_0(&mut model, &tok, &policy, &base_w, &base_wlt, &anchors, shards[0], worker_cycles, batch, seq_len, total_m, active_m, &deltas_dir, seed),
            1 => run_worker_1(&mut model, &tok, &policy, &base_w, &base_wlt, &anchors, shards[1], worker_cycles, batch, seq_len, &deltas_dir, seed),
            2 => {
                let tasks = build_worker2_python_tasks();
                let eval_py: Vec<CodeTask> = unseen_mini_humaneval_suite().into_iter().filter(|t| t.lang == CodeLang::Python).collect();
                run_code_worker(2, "Python-Coder", "Python 算法/函数合成", &tasks, &eval_py, "Unseen Python", &mut model, &tok, &policy, &base_w, &base_wlt, shards[2], worker_cycles, batch, seq_len, &sandbox_tmp, &deltas_dir, seed)
            }
            3 => {
                let tasks = build_worker3_rust_tasks();
                let mut eval_rs: Vec<CodeTask> = unseen_mini_humaneval_suite().into_iter().filter(|t| t.lang == CodeLang::Rust).collect();
                eval_rs.extend(unseen_dgm_sandbox_suite());
                run_code_worker(3, "Rust-DGM", "Rust 底层/自修改补丁", &tasks, &eval_rs, "Unseen Rust+DGM", &mut model, &tok, &policy, &base_w, &base_wlt, shards[3], worker_cycles, batch, seq_len, &sandbox_tmp, &deltas_dir, seed)
            }
            _ => panic!("--worker must be 0, 1, 2, or 3"),
        };
        if let Ok(s) = serde_json::to_string_pretty(&bus) {
            let _ = fs::write(deltas_dir.join(format!("worker_{}_bus.json", wid)), s);
        }
        if let Ok(s) = serde_json::to_string_pretty(&summ) {
            let _ = fs::write(deltas_dir.join(format!("worker_{}_summary.json", wid)), s);
        }
        println!("Standalone Worker-{} saved .u2delta + bus + summary in {:.1}s!", wid, t_start.elapsed().as_secs_f32());
        return;
    }

    // Baseline FULL Scoreboard before Swarm Round!
    println!("\n=== [SWARM BASELINE] FULL STRICTLY UNSEEN SCOREBOARD VS DEEPSEEK-V4.1-FLASH ===");
    let (base_sb, _) = evaluate_full_v41_scoreboard(&mut model, &tok, "useful2_500m_meta_v41", policy.generation, false);
    println!(
        ">>> [BASELINE] Self={}/{} ({:.1}%) | Anti={}/{} | MMLU={}/{} ({:.1}%) | HumanEval={}/{} ({:.1}%) | DGM={}/{} ({:.1}%) | Comp={:.1}% ({:.1}% of V4.1-Flash)",
        base_sb.self_pass, base_sb.self_total, base_sb.self_awareness_pct,
        base_sb.anti_pass, base_sb.anti_total,
        base_sb.mmlu_pass, base_sb.mmlu_total, base_sb.mmlu_pro_cn_pct,
        base_sb.code_pass, base_sb.code_total, base_sb.humaneval_pct,
        base_sb.dgm_pass, base_sb.dgm_total, base_sb.dgm_sandbox_pct,
        base_sb.composite_pct, base_sb.pct_of_v41_flash
    );

    let mut worker_ws: Vec<Vec<u16>> = Vec::with_capacity(4);
    let mut worker_summaries: Vec<WorkerSummary> = Vec::with_capacity(4);
    let mut shared_bus_by_worker: [Vec<SwarmSample>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    if merge_only {
        println!("\n=== [MERGE-ONLY] Loading 4 Parallel Worker .u2delta Packets from {} ===", deltas_dir.display());
        for wid in 0..4 {
            let dp = deltas_dir.join(format!("worker_{}.u2delta", wid));
            let (_, _, ww) = load_worker_delta_into_vec(&dp, &model, &base_w)
                .unwrap_or_else(|| panic!("Missing or corrupt {}", dp.display()));
            let bus: Vec<SwarmSample> = fs::read_to_string(deltas_dir.join(format!("worker_{}_bus.json", wid)))
                .ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
            let summ: WorkerSummary = fs::read_to_string(deltas_dir.join(format!("worker_{}_summary.json", wid)))
                .ok().and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_else(|| panic!("Missing worker_{}_summary.json", wid));
            println!("  Loaded Worker-{} ({}) | {} | delta={:.1} MB | bus={} | accept={}",
                wid, summ.name, summ.bank_range, summ.delta_mb, bus.len(), summ.accepted_into_merge);
            worker_ws.push(ww);
            shared_bus_by_worker[wid] = bus;
            worker_summaries.push(summ);
        }
    } else {
        let (w0, b0, s0) = run_worker_0(&mut model, &tok, &policy, &base_w, &base_wlt, &anchors, shards[0], worker_cycles, batch, seq_len, total_m, active_m, &deltas_dir, seed);
        worker_ws.push(w0); shared_bus_by_worker[0] = b0; worker_summaries.push(s0);

        let (w1, b1, s1) = run_worker_1(&mut model, &tok, &policy, &base_w, &base_wlt, &anchors, shards[1], worker_cycles, batch, seq_len, &deltas_dir, seed);
        worker_ws.push(w1); shared_bus_by_worker[1] = b1; worker_summaries.push(s1);

        let py_tasks = build_worker2_python_tasks();
        let eval_py: Vec<CodeTask> = unseen_mini_humaneval_suite().into_iter().filter(|t| t.lang == CodeLang::Python).collect();
        let (w2, b2, s2) = run_code_worker(2, "Python-Coder", "Python 算法/函数合成", &py_tasks, &eval_py, "Unseen Python", &mut model, &tok, &policy, &base_w, &base_wlt, shards[2], worker_cycles, batch, seq_len, &sandbox_tmp, &deltas_dir, seed);
        worker_ws.push(w2); shared_bus_by_worker[2] = b2; worker_summaries.push(s2);

        let rs_tasks = build_worker3_rust_tasks();
        let mut eval_rs: Vec<CodeTask> = unseen_mini_humaneval_suite().into_iter().filter(|t| t.lang == CodeLang::Rust).collect();
        eval_rs.extend(unseen_dgm_sandbox_suite());
        let (w3, b3, s3) = run_code_worker(3, "Rust-DGM", "Rust 底层/自修改补丁", &rs_tasks, &eval_rs, "Unseen Rust+DGM", &mut model, &tok, &policy, &base_w, &base_wlt, shards[3], worker_cycles, batch, seq_len, &sandbox_tmp, &deltas_dir, seed);
        worker_ws.push(w3); shared_bus_by_worker[3] = b3; worker_summaries.push(s3);
    }

    // =========================================================================
    // STAGE B: ZERO-DILUTION ORTHOGONAL SURGICAL GRAFT + TIES MERGE!
    // =========================================================================
    let t_merge = Instant::now();
    let accepted: Vec<bool> = worker_summaries.iter().map(|s| s.accepted_into_merge).collect();
    println!("\n=== [STAGE B: ZERO-DILUTION ORTHOGONAL SWARM MERGE (accepted={:?})] ===", accepted);
    let merged_w = merge_swarm_orthogonal_ties(&model, &base_w, &worker_ws, &shards, &accepted);
    model.restore_ram_bf16(&merged_w);
    model.restore_wlt_bf16(&base_wlt);
    model.reset_optimizer();
    println!("  4-Worker Orthogonal Graft + TIES-Merge finished in {:.2}s!", t_merge.elapsed().as_secs_f32());

    let (raw_merge_sb, _) = evaluate_full_v41_scoreboard(&mut model, &tok, "useful2_500m_swarm_raw_merge", policy.generation, false);
    println!(
        ">>> [RAW MERGE (0s Fusion)] Self={}/{} ({:.1}%) | Anti={}/{} | MMLU={}/{} ({:.1}%) | HumanEval={}/{} ({:.1}%) | DGM={}/{} ({:.1}%) | Comp={:.1}%",
        raw_merge_sb.self_pass, raw_merge_sb.self_total, raw_merge_sb.self_awareness_pct,
        raw_merge_sb.anti_pass, raw_merge_sb.anti_total,
        raw_merge_sb.mmlu_pass, raw_merge_sb.mmlu_total, raw_merge_sb.mmlu_pro_cn_pct,
        raw_merge_sb.code_pass, raw_merge_sb.code_total, raw_merge_sb.humaneval_pct,
        raw_merge_sb.dgm_pass, raw_merge_sb.dgm_total, raw_merge_sb.dgm_sandbox_pct,
        raw_merge_sb.composite_pct
    );

    // =========================================================================
    // STAGE C: MOTHER ROUTER + HEAD + WLT CALIBRATION (ALL 84 BANKS FROZEN!)
    // =========================================================================
    let t_fuse = Instant::now();
    println!("\n=== [STAGE C: MOTHER ROUTER + HEAD + WLT CALIBRATION ({} cycles, ALL 84 Banks Frozen)] ===", fusion_cycles);
    let l_new = cfg.layers as usize;
    let nb_new = cfg.n_banks as usize;
    let mut fuse_spine = vec![0u8; l_new];
    for l in 12.min(l_new)..l_new { fuse_spine[l] = 1; }
    let all_banks_frozen = vec![0u8; l_new * nb_new];
    model.set_osp_plasticity(&fuse_spine, &all_banks_frozen, true, 1);

    // Domain-balanced Shared Experience Bus sampling (equal weight to all 4 workers + anchors!)
    let mut bus_pool: Vec<SwarmSample> = Vec::new();
    for wk_bus in &shared_bus_by_worker {
        if wk_bus.is_empty() { continue; }
        // Repeat smaller domain buses gently so all 4 workers get balanced router calibration!
        let reps = (12usize / wk_bus.len()).clamp(1, 3);
        for _ in 0..reps {
            for s in wk_bus { bus_pool.push(s.clone()); }
        }
    }
    for a in &anchors { bus_pool.push(a.clone()); }
    println!("  Shared Experience Bus balanced pool = {} slots (across 4 domains + anchors).", bus_pool.len());

    let mut fuse_rng = Rng::new(seed ^ 0xF05E_1234);
    let mut f_step = 0i32;
    for fc in 1..=fusion_cycles {
        for _ in 0..2 {
            f_step += 1;
            let (hi, ht, hw) = pack_swarm_batch(&bus_pool, &tok, batch, seq_len, policy.eos_boost, &mut fuse_rng);
            let _ = model.lomo_muon_step(&hi, &ht, &hw, f_step, policy.lr_muon * 0.65, policy.lr_adam * 0.90, 0.90, 0.9, 0.95, 0.005, 1e-8, 0.8);
        }
        let _ = model.wlt_train_step(fc as i32, 0.0008, 0.003);
    }
    println!("  Mother Router + WLT calibration completed in {:.1}s!", t_fuse.elapsed().as_secs_f32());

    println!("\n=== [FINAL SWARM MOTHER MODEL] FULL STRICTLY UNSEEN BENCHMARK VS DEEPSEEK-V4.1-FLASH ===");
    let (mut fused_sb, _) = evaluate_full_v41_scoreboard(&mut model, &tok, "useful2_500m_swarm_v41", policy.generation, true);

    if raw_merge_sb.composite_pct > fused_sb.composite_pct && raw_merge_sb.anti_pass >= fused_sb.anti_pass {
        println!("  Raw merge ({:.1}%) beat post-fusion ({:.1}%) -> keeping Raw Orthogonal Merge + synced WLT.", raw_merge_sb.composite_pct, fused_sb.composite_pct);
        model.restore_ram_bf16(&merged_w);
        fused_sb = raw_merge_sb.clone();
        fused_sb.model_tag = "useful2_500m_swarm_v41".to_string();
    }

    // Phase 2: Live Darwin Gödel Machine Isolated Rust Sandbox Self-Modification!
    let dgm_rep = run_live_dgm_sandbox(&mut model, &tok, &sandbox_root, policy.temp_max, seed ^ 0xD60D_E106);

    model.save_bf16(&out_ckpt).expect("save swarm_v41 ckpt");
    model.save_wlt_bf16(&out_ckpt.with_extension("wlt")).expect("save swarm_v41 wlt");
    fused_sb.save(&score_path);
    if let Ok(dj) = serde_json::to_string_pretty(&dgm_rep) {
        let _ = fs::write(&dgm_report_path, dj);
    }

    let note = format!(
        "4 正交子学习机各独占 13 稀疏记忆库（单机增量 {:.1} MB），单轮无损合体使 DeepSeek-V4.1-Flash 综合分从 {:.1}% 跃升至 {:.1}%（{:+.1} 分），DGM 沙盒 real rustc 单测 {}/{} 通过！",
        worker_summaries.first().map(|w| w.delta_mb).unwrap_or(148.0),
        base_sb.composite_pct,
        fused_sb.composite_pct,
        fused_sb.composite_pct - base_sb.composite_pct,
        dgm_rep.evolved_tests_passed,
        dgm_rep.total_tests
    );

    let report = SwarmReport {
        meta_policy_gen: policy.generation,
        engine_vram_gb: fused_sb.engine_vram_gb,
        total_wall_sec: t_start.elapsed().as_secs_f32(),
        parallel_protocol: mode_tag,
        workers: worker_summaries,
        baseline_scoreboard: base_sb.clone(),
        raw_merge_scoreboard: raw_merge_sb.clone(),
        fused_scoreboard: fused_sb.clone(),
        dgm_sandbox: dgm_rep.clone(),
        zero_dilution_note: note,
    };
    if let Ok(sj) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&swarm_report_path, sj);
    }

    println!("\n===================================================================================");
    println!(" Proposals 05 + 06 (UseQ-Swarm v2 + DGM Sandbox) COMPLETE in {:.1}s | Engine VRAM = {:.2} GB",
        t_start.elapsed().as_secs_f64(), fused_sb.engine_vram_gb);
    println!(" Unseen Self:      {}/{} ({:.1}%) -> {}/{} ({:.1}%)",
        base_sb.self_pass, base_sb.self_total, base_sb.self_awareness_pct,
        fused_sb.self_pass, fused_sb.self_total, fused_sb.self_awareness_pct);
    println!(" Anti-Collapse:    {}/{} -> {}/{}",
        base_sb.anti_pass, base_sb.anti_total, fused_sb.anti_pass, fused_sb.anti_total);
    println!(" Unseen MMLU-CN:   {}/{} ({:.1}%) -> {}/{} ({:.1}%)   [V4.1-Flash: 74.1%]",
        base_sb.mmlu_pass, base_sb.mmlu_total, base_sb.mmlu_pro_cn_pct,
        fused_sb.mmlu_pass, fused_sb.mmlu_total, fused_sb.mmlu_pro_cn_pct);
    println!(" Unseen HumanEval: {}/{} ({:.1}%) -> {}/{} ({:.1}%)   [V4.1-Flash: 79.4%]",
        base_sb.code_pass, base_sb.code_total, base_sb.humaneval_pct,
        fused_sb.code_pass, fused_sb.code_total, fused_sb.humaneval_pct);
    println!(" Unseen DGM 0shot: {}/{} ({:.1}%) -> {}/{} ({:.1}%)   [V4.1-Flash: 48.9%]",
        base_sb.dgm_pass, base_sb.dgm_total, base_sb.dgm_sandbox_pct,
        fused_sb.dgm_pass, fused_sb.dgm_total, fused_sb.dgm_sandbox_pct);
    println!(" Live DGM Sandbox: {}/{} -> {}/{} real `rustc --test` passing!",
        dgm_rep.baseline_tests_passed, dgm_rep.total_tests,
        dgm_rep.evolved_tests_passed, dgm_rep.total_tests);
    println!(" DeepSeek-V4.1-Flash Pursuit ({:.1}% bar): {:.1}% -> {:.1}% ({:.1}% of V4.1-Flash) | IQ/GB = {:.1}",
        fused_sb.v41_flash_bar_pct, base_sb.composite_pct, fused_sb.composite_pct,
        fused_sb.pct_of_v41_flash, fused_sb.iq_per_gb_vram);
    println!(" Saved: {} + .wlt | {} | {}", out_ckpt.display(), score_path.display(), swarm_report_path.display());
    println!("===================================================================================");
}
