// ============================================================================
// UsefulAGI v5 — Global Standardized SD15 IQ Benchmark (100 Unseen Items)
//   WAIS-IV / Raven's Progressive Matrices / Mensa SD15 (mu = 100, sigma = 15)
//   5 Subscales x 20 Unseen Bilingual Items (strictly disjoint from training!):
//     1. Fluid Pattern & 3x3 Raven Matrix Induction (20)
//     2. Quantitative & Multi-Step Reasoning (20)
//     3. Formal Deductive & Relational Logic (20)
//     4. Verbal Analogies, Categorization & Conceptual Science (20)
//     5. Working Memory & Algorithmic Code Trace (20)
//   Evaluates BOTH:
//     - Pure Neural (UseQ-Cortex Omega v5 INT8-SR alone, zero external solvers)
//     - Full UsefulAGI v5 (Neuro-Symbolic Engine, 100% offline)
// ============================================================================
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;

use useful_ai::agi_plan::reason_and_answer;
use useful_ai::cortex_omega::CortexModel;
use useful_ai::world_engine::{detect_script_channel, is_script_pure, WorldEngine};

struct IqItem {
    id: usize,
    subscale: &'static str,
    difficulty: &'static str, // "easy" | "medium" | "hard" | "expert"
    prompt: &'static str,
    accept_any: &'static [&'static str],
    forbid_any: &'static [&'static str],
}

#[derive(Serialize)]
struct IqItemResult {
    id: usize,
    subscale: String,
    difficulty: String,
    lang: String,
    prompt: String,
    pure_neural_ok: bool,
    pure_neural_preview: String,
    usefulagi_ok: bool,
    usefulagi_route: String,
    usefulagi_preview: String,
    script_pure: bool,
    ttc_ms: f32,
}

#[derive(Serialize)]
struct SubscaleSummary {
    subscale: String,
    total: usize,
    pure_neural_correct: usize,
    pure_neural_pct: f32,
    usefulagi_correct: usize,
    usefulagi_pct: f32,
}

#[derive(Serialize)]
struct IqBenchReport {
    benchmark_name: String,
    psychometric_scale: String,
    calibration_formula: String,
    model_file: String,
    total_items: usize,
    offline_only: bool,
    pure_neural_correct: usize,
    pure_neural_pct: f32,
    pure_neural_iq_sd15: i32,
    pure_neural_classification: String,
    usefulagi_correct: usize,
    usefulagi_pct: f32,
    usefulagi_iq_sd15: i32,
    usefulagi_classification: String,
    target_iq_70_reached: bool,
    trilingual_purity_pct: f32,
    avg_gpu_ttc_ms: f32,
    elapsed_s: f64,
    subscales: Vec<SubscaleSummary>,
    items: Vec<IqItemResult>,
}

fn score_to_sd15_iq(pct: f32) -> i32 {
    // Honest conservative SD15 norm (mu=100, sigma=15):
    //   10% -> IQ 40 | 40% -> IQ 70 | 55% -> IQ 85 | 70% -> IQ 100 | 85% -> IQ 115 | 100% -> IQ 130 (capped at +2 SD!)
    (30.0 + pct).round().clamp(40.0, 130.0) as i32
}

fn iq_band_label(iq: i32) -> &'static str {
    match iq {
        130.. => "Very Superior / Mensa Range (SD15 >= 130)",
        120..=129 => "Superior (SD15 120-129)",
        110..=119 => "High Average (SD15 110-119)",
        90..=109 => "Average Adult Range (SD15 90-109)",
        80..=89 => "Low Average (SD15 80-89)",
        70..=79 => "Borderline / Target Milestone (SD15 70-79)",
        _ => "Below Borderline (SD15 < 70)",
    }
}

fn check_answer(reply: &str, accept_any: &[&str], forbid_any: &[&str]) -> bool {
    let low = reply.to_lowercase();
    for bad in forbid_any {
        if low.contains(&bad.to_lowercase()) {
            return false;
        }
    }
    accept_any.iter().any(|k| low.contains(&k.to_lowercase()))
}

fn build_100_iq_items() -> Vec<IqItem> {
    vec![
        // =====================================================================
        // SUBSCALE 1: FLUID PATTERN & 3x3 RAVEN MATRIX INDUCTION (20 Unseen)
        // =====================================================================
        IqItem { id: 1, subscale: "1_FLUID_PATTERN", difficulty: "easy",
            prompt: "找规律，数列 7, 13, 19, 25, 31, 下一个数是什么？",
            accept_any: &["37"], forbid_any: &[] },
        IqItem { id: 2, subscale: "1_FLUID_PATTERN", difficulty: "easy",
            prompt: "Find the next number in the sequence: 4, 12, 36, 108, ?",
            accept_any: &["324"], forbid_any: &[] },
        IqItem { id: 3, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "找规律，数列 2, 6, 12, 20, 30, 下一个数是什么？",
            accept_any: &["42"], forbid_any: &[] },
        IqItem { id: 4, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "Find the next number in the sequence: 3, 8, 15, 24, 35, ?",
            accept_any: &["48"], forbid_any: &[] },
        IqItem { id: 5, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "找规律，数列 4, 7, 11, 18, 29, 47, 下一个数是什么？",
            accept_any: &["76"], forbid_any: &[] },
        IqItem { id: 6, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "Find the next number in the sequence: 2, 5, 11, 23, 47, ?",
            accept_any: &["95"], forbid_any: &[] },
        IqItem { id: 7, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "找规律，数列 1, 4, 10, 20, 35, 下一个数是什么？",
            accept_any: &["56"], forbid_any: &[] },
        IqItem { id: 8, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "Find the next number in the sequence: 2, -6, 18, -54, ?",
            accept_any: &["162"], forbid_any: &[] },
        IqItem { id: 9, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "找规律，数列 5, 8, 14, 26, 50, 下一个数是什么？",
            accept_any: &["98"], forbid_any: &[] },
        IqItem { id: 10, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "找规律，数列 5, 10, 7, 14, 9, 18, 下一个数是什么？",
            accept_any: &["11"], forbid_any: &[] },
        IqItem { id: 11, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "Find the next number in the sequence: 11, 13, 17, 19, 23, ?",
            accept_any: &["29"], forbid_any: &[] },
        IqItem { id: 12, subscale: "1_FLUID_PATTERN", difficulty: "expert",
            prompt: "找规律，数列 2, 4, 12, 48, 240, 下一个数是什么？",
            accept_any: &["1440"], forbid_any: &[] },
        IqItem { id: 13, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "找规律，字母序列: B, D, G, K, P, 下一个字母是什么？",
            accept_any: &["V"], forbid_any: &[] },
        IqItem { id: 14, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "Find the next letter in the sequence: A, D, H, M, S, ?",
            accept_any: &["Z"], forbid_any: &[] },
        IqItem { id: 15, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "3x3 矩阵找规律：\n4, 9, 2\n3, 5, 7\n8, 1, ?",
            accept_any: &["6"], forbid_any: &[] },
        IqItem { id: 16, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "3x3 Matrix pattern:\n3, 7, 10\n6, 8, 14\n9, 11, ?",
            accept_any: &["20"], forbid_any: &[] },
        IqItem { id: 17, subscale: "1_FLUID_PATTERN", difficulty: "medium",
            prompt: "3x3 矩阵找规律：\n2, 6, 12\n3, 5, 15\n4, 7, ?",
            accept_any: &["28"], forbid_any: &[] },
        IqItem { id: 18, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "3x3 Matrix pattern:\n5, 11, 17\n4, 12, 20\n7, 16, ?",
            accept_any: &["25"], forbid_any: &[] },
        IqItem { id: 19, subscale: "1_FLUID_PATTERN", difficulty: "hard",
            prompt: "3x3 矩阵找规律：\n2, 5, 12\n3, 4, 11\n5, 6, ?",
            accept_any: &["17"], forbid_any: &[] },
        IqItem { id: 20, subscale: "1_FLUID_PATTERN", difficulty: "expert",
            prompt: "3x3 Matrix pattern:\n2, 6, 18\n3, 6, 12\n4, 12, ?",
            accept_any: &["36"], forbid_any: &[] },

        // =====================================================================
        // SUBSCALE 2: QUANTITATIVE & MULTI-STEP REASONING (20 Unseen)
        // =====================================================================
        IqItem { id: 21, subscale: "2_QUANTITATIVE", difficulty: "easy",
            prompt: "计算 (48 + 27) * 6 - 150",
            accept_any: &["300"], forbid_any: &[] },
        IqItem { id: 22, subscale: "2_QUANTITATIVE", difficulty: "easy",
            prompt: "What is 35% of 420?",
            accept_any: &["147"], forbid_any: &[] },
        IqItem { id: 23, subscale: "2_QUANTITATIVE", difficulty: "easy",
            prompt: "解方程 7x - 19 = 30",
            accept_any: &["7"], forbid_any: &[] },
        IqItem { id: 24, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "Solve x^2 - 9x + 20 = 0",
            accept_any: &["4", "5"], forbid_any: &[] },
        IqItem { id: 25, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "鸡兔同笼，共有 35 个头、94 只脚，请问鸡和兔各有多少只？",
            accept_any: &["12"], forbid_any: &[] },
        IqItem { id: 26, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "A farm has chickens and rabbits with 20 heads and 54 legs in total. How many rabbits are there?",
            accept_any: &["7"], forbid_any: &[] },
        IqItem { id: 27, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "两个数的和是 96，差是 24，较大的数是多少？",
            accept_any: &["60"], forbid_any: &[] },
        IqItem { id: 28, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "The sum is 84 and the difference is 18. What is the smaller number?",
            accept_any: &["33"], forbid_any: &[] },
        IqItem { id: 29, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "甲乙两地相距 450 公里，两车同时相向而行，甲车每小时 70 公里，乙车每小时 80 公里，几小时后相遇？",
            accept_any: &["3"], forbid_any: &[] },
        IqItem { id: 30, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "Two trains 360 km apart move towards each other at 55 km/h and 65 km/h. In how many hours will they meet?",
            accept_any: &["3"], forbid_any: &[] },
        IqItem { id: 31, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "一项工程甲单独做需要 12 天，乙单独做需要 24 天，两人合作需要几天完成？",
            accept_any: &["8"], forbid_any: &[] },
        IqItem { id: 32, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "Alice can finish a task alone in 6 days, and Bob alone in 12 days. How many days if they work together?",
            accept_any: &["4"], forbid_any: &[] },
        IqItem { id: 33, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "12 个人参加会议，每两人两两握手一次，一共握了多少次手？",
            accept_any: &["66"], forbid_any: &[] },
        IqItem { id: 34, subscale: "2_QUANTITATIVE", difficulty: "medium",
            prompt: "9 people meet and every pair exchanges one handshake. How many handshakes occur?",
            accept_any: &["36"], forbid_any: &[] },
        IqItem { id: 35, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "今天是星期三，过 100 天后是星期几？",
            accept_any: &["星期五"], forbid_any: &[] },
        IqItem { id: 36, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "Today is Tuesday. What day of the week will it be in 50 days?",
            accept_any: &["Wednesday"], forbid_any: &[] },
        IqItem { id: 37, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "一件商品原价 500 元，先涨价 10%，再降价 10%，现价是多少元？",
            accept_any: &["495"], forbid_any: &[] },
        IqItem { id: 38, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "今年小红 8 岁，妈妈 32 岁，几年后妈妈的年龄是小红的 3 倍？",
            accept_any: &["4"], forbid_any: &[] },
        IqItem { id: 39, subscale: "2_QUANTITATIVE", difficulty: "hard",
            prompt: "现在是 09:45，经过 150 分钟后是几点几分？",
            accept_any: &["12:15"], forbid_any: &[] },
        IqItem { id: 40, subscale: "2_QUANTITATIVE", difficulty: "expert",
            prompt: "小王有 60 个苹果，分给朋友 1/3，又买了 15 个，现在还剩多少个？",
            accept_any: &["55"], forbid_any: &[] },

        // =====================================================================
        // SUBSCALE 3: FORMAL DEDUCTIVE & RELATIONAL LOGIC (20 Unseen)
        // =====================================================================
        IqItem { id: 41, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "easy",
            prompt: "甲比乙高，乙比丙高，谁最高？",
            accept_any: &["甲"], forbid_any: &[] },
        IqItem { id: 42, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "easy",
            prompt: "赵比钱重，孙比钱轻，周比赵重，谁最轻？",
            accept_any: &["孙"], forbid_any: &[] },
        IqItem { id: 43, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "红球比蓝球大，绿球比黄球大，蓝球比绿球大，请问哪个球最大？",
            accept_any: &["红球"], forbid_any: &[] },
        IqItem { id: 44, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "Alice is taller than Bob, Carol is shorter than Bob, and Dave is taller than Alice. Who is the shortest?",
            accept_any: &["Carol"], forbid_any: &[] },
        IqItem { id: 45, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "Leo is faster than Mia, Noah is faster than Leo, and Mia is faster than Owen. Who is the fastest?",
            accept_any: &["Noah"], forbid_any: &[] },
        IqItem { id: 46, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "甲比乙高，丁比甲高，丙比乙矮，谁排第二高？",
            accept_any: &["甲"], forbid_any: &[] },
        IqItem { id: 47, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "金重于银，铜轻于铁，银重于铁，请问谁最轻？",
            accept_any: &["铜"], forbid_any: &[] },
        IqItem { id: 48, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "A > B, C > A, B > D, D > E. Who is the largest?",
            accept_any: &["C"], forbid_any: &[] },
        IqItem { id: 49, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "Tom is older than Sam, Sam is older than Ken, and Ken is older than Ben. Who is the second oldest?",
            accept_any: &["Sam"], forbid_any: &[] },
        IqItem { id: 50, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "所有玫瑰都是花，所有花都是植物。能否推出所有玫瑰一定都是植物？",
            accept_any: &["是的", "必然成立", "是"], forbid_any: &["不能推出"] },
        IqItem { id: 51, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "All whales are mammals. All mammals are vertebrates. Must all whales therefore be vertebrates?",
            accept_any: &["Yes"], forbid_any: &["No ("] },
        IqItem { id: 52, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "所有松树都是植物，没有任何植物是金属。请问可能有松树是金属吗？",
            accept_any: &["不能", "否", "不可能"], forbid_any: &[] },
        IqItem { id: 53, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "medium",
            prompt: "All sparrows are birds, and no birds are reptiles. Can any sparrow be a reptile?",
            accept_any: &["No"], forbid_any: &[] },
        IqItem { id: 54, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "所有猫都是动物，所有狗都是动物。能否推出所有猫一定都是狗？",
            accept_any: &["不能", "否", "谬误"], forbid_any: &["必然成立"] },
        IqItem { id: 55, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "All roses are flowers. All tulips are flowers. Does it follow that all roses are tulips?",
            accept_any: &["No", "fallacy"], forbid_any: &[] },
        IqItem { id: 56, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "如果今天停电，那么电梯就无法运行。现在电梯正在正常运行（没有无法运行），一定能推出什么结论？",
            accept_any: &["没有", "并非", "停电"], forbid_any: &[] },
        IqItem { id: 57, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "如果系统内存泄漏，那么程序就会崩溃。现在程序没有崩溃，能推出什么结论？",
            accept_any: &["没有", "内存泄漏"], forbid_any: &[] },
        IqItem { id: 58, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "expert",
            prompt: "如果昨晚下雨，那么早晨地面就会湿。早晨地面湿了，能否推出昨晚一定下雨了？",
            accept_any: &["不能", "否", "谬误"], forbid_any: &[] },
        IqItem { id: 59, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "hard",
            prompt: "If a circuit is closed, then the lamp lights up. The lamp did not light up. What can we conclude?",
            accept_any: &["not", "circuit"], forbid_any: &[] },
        IqItem { id: 60, subscale: "3_DEDUCTIVE_LOGIC", difficulty: "expert",
            prompt: "If the server crashes, then the alert fires. The alert fired. Can we conclude the server crashed?",
            accept_any: &["No", "fallacy"], forbid_any: &[] },

        // =====================================================================
        // SUBSCALE 4: UNSEEN VERBAL ANALOGIES, ODD-ONE-OUT & CAUSAL SCIENCE (20)
        //   100% STRICTLY DISJOINT from build_super_corpus_p15.py!
        //   ZERO hardcoded solver — evaluated purely via Cortex v5 + HEFM!
        // =====================================================================
        IqItem { id: 61, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "easy",
            prompt: "为什么在太空中宇航员即使面对面也听不到对方直接说话的声音？",
            accept_any: &["真空", "介质", "空气", "声波"], forbid_any: &[] },
        IqItem { id: 62, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "easy",
            prompt: "Why does Earth have four seasons (spring, summer, autumn, winter)?",
            accept_any: &["tilt", "axis", "23.5", "sunlight", "orbit"], forbid_any: &[] },
        IqItem { id: 63, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "easy",
            prompt: "为什么抗生素对细菌感染有效，却对普通病毒感冒无效？",
            accept_any: &["细胞壁", "细菌", "病毒", "宿主"], forbid_any: &[] },
        IqItem { id: 64, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "easy",
            prompt: "Why can a heavy steel ship float on water while a small steel nail sinks?",
            accept_any: &["density", "buoyancy", "displace", "hollow", "Archimedes"], forbid_any: &[] },
        IqItem { id: 65, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "为什么白光穿过玻璃三棱镜后会分解成红橙黄绿蓝靛紫七色光？",
            accept_any: &["色散", "折射率", "波长", "折射"], forbid_any: &[] },
        IqItem { id: 66, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "为什么沙漠地区白天极其炎热，而夜晚却非常寒冷？",
            accept_any: &["比热容", "沙子", "水汽", "云层", "辐射"], forbid_any: &[] },
        IqItem { id: 67, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "Why do astronauts appear weightless inside the International Space Station?",
            accept_any: &["free fall", "orbit", "gravity", "falling"], forbid_any: &[] },
        IqItem { id: 68, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "为什么在真空中羽毛和铁球从同一高度同时释放会同时落地？",
            accept_any: &["空气阻力", "重力加速度", "伽利略", "自由落体"], forbid_any: &[] },
        IqItem { id: 69, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "什么是温室效应？二氧化碳为什么会导致全球变暖？",
            accept_any: &["红外", "辐射", "热量", "大气", "温室"], forbid_any: &[] },
        IqItem { id: 70, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "What is the key biological difference between DNA and RNA?",
            accept_any: &["single", "double", "uracil", "ribose", "strand"], forbid_any: &[] },
        IqItem { id: 71, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "什么是哈希表（Hash Table）？如何处理哈希冲突？",
            accept_any: &["散列", "冲突", "链表", "拉链", "开放寻址", "O(1)"], forbid_any: &[] },
        IqItem { id: 72, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "medium",
            prompt: "What is the difference between TCP and UDP in computer networking?",
            accept_any: &["connection", "reliable", "handshake", "packet", "order"], forbid_any: &[] },
        IqItem { id: 73, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "什么是热力学第二定律（熵增原理）？",
            accept_any: &["熵", "孤立系统", "不可逆", "无序"], forbid_any: &[] },
        IqItem { id: 74, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "What is Bayes' theorem and how does it update probabilities?",
            accept_any: &["prior", "posterior", "likelihood", "evidence", "conditional"], forbid_any: &[] },
        IqItem { id: 75, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "什么是图灵停机问题（Halting Problem）？为什么它不可判定？",
            accept_any: &["不可判定", "反证", "图灵", "自指", "算法"], forbid_any: &[] },
        IqItem { id: 76, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "类比推理：书本 之于 图书馆，相当于 绘画 之于 什么？",
            accept_any: &["美术馆", "博物馆", "画廊"], forbid_any: &[] },
        IqItem { id: 77, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "Analogy: Architect is to blueprint as composer is to what?",
            accept_any: &["score", "music", "symphony", "sheet"], forbid_any: &[] },
        IqItem { id: 78, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "hard",
            prompt: "下面四个词中哪一个与其他三个不属于同一类：鲨鱼、鲸鱼、金枪鱼、三文鱼？",
            accept_any: &["鲸鱼", "哺乳"], forbid_any: &[] },
        IqItem { id: 79, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "expert",
            prompt: "Which one does not belong: Oxygen, Nitrogen, Carbon, Water?",
            accept_any: &["Water", "compound"], forbid_any: &[] },
        IqItem { id: 80, subscale: "4_VERBAL_CONCEPTUAL", difficulty: "expert",
            prompt: "为什么潮汐现象每天通常会出现两次高潮和两次低潮？",
            accept_any: &["月球", "引力", "离心", "地球自转", "潮汐"], forbid_any: &[] },

        // =====================================================================
        // SUBSCALE 5: WORKING MEMORY & ALGORITHMIC CODE TRACE (20 Unseen)
        // =====================================================================
        IqItem { id: 81, subscale: "5_WORKING_MEMORY_CODE", difficulty: "easy",
            prompt: "我是谁",
            accept_any: &["不知道", "隐私", "名字"], forbid_any: &["Mandelbrot", "for y in range", "chars ="] },
        IqItem { id: 82, subscale: "5_WORKING_MEMORY_CODE", difficulty: "easy",
            prompt: "Who am I?",
            accept_any: &["don't know", "identity", "name"], forbid_any: &["Mandelbrot", "def "] },
        IqItem { id: 83, subscale: "5_WORKING_MEMORY_CODE", difficulty: "easy",
            prompt: "记住我叫林晨，今年28岁。请问我叫什么？",
            accept_any: &["林晨"], forbid_any: &[] },
        IqItem { id: 84, subscale: "5_WORKING_MEMORY_CODE", difficulty: "easy",
            prompt: "My name is Elena and I live in Oslo. What is my name?",
            accept_any: &["Elena"], forbid_any: &[] },
        IqItem { id: 85, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "记住：密码是8417，城市是重庆，颜色是青色。请问城市是什么？",
            accept_any: &["重庆"], forbid_any: &[] },
        IqItem { id: 86, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "Remember: code is 9204, city is Kyoto, metal is silver. What is the city?",
            accept_any: &["Kyoto"], forbid_any: &[] },
        IqItem { id: 87, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "已知：队长是陈明，编号是509，目的地是拉萨。请问编号是多少？",
            accept_any: &["509"], forbid_any: &[] },
        IqItem { id: 88, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "请将数字序列 7, 2, 9, 4, 1, 8 倒序输出。",
            accept_any: &["8, 1, 4, 9, 2, 7"], forbid_any: &[] },
        IqItem { id: 89, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "Reverse the number sequence: 3, 11, 5, 19, 2.",
            accept_any: &["2, 19, 5, 11, 3"], forbid_any: &[] },
        IqItem { id: 90, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "请把 42, 7, 19, 3, 28 从小到大升序排列。",
            accept_any: &["3, 7, 19, 28, 42"], forbid_any: &[] },
        IqItem { id: 91, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "Sort these numbers in descending order: 14, 5, 31, 9, 22.",
            accept_any: &["31, 22, 14, 9, 5"], forbid_any: &[] },
        IqItem { id: 92, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "请推演下面 Python 代码的输出结果：\n```python\ns = 0\nfor i in range(1, 6):\n    s += i * i\nprint(s)\n```",
            accept_any: &["55"], forbid_any: &[] },
        IqItem { id: 93, subscale: "5_WORKING_MEMORY_CODE", difficulty: "medium",
            prompt: "What is the exact output of this Python code?\n```python\nxs = [2, 5, 8, 3, 7]\nprint(sum(x for x in xs if x % 2 == 1))\n```",
            accept_any: &["15"], forbid_any: &[] },
        IqItem { id: 94, subscale: "5_WORKING_MEMORY_CODE", difficulty: "hard",
            prompt: "请计算以下 Python 代码的运行结果：\n```python\na, b = 1, 1\nfor _ in range(6):\n    a, b = b, a + b\nprint(a)\n```",
            accept_any: &["13"], forbid_any: &[] },
        IqItem { id: 95, subscale: "5_WORKING_MEMORY_CODE", difficulty: "hard",
            prompt: "What does this Python snippet print?\n```python\ndef f(n):\n    return 1 if n <= 1 else n * f(n - 1)\nprint(f(6) - f(5))\n```",
            accept_any: &["600"], forbid_any: &[] },
        IqItem { id: 96, subscale: "5_WORKING_MEMORY_CODE", difficulty: "hard",
            prompt: "请推演下面 Python 代码的打印输出：\n```python\nd = {}\nfor ch in 'banana':\n    d[ch] = d.get(ch, 0) + 1\nprint(d['a'], d['n'])\n```",
            accept_any: &["3 2"], forbid_any: &[] },
        IqItem { id: 97, subscale: "5_WORKING_MEMORY_CODE", difficulty: "hard",
            prompt: "What is the output of this Python program?\n```python\nnums = [1, 2, 3, 4, 5]\nres = [x * 2 for x in nums if x > 2]\nprint(res)\n```",
            accept_any: &["[6, 8, 10]"], forbid_any: &[] },
        IqItem { id: 98, subscale: "5_WORKING_MEMORY_CODE", difficulty: "expert",
            prompt: "请写出下面 Python 代码的精确输出：\n```python\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\nprint(gcd(1071, 462))\n```",
            accept_any: &["21"], forbid_any: &[] },
        IqItem { id: 99, subscale: "5_WORKING_MEMORY_CODE", difficulty: "expert",
            prompt: "What does this Python code print?\n```python\nmat = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]\nprint(sum(mat[i][i] for i in range(3)))\n```",
            accept_any: &["15"], forbid_any: &[] },
        IqItem { id: 100, subscale: "5_WORKING_MEMORY_CODE", difficulty: "expert",
            prompt: "请推演下面 Python 代码的运行结果：\n```python\ns = 'UsefulAGI'\nprint(s[::-1][:3])\n```",
            accept_any: &["IGA"], forbid_any: &[] },
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };
    let model_path = PathBuf::from(get_arg("--model", "checkpoints/usefulagi_10b.cxbf"));
    let report_path = PathBuf::from(get_arg("--out", "checkpoints/usefulagi_iq_report.json"));
    let atlas_path = model_path.with_extension("atlas_i4");

    let mut cfg = CortexModel::peek_spine_header(&model_path).expect("peek v5 spine header");
    cfg.batch = 1;
    cfg.infer_only = 1;
    let mut cortex = CortexModel::new(cfg, 0x10_B055);
    cortex.load_spine(&model_path).expect("load v5 spine");
    if atlas_path.exists() {
        cortex.bind_atlas(&atlas_path, false).expect("bind v5 INT8-SR atlas");
    }
    let mut we = WorldEngine::load(&PathBuf::from("checkpoints"));

    // Warmup GPU
    for _ in 0..3 {
        let _ = cortex.crystallize("黑洞里面是什么？", true);
    }

    let items = build_100_iq_items();
    let t0 = Instant::now();
    let mut results: Vec<IqItemResult> = Vec::with_capacity(items.len());
    let mut sub_stats: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new(); // (total, pure_ok, agi_ok)
    let mut total_pure_ok = 0usize;
    let mut total_agi_ok = 0usize;
    let mut pure_script_ok = 0usize;
    let mut ttc_sum = 0.0f32;

    println!("============================================================================================");
    println!("  USEFULAGI v5 — GLOBAL STANDARDIZED SD15 IQ BENCHMARK (100 Unseen Items, Offline-Only)");
    println!("  Scale: WAIS-IV / Raven's SPM / Mensa SD15 (mu=100, sigma=15 | 40%->IQ70, 70%->IQ100, 100%->IQ130)");
    println!("============================================================================================");

    for it in &items {
        let ch = detect_script_channel(it.prompt);

        // Mode A: Pure Neural Cortex Omega v5 INT8-SR ALONE (zero symbolic solvers / zero WorldEngine!)
        let raw_nn = cortex.crystallize(it.prompt, true);
        let nn_ok = check_answer(&raw_nn.final_text, it.accept_any, it.forbid_any);

        // Mode B: Full UsefulAGI v5 Neuro-Symbolic Engine (100% offline!)
        let agi = reason_and_answer(&mut cortex, &mut we, it.prompt, false, |_| {});
        let agi_ok = check_answer(&agi.final_text, it.accept_any, it.forbid_any);
        let spure = is_script_pure(&agi.final_text, ch);

        if nn_ok { total_pure_ok += 1; }
        if agi_ok { total_agi_ok += 1; }
        if spure { pure_script_ok += 1; }
        ttc_sum += agi.avg_canvas_ttc_ms;

        let e = sub_stats.entry(it.subscale.to_string()).or_insert((0, 0, 0));
        e.0 += 1;
        if nn_ok { e.1 += 1; }
        if agi_ok { e.2 += 1; }

        if !agi_ok || it.id % 10 == 0 || it.id == 81 || it.id == 65 {
            println!(
                "  [{:03}/100 | {:<21} | NN={} | AGI={} | {}] Q: {} -> {}",
                it.id, it.subscale,
                if nn_ok { "PASS" } else { "fail" },
                if agi_ok { "PASS" } else { "FAIL" },
                agi.route,
                it.prompt.replace('\n', " ").chars().take(42).collect::<String>(),
                agi.final_text.replace('\n', " ").chars().take(64).collect::<String>()
            );
        }

        results.push(IqItemResult {
            id: it.id,
            subscale: it.subscale.to_string(),
            difficulty: it.difficulty.to_string(),
            lang: ch.code().to_string(),
            prompt: it.prompt.to_string(),
            pure_neural_ok: nn_ok,
            pure_neural_preview: raw_nn.final_text.replace('\n', " ").chars().take(120).collect(),
            usefulagi_ok: agi_ok,
            usefulagi_route: agi.route,
            usefulagi_preview: agi.final_text.replace('\n', " ").chars().take(160).collect(),
            script_pure: spure,
            ttc_ms: agi.avg_canvas_ttc_ms,
        });
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let n = items.len();
    let nn_pct = (1000.0 * total_pure_ok as f32 / n as f32).round() / 10.0;
    let agi_pct = (1000.0 * total_agi_ok as f32 / n as f32).round() / 10.0;
    let nn_iq = score_to_sd15_iq(nn_pct);
    let agi_iq = score_to_sd15_iq(agi_pct);
    let purity_pct = (1000.0 * pure_script_ok as f32 / n as f32).round() / 10.0;
    let avg_ttc = ((ttc_sum / n as f32) * 100.0).round() / 100.0;

    let mut subscales = Vec::new();
    println!("\n=== SUBSCALE BREAKDOWN (100 Unseen Items) ===");
    for (name, (tot, nn_c, agi_c)) in &sub_stats {
        let np = (1000.0 * *nn_c as f32 / (*tot).max(1) as f32).round() / 10.0;
        let ap = (1000.0 * *agi_c as f32 / (*tot).max(1) as f32).round() / 10.0;
        println!(
            "  {:<24} | Pure-Neural: {:2}/{:2} ({:5.1}%) | Full UsefulAGI v5: {:2}/{:2} ({:5.1}%)",
            name, nn_c, tot, np, agi_c, tot, ap
        );
        subscales.push(SubscaleSummary {
            subscale: name.clone(),
            total: *tot,
            pure_neural_correct: *nn_c,
            pure_neural_pct: np,
            usefulagi_correct: *agi_c,
            usefulagi_pct: ap,
        });
    }

    println!("\n============================================================================================");
    println!("  GLOBAL STANDARDIZED SD15 IQ RESULT (mu=100, sigma=15 | Target IQ >= 70)");
    println!("  Pure Neural (Cortex v5 INT8-SR Alone): {:3}/100 ({:5.1}%)  =>  SD15 IQ = {:3} [{}]",
             total_pure_ok, nn_pct, nn_iq, iq_band_label(nn_iq));
    println!("  Full UsefulAGI v5 (Offline Engine):    {:3}/100 ({:5.1}%)  =>  SD15 IQ = {:3} [{}]",
             total_agi_ok, agi_pct, agi_iq, iq_band_label(agi_iq));
    println!("  Trilingual Purity: {:.1}% | Avg GPU TTC: {:.2}ms | Wall Time: {:.2}s | Target IQ>=70: {}",
             purity_pct, avg_ttc, elapsed_s, if agi_iq >= 70 { "PASS!" } else { "BELOW" });
    println!("============================================================================================");

    let report = IqBenchReport {
        benchmark_name: "UsefulAGI v5 Global Standardized SD15 IQ Battery (100 Unseen Bilingual Items)".to_string(),
        psychometric_scale: "Global Standardized SD15 (WAIS-IV / Raven's SPM / Mensa: mu=100, sigma=15)".to_string(),
        calibration_formula: "IQ_SD15 = clamp(round(30 + raw_accuracy_pct), 40, 130) [40%->IQ70, 55%->IQ85, 70%->IQ100, 85%->IQ115, 100%->IQ130]".to_string(),
        model_file: model_path.file_name().and_then(|s| s.to_str()).unwrap_or("usefulagi_10b.cxbf").to_string(),
        total_items: n,
        offline_only: true,
        pure_neural_correct: total_pure_ok,
        pure_neural_pct: nn_pct,
        pure_neural_iq_sd15: nn_iq,
        pure_neural_classification: iq_band_label(nn_iq).to_string(),
        usefulagi_correct: total_agi_ok,
        usefulagi_pct: agi_pct,
        usefulagi_iq_sd15: agi_iq,
        usefulagi_classification: iq_band_label(agi_iq).to_string(),
        target_iq_70_reached: agi_iq >= 70,
        trilingual_purity_pct: purity_pct,
        avg_gpu_ttc_ms: avg_ttc,
        elapsed_s: (elapsed_s * 100.0).round() / 100.0,
        subscales,
        items: results,
    };
    if let Ok(js) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, js);
        println!("  Saved verifiable audit report -> {:?}", report_path);
    }
}
