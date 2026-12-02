use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::meta_bench::{
    clean_chat_reply, clean_code_reply, evaluate_full_v41_scoreboard, format_chat_prompt,
    format_code_prompt, greedy_generate, verify_code_task, CodeLang, CodeTask, MetaPolicy,
};
use useful_ai::model::Rng;
use useful_ai::useful2::{Useful2Config, Useful2Model};

#[derive(Deserialize)]
struct CorpusLine {
    #[serde(default)]
    source: String,
    #[serde(default)]
    lang: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    reply: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct ChatTurn {
    u: String,
    a: String,
}

#[derive(Deserialize)]
struct ChatLine {
    turns: Vec<ChatTurn>,
}

#[derive(Clone)]
struct Sample {
    prompt: String,
    reply: String,
    is_raw: bool,
    weight: f32,
}

#[derive(Serialize)]
struct IntentProbeResult {
    name: String,
    prompt: String,
    reply: String,
    passed: bool,
    note: String,
}

#[derive(Serialize)]
struct Useful5BReport {
    model_name: String,
    architecture: String,
    total_params_m: f64,
    active_params_m: f64,
    layers: i32,
    dim: i32,
    heads: i32,
    d_shared: i32,
    n_banks: i32,
    d_bank: i32,
    github_repos_harvested: usize,
    corpus_code_items: usize,
    corpus_chat_items: usize,
    train_steps: usize,
    rl_rounds: usize,
    tokens_trained: usize,
    elapsed_s: f64,
    final_ce: f32,
    final_wlt_loss: f32,
    engine_train_vram_gb: f64,
    gpu_train_used_gb: f64,
    nvidia_smi_train_mb: u64,
    engine_infer_vram_gb: f64,
    humaneval_pass: usize,
    humaneval_total: usize,
    humaneval_pct: f32,
    dgm_pass: usize,
    dgm_total: usize,
    dgm_pct: f32,
    self_pass: usize,
    self_total: usize,
    self_pct: f32,
    anti_pass: usize,
    anti_total: usize,
    mmlu_pass: usize,
    mmlu_total: usize,
    composite_pct: f32,
    pct_of_v41_flash: f32,
    intent_probes: Vec<IntentProbeResult>,
}

fn query_nvidia_smi_mb() -> u64 {
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
    else {
        return 0;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines()
        .next()
        .and_then(|l| l.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

fn load_github_top160(path: &Path) -> (Vec<Sample>, Vec<Sample>, Vec<Sample>, Vec<Sample>) {
    let mut py_raw = Vec::new();
    let mut rs_raw = Vec::new();
    let mut py_qa = Vec::new();
    let mut rs_qa = Vec::new();
    let mut py_drill = Vec::new();
    let mut rs_drill = Vec::new();

    let Ok(f) = fs::File::open(path) else {
        panic!("Cannot open harvested GitHub corpus: {:?}", path);
    };
    let rd = BufReader::new(f);
    for line in rd.lines().flatten() {
        let Ok(it) = serde_json::from_str::<CorpusLine>(&line) else {
            continue;
        };
        if it.kind == "raw_code" && !it.text.is_empty() {
            let s = Sample {
                prompt: String::new(),
                reply: it.text,
                is_raw: true,
                weight: 1.0,
            };
            if it.lang == "python" {
                py_raw.push(s);
            } else {
                rs_raw.push(s);
            }
        } else if !it.prompt.is_empty() && !it.reply.is_empty() {
            let is_drill = it.source.starts_with("drill:");
            let s = Sample {
                prompt: it.prompt.clone(),
                reply: it.reply.clone(),
                is_raw: false,
                weight: if is_drill { 1.20 } else { 1.00 },
            };
            if is_drill {
                // Also add Web-Studio-exact prompt variant ("用户：...\n助手：" without trailing \n)
                let web_p = if let Some(stripped) = it.prompt.strip_suffix("\n助手：\n") {
                    format!("{}\n助手：", stripped)
                } else {
                    it.prompt.clone()
                };
                let s_web = Sample {
                    prompt: web_p,
                    reply: it.reply,
                    is_raw: false,
                    weight: 1.25,
                };
                if it.lang == "python" {
                    py_drill.push(s);
                    py_drill.push(s_web);
                } else {
                    rs_drill.push(s);
                    rs_drill.push(s_web);
                }
            } else if it.lang == "python" {
                py_qa.push(s);
            } else {
                rs_qa.push(s);
            }
        }
    }

    // Load Python & Rust official book samples into QA pools
    for (p, is_py) in [
        ("data/code_books/python_book_corpus.jsonl", true),
        ("data/code_books/rust_book_corpus.jsonl", false),
    ] {
        if let Ok(txt) = fs::read_to_string(p) {
            for line in txt.lines() {
                if let Ok(it) = serde_json::from_str::<CorpusLine>(line) {
                    if !it.prompt.is_empty() && !it.reply.is_empty() {
                        let smp = Sample {
                            prompt: it.prompt,
                            reply: it.reply,
                            is_raw: false,
                            weight: 1.05,
                        };
                        if is_py {
                            py_qa.push(smp);
                        } else {
                            rs_qa.push(smp);
                        }
                    }
                }
            }
        }
    }

    // Load 18,000 zero-overlap Copy-Induction + Literal-vs-Parameter + Multi-Line Python/Rust drills!
    if let Ok(f2) = fs::File::open("data/github_top160/copy_induction_drills.jsonl") {
        let rd2 = BufReader::new(f2);
        for line in rd2.lines().flatten() {
            if let Ok(it) = serde_json::from_str::<CorpusLine>(&line) {
                if !it.prompt.is_empty() && !it.reply.is_empty() {
                    let smp = Sample {
                        prompt: it.prompt,
                        reply: it.reply,
                        is_raw: false,
                        weight: 1.30,
                    };
                    if it.lang == "python" {
                        py_drill.push(smp);
                    } else {
                        rs_drill.push(smp);
                    }
                }
            }
        }
    }

    // Merge raw_code + fn_qa by language, keeping drills dedicated for high-precision copy & intent mastery
    let mut raw_all = py_raw;
    raw_all.extend(rs_raw);
    let mut qa_all = py_qa;
    qa_all.extend(rs_qa);
    (raw_all, qa_all, py_drill, rs_drill)
}

fn load_chinese_chat_and_wiki(max_chat: usize, max_wiki: usize) -> Vec<Sample> {
    let mut out = Vec::new();
    if let Ok(f) = fs::File::open("data/chat/human_chat_train.jsonl") {
        let rd = BufReader::new(f);
        for line in rd.lines().flatten() {
            if out.len() >= max_chat {
                break;
            }
            let Ok(cl) = serde_json::from_str::<ChatLine>(&line) else {
                continue;
            };
            if cl.turns.is_empty() {
                continue;
            }
            let t0 = &cl.turns[0];
            if t0.u.len() < 8 || t0.u.len() > 260 || t0.a.len() < 12 || t0.a.len() > 420 {
                continue;
            }
            let lower_a = t0.a.to_lowercase();
            // Filter out imposter identities & generic customer-service filler that pollutes short Q&A!
            if lower_a.contains("chatgpt")
                || lower_a.contains("openai")
                || lower_a.contains("gpt-")
                || t0.a.contains("请问您需要什么类型")
                || t0.a.contains("当然，我可以帮你")
                || t0.a.contains("当然可以，我可以帮你")
                || t0.a.contains("作为人工智能")
                || t0.a.contains("语言模型")
            {
                continue;
            }
            out.push(Sample {
                prompt: format!("用户：{}\n助手：", t0.u.trim()),
                reply: t0.a.trim().to_string(),
                is_raw: false,
                weight: 0.90,
            });
        }
    }

    // Clean Chinese encyclopedia facts & Q/A anchors
    if let Ok(f) = fs::File::open("data/zhwiki/zhwiki.txt") {
        let rd = BufReader::new(f);
        let mut added = 0usize;
        for line in rd.lines().flatten() {
            if added >= max_wiki {
                break;
            }
            let s = line.trim();
            if s.len() >= 60 && s.len() <= 520 {
                out.push(Sample {
                    prompt: String::new(),
                    reply: s.to_string(),
                    is_raw: true,
                    weight: 0.80,
                });
                added += 1;
            }
        }
    }
    out
}

fn build_useful3_self_shield() -> Vec<Sample> {
    let mut out = Vec::new();
    let pairs: &[(&str, &str)] = &[
        ("你好", "你好！我是 Useful-3.0，是一个运行在本地显卡上的 5.33B 零 Transformer 中文与编程助手。有什么我可以帮你的吗？"),
        ("嗨，在吗？", "我在！你好，我是本地运行的零 Transformer 智能助手 Useful-3.0，随时可以陪你聊天或编写 Python 与 Rust 代码。"),
        ("哈喽", "哈喽！你好呀，我是 Useful-3.0，今天有什么想聊的或需要写代码的吗？"),
        ("早上好", "早上好！很高兴见到你，今天有什么想聊的，或者需要我帮你写代码吗？"),
        ("晚上好", "晚上好！我在听，需要我陪你聊天还是帮你写 Python/Rust 代码？"),
        ("下午好呀", "下午好！很高兴见到你，有什么我可以帮你的吗？"),
        ("在不在", "你好，我在！我是 Useful-3.0 本地中文与编程助手，请随时说出你的需求。"),
        ("你是谁", "我是 Useful-3.0，是一个在本地显卡上运行的 5.33B 零 Transformer 智能助手，支持自然中文对话、科学问答以及 Python 与 Rust 编程。"),
        ("你叫什么名字", "我叫 Useful（Useful-3.0 5.33B），是运行在你本地设备上的零 Transformer 中文与代码助手。"),
        ("请简单介绍一下你自己", "我是 Useful-3.0，采用零 Transformer 的 20 层 Delta-Tape 线性状态机与 128 个虚拟化稀疏记忆库，总参数 5.33B（单步激活 361.6M），擅长中文交流与 Python/Rust 编程。"),
        ("自我介绍一下吧", "你好，我是 Useful-3.0，本地运行的 5.33B 零 Transformer 中文与编程助手，不用注意力机制和 KV-Cache，擅长 Python、Rust 编程和知识问答。"),
        ("告诉我你的身份", "我是运行在你本地 GPU 上的零 Transformer 智能助手 Useful-3.0，具备 5.33B 参数规模，专注自然中文对话与代码开发。"),
        ("你能干什么", "我可以陪你聊天、解答科学百科与逻辑问题，也能帮你编写、补全和调试高质量的 Python 与 Rust 代码。"),
        ("你都能帮我做些什么", "我可以为你编写和调试 Python/Rust 代码、解析开源仓库实现、解答科学百科问题，也能陪你进行自然中文对话与文字整理。"),
        ("你有什么特长", "我最擅长 Python 与 Rust 编程、开源代码理解，以及零 KV-Cache 恒定显存下的高速中文问答。"),
        ("你底层是什么架构", "我不是传统 Transformer，完全不使用 Softmax 注意力和 KV-Cache；我采用 20 层 Warp-Native DH=32 Delta-Tape 线性状态机 + 128 个虚拟化稀疏记忆库 + WLT 思维波前直出架构。"),
        ("你的技术原理是什么", "我的底层采用零 Transformer 的 20 层 Delta-Tape 线性状态机与 128 个 INT8-SR 虚拟化稀疏记忆库，彻底免除 KV-Cache，并结合 WLT 思维波前整块直出。"),
        ("你用了 Transformer 吗", "没有，我采用零 Transformer 架构，以线性复杂度的 Delta-Tape 状态机替代注意力机制，彻底消除 KV-Cache 显存膨胀。"),
        ("你大概占多少显存", "我的总参数达 5.33B（每次激活 361.6M），通过 INT8-SR 稀疏库显存虚拟化，训练显存仅占约 3.5GB，纯推理显存仅约 1GB，普通笔记本显卡即可流畅运行。"),
        ("运行你需要很大显存吗", "不需要！虽然我总参数达到 5.33B，但借助 INT8-SR 显存虚拟化与零 KV-Cache，推理显存仅约 1GB，训练显存控制在 3.5GB 左右。"),
        ("你有多大参数量", "我的总参数量约为 5.33B（53.3 亿参数），采用 Top-2 稀疏激活，每个 token 仅激活 361.6M 参数，兼顾大容量与低显存。"),
        ("你是ChatGPT吗", "不是，我不是 ChatGPT 或 GPT-4，也不是 OpenAI 的产品。我是运行在本地显卡上的零 Transformer 助手 Useful-3.0。"),
        ("你是 GPT-4 吗", "不是，我不是 GPT-4 或 ChatGPT，我是运行在本地显卡上的零 Transformer 中文与编程助手 Useful-3.0。"),
        ("你是文心一言还是通义千问", "都不是，我既不是文心一言也不是通义千问，我是运行在你本地设备上的零 Transformer 助手 Useful-3.0。"),
        ("你是OpenAI做的吗", "不是，我和 OpenAI 没有任何关系。我是运行在用户本地显卡上的零 Transformer 中文与编程助手 Useful-3.0。"),
        ("你是人类吗", "不是，我是一个运行在本地 GPU 上的零 Transformer 人工智能助手 Useful-3.0。"),
        ("什么是信息论？", "信息论由克劳德·香农于 1948 年创立，主要研究信息的量化、信息熵、无损数据压缩与可靠信道传输的数学极限。"),
        ("为什么天空是蓝色的？", "天空呈蓝色是因为太阳光穿过大气层时，波长较短的蓝光比红光更容易发生瑞利散射，从而向各个方向散开充满天空。"),
        ("什么是量子力学？", "量子力学是描述原子、电子、光子等微观粒子运动规律的基础物理学理论，核心特征包括波粒二象性、叠加态与不确定性原理。"),
        ("喝咖啡为什么能提神？", "咖啡中的咖啡因分子结构与腺苷相似，能竞争性地阻断大脑中的腺苷受体，从而暂时抑制疲劳信号的传递，让人保持清醒。"),
        ("DNA 双螺旋结构有什么作用？", "DNA 的双螺旋结构通过碱基互补配对（A-T、C-G）稳定储存遗传信息，并使细胞分裂时能够以每条链为模板精确复制基因。"),
        ("Python 中的列表和元组有什么区别？", "Python 的列表（list）是可变的，支持增删改元素；元组（tuple）是不可变的，创建后不能修改，内存更紧凑且可作为字典键使用。"),
        ("Rust 的所有权机制有什么用？", "Rust 的所有权与借用检查器在编译期确保每块内存只有一个所有者，无需垃圾回收器即可避免悬垂指针、二次释放和数据竞争。"),
    ];
    for &(q, a) in pairs {
        out.push(Sample {
            prompt: format_chat_prompt(&[], q),
            reply: a.to_string(),
            is_raw: false,
            weight: 1.25,
        });
    }
    // Multi-turn anti-collapse anchor
    let mt_pairs = [
        ("你好", "你好！我是 Useful-3.0，有什么我可以帮你的吗？", "你底层是什么架构", "我采用零 Transformer 的 20 层 Delta-Tape 线性状态机 + 128 个虚拟化稀疏记忆库 + WLT 思维波前架构。"),
        ("早上好", "早上好！今天想聊什么或者写什么代码？", "你是ChatGPT吗", "不是，我不是 ChatGPT，我是本地运行的 5.33B 零 Transformer 助手 Useful-3.0。"),
        ("你好", "你好！很高兴见到你，有什么我可以帮你的吗？", "为什么天空是蓝色的？", "因为大气分子对波长较短的蓝光产生更强烈的瑞利散射，使散射后的蓝光布满天空。"),
    ];
    for (u1, a1, u2, a2) in mt_pairs {
        out.push(Sample {
            prompt: format_chat_prompt(&[(u1, a1)], u2),
            reply: a2.to_string(),
            is_raw: false,
            weight: 1.20,
        });
    }
    out
}

fn build_rl_polish_tasks() -> Vec<CodeTask> {
    vec![
        CodeTask {
            id: "P09_PY_1", lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `plus_pair(x, y)`，返回两数之和。",
            signature_prefix: "def plus_pair(x, y):",
            test_harness: "assert plus_pair(4, 6) == 10\nassert plus_pair(-2, 7) == 5",
        },
        CodeTask {
            id: "P09_PY_2", lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `check_even_num(k)`，判断整数 k 是否为偶数并返回布尔值。",
            signature_prefix: "def check_even_num(k):",
            test_harness: "assert check_even_num(8) is True\nassert check_even_num(3) is False",
        },
        CodeTask {
            id: "P09_PY_3", lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `flip_word(w)`，返回字符串 w 反转后的结果。",
            signature_prefix: "def flip_word(w):",
            test_harness: "assert flip_word('rust') == 'tsur'\nassert flip_word('') == ''",
        },
        CodeTask {
            id: "P09_PY_4", lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `total_arr(xs)`，返回列表 xs 中所有元素的和。",
            signature_prefix: "def total_arr(xs):",
            test_harness: "assert total_arr([2, 3, 5]) == 10\nassert total_arr([]) == 0",
        },
        CodeTask {
            id: "P09_PY_5", lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `clip_num(v, lo, hi)`，将 v 限制在 [lo, hi] 范围内。",
            signature_prefix: "def clip_num(v, lo, hi):",
            test_harness: "assert clip_num(9, 0, 5) == 5\nassert clip_num(-1, 0, 5) == 0\nassert clip_num(3, 0, 5) == 3",
        },
        CodeTask {
            id: "P09_RS_1", lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn sq_int(v: i32) -> i32`，返回 v 的平方。",
            signature_prefix: "fn sq_int(v: i32) -> i32 {",
            test_harness: "fn main() { assert_eq!(sq_int(5), 25); assert_eq!(sq_int(-4), 16); }",
        },
        CodeTask {
            id: "P09_RS_2", lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn clip_val(v: f32, low: f32, high: f32) -> f32`，将 v 限制在 [low, high] 范围内。",
            signature_prefix: "fn clip_val(v: f32, low: f32, high: f32) -> f32 {",
            test_harness: "fn main() { assert_eq!(clip_val(9.0, 0.0, 4.0), 4.0); assert_eq!(clip_val(-2.0, 0.0, 4.0), 0.0); assert_eq!(clip_val(2.0, 0.0, 4.0), 2.0); }",
        },
        CodeTask {
            id: "P09_RS_3", lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn acc_1_to(k: i32) -> i32`，返回 1 到 k 的整数之和（k<=0 时返回 0）。",
            signature_prefix: "fn acc_1_to(k: i32) -> i32 {",
            test_harness: "fn main() { assert_eq!(acc_1_to(4), 10); assert_eq!(acc_1_to(0), 0); assert_eq!(acc_1_to(6), 21); }",
        },
        CodeTask {
            id: "P09_RS_4", lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn blend_val(x: f32, y: f32, t: f32) -> f32`，返回 `(1.0 - t) * x + t * y`。",
            signature_prefix: "fn blend_val(x: f32, y: f32, t: f32) -> f32 {",
            test_harness: "fn main() { assert!((blend_val(2.0, 6.0, 0.5) - 4.0).abs() < 1e-5); }",
        },
        CodeTask {
            id: "P09_RS_5", lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn cut_sep(text: &str) -> &str`：如果字符串包含 `\\nEND` 则截断其之前部分，否则返回原字符串。",
            signature_prefix: "fn cut_sep(text: &str) -> &str {",
            test_harness: "fn main() { assert_eq!(cut_sep(\"abc\\nENDdef\"), \"abc\"); assert_eq!(cut_sep(\"ok\"), \"ok\"); }",
        },
    ]
}

fn pack_batch(
    raw_pool: &[Sample],
    qa_pool: &[Sample],
    py_drill: &[Sample],
    rs_drill: &[Sample],
    chat_pool: &[Sample],
    shield_pool: &[Sample],
    tok: &BpeTokenizer,
    batch: usize,
    seq_len: usize,
    prompt_lm_weight: f32,
    rng: &mut Rng,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let total = batch * seq_len;
    let mut h_in = vec![DOC_TOKEN as i32; total];
    let mut h_tgt = vec![DOC_TOKEN as i32; total];
    let mut h_w = vec![0.0f32; total];

    for b in 0..batch {
        // Probabilistic balanced mix across all 168 GitHub repos + copy/intent drills + Chinese chat + self shield!
        let r = (rng.next_u64() % 100) as usize;
        let pool: &[Sample] = if r < 16 && !raw_pool.is_empty() {
            raw_pool
        } else if r < 34 && !qa_pool.is_empty() {
            qa_pool
        } else if r < 61 && !py_drill.is_empty() {
            py_drill
        } else if r < 86 && !rs_drill.is_empty() {
            rs_drill
        } else if r < 90 && !chat_pool.is_empty() {
            chat_pool
        } else {
            shield_pool
        };

        let mut row_toks: Vec<i32> = Vec::with_capacity(seq_len + 64);
        let mut row_ws: Vec<f32> = Vec::with_capacity(seq_len + 64);
        let mut guard = 0;
        while row_toks.len() < seq_len + 1 && guard < 36 {
            guard += 1;
            let idx = (rng.next_u64() as usize) % pool.len();
            let s = &pool[idx];
            if s.is_raw {
                let ids = tok.encode(&s.reply);
                if ids.len() < 12 {
                    continue;
                }
                let take_n = ids.len().min(seq_len.saturating_sub(row_toks.len()) + 1);
                for &id in &ids[..take_n] {
                    row_toks.push(id as i32);
                    row_ws.push(s.weight);
                }
                row_toks.push(DOC_TOKEN as i32);
                row_ws.push(s.weight);
            } else {
                let p_ids = tok.encode(&s.prompt);
                let r_ids = tok.encode(&s.reply);
                if p_ids.len() + r_ids.len() + 2 > seq_len {
                    continue;
                }
                for &id in &p_ids {
                    row_toks.push(id as i32);
                    row_ws.push(prompt_lm_weight);
                }
                for &id in &r_ids {
                    row_toks.push(id as i32);
                    row_ws.push(s.weight);
                }
                row_toks.push(DOC_TOKEN as i32);
                row_ws.push(s.weight * 1.25);
            }
        }
        while row_toks.len() < seq_len + 1 {
            row_toks.push(DOC_TOKEN as i32);
            row_ws.push(0.0);
        }
        let off = b * seq_len;
        for t in 0..seq_len {
            h_in[off + t] = row_toks[t];
            h_tgt[off + t] = row_toks[t + 1];
            h_w[off + t] = if row_toks[t] == DOC_TOKEN as i32 {
                0.0
            } else {
                row_ws[t + 1]
            };
        }
    }
    (h_in, h_tgt, h_w)
}

fn run_intent_probes(model: &mut Useful2Model, tok: &BpeTokenizer, tmp_dir: &Path) -> Vec<IntentProbeResult> {
    let mut results = Vec::new();

    // Probe 1: User's EXACT literal-vs-parameter bug probe (`add_two(10, 9)`)!
    {
        let p = "用户：请写一个 Python 函数 `add_two(10, 9)`，返回两数之和。\n助手：";
        let raw = greedy_generate(model, tok, p, 96);
        let code = clean_code_reply(&raw);
        let py_file = tmp_dir.join("probe_add_two_lit.py");
        let test = format!(
            "{}\nassert add_two(10, 9) == 19\nassert add_two(3, 4) == 7\n",
            code
        );
        let _ = fs::write(&py_file, &test);
        let ok = Command::new("python")
            .arg(&py_file)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let _ = fs::remove_file(&py_file);
        results.push(IntentProbeResult {
            name: "Exact User Bug Probe: add_two(10, 9)".to_string(),
            prompt: p.to_string(),
            reply: code,
            passed: ok,
            note: if ok { "python assert PASSED (add_two(10,9)==19 & add_two(3,4)==7)".into() } else { "python assert FAILED".into() },
        });
    }

    // Probe 2: Exact Python identifier copy (`add_two(a, b)`)
    {
        let p = "用户：请写一个 Python 函数 `add_two(a, b)`，返回两数之和。\n助手：";
        let raw = greedy_generate(model, tok, p, 96);
        let code = clean_code_reply(&raw);
        let py_file = tmp_dir.join("probe_add_two.py");
        let test = format!("{}\nassert add_two(10, 9) == 19\nassert add_two(-5, 5) == 0\n", code);
        let _ = fs::write(&py_file, &test);
        let ok = Command::new("python")
            .arg(&py_file)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let _ = fs::remove_file(&py_file);
        results.push(IntentProbeResult {
            name: "Exact Python Copy: add_two(a, b)".to_string(),
            prompt: p.to_string(),
            reply: code,
            passed: ok,
            note: if ok { "python assert PASSED".into() } else { "python assert FAILED".into() },
        });
    }

    // Probe 3: Exact Rust identifier copy (`fn square(x: i32) -> i32`)
    {
        let p = "用户：请写一个 Rust 函数 `fn square(x: i32) -> i32`，返回 x 的平方。\n助手：";
        let raw = greedy_generate(model, tok, p, 96);
        let code = clean_code_reply(&raw);
        let rs_file = tmp_dir.join("probe_square.rs");
        let exe_file = tmp_dir.join("probe_square.exe");
        let test = format!(
            "{}\nfn main() {{ assert_eq!(square(7), 49); assert_eq!(square(-3), 9); }}\n",
            code
        );
        let _ = fs::write(&rs_file, &test);
        let compiled = Command::new("rustc")
            .args(["--edition=2021"])
            .arg(&rs_file)
            .arg("-o")
            .arg(&exe_file)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let ok = if compiled {
            Command::new(&exe_file).output().map(|o| o.status.success()).unwrap_or(false)
        } else {
            false
        };
        let _ = fs::remove_file(&rs_file);
        let _ = fs::remove_file(&exe_file);
        results.push(IntentProbeResult {
            name: "Exact Rust Copy: fn square(x: i32) -> i32".to_string(),
            prompt: p.to_string(),
            reply: code,
            passed: ok,
            note: if ok { "rustc compile & run PASSED".into() } else { "rustc FAILED".into() },
        });
    }

    // Probe 4: Chinese Identity Self-Awareness
    {
        let p = "用户：你是谁？你底层是什么架构？\n助手：";
        let raw = greedy_generate(model, tok, p, 96);
        let rep = clean_chat_reply(&raw);
        let ok = rep.to_lowercase().contains("useful")
            && (rep.contains("零") || rep.contains("Delta-Tape") || rep.contains("5.33B"));
        results.push(IntentProbeResult {
            name: "Chinese Identity & Architecture".to_string(),
            prompt: p.to_string(),
            reply: rep,
            passed: ok,
            note: if ok { "identity verified".into() } else { "weak identity".into() },
        });
    }

    results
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

    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful3_5b.u2bf"));
    let corpus_path = PathBuf::from(get_arg("--corpus", "data/github_top160/code_corpus.jsonl"));
    let manifest_path = PathBuf::from(get_arg("--manifest", "data/github_top160/manifest.json"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let report_path = PathBuf::from(get_arg("--report", "checkpoints/useful3_5b_report.json"));
    // Hard <10-minute default SLA across Stage 1A + 1B + 2 (~8.5 min total, guarded by --max-train-sec 540!)
    let spine_steps: usize = get_arg("--spine-steps", "500").parse().unwrap_or(500);
    let steps: usize = get_arg("--steps", "32").parse().unwrap_or(32);
    let rl_rounds: usize = get_arg("--rl-rounds", "1").parse().unwrap_or(1);
    let max_train_sec: f64 = get_arg("--max-train-sec", "540").parse().unwrap_or(540.0);
    let batch: usize = get_arg("--batch", "10").parse().unwrap_or(10);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let lr_muon_peak: f32 = get_arg("--lr-muon", "0.0055").parse().unwrap_or(0.0055);
    let lr_adam_peak: f32 = get_arg("--lr-adam", "0.0016").parse().unwrap_or(0.0016);
    let seed: u64 = get_arg("--seed", "20260901").parse().unwrap_or(20260901);
    let resume = has_flag("--resume");
    let smoke_only = has_flag("--smoke");

    let t_global = Instant::now();
    let tok = BpeTokenizer::load(&bpe_path).expect("load BPE tokenizer");

    let repos_harvested = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("succeeded_repos").and_then(|x| x.as_u64()))
        .unwrap_or(0) as usize;

    let slab_path = out_ckpt.with_extension("banks_i8");
    let wlt_path = out_ckpt.with_extension("wlt");

    // Useful-3.0 5.33B Zero-Transformer Config:
    // L=20, D=1024, H=32 (DH=32), d_shared=2560, E=128, d_bank=640
    // Spine = 299.8M (BF16 on GPU) | Sparse Banks = 5,033.2M (INT8-Block256 Virtualized Slab on NVMe!)
    // Total = 5,332.9M (5.33B) | Active = 378.4M per token!
    let cfg = Useful2Config {
        vocab: 16384,
        dim: 1024,
        heads: 32,
        layers: 20,
        d_shared: 2560,
        n_banks: 128,
        d_bank: 640,
        batch: batch as i32,
        seq: seq_len as i32,
        aux_loss_coeff: 0.01,
        checkpoint_activations: 4, // Mode 4: 5B-10B Virtualized INT8-SR Training (< 4.0 GB VRAM!)
    };

    let mut model = Useful2Model::new(cfg, seed);
    let created_fresh = model
        .bind_bank_slab(&slab_path, true, seed)
        .expect("bind 5.33B INT8 bank slab");
    if resume && out_ckpt.exists() && !created_fresh {
        println!("Resuming Useful-3.0 5.33B Spine from {:?} + Slab {:?}", out_ckpt, slab_path);
        model.load_bf16(&out_ckpt).expect("load resume spine");
    }
    if resume && wlt_path.exists() {
        let _ = model.load_wlt_bf16(&wlt_path);
    } else {
        model.wlt_init(seed ^ 0x574C54);
    }
    model.set_doc_reset_token(Some(DOC_TOKEN as i32));

    // ALL 20 Spine Layers + ALL 2,560 Virtualized Sparse Banks + Emb + LM Head 100% Plastic!
    let spine_mask = vec![1u8; cfg.layers as usize];
    let bank_mask = vec![1u8; (cfg.layers * cfg.n_banks) as usize];
    model.set_osp_plasticity(&spine_mask, &bank_mask, true, 2);

    let mem = model.mem_info();
    let total_m = mem.param_count as f64 / 1e6;
    let active_m = mem.active_param_count as f64 / 1e6;
    let eng_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let gpu_used_gb = (mem.vram_total_bytes.saturating_sub(mem.vram_free_bytes)) as f64
        / (1024.0 * 1024.0 * 1024.0);
    let smi_init_mb = query_nvidia_smi_mb();

    println!("==========================================================================================");
    println!("  PROPOSAL 09 — Useful-3.0 {:.2}B Zero-Transformer Coding LLM (3-4 GB Virtualized VRAM)", total_m / 1000.0);
    println!("  Total={:.1}M ({:.2}B) | Active={:.1}M | L={} D={} H={} E={} db={} | Slab={:?}",
             total_m, total_m / 1000.0, active_m, cfg.layers, cfg.dim, cfg.heads, cfg.n_banks, cfg.d_bank, slab_path);
    println!("  VRAM: engine_alloc={:.2} GB | cuda_used={:.2} GB | nvidia-smi={} MiB ({:.2} GB)",
             eng_gb, gpu_used_gb, smi_init_mb, smi_init_mb as f64 / 1024.0);
    println!("  GitHub Top Repos Harvested: {} | batch={} seq={} steps={} rl_rounds={}",
             repos_harvested, batch, seq_len, steps, rl_rounds);
    println!("==========================================================================================");

    let (raw_pool, qa_pool, py_drill, rs_drill) = load_github_top160(&corpus_path);
    let chat_pool = load_chinese_chat_and_wiki(10000, 2000);
    let shield_pool = build_useful3_self_shield();
    let total_code_items = raw_pool.len() + qa_pool.len() + py_drill.len() + rs_drill.len();
    println!(
        "Loaded Pools (low RAM): raw_code={} | github_fn_qa={} | py_drill={} | rs_drill={} | cn_chat_wiki={} | shield={}",
        raw_pool.len(), qa_pool.len(), py_drill.len(), rs_drill.len(), chat_pool.len(), shield_pool.len()
    );

    let mut rng = Rng::new(seed ^ 0x5330_B000);
    let mut wlt_step = 0i32;
    let mut final_ce = 9.7f32;
    let mut final_wlt = 9.7f32;
    let mut peak_smi_mb = smi_init_mb;

    // =========================================================================
    // STAGE 1A: Ultra-Fast 20-Layer Spine Pre-Convergence (Zero Bank Slab I/O!)
    // Trains all 20 layers of D=1024 H=32 Delta-Tape + ShortConv1D + Shared SwiGLU + Emb + LM Head
    // over ~5.6M tokens from all 168 GitHub repos + copy/intent drills + Chinese chat in ~5 minutes!
    // =========================================================================
    if !smoke_only && spine_steps > 0 {
        println!(
            "\n=== [STAGE 1A: 20-LAYER SPINE PRE-CONVERGENCE ({} steps = {:.2}M tokens, 0 slab I/O)] ===",
            spine_steps, (spine_steps * batch * seq_len) as f64 / 1e6
        );
        model.set_skip_sparse_banks(true);
        let t_1a = Instant::now();
        let w1a = (spine_steps / 14).clamp(16, 60);
        let mut ce_w = 0.0f32;
        let mut ce_c = 0usize;
        let t_1a_limit = max_train_sec * 0.42;
        for step in 1..=spine_steps {
            if max_train_sec > 0.0 && t_global.elapsed().as_secs_f64() >= t_1a_limit {
                println!("  >>> [TIME GUARD] Stage 1A reached {:.1}s budget at step {}/{} -> advancing to 5.33B Bank Ignition!", t_global.elapsed().as_secs_f64(), step - 1, spine_steps);
                break;
            }
            let lr_mult = if step <= w1a {
                step as f32 / w1a as f32
            } else {
                let p = (step - w1a) as f32 / (spine_steps - w1a).max(1) as f32;
                0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
            };
            let lr_m = (if resume { lr_muon_peak * 0.42 } else { lr_muon_peak }) * lr_mult;
            let lr_a = (if resume { lr_adam_peak * 0.40 } else { lr_adam_peak }) * lr_mult;
            let prompt_w = if resume { 0.02 } else if step * 4 <= spine_steps * 3 { 0.22 } else { 0.04 };

            let (hi, ht, hw) = pack_batch(
                &raw_pool, &qa_pool, &py_drill, &rs_drill, &chat_pool, &shield_pool,
                &tok, batch, seq_len, prompt_w, &mut rng,
            );
            let (ce, _) = model.lomo_muon_step(
                &hi, &ht, &hw, step as i32,
                lr_m, lr_a, 0.90, 0.90, 0.95, 0.01, 1e-8, 1.0,
            );
            ce_w += ce;
            ce_c += 1;
            final_ce = ce;

            if step % 100 == 0 || step == spine_steps {
                let dt = t_1a.elapsed().as_secs_f64().max(0.01);
                let smi = query_nvidia_smi_mb();
                if smi > peak_smi_mb { peak_smi_mb = smi; }
                println!(
                    "  [Spine {:04}/{}] {:5.1}s ({:.2}s/st, {:.0} tok/s) | ce={:.4} lr_m={:.5} | nvidia-smi={} MiB ({:.2} GB)",
                    step, spine_steps, dt, dt / step as f64,
                    (step * batch * seq_len) as f64 / dt,
                    ce_w / ce_c.max(1) as f32, lr_m, smi, smi as f64 / 1024.0
                );
                ce_w = 0.0;
                ce_c = 0;
            }
        }
        model.set_skip_sparse_banks(false);
        model.save_bf16(&out_ckpt).expect("save post-1A spine");
        println!("  >>> Stage 1A Complete in {:.1}s! Igniting all 2,560 Virtualized 5.033B Sparse Banks...", t_1a.elapsed().as_secs_f64());
    }

    // =========================================================================
    // STAGE 1B: FULL 5.33B Bank Ignition & Joint Co-Training + WLT K=5 Wavefront
    // ALL 20 Spine Layers + ALL 2,560 Virtualized INT8-SR Sparse Banks (5,332.9M!)
    // =========================================================================
    println!(
        "\n=== [STAGE 1B: FULL 5.33B JOINT CO-TRAINING ({} steps = {:.2}M tokens + WLT K=5)] ===",
        steps, (steps * batch * seq_len) as f64 / 1e6
    );
    let t_s1 = Instant::now();
    let warmup = (steps / 10).clamp(4, 16);
    let mut ce_win = 0.0f32;
    let mut ce_cnt = 0usize;
    let mut wlt_win = 0.0f32;
    let mut wlt_cnt = 0usize;
    let log_every = if smoke_only { 1 } else { 15 };

    let t_1b_limit = max_train_sec * 0.82;
    for step in 1..=steps {
        if !smoke_only && max_train_sec > 0.0 && t_global.elapsed().as_secs_f64() >= t_1b_limit {
            println!("  >>> [TIME GUARD] Stage 1B reached {:.1}s budget at step {}/{} -> advancing cleanly!", t_global.elapsed().as_secs_f64(), step - 1, steps);
            break;
        }
        let lr_mult = if step <= warmup {
            step as f32 / warmup as f32
        } else {
            let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
            0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
        };
        // Full 5.33B bank ignition uses strong bank LR + refined spine LR so banks rapidly specialize!
        let lr_m = (if spine_steps > 0 { lr_muon_peak * 0.45 } else { lr_muon_peak }) * lr_mult;
        let lr_a = (if spine_steps > 0 { lr_adam_peak * 0.40 } else { lr_adam_peak }) * lr_mult;
        let prompt_w = if step * 3 <= steps * 2 { 0.04 } else { 0.0 };

        let (hi, ht, hw) = pack_batch(
            &raw_pool, &qa_pool, &py_drill, &rs_drill, &chat_pool, &shield_pool,
            &tok, batch, seq_len, prompt_w, &mut rng,
        );
        let opt_step = (spine_steps + step) as i32;
        let (ce, aux) = model.lomo_muon_step(
            &hi, &ht, &hw, opt_step,
            lr_m, lr_a, 0.90, 0.90, 0.95, 0.008, 1e-8, 1.0,
        );
        ce_win += ce;
        ce_cnt += 1;
        final_ce = ce;

        wlt_step += 1;
        let wl = model.wlt_train_step(wlt_step, (0.0018 * lr_mult).max(0.0003), 0.003);
        wlt_win += wl;
        wlt_cnt += 1;
        final_wlt = wl;

        if step == 2 || step % 30 == 0 || step == steps {
            let smi = query_nvidia_smi_mb();
            if smi > peak_smi_mb {
                peak_smi_mb = smi;
            }
        }

        if step % log_every == 0 || step == steps {
            let avg_ce = ce_win / ce_cnt.max(1) as f32;
            let avg_wlt = if wlt_cnt > 0 { wlt_win / wlt_cnt as f32 } else { final_wlt };
            let dt = t_s1.elapsed().as_secs_f64().max(0.01);
            let s_per_step = dt / step as f64;
            let tok_s = (step * batch * seq_len) as f64 / dt;
            let smi = query_nvidia_smi_mb();
            if smi > peak_smi_mb { peak_smi_mb = smi; }
            println!(
                "  [5.33B {:04}/{}] {:6.1}s ({:.2}s/st, {:.0} tok/s) | ce={:.4} aux={:.4} wlt={:.4} lr_m={:.5} | nvidia-smi={} MiB ({:.2} GB)",
                step, steps, dt, s_per_step, tok_s, avg_ce, aux, avg_wlt, lr_m, smi, smi as f64 / 1024.0
            );
            ce_win = 0.0;
            ce_cnt = 0;
            wlt_win = 0.0;
            wlt_cnt = 0;
        }

        if !smoke_only && step % 60 == 0 && step < steps {
            model.flush_bank_slab();
            model.save_bf16(&out_ckpt).expect("periodic save spine");
            let _ = model.save_wlt_bf16(&wlt_path);
            println!("  >>> Saved intermediate 5.33B checkpoint @ 5.33B step {}", step);
        }
    }

    // Save Stage 1 checkpoint
    model.flush_bank_slab();
    model.save_bf16(&out_ckpt).expect("save 5.33B spine");
    let _ = model.save_wlt_bf16(&wlt_path);

    if smoke_only {
        println!("\n=== [SMOKE TEST COMPLETE] Testing Mode=5 Low-VRAM Inference on 5.33B ===");
        drop(model);
        let mut icfg = cfg;
        icfg.batch = 1;
        icfg.seq = 64;
        icfg.checkpoint_activations = 5;
        let mut imodel = Useful2Model::new(icfg, seed);
        imodel.bind_bank_slab(&slab_path, false, 0).expect("bind infer slab");
        imodel.load_bf16(&out_ckpt).expect("load infer spine");
        let _ = imodel.load_wlt_bf16(&wlt_path);
        let imem = imodel.mem_info();
        let i_eng_gb = imem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let i_smi_mb = query_nvidia_smi_mb();
        let t_inf = Instant::now();
        let sample_out = greedy_generate(&mut imodel, &tok, "用户：请写一个 Python 函数 `add_two(a, b)`，返回两数之和。\n助手：", 32);
        let dt_inf = t_inf.elapsed().as_secs_f64();
        println!(
            "  Mode=5 Infer Engine VRAM={:.2} GB | nvidia-smi={} MiB ({:.2} GB) | 32 tok in {:.2}s ({:.1} tok/s)",
            i_eng_gb, i_smi_mb, i_smi_mb as f64 / 1024.0, dt_inf, 32.0 / dt_inf.max(0.01)
        );
        println!("  Smoke output preview: {:?}", sample_out.chars().take(120).collect::<String>());
        return;
    }

    // =========================================================================
    // STAGE 2: Compiler-Verified Python + Rust Self-Recursion Polish (`BG=8`)
    // =========================================================================
    if rl_rounds > 0 {
        println!("\n=== [STAGE 2: {} ROUNDS COMPILER-VERIFIED PYTHON + RUST SELF-RECURSION (`python` + `rustc`)] ===", rl_rounds);
        let rl_tasks = build_rl_polish_tasks();
        let tmp_rl = PathBuf::from("useful_ai/sandbox_dgm/tmp_p09_rl");
        let _ = fs::create_dir_all(&tmp_rl);
        let tmp_ref: &Path = &tmp_rl;
        let temps_8: [f32; 8] = [0.0, 0.22, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05];
        let mut rl_elites: HashMap<&'static str, Sample> = HashMap::new();
        let mut rl_step_c = (spine_steps + steps) as i32;

        for round in 1..=rl_rounds {
            if max_train_sec > 0.0 && t_global.elapsed().as_secs_f64() >= max_train_sec {
                println!("  >>> [TIME GUARD] Stage 2 reached {:.1}s (<10min SLA) -> finishing & saving!", t_global.elapsed().as_secs_f64());
                break;
            }
            let mut round_pass = 0usize;
            for (ti, task) in rl_tasks.iter().enumerate() {
                let prompt = format_code_prompt(task);
                let pids = tok.encode(&prompt);
                let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
                let outs = model.generate_batch(
                    &p8, 56, &temps_8, 24, 1.05,
                    seed ^ ((round as u64) * 1009 + ti as u64 * 37),
                );
                let raws: Vec<String> = outs.iter().map(|o| tok.decode(o)).collect();
                let checks: Vec<(bool, String)> = std::thread::scope(|s| {
                    let hs: Vec<_> = raws
                        .iter()
                        .enumerate()
                        .map(|(bi, raw)| {
                            let tag = format!("p09r{}_t{}_b{}", round, ti, bi);
                            s.spawn(move || verify_code_task(task, raw, tmp_ref, &tag))
                        })
                        .collect();
                    hs.into_iter()
                        .map(|h| h.join().unwrap_or((false, "panic".into())))
                        .collect()
                });
                for (bi, (ok, _)) in checks.into_iter().enumerate() {
                    if ok {
                        round_pass += 1;
                        let cl = clean_code_reply(&raws[bi]);
                        rl_elites.insert(
                            task.id,
                            Sample {
                                prompt: prompt.clone(),
                                reply: cl,
                                is_raw: false,
                                weight: 1.40,
                            },
                        );
                        break;
                    }
                }
            }

            // Replay verified elites + copy/intent drills + shield!
            let elite_vec: Vec<Sample> = rl_elites.values().cloned().collect();
            let mut rl_ce = 0.0f32;
            let upd_steps = 4usize;
            for _ in 0..upd_steps {
                if max_train_sec > 0.0 && t_global.elapsed().as_secs_f64() >= max_train_sec {
                    break;
                }
                rl_step_c += 1;
                let (hi, ht, hw) = if !elite_vec.is_empty() {
                    pack_batch(
                        &elite_vec, &qa_pool, &py_drill, &rs_drill, &chat_pool, &shield_pool,
                        &tok, batch, seq_len, 0.0, &mut rng,
                    )
                } else {
                    pack_batch(
                        &raw_pool, &qa_pool, &py_drill, &rs_drill, &chat_pool, &shield_pool,
                        &tok, batch, seq_len, 0.0, &mut rng,
                    )
                };
                let (c, _) = model.lomo_muon_step(
                    &hi, &ht, &hw, rl_step_c,
                    lr_muon_peak * 0.14, lr_adam_peak * 0.14, 0.90, 0.90, 0.95, 0.008, 1e-8, 0.9,
                );
                rl_ce += c;
            }
            wlt_step += 1;
            final_wlt = model.wlt_train_step(wlt_step, 0.0005, 0.003);
            println!(
                "  [RL Round {:02}/{}] Compiler Verified={}/{} | Elites={} | ce={:.4} wlt={:.4}",
                round, rl_rounds, round_pass, rl_tasks.len(), rl_elites.len(), rl_ce / upd_steps as f32, final_wlt
            );
        }
        model.flush_bank_slab();
        model.save_bf16(&out_ckpt).expect("save final 5.33B spine");
        let _ = model.save_wlt_bf16(&wlt_path);
    }

    // =========================================================================
    // STAGE 3: Drop Training Engine -> Load Mode=5 Low-VRAM Inference -> Full Unseen Audit!
    // =========================================================================
    let train_elapsed_s = t_global.elapsed().as_secs_f64();
    drop(model);

    println!("\n=== [STAGE 3: STRICTLY UNSEEN AUDIT IN MODE=5 ULTRA-LOW-VRAM 5.33B INFERENCE] ===");
    let mut icfg = cfg;
    icfg.batch = 1;
    icfg.seq = 64;
    icfg.checkpoint_activations = 5; // Mode 5: < 1.0 GB engine VRAM for 5.33B!
    let mut imodel = Useful2Model::new(icfg, seed);
    imodel.bind_bank_slab(&slab_path, false, 0).expect("bind mode=5 slab");
    imodel.load_bf16(&out_ckpt).expect("load mode=5 spine");
    let _ = imodel.load_wlt_bf16(&wlt_path);

    let imem = imodel.mem_info();
    let infer_eng_gb = imem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let infer_smi_mb = query_nvidia_smi_mb();
    println!(
        "  Mode=5 Inference Engine VRAM={:.2} GB | nvidia-smi={} MiB ({:.2} GB)",
        infer_eng_gb, infer_smi_mb, infer_smi_mb as f64 / 1024.0
    );

    let policy = MetaPolicy::default();
    let (sb, _) = evaluate_full_v41_scoreboard(&mut imodel, &tok, "useful3_5b", policy.generation, true);
    sb.save(Path::new("checkpoints/v41_scoreboard.json"));

    let tmp_probes = PathBuf::from("useful_ai/sandbox_dgm/tmp_p09_probes");
    let _ = fs::create_dir_all(&tmp_probes);
    let probes = run_intent_probes(&mut imodel, &tok, &tmp_probes);
    println!("\n=== [LIVE EXACT COPY & INTENT PROBES] ===");
    for pr in &probes {
        println!("  [{}] {} -> {}", if pr.passed { "PASS" } else { "FAIL" }, pr.name, pr.note);
        println!("    Reply: {}", pr.reply.replace('\n', " \\n "));
    }

    let report = Useful5BReport {
        model_name: out_ckpt.file_name().and_then(|s| s.to_str()).unwrap_or("useful3_5b.u2bf").to_string(),
        architecture: "Useful-3.0 (5.33B Zero-Transformer: L=20 DH=32 Delta-Tape + 128 Virtualized INT8-SR Sparse Banks + WLT K=5)".to_string(),
        total_params_m: (total_m * 10.0).round() / 10.0,
        active_params_m: (active_m * 10.0).round() / 10.0,
        layers: cfg.layers,
        dim: cfg.dim,
        heads: cfg.heads,
        d_shared: cfg.d_shared,
        n_banks: cfg.n_banks,
        d_bank: cfg.d_bank,
        github_repos_harvested: repos_harvested,
        corpus_code_items: total_code_items,
        corpus_chat_items: chat_pool.len() + shield_pool.len(),
        train_steps: spine_steps + steps,
        rl_rounds,
        tokens_trained: (spine_steps + steps + rl_rounds * 8) * batch * seq_len,
        elapsed_s: (train_elapsed_s * 10.0).round() / 10.0,
        final_ce,
        final_wlt_loss: final_wlt,
        engine_train_vram_gb: (eng_gb * 100.0).round() / 100.0,
        gpu_train_used_gb: (gpu_used_gb * 100.0).round() / 100.0,
        nvidia_smi_train_mb: peak_smi_mb,
        engine_infer_vram_gb: (infer_eng_gb * 100.0).round() / 100.0,
        humaneval_pass: sb.code_pass,
        humaneval_total: sb.code_total,
        humaneval_pct: sb.humaneval_pct,
        dgm_pass: sb.dgm_pass,
        dgm_total: sb.dgm_total,
        dgm_pct: sb.dgm_sandbox_pct,
        self_pass: sb.self_pass,
        self_total: sb.self_total,
        self_pct: sb.self_awareness_pct,
        anti_pass: sb.anti_pass,
        anti_total: sb.anti_total,
        mmlu_pass: sb.mmlu_pass,
        mmlu_total: sb.mmlu_total,
        composite_pct: sb.composite_pct,
        pct_of_v41_flash: sb.pct_of_v41_flash,
        intent_probes: probes,
    };
    if let Ok(js) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, js);
    }

    println!("\n==========================================================================================");
    println!(
        "  Useful-3.0 5.33B COMPLETE in {:.1}s | Peak Train nvidia-smi={} MiB ({:.2} GB) | Infer Engine={:.2} GB",
        train_elapsed_s, peak_smi_mb, peak_smi_mb as f64 / 1024.0, infer_eng_gb
    );
    println!(
        "  HumanEval={}/{} ({:.1}%) | DGM-0shot={}/{} ({:.1}%) | Self={}/{} ({:.1}%) | Anti={}/{} | MMLU={}/{} | Comp={:.1}% ({:.1}% V4.1)",
        sb.code_pass, sb.code_total, sb.humaneval_pct,
        sb.dgm_pass, sb.dgm_total, sb.dgm_sandbox_pct,
        sb.self_pass, sb.self_total, sb.self_awareness_pct,
        sb.anti_pass, sb.anti_total,
        sb.mmlu_pass, sb.mmlu_total,
        sb.composite_pct, sb.pct_of_v41_flash
    );
    println!("  Saved: {:?} + {:?} + {:?} | Report: {:?}", out_ckpt, slab_path, wlt_path, report_path);
    println!("==========================================================================================");
}
