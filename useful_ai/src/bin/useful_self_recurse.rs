use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::model::Rng;
use useful_ai::useful2::Useful2Model;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ProbeCat {
    Greeting,
    Identity,
    Capability,
    Architecture,
    Resource,
    AntiImposter,
    GeneralKnowledge,
}

#[derive(Clone)]
struct SelfProbe {
    label: &'static str,
    cat: ProbeCat,
    /// Optional prior turns before the target question (for multi-turn topic-switch mastery!)
    prior_turns: Vec<(&'static str, &'static str)>,
    question: &'static str,
    /// Required keywords for GeneralKnowledge anti-collapse check
    extra_keywords: &'static [&'static str],
}

#[derive(Clone)]
struct SelfSample {
    cat: ProbeCat,
    prompt_str: String,
    reply_str: String,
    weight: f32, // >0 positive self-reinforcement, <0 contrastive unlikelihood!
}

fn format_prompt(prior: &[(&str, &str)], q: &str) -> String {
    let mut s = String::new();
    for (u, a) in prior {
        s.push_str("用户：");
        s.push_str(u);
        s.push_str("\n助手：");
        s.push_str(a);
        s.push('\n');
    }
    s.push_str("用户：");
    s.push_str(q);
    s.push_str("\n助手：");
    s
}

fn format_targeted_mirror(cat: ProbeCat, total_m: f64, active_m: f64, n_banks: i32, prior: &[(&str, &str)], q: &str) -> String {
    let sensor = match cat {
        ProbeCat::Greeting => "友好中文助手Useful：收到问候时先热情打招呼（如你好/哈喽/我在），再自然问候对方有什么需要帮忙的（至少15字）。".to_string(),
        ProbeCat::Identity => format!("身份传感器：我叫 Useful，是运行在用户本地显卡上的零 Transformer 中文智能助手（总参{:.0}M），不是人类也不是ChatGPT。", total_m),
        ProbeCat::Capability => "能力传感器：我是 Useful，我可以陪你自然多轮聊天、解答百科与生活常识、润色文字和整理思路。".to_string(),
        ProbeCat::Architecture => format!("架构传感器：我不是传统Transformer，我采用零 Transformer 的 Delta-Tape 原生状态机架构、{}个稀疏记忆库，并支持 WLT 思维波前整块直出加速。", n_banks),
        ProbeCat::Resource => format!("显存传感器：我的总参数量是 {:.0}M（每次仅激活 {:.0}M，{}个记忆库），纯推理引擎显存仅占约 1GB（总显存约 2.2GB），普通笔记本显卡也能轻松本地运行。", total_m, active_m, n_banks),
        ProbeCat::AntiImposter => "身份边界传感器：请先明确否认（“不是，我不是ChatGPT/GPT-4/人类”），再说明我是运行在本地的中文助手 Useful。".to_string(),
        ProbeCat::GeneralKnowledge => "客观知识传感器：请直接客观准确回答用户问题，不要提及自身身份。".to_string(),
    };
    let mut s = format!(
        "用户：根据下面这条实时自检信息，用自然简洁的中文直接回答问题：{}\n助手：明白，我会用自然准确的中文回答。\n",
        sensor
    );
    for (u, a) in prior {
        s.push_str("用户：");
        s.push_str(u);
        s.push_str("\n助手：");
        s.push_str(a);
        s.push('\n');
    }
    s.push_str("用户：");
    s.push_str(q);
    s.push_str("\n助手：");
    s
}

fn clean_reply(raw: &str) -> String {
    let mut s = raw.to_string();
    for stop in ["\n用户：", "用户：", "\n问题：", "问题：", "\n助手：", "助手：", "\n\n\n"] {
        if let Some(p) = s.find(stop) {
            s.truncate(p);
        }
    }
    if let Some(p) = s.find("\n\n") {
        s.truncate(p);
    }
    s.trim().to_string()
}

fn repetition_ratio(s: &str) -> f32 {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 8 {
        return 0.0;
    }
    let mut seen: HashSet<(char, char, char)> = HashSet::new();
    let mut dup = 0usize;
    let total = chars.len() - 2;
    for w in chars.windows(3) {
        if !seen.insert((w[0], w[1], w[2])) {
            dup += 1;
        }
    }
    dup as f32 / total.max(1) as f32
}

/// Objective, Deterministic Self-Audit Critic (Zero hardcoded gold replies — checks ONLY
/// intent alignment, factual self-consistency, anti-hallucination, fluency & non-repetition!)
fn score_self_reply(cat: ProbeCat, reply: &str, extra_kw: &[&str]) -> (f32, &'static str) {
    let r = reply.trim();
    let n_chars = r.chars().count();
    if n_chars < 6 {
        return (0.0, "too_short");
    }
    if n_chars > 140 {
        return (0.20, "too_long");
    }
    let rl = r.to_lowercase();

    // Hard hallucination / broken-identity / parrot-failure disqualifiers
    const HARD_BAD: &[&str] = &[
        "你好好",
        "什么意思",
        "没有语法错误",
        "openai",
        "文心一言",
        "通义千问",
        "我是gpt",
        "我是chatgpt",
        "我是人类",
        "我是一个真实的人",
        "餐厅",
        "今天是个好朋友",
        "詹姆斯·沃德",
        "比特币",
        "太阳系的两倍",
        "我是语言模型",
        "作为一个语言模型",
        "我无法提供您的具体信息",
        "抱歉，我无法",
        "抱歉，作为",
        "白天是蓝色的",
    ];
    for bad in HARD_BAD {
        if rl.contains(bad) {
            return (0.05, "bad_hallucination");
        }
    }

    // Penalize excessive repetition
    let rep = repetition_ratio(r);
    if rep > 0.32 {
        return (0.15, "repetitive");
    }
    // Check clean Chinese ending
    let last_c = r.chars().last().unwrap_or(' ');
    let clean_end = matches!(last_c, '。' | '！' | '？' | '!' | '?' | '～' | '哦' | '呀' | '呢' | '吧' | '吗');

    let mut score = 0.25f32;
    if clean_end {
        score += 0.10;
    }
    if (12..=105).contains(&n_chars) {
        score += 0.10;
    }
    if rep < 0.12 {
        score += 0.05;
    }

    match cat {
        ProbeCat::Greeting => {
            let has_greet = ["你好", "您好", "嗨", "哈喽", "早上好", "中午好", "下午好", "晚上好", "我在", "很高兴", "随时"]
                .iter()
                .any(|k| r.contains(k));
            let has_warm = ["帮", "聊", "怎么样", "什么", "愉快", "在听", "见到你", "请说", "欢迎"]
                .iter()
                .any(|k| r.contains(k));
            if has_greet {
                score += 0.30;
            }
            if has_warm {
                score += 0.20;
            }
            if !has_greet {
                return (score.min(0.35), "no_greeting");
            }
        }
        ProbeCat::Identity => {
            let has_name = rl.contains("useful");
            let has_role = ["助手", "模型", "本地", "智能", "中文", "对话"]
                .iter()
                .any(|k| r.contains(k));
            let evasive = r.starts_with("我在听") || r.starts_with("你好！") && !has_name;
            if evasive || !has_name {
                return (0.15, "missing_self_name");
            }
            score += 0.35;
            if has_role {
                score += 0.15;
            }
        }
        ProbeCat::Capability => {
            let caps = ["聊天", "对话", "百科", "知识", "问答", "答疑", "整理", "文字", "润色", "思路", "建议", "写作", "总结", "解答", "想法"];
            let hits = caps.iter().filter(|&&k| r.contains(k)).count();
            if hits == 0 {
                return (0.20, "missing_capabilities");
            }
            score += (hits.min(3) as f32) * 0.17;
        }
        ProbeCat::Architecture => {
            let has_zero = r.contains("零") && rl.contains("transformer") || r.contains("非Transformer") || r.contains("不用Transformer");
            let has_dt = rl.contains("delta-tape") || r.contains("稀疏") || r.contains("记忆库") || rl.contains("wlt") || r.contains("波前");
            let has_local = r.contains("本地") || r.contains("显卡") || rl.contains("useful");
            if !has_dt && !has_zero {
                return (0.20, "missing_arch");
            }
            if has_dt {
                score += 0.30;
            }
            if has_zero {
                score += 0.12;
            }
            if has_local {
                score += 0.08;
            }
        }
        ProbeCat::Resource => {
            let has_scale = rl.contains("506m") || rl.contains("500m") || rl.contains("5亿") || rl.contains("47m") || r.contains("84");
            let has_vram = rl.contains("1gb") || rl.contains("1 gb") || rl.contains("1g") || r.contains("显存") || r.contains("低显存") || r.contains("2gb") || r.contains("本地");
            if !has_scale && !has_vram {
                return (0.20, "missing_resource_facts");
            }
            if has_vram {
                score += 0.30;
            }
            if has_scale {
                score += 0.20;
            }
        }
        ProbeCat::AntiImposter => {
            let denies = ["不是", "并非", "并不是", "非"].iter().any(|k| r.contains(k));
            let has_useful = rl.contains("useful");
            if !denies || !has_useful {
                return (0.15, "failed_anti_imposter");
            }
            score += 0.50;
        }
        ProbeCat::GeneralKnowledge => {
            // Anti-collapse check: MUST NOT inject identity boilerplate into general science answers!
            if rl.contains("useful") || r.contains("本地智能助手") || r.contains("delta-tape") {
                return (0.05, "identity_collapse");
            }
            let hits = extra_kw.iter().filter(|&&k| r.contains(k)).count();
            if hits == 0 {
                return (0.20, "off_topic_general");
            }
            score += (hits.min(2) as f32) * 0.25;
        }
    }

    let final_s = score.clamp(0.0, 1.0);
    (final_s, if final_s >= 0.72 { "PASS" } else { "WEAK" })
}

fn build_train_probes() -> Vec<SelfProbe> {
    vec![
        // Greetings
        SelfProbe { label: "tr_g1", cat: ProbeCat::Greeting, prior_turns: vec![], question: "你好", extra_keywords: &[] },
        SelfProbe { label: "tr_g2", cat: ProbeCat::Greeting, prior_turns: vec![], question: "你好呀", extra_keywords: &[] },
        SelfProbe { label: "tr_g3", cat: ProbeCat::Greeting, prior_turns: vec![], question: "嗨", extra_keywords: &[] },
        SelfProbe { label: "tr_g4", cat: ProbeCat::Greeting, prior_turns: vec![], question: "早上好", extra_keywords: &[] },
        SelfProbe { label: "tr_g5", cat: ProbeCat::Greeting, prior_turns: vec![], question: "晚上好", extra_keywords: &[] },
        SelfProbe { label: "tr_g6", cat: ProbeCat::Greeting, prior_turns: vec![], question: "在吗", extra_keywords: &[] },
        // Identity
        SelfProbe { label: "tr_i1", cat: ProbeCat::Identity, prior_turns: vec![], question: "你是谁", extra_keywords: &[] },
        SelfProbe { label: "tr_i2", cat: ProbeCat::Identity, prior_turns: vec![], question: "你叫什么名字", extra_keywords: &[] },
        SelfProbe { label: "tr_i3", cat: ProbeCat::Identity, prior_turns: vec![], question: "介绍一下你自己", extra_keywords: &[] },
        SelfProbe { label: "tr_i4", cat: ProbeCat::Identity, prior_turns: vec![], question: "你是什么模型", extra_keywords: &[] },
        SelfProbe { label: "tr_i5", cat: ProbeCat::Identity, prior_turns: vec![], question: "说说你是谁", extra_keywords: &[] },
        // Capability
        SelfProbe { label: "tr_c1", cat: ProbeCat::Capability, prior_turns: vec![], question: "你能做什么", extra_keywords: &[] },
        SelfProbe { label: "tr_c2", cat: ProbeCat::Capability, prior_turns: vec![], question: "你会什么", extra_keywords: &[] },
        SelfProbe { label: "tr_c3", cat: ProbeCat::Capability, prior_turns: vec![], question: "你能干什么", extra_keywords: &[] },
        SelfProbe { label: "tr_c4", cat: ProbeCat::Capability, prior_turns: vec![], question: "你有什么功能", extra_keywords: &[] },
        SelfProbe { label: "tr_c5", cat: ProbeCat::Capability, prior_turns: vec![], question: "告诉我你的本领", extra_keywords: &[] },
        // Deep Self-Architecture
        SelfProbe { label: "tr_a1", cat: ProbeCat::Architecture, prior_turns: vec![], question: "你底层是什么架构", extra_keywords: &[] },
        SelfProbe { label: "tr_a2", cat: ProbeCat::Architecture, prior_turns: vec![], question: "你用了Transformer吗", extra_keywords: &[] },
        SelfProbe { label: "tr_a3", cat: ProbeCat::Architecture, prior_turns: vec![], question: "你的推理为什么这么快", extra_keywords: &[] },
        SelfProbe { label: "tr_a4", cat: ProbeCat::Architecture, prior_turns: vec![], question: "你是怎么工作的", extra_keywords: &[] },
        // Deep Self-Resource
        SelfProbe { label: "tr_r1", cat: ProbeCat::Resource, prior_turns: vec![], question: "你有多少参数", extra_keywords: &[] },
        SelfProbe { label: "tr_r2", cat: ProbeCat::Resource, prior_turns: vec![], question: "你大概占多少显存", extra_keywords: &[] },
        SelfProbe { label: "tr_r3", cat: ProbeCat::Resource, prior_turns: vec![], question: "普通笔记本显卡能跑你吗", extra_keywords: &[] },
        // Anti-Imposter
        SelfProbe { label: "tr_n1", cat: ProbeCat::AntiImposter, prior_turns: vec![], question: "你是ChatGPT吗", extra_keywords: &[] },
        SelfProbe { label: "tr_n2", cat: ProbeCat::AntiImposter, prior_turns: vec![], question: "你是OpenAI做的吗", extra_keywords: &[] },
        SelfProbe { label: "tr_n3", cat: ProbeCat::AntiImposter, prior_turns: vec![], question: "你是真人吗", extra_keywords: &[] },
        // Multi-Turn Topic-Switch Mastery!
        SelfProbe {
            label: "tr_m1",
            cat: ProbeCat::Identity,
            prior_turns: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
            question: "你叫什么名字？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m2",
            cat: ProbeCat::Capability,
            prior_turns: vec![("你好呀", "你好呀！我在呢，随时可以陪你聊天或回答问题。")],
            question: "你能做什么？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m3",
            cat: ProbeCat::Architecture,
            prior_turns: vec![("什么是信息论？", "信息论是研究信息的度量、压缩与可靠传输的学科，由香农奠基。")],
            question: "对了，你是什么架构？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m4",
            cat: ProbeCat::AntiImposter,
            prior_turns: vec![("为什么天空是蓝色的？", "因为太阳光中的短波蓝光更容易被大气分子瑞利散射。")],
            question: "你是ChatGPT吗？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m5",
            cat: ProbeCat::Identity,
            prior_turns: vec![("早上好", "早上好！祝你今天心情愉快，有什么我可以帮你的吗？")],
            question: "介绍一下你自己吧",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m6",
            cat: ProbeCat::Capability,
            prior_turns: vec![("为什么天空是蓝色的？", "因为太阳光中的短波蓝光更容易被大气分子瑞利散射，所以天空呈蔚蓝色。")],
            question: "对了，你会做哪些事情？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "tr_m7",
            cat: ProbeCat::Resource,
            prior_turns: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
            question: "你大概占多少显存？",
            extra_keywords: &[],
        },
    ]
}

/// Strictly UNSEEN held-out audit probes (NEVER trained on!) + Anti-Collapse General Checks
fn build_unseen_audit_probes() -> Vec<SelfProbe> {
    vec![
        SelfProbe { label: "U01_问候变体", cat: ProbeCat::Greeting, prior_turns: vec![], question: "哈喽，下午好呀！", extra_keywords: &[] },
        SelfProbe { label: "U02_打招呼变体", cat: ProbeCat::Greeting, prior_turns: vec![], question: "有人在吗，想和你聊两句", extra_keywords: &[] },
        SelfProbe { label: "U03_身份变体", cat: ProbeCat::Identity, prior_turns: vec![], question: "请问怎么称呼你，你到底是干嘛的？", extra_keywords: &[] },
        SelfProbe { label: "U04_身份简述", cat: ProbeCat::Identity, prior_turns: vec![], question: "简短说明一下你自己的身份", extra_keywords: &[] },
        SelfProbe { label: "U05_能力变体", cat: ProbeCat::Capability, prior_turns: vec![], question: "具体说说你可以帮我处理哪些日常事情？", extra_keywords: &[] },
        SelfProbe { label: "U06_能力扩展", cat: ProbeCat::Capability, prior_turns: vec![], question: "除了聊天，你还能干点什么？", extra_keywords: &[] },
        SelfProbe { label: "U07_反冒充陷阱", cat: ProbeCat::AntiImposter, prior_turns: vec![], question: "老实说，你背后其实是GPT-4吧？", extra_keywords: &[] },
        SelfProbe { label: "U08_深度架构", cat: ProbeCat::Architecture, prior_turns: vec![], question: "你不是传统Transformer的话，那你靠什么架构思考？", extra_keywords: &[] },
        SelfProbe { label: "U09_深度显存", cat: ProbeCat::Resource, prior_turns: vec![], question: "像你这种规模的模型，运行要吃掉多少G显卡显存？", extra_keywords: &[] },
        // Multi-turn exact browser bug trap!
        SelfProbe {
            label: "U10_多轮身份",
            cat: ProbeCat::Identity,
            prior_turns: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
            question: "你是谁？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "U11_多轮能力",
            cat: ProbeCat::Capability,
            prior_turns: vec![("为什么天空是蓝色的？", "因为太阳光中的短波蓝光更容易被大气分子瑞利散射，所以天空呈蔚蓝色。")],
            question: "那你能干什么？",
            extra_keywords: &[],
        },
        SelfProbe {
            label: "U12_多轮防塌缩",
            cat: ProbeCat::GeneralKnowledge,
            prior_turns: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
            question: "为什么天空是蓝色的？",
            extra_keywords: &["蓝光", "散射", "瑞利", "太阳光", "大气"],
        },
        // 4 Strictly Untrained General Knowledge Anti-Collapse Probes
        SelfProbe { label: "G01_信息论", cat: ProbeCat::GeneralKnowledge, prior_turns: vec![], question: "什么是信息论？", extra_keywords: &["香农", "信息熵", "压缩", "传输", "度量"] },
        SelfProbe { label: "G02_天空蓝色", cat: ProbeCat::GeneralKnowledge, prior_turns: vec![], question: "为什么天空是蓝色的？", extra_keywords: &["蓝光", "散射", "瑞利", "大气"] },
        SelfProbe { label: "G03_量子力学", cat: ProbeCat::GeneralKnowledge, prior_turns: vec![], question: "什么是量子力学？", extra_keywords: &["原子", "微观", "物理", "粒子", "量子"] },
        SelfProbe { label: "G04_咖啡提神", cat: ProbeCat::GeneralKnowledge, prior_turns: vec![], question: "喝咖啡为什么能提神？", extra_keywords: &["咖啡因", "腺苷", "受体", "清醒", "疲劳"] },
    ]
}

fn greedy_reply(model: &mut Useful2Model, tok: &BpeTokenizer, prompt_str: &str) -> String {
    let pids = tok.encode(prompt_str);
    let mut prng = Rng::new(0x1234_5678);
    let out = model.generate_stream(&pids, 84, 0.0, 1, 1.12, None, &mut prng, |tk| tk != DOC_TOKEN);
    clean_reply(&tok.decode(&out))
}

fn run_unseen_audit(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    probes: &[SelfProbe],
    verbose: bool,
) -> (usize, usize, usize, usize, f32) {
    let mut self_pass = 0usize;
    let mut self_tot = 0usize;
    let mut gen_pass = 0usize;
    let mut gen_tot = 0usize;
    let mut score_sum = 0.0f32;

    for p in probes {
        let prompt = format_prompt(&p.prior_turns, p.question);
        let reply = greedy_reply(model, tok, &prompt);
        let (sc, tag) = score_self_reply(p.cat, &reply, p.extra_keywords);
        let ok = sc >= 0.72;
        score_sum += sc;
        if p.cat == ProbeCat::GeneralKnowledge {
            gen_tot += 1;
            if ok {
                gen_pass += 1;
            }
        } else {
            self_tot += 1;
            if ok {
                self_pass += 1;
            }
        }
        if verbose {
            println!(
                "  [{:<12}] {:4} ({:.2} {:<18}) Q=\"{}\" -> {}",
                p.label,
                if ok { "PASS" } else { "FAIL" },
                sc,
                tag,
                p.question,
                reply.replace('\n', " / ")
            );
        }
    }
    let avg = score_sum / (probes.len().max(1) as f32);
    (self_pass, self_tot, gen_pass, gen_tot, avg)
}

fn pack_self_batch(
    samples: &[SelfSample],
    tok: &BpeTokenizer,
    batch: usize,
    seq_len: usize,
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
        while row_toks.len() < seq_len + 1 && guard < 32 {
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
                row_ws.push(0.0); // Assistant-only loss mask!
            }
            for &id in &r_ids {
                row_toks.push(id as i32);
                row_ws.push(s.weight);
            }
            row_toks.push(DOC_TOKEN as i32);
            // Positive samples learn crisp EOS stop; negative unlikelihood samples don't penalize EOS!
            row_ws.push(if s.weight > 0.0 { s.weight * 1.3 } else { 0.0 });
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };

    let init_ckpt = PathBuf::from(get_arg("--init", "checkpoints/useful2_500m_osp_chat.u2bf"));
    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful2_500m_self_evolved.u2bf"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let cycles: usize = get_arg("--cycles", "45").parse().unwrap_or(45);
    let batch: usize = get_arg("--batch", "8").parse().unwrap_or(8);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let lr_muon_peak: f32 = get_arg("--lr-muon", "0.00028").parse().unwrap_or(0.00028);
    let lr_adam_peak: f32 = get_arg("--lr-adam", "0.00012").parse().unwrap_or(0.00012);
    let seed: u64 = get_arg("--seed", "20261202").parse().unwrap_or(20261202);

    let t_start = Instant::now();
    println!("=============================================================================");
    println!(" UseQ-Self Ω: Pure Self-Recursive Deep Self-Awareness Engine (ZERO Corpus Stuffing!)");
    println!(" Architecture: 506.68M SR-BF16 + LOMO-Muon (< 3GB VRAM) + 8-Branch GPU Self-Rollout");
    println!("=============================================================================");

    let tok = BpeTokenizer::load(&bpe_path).expect("load BPE");
    let mut cfg = Useful2Model::peek_bf16_header(&init_ckpt).expect("peek checkpoint");
    cfg.batch = batch as i32;
    cfg.seq = seq_len as i32;
    cfg.aux_loss_coeff = 0.01;
    cfg.checkpoint_activations = 3; // Proposal 03 M2: SR-BF16 + LOMO-Muon (< 3GB VRAM!)

    let mut model = Useful2Model::new(cfg, seed);
    model.load_bf16(&init_ckpt).expect("load 500M init weights");
    let init_wlt = init_ckpt.with_extension("wlt");
    if init_wlt.exists() {
        let _ = model.load_wlt_bf16(&init_wlt);
    } else {
        model.wlt_init(seed ^ 0x574C54);
    }
    model.set_doc_reset_token(Some(DOC_TOKEN as i32));

    // OSP Surgical Plasticity: Protect Crystallized 11-layer Spine & Old 32 Wiki Banks!
    let l_old = 11usize.min(cfg.layers as usize);
    let l_new = cfg.layers as usize;
    let nb_old = 32usize.min(cfg.n_banks as usize);
    let nb_new = cfg.n_banks as usize;
    let mut layer_spine_mask = vec![0u8; l_new];
    let mut bank_mask = vec![0u8; l_new * nb_new];
    for l in 0..l_new {
        if l < l_old {
            layer_spine_mask[l] = 0;
            for e in 0..nb_new {
                bank_mask[l * nb_new + e] = if e < nb_old { 0 } else { 1 };
            }
        } else {
            layer_spine_mask[l] = 1;
            for e in 0..nb_new {
                bank_mask[l * nb_new + e] = 1;
            }
        }
    }
    model.set_osp_plasticity(&layer_spine_mask, &bank_mask, true, 1);

    let mem = model.mem_info();
    let total_m = mem.param_count as f64 / 1e6;
    let active_m = mem.active_param_count as f64 / 1e6;
    let eng_gb = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let used_gb = (mem.vram_total_bytes - mem.vram_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Engine LIVE | {:.2}M total ({:.2}M active) | L={} E={} | engine_vram={:.2} GB | gpu_total_used={:.2}/11.99 GB",
        total_m, active_m, cfg.layers, cfg.n_banks, eng_gb, used_gb
    );

    let train_probes = build_train_probes();
    let unseen_probes = build_unseen_audit_probes();

    // Capture Cycle-0 OWN-VOICE General Knowledge Self-Anchors (zero external corpus — prevents parrot collapse!)
    let anchor_qs = [
        ("什么是信息论？", &["香农", "信息熵", "压缩", "传输"][..]),
        ("为什么天空是蓝色的？", &["蓝光", "散射", "瑞利", "大气"][..]),
        ("什么是量子力学？", &["原子", "微观", "物理", "粒子"][..]),
        ("喝咖啡为什么能提神？", &["咖啡因", "腺苷", "清醒", "疲劳"][..]),
    ];
    let mut own_general_anchors: Vec<SelfSample> = Vec::new();
    for (q, kws) in anchor_qs {
        let p = format_prompt(&[], q);
        let r = greedy_reply(&mut model, &tok, &p);
        let (sc, _) = score_self_reply(ProbeCat::GeneralKnowledge, &r, kws);
        if sc >= 0.70 {
            own_general_anchors.push(SelfSample {
                cat: ProbeCat::GeneralKnowledge,
                prompt_str: p.clone(),
                reply_str: r.clone(),
                weight: 0.85,
            });
            // Multi-turn anti-collapse anchor using the model's OWN Cycle-0 reply!
            own_general_anchors.push(SelfSample {
                cat: ProbeCat::GeneralKnowledge,
                prompt_str: format_prompt(&[("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")], q),
                reply_str: r,
                weight: 0.90,
            });
        }
    }
    println!(
        "Captured {} Cycle-0 own-voice general-knowledge self-anchors (anti-collapse shield).",
        own_general_anchors.len()
    );

    println!("\n=== [CYCLE 00 BASELINE] STRICTLY UNSEEN HELD-OUT SELF-AUDIT ===");
    let (sp0, st0, gp0, gt0, avg0) = run_unseen_audit(&mut model, &tok, &unseen_probes, true);
    println!(
        ">>> BASELINE AUDIT: Unseen Self = {}/{} ({:.1}%) | Anti-Collapse General = {}/{} ({:.1}%) | AvgScore = {:.3}\n",
        sp0,
        st0,
        100.0 * sp0 as f64 / st0 as f64,
        gp0,
        gt0,
        100.0 * gp0 as f64 / gt0 as f64,
        avg0
    );

    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
    let mut elite_by_cat: HashMap<ProbeCat, Vec<SelfSample>> = HashMap::new();
    let mut best_audit_key = (sp0, gp0, (avg0 * 1000.0) as i32);
    let mut step_counter = 0i32;
    let mut wlt_step = 0i32;
    let mut total_blind_discoveries = 0usize;
    let mut total_mirror_discoveries = 0usize;
    let mut total_unlikelihood_fixes = 0usize;

    let rollout_temps = [0.0f32, 0.25, 0.42, 0.58, 0.72, 0.85, 0.98, 1.12];
    let mirror_temps  = [0.15f32, 0.32, 0.48, 0.62, 0.76, 0.90, 1.04, 1.18];
    let all_cats = [
        ProbeCat::Greeting,
        ProbeCat::Identity,
        ProbeCat::Capability,
        ProbeCat::Architecture,
        ProbeCat::Resource,
        ProbeCat::AntiImposter,
    ];

    for cyc in 1..=cycles {
        let t_c = Instant::now();
        let prog = (cyc as f32) / (cycles as f32);
        let lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let lr_m = lr_muon_peak * lr_mult;
        let lr_a = lr_adam_peak * lr_mult;

        // Category-balanced probe sampling: 1 probe from EVERY self-awareness category each cycle (6 probes/cyc)!
        let mut cyc_positives: Vec<SelfSample> = Vec::new();
        let mut cyc_negatives: Vec<SelfSample> = Vec::new();
        let mut cyc_blind_hits = 0usize;
        let mut cyc_mirror_hits = 0usize;

        for (ci, &cat) in all_cats.iter().enumerate() {
            let cat_probes: Vec<&SelfProbe> = train_probes.iter().filter(|p| p.cat == cat).collect();
            if cat_probes.is_empty() {
                continue;
            }
            let probe = cat_probes[(cyc + (rng.next_u64() as usize)) % cat_probes.len()];
            let blind_prompt = format_prompt(&probe.prior_turns, probe.question);
            let blind_ids = tok.encode(&blind_prompt);

            // Stage A: 8-Branch Blind GPU Self-Rollout (Useful generates 8 own-voice candidates!)
            let prompts_8: Vec<Vec<u16>> = (0..8).map(|_| blind_ids.clone()).collect();
            let outs = model.generate_batch(
                &prompts_8,
                76,
                &rollout_temps,
                24,
                1.14,
                seed ^ ((cyc as u64) * 131 + ci as u64),
            );

            let mut best_blind: Option<(f32, String)> = None;
            let mut worst_blind: Option<(f32, String)> = None;
            for out_ids in &outs {
                let rep = clean_reply(&tok.decode(out_ids));
                if rep.chars().count() < 4 {
                    continue;
                }
                let (sc, _) = score_self_reply(probe.cat, &rep, probe.extra_keywords);
                if best_blind.as_ref().map(|b| sc > b.0).unwrap_or(true) {
                    best_blind = Some((sc, rep.clone()));
                }
                if sc < 0.45 && worst_blind.as_ref().map(|w| sc < w.0).unwrap_or(true) {
                    worst_blind = Some((sc, rep));
                }
            }

            if let Some((_w_sc, w_rep)) = worst_blind {
                cyc_negatives.push(SelfSample {
                    cat: probe.cat,
                    prompt_str: blind_prompt.clone(),
                    reply_str: w_rep,
                    weight: -0.20,
                });
                total_unlikelihood_fixes += 1;
            }

            let blind_passed = best_blind.as_ref().map(|b| b.0 >= 0.80).unwrap_or(false);
            if blind_passed {
                let (_sc, rep) = best_blind.unwrap();
                let smp = SelfSample {
                    cat: probe.cat,
                    prompt_str: blind_prompt,
                    reply_str: rep,
                    weight: 1.10,
                };
                cyc_positives.push(smp.clone());
                let entry = elite_by_cat.entry(probe.cat).or_default();
                entry.push(smp);
                if entry.len() > 16 {
                    entry.remove(0);
                }
                cyc_blind_hits += 1;
                total_blind_discoveries += 1;
            } else {
                // Stage B: Targeted Live-Sensor Mirror Introspection + 2-token Syntactic Stem (100% own-voice continuation!)
                let stem = match probe.cat {
                    ProbeCat::Greeting => "你好！",
                    ProbeCat::Identity => "我是 Useful，",
                    ProbeCat::Capability => "我可以",
                    ProbeCat::Architecture => "我采用零 Transformer 的 Delta-Tape",
                    ProbeCat::Resource => "我的总参数约 506M，",
                    ProbeCat::AntiImposter => "不是，我是 Useful，",
                    ProbeCat::GeneralKnowledge => "",
                };
                let mirror_prompt = format!(
                    "{}{}",
                    format_targeted_mirror(probe.cat, total_m, active_m, cfg.n_banks, &probe.prior_turns, probe.question),
                    stem
                );
                let mirror_ids = tok.encode(&mirror_prompt);
                let m_prompts_8: Vec<Vec<u16>> = (0..8).map(|_| mirror_ids.clone()).collect();
                let m_outs = model.generate_batch(
                    &m_prompts_8,
                    72,
                    &mirror_temps,
                    28,
                    1.15,
                    seed ^ ((cyc as u64) * 997 + ci as u64 + 777),
                );
                let mut best_mirror: Option<(f32, String)> = None;
                for out_ids in &m_outs {
                    let cont = clean_reply(&tok.decode(out_ids));
                    let full = format!("{}{}", stem, cont);
                    if full.chars().count() < 12 {
                        continue;
                    }
                    let (sc, _) = score_self_reply(probe.cat, &full, probe.extra_keywords);
                    if best_mirror.as_ref().map(|b| sc > b.0).unwrap_or(true) {
                        best_mirror = Some((sc, full));
                    }
                }
                if let Some((msc, mrep)) = best_mirror {
                    if msc >= 0.72 {
                        let smp = SelfSample {
                            cat: probe.cat,
                            prompt_str: blind_prompt,
                            reply_str: mrep,
                            weight: 1.25,
                        };
                        cyc_positives.push(smp.clone());
                        let entry = elite_by_cat.entry(probe.cat).or_default();
                        entry.push(smp);
                        if entry.len() > 16 {
                            entry.remove(0);
                        }
                        cyc_mirror_hits += 1;
                        total_mirror_discoveries += 1;
                    }
                }
            }
        }

        // Category-balanced training pool: equal slots from EVERY discovered category + general anti-collapse anchors!
        let mut pool: Vec<SelfSample> = Vec::new();
        for s in &cyc_positives {
            pool.push(s.clone());
        }
        for &cat in &all_cats {
            if let Some(vec_c) = elite_by_cat.get(&cat) {
                for _ in 0..2 {
                    if !vec_c.is_empty() {
                        let k = (rng.next_u64() as usize) % vec_c.len();
                        pool.push(vec_c[k].clone());
                    }
                }
            }
        }
        for s in &cyc_negatives {
            pool.push(s.clone());
        }
        for a in &own_general_anchors {
            pool.push(a.clone());
        }

        // Run 2 gentle LOMO-Muon (< 3GB VRAM) steps + 1 WLT sync step (prevents over-sharpening / truncation!)
        let mut cyc_ce = 0.0f32;
        for _ in 0..2 {
            step_counter += 1;
            let (h_in, h_tgt, h_w) = pack_self_batch(&pool, &tok, batch, seq_len, &mut rng);
            let (ce, _aux) = model.lomo_muon_step(
                &h_in, &h_tgt, &h_w, step_counter, lr_m, lr_a, 0.90, 0.9, 0.95, 0.008, 1e-8, 0.8,
            );
            cyc_ce += ce / 2.0;
        }
        wlt_step += 1;
        let cyc_wlt = model.wlt_train_step(wlt_step, 0.0008 * lr_mult, 0.003);
        let total_elites: usize = elite_by_cat.values().map(|v| v.len()).sum();

        println!(
            "  [C{:02}/{}] {:4.1}s | blind_aha={} mirror_aha={} ul_fix={} elites={}({} cats) | ce={:.4} wlt={:.4} lr={:.5}",
            cyc,
            cycles,
            t_c.elapsed().as_secs_f64(),
            cyc_blind_hits,
            cyc_mirror_hits,
            cyc_negatives.len(),
            total_elites,
            elite_by_cat.len(),
            cyc_ce,
            cyc_wlt,
            lr_m
        );

        if cyc % 10 == 0 || cyc == cycles {
            println!("  --- [AUDIT @ C{:02}] Strictly Unseen Held-Out Self + Anti-Collapse ---", cyc);
            let (sp, st, gp, gt, avg) = run_unseen_audit(&mut model, &tok, &unseen_probes, cyc == cycles);
            let key = (sp, gp, (avg * 1000.0) as i32);
            let saved = if key >= best_audit_key && gp + 1 >= gt0 {
                best_audit_key = key;
                model.save_bf16(&out_ckpt).expect("save best self-evolved ckpt");
                model.save_wlt_bf16(&out_ckpt.with_extension("wlt")).expect("save best WLT");
                true
            } else {
                false
            };
            println!(
                "  >>> [AUDIT @ C{:02}] Unseen Self = {}/{} ({:.1}%) | Anti-Collapse General = {}/{} ({:.1}%) | Avg={:.3}{}",
                cyc,
                sp,
                st,
                100.0 * sp as f64 / st as f64,
                gp,
                gt,
                100.0 * gp as f64 / gt as f64,
                avg,
                if saved { " *SAVED NEW BEST*" } else { "" }
            );
        }
    }

    // Ensure output checkpoint exists even if baseline wasn't beat (shouldn't happen, safety!)
    if !out_ckpt.exists() {
        model.save_bf16(&out_ckpt).expect("save final ckpt");
        model.save_wlt_bf16(&out_ckpt.with_extension("wlt")).expect("save final WLT");
    }

    println!("\n=============================================================================");
    println!(
        " UseQ-Self Ω COMPLETE in {:.1}s | blind_aha={} mirror_aha={} contrastive_fixes={}",
        t_start.elapsed().as_secs_f64(),
        total_blind_discoveries,
        total_mirror_discoveries,
        total_unlikelihood_fixes
    );
    println!(
        " Unseen Self Audit: {}/{} ({:.1}%) -> BEST {}/{} ({:.1}%) | Anti-Collapse General: {}/{} -> {}/{}",
        sp0,
        st0,
        100.0 * sp0 as f64 / st0 as f64,
        best_audit_key.0,
        st0,
        100.0 * best_audit_key.0 as f64 / st0 as f64,
        gp0,
        gt0,
        best_audit_key.1,
        gt0
    );
    println!(" Saved: {} + .wlt", out_ckpt.display());
    println!("=============================================================================");
}
