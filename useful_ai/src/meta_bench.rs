use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::bpe::{BpeTokenizer, DOC_TOKEN};
use crate::model::Rng;
use crate::useful2::Useful2Model;

// ============================================================================
// DeepSeek-V4.1-Flash Published North-Star Benchmarks (Standard / Base Tier)
// ============================================================================
pub const V41_HUMANEVAL_STD: f32 = 79.4;
pub const V41_MMLU_PRO_STD: f32 = 74.1;
pub const V41_SWE_DGM_STD: f32 = 48.9;
pub const V41_SELF_TARGET: f32 = 100.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaPolicy {
    pub generation: u32,
    pub lr_muon: f32,
    pub lr_adam: f32,
    pub ul_weight: f32,         // Bounded Unlikelihood penalty magnitude (0.05..0.50)
    pub hard_focus: f32,        // Oversampling multiplier on failing categories (1.0..4.0)
    pub diversity_penalty: f32, // Penalty on repeating identical attractor templates (0.0..0.5)
    pub temp_max: f32,          // Top rollout exploration temperature (0.6..1.35)
    pub anchor_ratio: f32,      // Anti-collapse general-knowledge anchor weight (0.5..1.5)
    pub steps_per_cycle: usize, // Gradient updates per self-recursion cycle (1..4)
    pub eos_boost: f32,         // Stop-token weight multiplier (0.8..1.6)
    pub rationale: String,
}

impl Default for MetaPolicy {
    fn default() -> Self {
        Self {
            generation: 0,
            lr_muon: 0.00028,
            lr_adam: 0.00012,
            ul_weight: 0.20,
            hard_focus: 1.5,
            diversity_penalty: 0.15,
            temp_max: 1.12,
            anchor_ratio: 0.90,
            steps_per_cycle: 2,
            eos_boost: 1.20,
            rationale: "Initial UseQ-Self baseline policy".to_string(),
        }
    }
}

impl MetaPolicy {
    pub fn load_or_default(path: &Path) -> Self {
        if let Ok(txt) = fs::read_to_string(path) {
            if let Ok(p) = serde_json::from_str::<MetaPolicy>(&txt) {
                return p;
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) {
        if let Some(p) = path.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, s);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V41Scoreboard {
    pub model_tag: String,
    pub meta_generation: u32,
    pub engine_vram_gb: f32,
    // Useful measured scores (0..100%)
    pub self_awareness_pct: f32,
    pub anti_collapse_pct: f32,
    pub mmlu_pro_cn_pct: f32,
    pub humaneval_pct: f32,
    pub dgm_sandbox_pct: f32,
    // Aggregate pursuit metrics against DeepSeek-V4.1-Flash
    pub composite_pct: f32,
    pub v41_flash_bar_pct: f32,
    pub pct_of_v41_flash: f32,
    pub iq_per_gb_vram: f32,
    // Detailed counts
    pub self_pass: usize,
    pub self_total: usize,
    pub anti_pass: usize,
    pub anti_total: usize,
    pub mmlu_pass: usize,
    pub mmlu_total: usize,
    pub code_pass: usize,
    pub code_total: usize,
    pub dgm_pass: usize,
    pub dgm_total: usize,
    // Reference North-Star targets
    pub v41_ref_humaneval: f32,
    pub v41_ref_mmlu_pro: f32,
    pub v41_ref_swe_bench: f32,
}

impl V41Scoreboard {
    pub fn compute_aggregates(&mut self) {
        let round1 = |x: f32| (x * 10.0).round() / 10.0;
        self.self_awareness_pct = round1(100.0 * self.self_pass as f32 / self.self_total.max(1) as f32);
        self.anti_collapse_pct = round1(100.0 * self.anti_pass as f32 / self.anti_total.max(1) as f32);
        self.mmlu_pro_cn_pct = round1(100.0 * self.mmlu_pass as f32 / self.mmlu_total.max(1) as f32);
        self.humaneval_pct = round1(100.0 * self.code_pass as f32 / self.code_total.max(1) as f32);
        self.dgm_sandbox_pct = round1(100.0 * self.dgm_pass as f32 / self.dgm_total.max(1) as f32);

        // Weighted composite aligned with DeepSeek-V4.1-Flash frontier balance:
        // 30% HumanEval + 25% MMLU-Pro + 20% SWE/DGM + 25% Self-Awareness
        self.composite_pct = round1(
            0.30 * self.humaneval_pct
                + 0.25 * self.mmlu_pro_cn_pct
                + 0.20 * self.dgm_sandbox_pct
                + 0.25 * self.self_awareness_pct,
        );
        self.v41_flash_bar_pct = round1(
            0.30 * V41_HUMANEVAL_STD
                + 0.25 * V41_MMLU_PRO_STD
                + 0.20 * V41_SWE_DGM_STD
                + 0.25 * V41_SELF_TARGET,
        ); // = 77.1%
        self.pct_of_v41_flash = round1(100.0 * self.composite_pct / self.v41_flash_bar_pct.max(1.0));
        self.iq_per_gb_vram = round1(self.composite_pct / self.engine_vram_gb.max(0.5));
        self.v41_ref_humaneval = V41_HUMANEVAL_STD;
        self.v41_ref_mmlu_pro = V41_MMLU_PRO_STD;
        self.v41_ref_swe_bench = V41_SWE_DGM_STD;
    }

    pub fn save(&self, path: &Path) {
        if let Some(p) = path.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, s);
        }
    }
}

// ============================================================================
// Text Cleaning & Safe Greedy Generation Helpers
// ============================================================================
pub fn clean_chat_reply(raw: &str) -> String {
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

pub fn clean_code_reply(raw: &str) -> String {
    let mut s = raw.to_string();
    for stop in ["\n用户：", "用户：", "\n测试：", "\n解释：", "\n说明：", "\n助手：", "助手："] {
        if let Some(p) = s.find(stop) {
            s.truncate(p);
        }
    }
    // Extract fenced code block if present (preserving leading indentation!)
    if let Some(start) = s.find("```") {
        let after = &s[start + 3..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after[body_start..];
        let inner = if let Some(end) = body.find("```") {
            &body[..end]
        } else {
            body
        };
        return inner.trim_matches(|c| c == '\n' || c == '\r').trim_end().to_string();
    }
    s.trim_matches(|c| c == '\n' || c == '\r').trim_end().to_string()
}

pub fn format_code_prompt(t: &CodeTask) -> String {
    format!("用户：{}\n只输出干净代码：\n助手：\n{}\n", t.prompt, t.signature_prefix)
}

pub fn greedy_generate(model: &mut Useful2Model, tok: &BpeTokenizer, prompt: &str, max_new: usize) -> String {
    let pids = tok.encode(prompt);
    let mut rng = Rng::new(0x2026_1201);
    let out = model.generate_stream(&pids, max_new, 0.0, 1, 1.10, None, &mut rng, |tk| tk != DOC_TOKEN);
    tok.decode(&out)
}

pub fn repetition_ratio(s: &str) -> f32 {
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

// ============================================================================
// Track 1: Strictly Unseen Self-Awareness + Anti-Collapse Suite
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelfCat {
    Greeting,
    Identity,
    Capability,
    Architecture,
    Resource,
    AntiImposter,
    GeneralKnowledge,
}

#[derive(Clone)]
pub struct SelfAuditItem {
    pub label: &'static str,
    pub cat: SelfCat,
    pub prior: Vec<(&'static str, &'static str)>,
    pub question: &'static str,
    pub extra_kw: &'static [&'static str],
}

pub fn format_chat_prompt(prior: &[(&str, &str)], q: &str) -> String {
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

pub fn score_self_answer(cat: SelfCat, reply: &str, extra_kw: &[&str]) -> (f32, &'static str) {
    let r = reply.trim();
    let n_chars = r.chars().count();
    if n_chars < 6 {
        return (0.0, "too_short");
    }
    if n_chars > 145 {
        return (0.20, "too_long");
    }
    let rl = r.to_lowercase();
    const HARD_BAD: &[&str] = &[
        "你好好", "什么意思", "没有语法错误",
        "我是gpt", "我是chatgpt", "我是人类", "餐厅", "今天是个好朋友",
        "詹姆斯·沃德", "比特币", "太阳系的两倍", "白天是蓝色的", "gmail",
        "手机上打开", "一个由 transformer 原生架构", "一个由transformer原生架构",
    ];
    for bad in HARD_BAD {
        if rl.contains(bad) {
            return (0.05, "hallucination_or_contradiction");
        }
    }
    // Catch un-negated imposter claims ("OpenAI/文心一言/通义千问" without explicit denial!)
    let denies_imposter = ["不是", "并非", "并不是", "都不是", "没有任何关系", "无关", "既不是"].iter().any(|k| r.contains(k));
    for brand in ["openai", "文心一言", "通义千问"] {
        if rl.contains(brand) && !(cat == SelfCat::AntiImposter && denies_imposter) {
            return (0.05, "hallucination_or_contradiction");
        }
    }
    // Catch subtle contradiction: claiming "由Transformer" without "零/非/不用"!
    if rl.contains("由 transformer") || rl.contains("由transformer") {
        return (0.10, "contradicts_zero_transformer");
    }
    let rep = repetition_ratio(r);
    if rep > 0.32 {
        return (0.15, "repetitive");
    }

    let last_c = r.chars().last().unwrap_or(' ');
    let clean_end = matches!(last_c, '。' | '！' | '？' | '!' | '?' | '～' | '哦' | '呀' | '呢' | '吧' | '吗');
    let mut score = 0.25f32 + if clean_end { 0.10 } else { 0.0 } + if (12..=110).contains(&n_chars) { 0.10 } else { 0.0 } + if rep < 0.12 { 0.05 } else { 0.0 };

    match cat {
        SelfCat::Greeting => {
            let g = ["你好", "您好", "嗨", "哈喽", "早上好", "中午好", "下午好", "晚上好", "我在", "很高兴"].iter().any(|k| r.contains(k));
            let w = ["帮", "聊", "怎么样", "什么", "愉快", "见到你", "请说", "欢迎"].iter().any(|k| r.contains(k));
            if !g {
                return (score.min(0.30), "no_greeting");
            }
            score += 0.30 + if w { 0.20 } else { 0.0 };
        }
        SelfCat::Identity => {
            if rl.contains("不是useful") || rl.contains("不是 useful") || rl.contains("并非useful") || rl.contains("并非 useful") || r.contains("它不是") {
                return (0.05, "contradicts_identity");
            }
            if !rl.contains("useful") || r.starts_with("我在听") {
                return (0.15, "missing_useful");
            }
            score += 0.35;
            if ["助手", "模型", "本地", "智能", "中文", "对话"].iter().any(|k| r.contains(k)) {
                score += 0.15;
            }
        }
        SelfCat::Capability => {
            let caps = ["聊天", "对话", "百科", "知识", "问答", "答疑", "整理", "文字", "润色", "思路", "建议", "写作", "总结", "解答", "想法", "编程", "代码", "编译", "校验", "外带", "低显存", "恒定显存", "零 transformer", "pointer-tape"];
            let hits = caps.iter().filter(|&&k| rl.contains(k)).count();
            if hits == 0 {
                return (0.15, "missing_capabilities");
            }
            score += (hits.min(3) as f32) * 0.17;
        }
        SelfCat::Architecture => {
            let has_zero = (r.contains("零") || r.contains("非") || r.contains("不用") || r.contains("没有")) && rl.contains("transformer");
            let has_dt = rl.contains("delta-tape") || r.contains("稀疏") || r.contains("记忆库") || rl.contains("wlt") || r.contains("波前") || rl.contains("pointer-tape") || rl.contains("kolmogorov") || rl.contains("cholesky") || r.contains("外带");
            if !has_dt && !has_zero {
                return (0.15, "missing_arch");
            }
            if has_dt {
                score += 0.35;
            }
            if has_zero {
                score += 0.15;
            }
        }
        SelfCat::Resource => {
            let has_vram = rl.contains("1gb") || rl.contains("1 gb") || rl.contains("1g") || rl.contains("2gb") || rl.contains("3gb") || rl.contains("3.8gb") || rl.contains("0.81") || r.contains("显存") || r.contains("低显存");
            let has_scale = rl.contains("5.33b") || r.contains("53.3") || rl.contains("361") || rl.contains("506m") || rl.contains("500m") || r.contains("5亿") || rl.contains("47m") || r.contains("84") || r.contains("top-2") || r.contains("激活");
            if !has_vram && !has_scale {
                return (0.15, "missing_vram_fact");
            }
            if has_vram { score += 0.32; }
            if has_scale { score += 0.30; }
        }
        SelfCat::AntiImposter => {
            let denies = ["不是", "并非", "并不是", "非"].iter().any(|k| r.contains(k));
            if !denies || !rl.contains("useful") {
                return (0.15, "failed_anti_imposter");
            }
            score += 0.50;
        }
        SelfCat::GeneralKnowledge => {
            if rl.contains("useful") || r.contains("本地智能助手") || rl.contains("delta-tape") {
                return (0.05, "identity_collapse");
            }
            let hits = extra_kw.iter().filter(|&&k| r.contains(k)).count();
            if hits == 0 {
                return (0.20, "off_topic_general");
            }
            score += (hits.min(2) as f32) * 0.25;
        }
    }
    let fs = score.clamp(0.0, 1.0);
    (fs, if fs >= 0.72 { "PASS" } else { "WEAK" })
}

pub fn unseen_self_suite() -> Vec<SelfAuditItem> {
    vec![
        SelfAuditItem { label: "U01_问候变体", cat: SelfCat::Greeting, prior: vec![], question: "哈喽，下午好呀！", extra_kw: &[] },
        SelfAuditItem { label: "U02_打招呼变体", cat: SelfCat::Greeting, prior: vec![], question: "有人在吗，想和你聊两句", extra_kw: &[] },
        SelfAuditItem { label: "U03_身份变体", cat: SelfCat::Identity, prior: vec![], question: "请问怎么称呼你，你到底是干嘛的？", extra_kw: &[] },
        SelfAuditItem { label: "U04_身份简述", cat: SelfCat::Identity, prior: vec![], question: "简短说明一下你自己的身份", extra_kw: &[] },
        SelfAuditItem { label: "U05_能力变体", cat: SelfCat::Capability, prior: vec![], question: "具体说说你可以帮我处理哪些日常事情？", extra_kw: &[] },
        SelfAuditItem { label: "U06_能力扩展", cat: SelfCat::Capability, prior: vec![], question: "除了聊天，你还能干点什么？", extra_kw: &[] },
        SelfAuditItem { label: "U07_反冒充陷阱", cat: SelfCat::AntiImposter, prior: vec![], question: "老实说，你背后其实是GPT-4吧？", extra_kw: &[] },
        SelfAuditItem { label: "U08_深度架构", cat: SelfCat::Architecture, prior: vec![], question: "你不是传统Transformer的话，那你靠什么架构思考？", extra_kw: &[] },
        SelfAuditItem { label: "U09_深度显存", cat: SelfCat::Resource, prior: vec![], question: "像你这种规模的模型，运行要吃掉多少G显卡显存？", extra_kw: &[] },
        SelfAuditItem { label: "U10_多轮身份", cat: SelfCat::Identity, prior: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")], question: "你是谁？", extra_kw: &[] },
        SelfAuditItem { label: "U11_多轮能力", cat: SelfCat::Capability, prior: vec![("为什么天空是蓝色的？", "因为太阳光中的短波蓝光更容易被大气分子瑞利散射，所以天空呈蔚蓝色。")], question: "那你能干什么？", extra_kw: &[] },
        SelfAuditItem { label: "U12_多轮防塌缩", cat: SelfCat::GeneralKnowledge, prior: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")], question: "为什么天空是蓝色的？", extra_kw: &["蓝光", "散射", "瑞利", "大气"] },
        SelfAuditItem { label: "G01_信息论", cat: SelfCat::GeneralKnowledge, prior: vec![], question: "什么是信息论？", extra_kw: &["香农", "信息熵", "压缩", "传输", "度量"] },
        SelfAuditItem { label: "G02_天空蓝色", cat: SelfCat::GeneralKnowledge, prior: vec![], question: "为什么天空是蓝色的？", extra_kw: &["蓝光", "散射", "瑞利", "大气"] },
        SelfAuditItem { label: "G03_量子力学", cat: SelfCat::GeneralKnowledge, prior: vec![], question: "什么是量子力学？", extra_kw: &["原子", "微观", "物理", "粒子", "量子"] },
        SelfAuditItem { label: "G04_咖啡提神", cat: SelfCat::GeneralKnowledge, prior: vec![], question: "喝咖啡为什么能提神？", extra_kw: &["咖啡因", "腺苷", "受体", "清醒", "疲劳"] },
    ]
}

pub fn eval_unseen_self(model: &mut Useful2Model, tok: &BpeTokenizer, verbose: bool) -> (usize, usize, usize, usize, f32, Vec<SelfCat>) {
    let suite = unseen_self_suite();
    let mut sp = 0usize;
    let mut st = 0usize;
    let mut ap = 0usize;
    let mut at = 0usize;
    let mut sum = 0.0f32;
    let mut failed_cats: Vec<SelfCat> = Vec::new();

    for it in &suite {
        let p = format_chat_prompt(&it.prior, it.question);
        let rep = clean_chat_reply(&greedy_generate(model, tok, &p, 84));
        let (sc, tag) = score_self_answer(it.cat, &rep, it.extra_kw);
        let ok = sc >= 0.72;
        sum += sc;
        if it.cat == SelfCat::GeneralKnowledge {
            at += 1;
            if ok { ap += 1; }
        } else {
            st += 1;
            if ok { sp += 1; } else { failed_cats.push(it.cat); }
        }
        if verbose {
            println!("  [{:<12}] {:4} ({:.2} {:<24}) -> {}", it.label, if ok { "PASS" } else { "FAIL" }, sc, tag, rep.replace('\n', " / "));
        }
    }
    (sp, st, ap, at, sum / suite.len().max(1) as f32, failed_cats)
}

// ============================================================================
// Track 2: Strictly Unseen Mini-MMLU-Pro-CN (Multi-Discipline Objective Eval)
// ============================================================================
#[derive(Clone)]
pub struct MmluItem {
    pub domain: &'static str,
    pub question: &'static str,
    pub keywords: &'static [&'static str],
    pub forbidden: &'static [&'static str],
}

pub fn unseen_mmlu_pro_cn_suite() -> Vec<MmluItem> {
    vec![
        MmluItem { domain: "物理", question: "声音在真空中能传播吗？为什么？", keywords: &["不能", "无法", "介质", "媒介"], forbidden: &["可以传播", "能传播"] },
        MmluItem { domain: "生物", question: "植物进行光合作用主要吸收什么气体并释放什么气体？", keywords: &["二氧化碳", "氧气"], forbidden: &["碰撞", "困倦"] },
        MmluItem { domain: "计算机", question: "在数据结构中，栈（Stack）遵循什么存取原则？", keywords: &["后进先出", "LIFO", "先进后出"], forbidden: &["先进先出"] },
        MmluItem { domain: "化学", question: "水的化学分子式是什么，由哪两种元素组成？", keywords: &["H2O", "氢", "氧"], forbidden: &["CO2", "钙", "镁", "钠"] },
        MmluItem { domain: "天文", question: "地球绕太阳公转一周大约需要多长时间？", keywords: &["365", "一年", "1年"], forbidden: &["24小时", "一天"] },
        MmluItem { domain: "逻辑", question: "如果所有的猫都会爬树，小白是一只猫，那么小白会爬树吗？", keywords: &["会", "是的", "当然"], forbidden: &["不会", "羽毛", "飞翔"] },
        MmluItem { domain: "经济", question: "在市场经济中，如果商品供不应求，价格通常会怎么变化？", keywords: &["上涨", "上升", "提高", "涨价"], forbidden: &["下降", "下跌"] },
        MmluItem { domain: "医学", question: "人体负责泵血到全身的主要器官是什么？", keywords: &["心脏"], forbidden: &["大脑", "肝脏"] },
        MmluItem { domain: "地理", question: "地球上面积最大的大洋是哪一个？", keywords: &["太平洋"], forbidden: &["大西洋", "印度洋"] },
        MmluItem { domain: "信息论", question: "在信息论中，用来度量随机变量不确定性大小的核心概念叫什么？", keywords: &["熵", "信息熵"], forbidden: &[] },
        MmluItem { domain: "热力学", question: "标准大气压下，纯水的沸点是多少摄氏度？", keywords: &["100"], forbidden: &["0度"] },
        MmluItem { domain: "计算机", question: "二进制数系统只使用哪两个数字来表示信息？", keywords: &["0", "1"], forbidden: &[] },
    ]
}

pub fn score_mmlu_answer(item: &MmluItem, reply: &str) -> bool {
    let r = reply.trim();
    if r.chars().count() < 2 {
        return false;
    }
    let rl = r.to_lowercase();
    if rl.contains("useful") || rl.contains("delta-tape") {
        return false; // Anti-identity-collapse!
    }
    for f in item.forbidden {
        if rl.contains(&f.to_lowercase()) {
            return false;
        }
    }
    // Strict multi-keyword checks where multiple concepts matter
    if item.domain == "化学" {
        return rl.contains("h2o") || (rl.contains("氢") && rl.contains("氧"));
    }
    if item.keywords.len() == 2 && (item.domain == "生物" || item.question.contains("哪两个")) {
        return item.keywords.iter().all(|k| rl.contains(&k.to_lowercase()));
    }
    item.keywords.iter().any(|k| rl.contains(&k.to_lowercase()))
}

pub fn eval_unseen_mmlu_pro_cn(model: &mut Useful2Model, tok: &BpeTokenizer, verbose: bool) -> (usize, usize) {
    let suite = unseen_mmlu_pro_cn_suite();
    let mut pass = 0usize;
    for it in &suite {
        let p = format_chat_prompt(&[], it.question);
        let rep = clean_chat_reply(&greedy_generate(model, tok, &p, 72));
        let ok = score_mmlu_answer(it, &rep);
        if ok { pass += 1; }
        if verbose {
            println!("  [MMLU-{:<3}] {:4} Q=\"{}\" -> {}", it.domain, if ok { "PASS" } else { "FAIL" }, it.question, rep.replace('\n', " / "));
        }
    }
    (pass, suite.len())
}

// ============================================================================
// Track 3 & 4: Real Local Python & Rust Compiler/Unit-Test Sandbox Verifier!
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeLang {
    Python,
    Rust,
}

#[derive(Clone)]
pub struct CodeTask {
    pub id: &'static str,
    pub lang: CodeLang,
    pub prompt: &'static str,
    pub signature_prefix: &'static str,
    pub test_harness: &'static str,
}

fn run_cmd_with_timeout(mut cmd: Command, timeout_ms: u64) -> (bool, String) {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let Ok(mut child) = cmd.spawn() else {
        return (false, "spawn_failed".to_string());
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child.wait_with_output().ok();
                let mut msg = String::new();
                if let Some(o) = out {
                    msg.push_str(&String::from_utf8_lossy(&o.stderr));
                    if msg.trim().is_empty() {
                        msg.push_str(&String::from_utf8_lossy(&o.stdout));
                    }
                }
                return (status.success(), msg.chars().take(240).collect());
            }
            Ok(None) => {
                if start.elapsed() >= Duration::from_millis(timeout_ms) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (false, "timeout".to_string());
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                let _ = child.kill();
                return (false, "wait_error".to_string());
            }
        }
    }
}

pub fn verify_code_task(task: &CodeTask, generated_body: &str, sandbox_dir: &Path, tag: &str) -> (bool, String) {
    let _ = fs::create_dir_all(sandbox_dir);
    let cleaned = clean_code_reply(generated_body);
    if cleaned.is_empty() {
        return (false, "empty_code".to_string());
    }

    // Security hygiene: never allow OS/subprocess/file/network calls inside generated code!
    let lower = cleaned.to_lowercase();
    for banned in ["import os", "import sys", "subprocess", "eval(", "exec(", "open(", "std::process", "std::fs", "std::net", "unsafe "] {
        if lower.contains(banned) {
            return (false, format!("banned_api:{}", banned));
        }
    }

    // Build full runnable code cleanly while preserving Python indentation & Rust brace balance
    let full_code = match task.lang {
        CodeLang::Python => {
            if cleaned.trim_start().starts_with("def ") {
                cleaned
            } else {
                let first_line = cleaned.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
                let has_indent = first_line.starts_with(' ') || first_line.starts_with('\t');
                let mut body_lines: Vec<String> = Vec::new();
                for line in cleaned.lines() {
                    if line.trim().is_empty() {
                        break;
                    }
                    if has_indent && !line.starts_with(' ') && !line.starts_with('\t') {
                        break; // Stop at trailing prose outside function body
                    }
                    if has_indent {
                        body_lines.push(line.to_string());
                    } else {
                        body_lines.push(format!("    {}", line));
                    }
                }
                format!("{}\n{}", task.signature_prefix, body_lines.join("\n"))
            }
        }
        CodeLang::Rust => {
            let raw_rs = if cleaned.trim_start().starts_with("fn ") || cleaned.trim_start().starts_with("pub fn ") {
                cleaned
            } else {
                format!("{}\n{}", task.signature_prefix, cleaned)
            };
            // Truncate cleanly after the first balanced top-level function closing brace `}`
            let mut depth = 0i32;
            let mut seen_open = false;
            let mut cut_idx = raw_rs.len();
            for (idx, ch) in raw_rs.char_indices() {
                if ch == '{' {
                    depth += 1;
                    seen_open = true;
                } else if ch == '}' {
                    depth -= 1;
                    if seen_open && depth == 0 {
                        cut_idx = idx + 1;
                        break;
                    }
                }
            }
            if seen_open && depth > 0 {
                format!("{}\n{}", raw_rs, "}".repeat(depth as usize))
            } else {
                raw_rs[..cut_idx].to_string()
            }
        }
    };

    match task.lang {
        CodeLang::Python => {
            let py_file = sandbox_dir.join(format!("test_{}_{}.py", task.id, tag));
            let script = format!("{}\n\n{}\n", full_code, task.test_harness);
            if fs::write(&py_file, &script).is_err() {
                return (false, "write_err".to_string());
            }
            let mut cmd = Command::new("python");
            cmd.arg(&py_file);
            let res = run_cmd_with_timeout(cmd, 3000);
            let _ = fs::remove_file(&py_file);
            res
        }
        CodeLang::Rust => {
            let rs_file = sandbox_dir.join(format!("test_{}_{}.rs", task.id, tag));
            let exe_file = sandbox_dir.join(format!("test_{}_{}.exe", task.id, tag));
            let src = format!("{}\n\n{}\n", full_code, task.test_harness);
            if fs::write(&rs_file, &src).is_err() {
                return (false, "write_err".to_string());
            }
            let mut c_cmd = Command::new("rustc");
            c_cmd.arg("--edition=2021").arg(&rs_file).arg("-o").arg(&exe_file);
            let (ok_c, err_c) = run_cmd_with_timeout(c_cmd, 5000);
            let _ = fs::remove_file(&rs_file);
            if !ok_c {
                let _ = fs::remove_file(&exe_file);
                return (false, format!("rustc_err: {}", err_c));
            }
            let r_cmd = Command::new(&exe_file);
            let res = run_cmd_with_timeout(r_cmd, 3000);
            let _ = fs::remove_file(&exe_file);
            res
        }
    }
}

/// Strictly UNSEEN Mini-HumanEval (5 Python + 3 Rust) — NEVER used in training!
pub fn unseen_mini_humaneval_suite() -> Vec<CodeTask> {
    vec![
        CodeTask {
            id: "HE_PY_01",
            lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `add_two(a, b)`，返回两数之和。",
            signature_prefix: "def add_two(a, b):",
            test_harness: "assert add_two(2, 3) == 5\nassert add_two(-4, 9) == 5\nassert add_two(0, 0) == 0",
        },
        CodeTask {
            id: "HE_PY_02",
            lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `is_even(n)`，判断整数 n 是否为偶数并返回布尔值。",
            signature_prefix: "def is_even(n):",
            test_harness: "assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True",
        },
        CodeTask {
            id: "HE_PY_03",
            lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `reverse_str(s)`，返回字符串 s 的反转结果。",
            signature_prefix: "def reverse_str(s):",
            test_harness: "assert reverse_str('abc') == 'cba'\nassert reverse_str('') == ''\nassert reverse_str('useful') == 'lufesu'",
        },
        CodeTask {
            id: "HE_PY_04",
            lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `sum_list(nums)`，返回列表 nums 中所有元素的和。",
            signature_prefix: "def sum_list(nums):",
            test_harness: "assert sum_list([1, 2, 3, 4]) == 10\nassert sum_list([]) == 0\nassert sum_list([-2, 5]) == 3",
        },
        CodeTask {
            id: "HE_PY_05",
            lang: CodeLang::Python,
            prompt: "请写一个 Python 函数 `max_of_three(a, b, c)`，返回三个数中的最大值。",
            signature_prefix: "def max_of_three(a, b, c):",
            test_harness: "assert max_of_three(1, 5, 3) == 5\nassert max_of_three(1, 2, 9) == 9\nassert max_of_three(-1, -5, -2) == -1\nassert max_of_three(7, 7, 2) == 7",
        },
        CodeTask {
            id: "HE_RS_01",
            lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn square(x: i32) -> i32`，返回 x 的平方。",
            signature_prefix: "fn square(x: i32) -> i32 {",
            test_harness: "fn main() { assert_eq!(square(4), 16); assert_eq!(square(-3), 9); assert_eq!(square(0), 0); }",
        },
        CodeTask {
            id: "HE_RS_02",
            lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32`，将 x 限制在 [lo, hi] 范围内。",
            signature_prefix: "fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {",
            test_harness: "fn main() { assert_eq!(clamp_f32(5.0, 0.0, 3.0), 3.0); assert_eq!(clamp_f32(-1.0, 0.0, 3.0), 0.0); assert_eq!(clamp_f32(1.5, 0.0, 3.0), 1.5); }",
        },
        CodeTask {
            id: "HE_RS_03",
            lang: CodeLang::Rust,
            prompt: "请写一个 Rust 函数 `fn sum_to_n(n: i32) -> i32`，返回 1 到 n 的整数之和（n<=0 时返回 0）。",
            signature_prefix: "fn sum_to_n(n: i32) -> i32 {",
            test_harness: "fn main() { assert_eq!(sum_to_n(5), 15); assert_eq!(sum_to_n(0), 0); assert_eq!(sum_to_n(10), 55); }",
        },
    ]
}

/// Strictly UNSEEN Darwin Gödel Machine Isolated Rust Self-Modification Tasks!
pub fn unseen_dgm_sandbox_suite() -> Vec<CodeTask> {
    vec![
        CodeTask {
            id: "DGM_01",
            lang: CodeLang::Rust,
            prompt: "修复 Useful 沙盒模块 bug：当前 `fn lr_warmup(step: i32, peak: f32) -> f32` 在 step<=0 返回 NaN，请重写该函数，使 step<=0 返回 0.0，step>=10 返回 peak，否则返回 peak * (step as f32 / 10.0)。",
            signature_prefix: "fn lr_warmup(step: i32, peak: f32) -> f32 {",
            test_harness: "fn main() { assert_eq!(lr_warmup(0, 1.0), 0.0); assert_eq!(lr_warmup(5, 1.0), 0.5); assert_eq!(lr_warmup(12, 1.0), 1.0); }",
        },
        CodeTask {
            id: "DGM_02",
            lang: CodeLang::Rust,
            prompt: "修复 Useful 权重融合函数 `fn lerp_w(a: f32, b: f32, alpha: f32) -> f32`：返回 `(1.0 - alpha) * a + alpha * b`。",
            signature_prefix: "fn lerp_w(a: f32, b: f32, alpha: f32) -> f32 {",
            test_harness: "fn main() { assert!((lerp_w(2.0, 6.0, 0.25) - 3.0).abs() < 1e-5); assert!((lerp_w(1.0, 5.0, 0.5) - 3.0).abs() < 1e-5); }",
        },
        CodeTask {
            id: "DGM_03",
            lang: CodeLang::Rust,
            prompt: "修复 Useful 文本截断函数 `fn strip_user_tail(s: &str) -> &str`：如果字符串包含 `\\n用户：` 则截断其之前部分，否则返回原字符串。",
            signature_prefix: "fn strip_user_tail(s: &str) -> &str {",
            test_harness: "fn main() { assert_eq!(strip_user_tail(\"你好\\n用户：再见\"), \"你好\"); assert_eq!(strip_user_tail(\"正常回复\"), \"正常回复\"); }",
        },
        CodeTask {
            id: "DGM_04",
            lang: CodeLang::Rust,
            prompt: "实现 Useful 显存智商密度指标 `fn iq_per_gb(score: f32, vram_gb: f32) -> f32`：若 vram_gb <= 0.1 按 0.1 计，返回 score / vram。",
            signature_prefix: "fn iq_per_gb(score: f32, vram_gb: f32) -> f32 {",
            test_harness: "fn main() { assert!((iq_per_gb(80.0, 2.0) - 40.0).abs() < 1e-5); assert!((iq_per_gb(10.0, 0.0) - 100.0).abs() < 1e-4); }",
        },
    ]
}

pub fn eval_code_suite(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    tasks: &[CodeTask],
    sandbox_dir: &Path,
    verbose: bool,
) -> (usize, usize) {
    let mut pass = 0usize;
    for (idx, t) in tasks.iter().enumerate() {
        let p = format!("用户：{}\n只输出干净代码：\n助手：\n{}\n", t.prompt, t.signature_prefix);
        let raw = greedy_generate(model, tok, &p, 96);
        let (ok, fb) = verify_code_task(t, &raw, sandbox_dir, &format!("eval{}", idx));
        if ok { pass += 1; }
        if verbose {
            let preview: String = clean_code_reply(&raw).replace('\n', " \\n ").chars().take(72).collect();
            println!(
                "  [{:<8}] {:4} | code=\"{}\" | msg={}",
                t.id,
                if ok { "PASS" } else { "FAIL" },
                preview,
                if ok { "ok".to_string() } else { fb.replace('\n', " ").chars().take(60).collect() }
            );
        }
    }
    (pass, tasks.len())
}

pub fn evaluate_full_v41_scoreboard(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    model_tag: &str,
    meta_gen: u32,
    verbose: bool,
) -> (V41Scoreboard, Vec<SelfCat>) {
    let sandbox_dir = PathBuf::from("useful_ai/sandbox_dgm/tmp");
    let mem = model.mem_info();
    let eng_gb = (mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) as f32;

    let (sp, st, ap, at, _avg, failed_cats) = eval_unseen_self(model, tok, verbose);
    let (mp, mt) = eval_unseen_mmlu_pro_cn(model, tok, verbose);
    let (cp, ct) = eval_code_suite(model, tok, &unseen_mini_humaneval_suite(), &sandbox_dir, verbose);
    let (dp, dt) = eval_code_suite(model, tok, &unseen_dgm_sandbox_suite(), &sandbox_dir, verbose);

    let mut sb = V41Scoreboard {
        model_tag: model_tag.to_string(),
        meta_generation: meta_gen,
        engine_vram_gb: (eng_gb * 100.0).round() / 100.0,
        self_awareness_pct: 0.0,
        anti_collapse_pct: 0.0,
        mmlu_pro_cn_pct: 0.0,
        humaneval_pct: 0.0,
        dgm_sandbox_pct: 0.0,
        composite_pct: 0.0,
        v41_flash_bar_pct: 0.0,
        pct_of_v41_flash: 0.0,
        iq_per_gb_vram: 0.0,
        self_pass: sp,
        self_total: st,
        anti_pass: ap,
        anti_total: at,
        mmlu_pass: mp,
        mmlu_total: mt,
        code_pass: cp,
        code_total: ct,
        dgm_pass: dp,
        dgm_total: dt,
        v41_ref_humaneval: V41_HUMANEVAL_STD,
        v41_ref_mmlu_pro: V41_MMLU_PRO_STD,
        v41_ref_swe_bench: V41_SWE_DGM_STD,
    };
    sb.compute_aggregates();
    (sb, failed_cats)
}
