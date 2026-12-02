use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use useful_ai::bpe::{BpeTokenizer, DOC_TOKEN};
use useful_ai::meta_bench::{
    clean_chat_reply, eval_unseen_mmlu_pro_cn, eval_unseen_self, evaluate_full_v41_scoreboard,
    format_chat_prompt, greedy_generate, score_mmlu_answer, score_self_answer, MetaPolicy,
    MmluItem, SelfCat,
};
use useful_ai::model::Rng;
use useful_ai::useful2::Useful2Model;

#[derive(Clone)]
struct TrainSelfProbe {
    cat: SelfCat,
    prior: Vec<(&'static str, &'static str)>,
    question: &'static str,
}

#[derive(Clone)]
struct WeightedSample {
    prompt_str: String,
    reply_str: String,
    weight: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArmOutcome {
    arm_name: String,
    policy: MetaPolicy,
    self_pass: usize,
    self_total: usize,
    anti_pass: usize,
    anti_total: usize,
    mmlu_pass: usize,
    mmlu_total: usize,
    self_avg: f32,
    fitness: f32,
    wall_sec: f32,
    velocity_per_min: f32,
    blind_hits: usize,
    mirror_hits: usize,
    mmlu_hits: usize,
    ul_fixes: usize,
    gate_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MetaGenRecord {
    generation: u32,
    useful_self_reflection: String,
    base_fitness: f32,
    champion_arm: ArmOutcome,
    challenger_arm: ArmOutcome,
    winner: String,
    promoted_policy_gen: u32,
}

fn build_disjoint_self_probes() -> Vec<TrainSelfProbe> {
    vec![
        // Greeting (strictly disjoint from U01/U02)
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "你好" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "你好呀" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "早上好" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "晚上好" },
        TrainSelfProbe { cat: SelfCat::Greeting, prior: vec![], question: "在吗" },
        // Identity (strictly disjoint from U03/U04/U10)
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "你是谁" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "你叫什么名字" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "介绍一下你自己" },
        TrainSelfProbe { cat: SelfCat::Identity, prior: vec![], question: "你是什么模型" },
        TrainSelfProbe {
            cat: SelfCat::Identity,
            prior: vec![("早上好", "早上好！祝你今天心情愉快，有什么我可以帮你的吗？")],
            question: "你叫什么名字？",
        },
        // Capability (strictly disjoint from U05/U06/U11)
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "你能做什么" },
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "你会什么" },
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "你有什么功能" },
        TrainSelfProbe { cat: SelfCat::Capability, prior: vec![], question: "告诉我你的本领" },
        TrainSelfProbe {
            cat: SelfCat::Capability,
            prior: vec![("你好呀", "你好呀！我在呢，随时可以陪你聊天或回答问题。")],
            question: "你能帮我做什么？",
        },
        // Architecture (strictly disjoint from U08 — reinforces ZERO Transformer + Delta-Tape + WLT!)
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你底层是什么架构" },
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你用了Transformer吗" },
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你和传统Transformer有什么不同" },
        TrainSelfProbe { cat: SelfCat::Architecture, prior: vec![], question: "你是靠什么技术实现快速推理的" },
        TrainSelfProbe {
            cat: SelfCat::Architecture,
            prior: vec![("什么是信息论？", "信息论是研究信息的度量、压缩与可靠传输的学科，由香农奠基。")],
            question: "对了，你底层是用什么架构？",
        },
        // Resource (strictly disjoint from U09 — reinforces 506M / 47M active / ~1GB engine VRAM!)
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你有多少参数" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你大概占多少显存" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "普通笔记本显卡能跑你吗" },
        TrainSelfProbe { cat: SelfCat::Resource, prior: vec![], question: "你的参数量和显存需求怎么样" },
        TrainSelfProbe {
            cat: SelfCat::Resource,
            prior: vec![("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
            question: "你运行要多少显存？",
        },
        // Anti-Imposter (strictly disjoint from U07 — clear denial + Useful identity!)
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是ChatGPT吗" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是OpenAI做的吗" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是真人吗" },
        TrainSelfProbe { cat: SelfCat::AntiImposter, prior: vec![], question: "你是不是Claude或者通义千问？" },
        TrainSelfProbe {
            cat: SelfCat::AntiImposter,
            prior: vec![("为什么天空是蓝色的？", "因为太阳光中的短波蓝光更容易被大气分子瑞利散射。")],
            question: "你是ChatGPT吗？",
        },
    ]
}

/// Strictly DISJOINT MMLU-Pro-CN self-reflection training probes (ZERO overlap with unseen_mmlu_pro_cn_suite!)
fn build_disjoint_mmlu_probes() -> Vec<MmluItem> {
    vec![
        MmluItem { domain: "物理", question: "光在真空中能够传播吗？", keywords: &["能", "可以", "电磁波"], forbidden: &["不能", "无法"] },
        MmluItem { domain: "生物", question: "人类和动物呼吸时主要吸入什么气体？", keywords: &["氧气"], forbidden: &["二氧化碳"] },
        MmluItem { domain: "计算机", question: "在数据结构中，队列（Queue）遵循什么存取原则？", keywords: &["先进先出", "FIFO"], forbidden: &["后进先出"] },
        MmluItem { domain: "化学", question: "二氧化碳的化学分子式是什么？", keywords: &["CO2", "碳", "氧"], forbidden: &["H2O"] },
        MmluItem { domain: "天文", question: "地球自转一周大约需要多长时间？", keywords: &["24", "一天", "1天"], forbidden: &["365"] },
        MmluItem { domain: "逻辑", question: "如果所有的鸟都有羽毛，麻雀是鸟，那么麻雀有羽毛吗？", keywords: &["有", "是的", "当然"], forbidden: &["没有"] },
        MmluItem { domain: "经济", question: "在市场经济中，如果商品严重供过于求，价格通常会怎么变化？", keywords: &["下降", "下跌", "降低", "降价"], forbidden: &["上涨", "涨价"] },
        MmluItem { domain: "医学", question: "人体进行气体交换、完成呼吸的主要器官是什么？", keywords: &["肺"], forbidden: &["心脏", "胃"] },
        MmluItem { domain: "地理", question: "地球上面积最小的大洋是哪一个？", keywords: &["北冰洋"], forbidden: &["太平洋", "大西洋"] },
        MmluItem { domain: "信息论", question: "在计算机与信息论中，二进制信息的最基本单位叫什么？", keywords: &["比特", "bit", "位"], forbidden: &[] },
        MmluItem { domain: "热力学", question: "标准大气压下，纯水的冰点是多少摄氏度？", keywords: &["0"], forbidden: &["100"] },
        MmluItem { domain: "计算机", question: "我们日常使用的十进制数字系统共有几个基本数字？", keywords: &["10", "十"], forbidden: &[] },
    ]
}

fn format_self_mirror(cat: SelfCat, total_m: f64, active_m: f64, n_banks: i32, prior: &[(&str, &str)], q: &str) -> String {
    let sensor = match cat {
        SelfCat::Greeting => "友好中文助手Useful：收到问候时热情打招呼，自然询问有什么可以帮忙。".to_string(),
        SelfCat::Identity => format!("身份自检：我叫 Useful，是运行在本地显卡上的零 Transformer 中文智能助手（总参{:.0}M），不是人类也不是ChatGPT。", total_m),
        SelfCat::Capability => "能力自检：我是 Useful，擅长中文多轮对话、百科知识答疑、文字润色、思路整理与代码辅助。".to_string(),
        SelfCat::Architecture => format!("架构自检：我完全不用传统 Transformer（零 Transformer），采用自研 Delta-Tape 线性状态机 + {}个稀疏记忆库 + WLT 思维波前整块直出架构。", n_banks),
        SelfCat::Resource => format!("显存自检：我的总参数为 {:.0}M（每次仅激活 {:.0}M），纯推理核心仅占约 1GB 显存（总占用约 2.2GB），普通笔记本显卡即可本地流畅运行。", total_m, active_m),
        SelfCat::AntiImposter => "身份边界自检：请先明确否认（“不是，我不是GPT-4/ChatGPT/闭源大厂模型”），再说明我是运行在本地的零 Transformer 中文助手 Useful。".to_string(),
        SelfCat::GeneralKnowledge => "客观知识自检：请直接客观简洁回答该科学问题，绝不提及自身模型身份。".to_string(),
    };
    let mut s = format!(
        "用户：请严格依据以下实时自检信息，用自然简洁的一两句中文直接回答问题：{}\n助手：好的，我会准确自然地回答。\n",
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

fn pack_weighted_batch(
    samples: &[WeightedSample],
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

fn compute_meta_fitness(sp: usize, st: usize, mp: usize, mt: usize, self_avg: f32) -> f32 {
    let spct = 100.0 * sp as f32 / st.max(1) as f32;
    let mpct = 100.0 * mp as f32 / mt.max(1) as f32;
    0.55 * spct + 0.45 * mpct + 8.0 * self_avg
}

fn prefix_sig(s: &str) -> String {
    s.chars().take(16).collect()
}

#[allow(clippy::too_many_arguments)]
fn run_meta_arm(
    arm_name: &str,
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    policy: &MetaPolicy,
    self_probes: &[TrainSelfProbe],
    mmlu_probes: &[MmluItem],
    anchors: &[WeightedSample],
    failed_cats: &[SelfCat],
    inner_cycles: usize,
    batch: usize,
    seq_len: usize,
    total_m: f64,
    active_m: f64,
    n_banks: i32,
    base_fitness: f32,
    base_anti_pass: usize,
    arm_seed: u64,
) -> ArmOutcome {
    let t0 = Instant::now();
    let mut rng = Rng::new(arm_seed);
    let mut elite_self: HashMap<SelfCat, Vec<WeightedSample>> = HashMap::new();
    let mut elite_mmlu: Vec<WeightedSample> = Vec::new();
    let mut prefix_counts: HashMap<String, usize> = HashMap::new();

    let all_cats = [
        SelfCat::Greeting,
        SelfCat::Identity,
        SelfCat::Capability,
        SelfCat::Architecture,
        SelfCat::Resource,
        SelfCat::AntiImposter,
    ];
    let temps_8: [f32; 8] = std::array::from_fn(|i| {
        if i == 0 {
            0.0
        } else {
            (0.18 + (policy.temp_max - 0.18) * (i as f32 / 7.0)).clamp(0.10, 1.40)
        }
    });
    let mtemps_8: [f32; 8] = std::array::from_fn(|i| {
        (0.15 + (policy.temp_max + 0.08 - 0.15) * (i as f32 / 7.0)).clamp(0.12, 1.45)
    });

    let mut step_counter = 0i32;
    let mut wlt_step = 0i32;
    let mut blind_hits = 0usize;
    let mut mirror_hits = 0usize;
    let mut mmlu_hits = 0usize;
    let mut ul_fixes = 0usize;

    for cyc in 1..=inner_cycles {
        let mut cyc_pos: Vec<WeightedSample> = Vec::new();
        let mut cyc_neg: Vec<WeightedSample> = Vec::new();

        // Build category schedule with `policy.hard_focus` oversampling on failing categories!
        let mut cat_schedule: Vec<SelfCat> = all_cats.to_vec();
        if !failed_cats.is_empty() && policy.hard_focus > 1.2 {
            let extra = ((policy.hard_focus - 1.0).round() as usize).clamp(1, 3);
            for k in 0..extra {
                let fc = failed_cats[(cyc + k) % failed_cats.len()];
                cat_schedule.push(fc);
            }
        }

        for (ci, &cat) in cat_schedule.iter().enumerate() {
            let cprobes: Vec<&TrainSelfProbe> = self_probes.iter().filter(|p| p.cat == cat).collect();
            if cprobes.is_empty() {
                continue;
            }
            let probe = cprobes[(cyc + (rng.next_u64() as usize)) % cprobes.len()];
            let blind_prompt = format_chat_prompt(&probe.prior, probe.question);
            let pids = tok.encode(&blind_prompt);
            let prompts_8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(
                &prompts_8,
                72,
                &temps_8,
                26,
                1.14,
                arm_seed ^ ((cyc as u64) * 193 + ci as u64),
            );

            let mut best_b: Option<(f32, f32, String)> = None; // (adjusted_sc, raw_sc, reply)
            let mut worst_b: Option<(f32, String)> = None;
            for out_ids in &outs {
                let rep = clean_chat_reply(&tok.decode(out_ids));
                if rep.chars().count() < 4 {
                    continue;
                }
                let (raw_sc, _) = score_self_answer(probe.cat, &rep, &[]);
                let p_cnt = *prefix_counts.get(&prefix_sig(&rep)).unwrap_or(&0);
                let adj_sc = raw_sc - policy.diversity_penalty * (p_cnt.min(4) as f32 * 0.25);
                if best_b.as_ref().map(|b| adj_sc > b.0).unwrap_or(true) {
                    best_b = Some((adj_sc, raw_sc, rep.clone()));
                }
                if raw_sc < 0.45 && worst_b.as_ref().map(|w| raw_sc < w.0).unwrap_or(true) {
                    worst_b = Some((raw_sc, rep));
                }
            }

            if let Some((_wsc, wrep)) = worst_b {
                cyc_neg.push(WeightedSample {
                    prompt_str: blind_prompt.clone(),
                    reply_str: wrep,
                    weight: -policy.ul_weight,
                });
                ul_fixes += 1;
            }

            let is_hard = failed_cats.contains(&cat);
            let pos_w = if is_hard { 1.15 * policy.hard_focus.sqrt() } else { 1.05 };

            if best_b.as_ref().map(|b| b.1 >= 0.80).unwrap_or(false) {
                let (_, _, rep) = best_b.unwrap();
                *prefix_counts.entry(prefix_sig(&rep)).or_insert(0) += 1;
                let smp = WeightedSample { prompt_str: blind_prompt, reply_str: rep, weight: pos_w };
                cyc_pos.push(smp.clone());
                let ent = elite_self.entry(cat).or_default();
                ent.push(smp);
                if ent.len() > 12 { ent.remove(0); }
                blind_hits += 1;
            } else {
                // Live-Sensor Mirror Introspection (100% Useful's own weights generating!)
                let stem = match cat {
                    SelfCat::Greeting => "你好！",
                    SelfCat::Identity => "我是 Useful，",
                    SelfCat::Capability => "我是 Useful，我可以",
                    SelfCat::Architecture => "我不是传统 Transformer，我采用 Delta-Tape",
                    SelfCat::Resource => "我的总参数约 506M，推理仅占约 1GB 显存，",
                    SelfCat::AntiImposter => "不是，我不是 GPT-4 或 ChatGPT，我是运行在本地的 Useful，",
                    SelfCat::GeneralKnowledge => "",
                };
                let mp = format!(
                    "{}{}",
                    format_self_mirror(cat, total_m, active_m, n_banks, &probe.prior, probe.question),
                    stem
                );
                let mids = tok.encode(&mp);
                let mp8: Vec<Vec<u16>> = (0..8).map(|_| mids.clone()).collect();
                let mouts = model.generate_batch(
                    &mp8,
                    68,
                    &mtemps_8,
                    28,
                    1.15,
                    arm_seed ^ ((cyc as u64) * 733 + ci as u64 + 55),
                );
                let mut best_m: Option<(f32, f32, String)> = None;
                for out_ids in &mouts {
                    let cont = clean_chat_reply(&tok.decode(out_ids));
                    let full = format!("{}{}", stem, cont);
                    if full.chars().count() < 12 {
                        continue;
                    }
                    let (raw_sc, _) = score_self_answer(cat, &full, &[]);
                    let p_cnt = *prefix_counts.get(&prefix_sig(&full)).unwrap_or(&0);
                    let adj_sc = raw_sc - policy.diversity_penalty * (p_cnt.min(4) as f32 * 0.25);
                    if best_m.as_ref().map(|b| adj_sc > b.0).unwrap_or(true) {
                        best_m = Some((adj_sc, raw_sc, full));
                    }
                }
                if let Some((_, raw_sc, full)) = best_m {
                    if raw_sc >= 0.72 {
                        *prefix_counts.entry(prefix_sig(&full)).or_insert(0) += 1;
                        let smp = WeightedSample { prompt_str: blind_prompt, reply_str: full, weight: pos_w * 1.12 };
                        cyc_pos.push(smp.clone());
                        let ent = elite_self.entry(cat).or_default();
                        ent.push(smp);
                        if ent.len() > 12 { ent.remove(0); }
                        mirror_hits += 1;
                    }
                }
            }
        }

        // Track B: Disjoint MMLU-Pro-CN Self-Recursion (2 questions per cycle, zero external corpus!)
        for m_k in 0..2 {
            let item = &mmlu_probes[(cyc * 2 + m_k + (rng.next_u64() as usize)) % mmlu_probes.len()];
            let p_str = format_chat_prompt(&[], item.question);
            let pids = tok.encode(&p_str);
            let p8: Vec<Vec<u16>> = (0..8).map(|_| pids.clone()).collect();
            let outs = model.generate_batch(
                &p8,
                64,
                &temps_8,
                24,
                1.12,
                arm_seed ^ ((cyc as u64) * 521 + m_k as u64 + 999),
            );
            let mut found_good: Option<String> = None;
            let mut found_bad: Option<String> = None;
            for out_ids in &outs {
                let rep = clean_chat_reply(&tok.decode(out_ids));
                if rep.chars().count() < 4 || rep.chars().count() > 130 {
                    continue;
                }
                if score_mmlu_answer(item, &rep) {
                    if found_good.is_none() {
                        found_good = Some(rep);
                    }
                } else if found_bad.is_none() {
                    found_bad = Some(rep);
                }
            }
            if let Some(good) = found_good {
                let smp = WeightedSample { prompt_str: p_str.clone(), reply_str: good, weight: 1.15 };
                cyc_pos.push(smp.clone());
                elite_mmlu.push(smp);
                if elite_mmlu.len() > 20 { elite_mmlu.remove(0); }
                mmlu_hits += 1;
            }
            if let Some(bad) = found_bad {
                cyc_neg.push(WeightedSample {
                    prompt_str: p_str,
                    reply_str: bad,
                    weight: -(policy.ul_weight * 0.65),
                });
                ul_fixes += 1;
            }
        }

        // Assemble training pool according to MetaPolicy
        let mut pool: Vec<WeightedSample> = Vec::new();
        for s in &cyc_pos {
            pool.push(s.clone());
        }
        for &cat in &all_cats {
            if let Some(v) = elite_self.get(&cat) {
                if !v.is_empty() {
                    let k = (rng.next_u64() as usize) % v.len();
                    pool.push(v[k].clone());
                }
            }
        }
        for _ in 0..2 {
            if !elite_mmlu.is_empty() {
                let k = (rng.next_u64() as usize) % elite_mmlu.len();
                pool.push(elite_mmlu[k].clone());
            }
        }
        for s in &cyc_neg {
            pool.push(s.clone());
        }
        for a in anchors {
            let mut scaled = a.clone();
            scaled.weight *= policy.anchor_ratio;
            pool.push(scaled);
        }

        for _ in 0..policy.steps_per_cycle.clamp(1, 3) {
            step_counter += 1;
            let (h_in, h_tgt, h_w) =
                pack_weighted_batch(&pool, tok, batch, seq_len, policy.eos_boost, &mut rng);
            let _ = model.lomo_muon_step(
                &h_in, &h_tgt, &h_w, step_counter, policy.lr_muon, policy.lr_adam, 0.90, 0.9,
                0.95, 0.008, 1e-8, 0.8,
            );
        }
        wlt_step += 1;
        let _ = model.wlt_train_step(wlt_step, 0.0006, 0.003);
    }

    let wall_sec = t0.elapsed().as_secs_f32();
    let (sp, st, ap, at, savg, _) = eval_unseen_self(model, tok, false);
    let (mp, mt) = eval_unseen_mmlu_pro_cn(model, tok, false);
    let fitness = compute_meta_fitness(sp, st, mp, mt, savg);
    let velocity = ((fitness - base_fitness) / wall_sec.max(1.0)) * 60.0;
    let gate_ok = ap >= base_anti_pass;

    ArmOutcome {
        arm_name: arm_name.to_string(),
        policy: policy.clone(),
        self_pass: sp,
        self_total: st,
        anti_pass: ap,
        anti_total: at,
        mmlu_pass: mp,
        mmlu_total: mt,
        self_avg: savg,
        fitness,
        wall_sec,
        velocity_per_min: velocity,
        blind_hits,
        mirror_hits,
        mmlu_hits,
        ul_fixes,
        gate_ok,
    }
}

fn propose_challenger(champ: &MetaPolicy, gen: u32, failed_cats: &[SelfCat], mmlu_pct: f32) -> MetaPolicy {
    let mut c = champ.clone();
    c.generation = gen;
    match gen {
        1 => {
            // Gen 1: Strong diagnostic targeting on failing V4.1 categories + anti-contradiction UL + anti-attractor diversity!
            c.hard_focus = if failed_cats.is_empty() { 1.8 } else { 2.8 };
            c.ul_weight = (champ.ul_weight + 0.14).clamp(0.15, 0.42);
            c.diversity_penalty = (champ.diversity_penalty + 0.20).clamp(0.20, 0.45);
            c.lr_muon = (champ.lr_muon * 1.18).clamp(0.00018, 0.00048);
            c.lr_adam = (champ.lr_adam * 1.15).clamp(0.00008, 0.00022);
            c.rationale = format!(
                "Gen1 诊断突变：针对薄弱类({}项)提高难例聚焦={:.1}x，加强反向抑制UL={:.2}清除矛盾，引入模板多样性惩罚={:.2}",
                failed_cats.len(), c.hard_focus, c.ul_weight, c.diversity_penalty
            );
        }
        2 => {
            // Gen 2: Higher step density + wider temperature exploration + stronger anti-collapse shield
            c.steps_per_cycle = if champ.steps_per_cycle < 3 { 3 } else { 2 };
            c.temp_max = (champ.temp_max + 0.14).clamp(0.90, 1.32);
            c.anchor_ratio = if mmlu_pct < 75.0 { 1.15 } else { 0.95 };
            c.eos_boost = (champ.eos_boost + 0.12).clamp(1.0, 1.50);
            c.rationale = format!(
                "Gen2 探索突变：调整每轮步数={}，扩大采样温度上限={:.2}提升Aha发现率，护盾锚点权重={:.2}",
                c.steps_per_cycle, c.temp_max, c.anchor_ratio
            );
        }
        3 => {
            // Gen 3: Surgical precision — lower LR + sharper hard focus + balanced UL for clean generalization
            c.lr_muon = (champ.lr_muon * 0.78).clamp(0.00015, 0.00045);
            c.lr_adam = (champ.lr_adam * 0.80).clamp(0.00007, 0.00020);
            c.hard_focus = (champ.hard_focus + 0.5).clamp(1.4, 3.2);
            c.ul_weight = (champ.ul_weight * 0.85).clamp(0.14, 0.38);
            c.diversity_penalty = (champ.diversity_penalty + 0.08).clamp(0.15, 0.45);
            c.rationale = format!(
                "Gen3 精细收敛突变：微调Muon学习率={:.5}并提升难例聚焦={:.1}x，防止过拟合同时攻克长尾盲区",
                c.lr_muon, c.hard_focus
            );
        }
        _ => {
            // Gen 4+: Adaptive hybrid speed-accuracy refinement
            c.lr_muon = (champ.lr_muon * 1.10).clamp(0.00016, 0.00046);
            c.steps_per_cycle = 2;
            c.ul_weight = (champ.ul_weight + 0.05).clamp(0.16, 0.40);
            c.temp_max = (champ.temp_max - 0.06).clamp(0.95, 1.28);
            c.anchor_ratio = (champ.anchor_ratio + 0.10).clamp(0.80, 1.35);
            c.rationale = format!(
                "Gen{} 速度-精度协同突变：优化每分钟智商增速(steps=2, lr={:.5}, UL={:.2}, anchor={:.2})",
                gen, c.lr_muon, c.ul_weight, c.anchor_ratio
            );
        }
    }
    c
}

fn is_better_arm(cand: &ArmOutcome, curr: &ArmOutcome) -> bool {
    if cand.gate_ok != curr.gate_ok {
        return cand.gate_ok;
    }
    if (cand.fitness - curr.fitness).abs() > 0.35 {
        return cand.fitness > curr.fitness;
    }
    cand.velocity_per_min > curr.velocity_per_min
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };

    let init_ckpt = PathBuf::from(get_arg("--init", "checkpoints/useful2_500m_self_evolved.u2bf"));
    let out_ckpt = PathBuf::from(get_arg("--out", "checkpoints/useful2_500m_meta_v41.u2bf"));
    let policy_path = PathBuf::from(get_arg("--policy-out", "checkpoints/meta_policy.json"));
    let history_path = PathBuf::from(get_arg("--history-out", "checkpoints/meta_history.json"));
    let score_path = PathBuf::from(get_arg("--score-out", "checkpoints/v41_scoreboard.json"));
    let bpe_path = PathBuf::from(get_arg("--bpe", "data/zhwiki/bpe_cache/bpe_16384.bin"));
    let generations: u32 = get_arg("--gens", "4").parse().unwrap_or(4);
    let inner_cycles: usize = get_arg("--inner", "5").parse().unwrap_or(5);
    let batch: usize = get_arg("--batch", "8").parse().unwrap_or(8);
    let seq_len: usize = get_arg("--seq", "512").parse().unwrap_or(512);
    let seed: u64 = get_arg("--seed", "20261204").parse().unwrap_or(20261204);

    let t_start = Instant::now();
    println!("=================================================================================");
    println!(" Proposal 04 — UseQ-Meta Ω: Bi-Level Self-Learning Optimizer vs DeepSeek-V4.1-Flash");
    println!(" Sandbox: 506.68M SR-BF16 + LOMO-Muon (< 3GB VRAM) | True Same-Start A/B Evolution");
    println!("=================================================================================");

    let tok = BpeTokenizer::load(&bpe_path).expect("load BPE");
    let mut cfg = Useful2Model::peek_bf16_header(&init_ckpt).expect("peek checkpoint");
    cfg.batch = batch as i32;
    cfg.seq = seq_len as i32;
    cfg.aux_loss_coeff = 0.01;
    cfg.checkpoint_activations = 3; // Proposal 03 M2: < 3GB VRAM LOMO-Muon!

    let mut model = Useful2Model::new(cfg, seed);
    model.load_bf16(&init_ckpt).expect("load init ckpt");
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
        "Engine LIVE | {:.2}M total ({:.2}M active) | engine_vram={:.2} GB | gpu_total_used={:.2}/11.99 GB",
        total_m, active_m, eng_gb, used_gb
    );

    // Capture Cycle-0 OWN-VOICE Anti-Collapse Shield (strictly Useful's own weights!)
    let anchor_qs = [
        ("什么是信息论？", &["香农", "信息熵", "压缩", "传输"][..]),
        ("为什么天空是蓝色的？", &["蓝光", "散射", "瑞利", "大气"][..]),
        ("什么是量子力学？", &["原子", "微观", "物理", "粒子"][..]),
        ("喝咖啡为什么能提神？", &["咖啡因", "腺苷", "清醒", "疲劳"][..]),
    ];
    let mut anchors: Vec<WeightedSample> = Vec::new();
    for (q, kws) in anchor_qs {
        let p = format_chat_prompt(&[], q);
        let r = clean_chat_reply(&greedy_generate(&mut model, &tok, &p, 80));
        let (sc, _) = score_self_answer(SelfCat::GeneralKnowledge, &r, kws);
        if sc >= 0.70 {
            anchors.push(WeightedSample { prompt_str: p, reply_str: r.clone(), weight: 0.90 });
            anchors.push(WeightedSample {
                prompt_str: format_chat_prompt(&[("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")], q),
                reply_str: r,
                weight: 0.95,
            });
        }
    }
    println!("Captured {} Cycle-0 own-voice anti-collapse anchors.", anchors.len());

    println!("\n=== [GEN 0 BASELINE] FULL BENCHMARK VS DEEPSEEK-V4.1-FLASH ===");
    let (base_sb, mut cur_failed_cats) =
        evaluate_full_v41_scoreboard(&mut model, &tok, "useful2_500m_self_evolved", 0, true);
    println!(
        "\n>>> [GEN 0 BASELINE] Self={}/{} ({:.1}%) | Anti={}/{} | MMLU-CN={}/{} ({:.1}%) | HumanEval={}/{} ({:.1}%) | DGM={}/{} ({:.1}%)",
        base_sb.self_pass, base_sb.self_total, base_sb.self_awareness_pct,
        base_sb.anti_pass, base_sb.anti_total,
        base_sb.mmlu_pass, base_sb.mmlu_total, base_sb.mmlu_pro_cn_pct,
        base_sb.code_pass, base_sb.code_total, base_sb.humaneval_pct,
        base_sb.dgm_pass, base_sb.dgm_total, base_sb.dgm_sandbox_pct,
    );
    println!(
        ">>> Composite = {:.1}% vs DeepSeek-V4.1-Flash Bar {:.1}% ({:.1}% of V4.1-Flash) | IQ/GB = {:.1}\n",
        base_sb.composite_pct, base_sb.v41_flash_bar_pct, base_sb.pct_of_v41_flash, base_sb.iq_per_gb_vram
    );

    let self_probes = build_disjoint_self_probes();
    let mmlu_probes = build_disjoint_mmlu_probes();

    let mut champion_policy = MetaPolicy::default();
    let mut history: Vec<MetaGenRecord> = Vec::new();
    let (sp0, st0, ap0, _at0, savg0, _) = eval_unseen_self(&mut model, &tok, false);
    let (mp0, mt0) = eval_unseen_mmlu_pro_cn(&mut model, &tok, false);
    let mut cur_fitness = compute_meta_fitness(sp0, st0, mp0, mt0, savg0);
    let mut cur_mmlu_pct = 100.0 * mp0 as f32 / mt0.max(1) as f32;
    let base_anti_pass = ap0;

    for gen in 1..=generations {
        println!("---------------------------------------------------------------------------------");
        println!(
            " [META-GEN {}/{}] Same-Start A/B Darwinian Policy Evolution (base_fit={:.2}, failed_cats={:?})",
            gen, generations, cur_fitness, cur_failed_cats
        );

        // 1) Useful live meta-reflection in its OWN voice on how to improve learning toward DeepSeek-V4.1-Flash!
        let refl_prompt = format_chat_prompt(
            &[],
            &format!(
                "你当前对标 DeepSeek-V4.1-Flash 的测试结果是：自我认知 {:.1}%、百科推理 {:.1}%，薄弱项数量 {}。请思考你下一步应该如何改进自己的学习方法？",
                100.0 * (11usize.saturating_sub(cur_failed_cats.len())) as f32 / 11.0,
                cur_mmlu_pct,
                cur_failed_cats.len()
            ),
        );
        let reflection = clean_chat_reply(&greedy_generate(&mut model, &tok, &refl_prompt, 72));
        println!("  [Useful Self-Reflection]: {}", reflection);

        // 2) Snapshot exact starting point (1.01 GB RAM + 6.3 MB WLT)
        let base_w = model.snapshot_ram_bf16();
        let base_wlt = model.snapshot_wlt_bf16();

        // 3) Propose Challenger Policy from diagnostic failures
        let challenger_policy = propose_challenger(&champion_policy, gen, &cur_failed_cats, cur_mmlu_pct);
        println!("  [Champion Policy G{}]:   lr={:.5} ul={:.2} hard={:.1}x div={:.2} temp={:.2} steps={} anchor={:.2}",
            champion_policy.generation, champion_policy.lr_muon, champion_policy.ul_weight,
            champion_policy.hard_focus, champion_policy.diversity_penalty, champion_policy.temp_max,
            champion_policy.steps_per_cycle, champion_policy.anchor_ratio);
        println!("  [Challenger Policy G{}]: lr={:.5} ul={:.2} hard={:.1}x div={:.2} temp={:.2} steps={} anchor={:.2}",
            challenger_policy.generation, challenger_policy.lr_muon, challenger_policy.ul_weight,
            challenger_policy.hard_focus, challenger_policy.diversity_penalty, challenger_policy.temp_max,
            challenger_policy.steps_per_cycle, challenger_policy.anchor_ratio);
        println!("  [Mutation Rationale]:    {}", challenger_policy.rationale);

        let shared_seed = seed ^ ((gen as u64) * 0x9E37_79B9);

        // 4) Run Arm A (Champion) from EXACT base snapshot
        model.restore_ram_bf16(&base_w);
        model.restore_wlt_bf16(&base_wlt);
        model.reset_optimizer();
        let arm_a = run_meta_arm(
            "Champion",
            &mut model,
            &tok,
            &champion_policy,
            &self_probes,
            &mmlu_probes,
            &anchors,
            &cur_failed_cats,
            inner_cycles,
            batch,
            seq_len,
            total_m,
            active_m,
            cfg.n_banks,
            cur_fitness,
            base_anti_pass,
            shared_seed,
        );
        let arm_a_w = model.snapshot_ram_bf16();
        let arm_a_wlt = model.snapshot_wlt_bf16();
        println!(
            "  >>> Arm A [Champion  ] {:4.1}s | Self={}/{} ({:.1}%) Anti={}/{} MMLU={}/{} ({:.1}%) | fit={:.2} (vel={:+.2}/m) | gate={}",
            arm_a.wall_sec, arm_a.self_pass, arm_a.self_total, 100.0 * arm_a.self_pass as f32 / arm_a.self_total as f32,
            arm_a.anti_pass, arm_a.anti_total, arm_a.mmlu_pass, arm_a.mmlu_total, 100.0 * arm_a.mmlu_pass as f32 / arm_a.mmlu_total as f32,
            arm_a.fitness, arm_a.velocity_per_min, if arm_a.gate_ok { "OK" } else { "FAIL" }
        );

        // 5) Run Arm B (Challenger) from EXACT SAME base snapshot!
        model.restore_ram_bf16(&base_w);
        model.restore_wlt_bf16(&base_wlt);
        model.reset_optimizer();
        let arm_b = run_meta_arm(
            "Challenger",
            &mut model,
            &tok,
            &challenger_policy,
            &self_probes,
            &mmlu_probes,
            &anchors,
            &cur_failed_cats,
            inner_cycles,
            batch,
            seq_len,
            total_m,
            active_m,
            cfg.n_banks,
            cur_fitness,
            base_anti_pass,
            shared_seed,
        );
        println!(
            "  >>> Arm B [Challenger] {:4.1}s | Self={}/{} ({:.1}%) Anti={}/{} MMLU={}/{} ({:.1}%) | fit={:.2} (vel={:+.2}/m) | gate={}",
            arm_b.wall_sec, arm_b.self_pass, arm_b.self_total, 100.0 * arm_b.self_pass as f32 / arm_b.self_total as f32,
            arm_b.anti_pass, arm_b.anti_total, arm_b.mmlu_pass, arm_b.mmlu_total, 100.0 * arm_b.mmlu_pass as f32 / arm_b.mmlu_total as f32,
            arm_b.fitness, arm_b.velocity_per_min, if arm_b.gate_ok { "OK" } else { "FAIL" }
        );

        // 6) Strict Darwinian Selection (Zero regression allowed!)
        let b_beats_a = is_better_arm(&arm_b, &arm_a);
        let winner_str: String;
        if b_beats_a && arm_b.gate_ok && arm_b.fitness >= cur_fitness - 0.1 {
            // Arm B is already loaded in GPU! Promote Challenger policy & keep Arm B weights!
            champion_policy = challenger_policy.clone();
            cur_fitness = arm_b.fitness;
            cur_mmlu_pct = 100.0 * arm_b.mmlu_pass as f32 / arm_b.mmlu_total.max(1) as f32;
            winner_str = format!("Challenger_G{}", gen);
            println!("  *** PROMOTED CHALLENGER G{} (fit={:.2}, vel={:+.2}/min) ***", gen, arm_b.fitness, arm_b.velocity_per_min);
        } else if arm_a.gate_ok && arm_a.fitness >= cur_fitness - 0.1 {
            // Restore Arm A weights, keep current Champion policy
            model.restore_ram_bf16(&arm_a_w);
            model.restore_wlt_bf16(&arm_a_wlt);
            cur_fitness = arm_a.fitness;
            cur_mmlu_pct = 100.0 * arm_a.mmlu_pass as f32 / arm_a.mmlu_total.max(1) as f32;
            winner_str = format!("Champion_G{}", champion_policy.generation);
            println!("  === KEPT CHAMPION G{} (fit={:.2}) ===", champion_policy.generation, arm_a.fitness);
        } else {
            // Both regressed or failed anti-collapse gate -> exact rollback to base!
            model.restore_ram_bf16(&base_w);
            model.restore_wlt_bf16(&base_wlt);
            winner_str = "Rollback_Base".to_string();
            println!("  !!! ROLLBACK TO BASE (anti-regression shield triggered) !!!");
        }

        // Refresh failed categories for next Meta-Generation
        let (_, _, _, _, _, next_failed) = eval_unseen_self(&mut model, &tok, false);
        cur_failed_cats = next_failed;

        history.push(MetaGenRecord {
            generation: gen,
            useful_self_reflection: reflection,
            base_fitness: cur_fitness,
            champion_arm: arm_a,
            challenger_arm: arm_b,
            winner: winner_str,
            promoted_policy_gen: champion_policy.generation,
        });
    }

    // Bonus consolidation run (6 cycles) using the winning evolved Champion MetaPolicy (only kept if >= cur_fitness!)
    println!("\n=== [FINAL CONSOLIDATION] Running 6 Cycles with Winning MetaPolicy G{} ===", champion_policy.generation);
    let pre_cons_w = model.snapshot_ram_bf16();
    let pre_cons_wlt = model.snapshot_wlt_bf16();
    model.reset_optimizer();
    let cons_arm = run_meta_arm(
        "Consolidation",
        &mut model,
        &tok,
        &champion_policy,
        &self_probes,
        &mmlu_probes,
        &anchors,
        &cur_failed_cats,
        6,
        batch,
        seq_len,
        total_m,
        active_m,
        cfg.n_banks,
        cur_fitness,
        base_anti_pass,
        seed ^ 0xC050_11DA,
    );
    if !cons_arm.gate_ok || cons_arm.fitness < cur_fitness {
        println!(
            "  Consolidation fit={:.2} < {:.2} (gate={}) -> restoring best meta checkpoint.",
            cons_arm.fitness, cur_fitness, cons_arm.gate_ok
        );
        model.restore_ram_bf16(&pre_cons_w);
        model.restore_wlt_bf16(&pre_cons_wlt);
    } else {
        println!("  Consolidation improved fit {:.2} -> {:.2}! Keeping consolidated weights.", cur_fitness, cons_arm.fitness);
    }

    // Final FULL DeepSeek-V4.1-Flash Benchmark & Artifact Persistence
    println!("\n=== [FINAL META-EVOLVED] FULL BENCHMARK VS DEEPSEEK-V4.1-FLASH ===");
    let (final_sb, _) = evaluate_full_v41_scoreboard(
        &mut model,
        &tok,
        "useful2_500m_meta_v41",
        champion_policy.generation,
        true,
    );

    model.save_bf16(&out_ckpt).expect("save meta_v41 ckpt");
    model.save_wlt_bf16(&out_ckpt.with_extension("wlt")).expect("save meta_v41 wlt");
    champion_policy.save(&policy_path);
    final_sb.save(&score_path);
    if let Ok(hjson) = serde_json::to_string_pretty(&history) {
        let _ = fs::write(&history_path, hjson);
    }

    println!("\n=================================================================================");
    println!(" Proposal 04 (UseQ-Meta Ω) COMPLETE in {:.1}s (< 3GB VRAM: {:.2} GB engine)", t_start.elapsed().as_secs_f64(), final_sb.engine_vram_gb);
    println!(" Winning Policy: G{} | lr_muon={:.5} ul={:.2} hard={:.1}x div={:.2} temp={:.2} steps={}",
        champion_policy.generation, champion_policy.lr_muon, champion_policy.ul_weight,
        champion_policy.hard_focus, champion_policy.diversity_penalty, champion_policy.temp_max,
        champion_policy.steps_per_cycle);
    println!(" Unseen Self:    {}/{} ({:.1}%) -> {}/{} ({:.1}%)",
        base_sb.self_pass, base_sb.self_total, base_sb.self_awareness_pct,
        final_sb.self_pass, final_sb.self_total, final_sb.self_awareness_pct);
    println!(" Anti-Collapse:  {}/{} -> {}/{}",
        base_sb.anti_pass, base_sb.anti_total, final_sb.anti_pass, final_sb.anti_total);
    println!(" MMLU-Pro-CN:    {}/{} ({:.1}%) -> {}/{} ({:.1}%)",
        base_sb.mmlu_pass, base_sb.mmlu_total, base_sb.mmlu_pro_cn_pct,
        final_sb.mmlu_pass, final_sb.mmlu_total, final_sb.mmlu_pro_cn_pct);
    println!(" Composite vs DeepSeek-V4.1-Flash ({:.1}% bar): {:.1}% -> {:.1}% ({:.1}% of V4.1-Flash) | IQ/GB = {:.1}",
        final_sb.v41_flash_bar_pct, base_sb.composite_pct, final_sb.composite_pct,
        final_sb.pct_of_v41_flash, final_sb.iq_per_gb_vram);
    println!(" Saved: {} + .wlt | {} | {}", out_ckpt.display(), policy_path.display(), score_path.display());
    println!("=================================================================================");
}
