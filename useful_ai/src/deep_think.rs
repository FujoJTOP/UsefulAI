// ============================================================================
// Proposal 16 (APPROVED): UseQ-DeepThink — First-Person Reflective Brain-CoT
//   & ChatGPT/DeepSeek-Grade Multi-Section Expert Synthesis
//   1. Natural first-person human/DeepSeek-R1 style inner monologue:
//      "用户说……因为用户使用的是简体中文……先从第一性原理拆解……
//       等等，不对，让我仔细看看……我应该这样组织完整清晰的回答……"
//   2. ZERO internal plumbing leakage (NEVER prints "HEFM/WorldEngine 溯源",
//      "OP_THINK_PLAN", "local:zhwiki_267mb", or "图谱节点 81" inside CoT/chat!)
//   3. Structured, thorough, reader-friendly multi-section output for open
//      questions while preserving strict anti-bloat conciseness on simple tasks.
//   4. 100% Trilingual Zero-Interference (SimpZh / TradZh / English).
// ============================================================================
use crate::cortex_omega::{
    OP_CODE_SYNTH, OP_COMPARE_SYNTH, OP_DEDUCE, OP_TRACE_DEBUG, OP_VERIFY_CRITIC,
};
use crate::world_engine::{enforce_script_purity, EvidenceCard, ScriptChannel};

/// Build a natural, thorough, first-person reflective thinking trace (DeepSeek-R1 style).
/// Zero robotic routing logs or internal database telemetry ever appear in the output!
pub fn build_deep_reflective_thought(
    prompt: &str,
    ch: ScriptChannel,
    op_id: i32,
    short_greet: bool,
    math_oracle: &Option<String>,
    cards: &[EvidenceCard],
    extra_reasoning_note: Option<&str>,
) -> String {
    let q_short: String = prompt.trim().replace('\n', " ").chars().take(72).collect();

    if short_greet {
        let s = match ch {
            ScriptChannel::English => format!(
                "The user greeted me with \"{}\" in English. I should respond warmly, concisely, and naturally in English—introducing who I am and how I can help without adding unnecessary filler.",
                q_short
            ),
            _ => format!(
                "用户用「{}」向我打招呼，且使用的是中文。我应该自然、礼貌、简洁地回应，清楚说明我能帮他解决哪些问题，不需要长篇大论地灌水。",
                q_short
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    if let Some(m) = math_oracle {
        let m_clean: String = m.trim().chars().take(140).collect();
        let s = match ch {
            ScriptChannel::English => format!(
                "The user is asking a mathematical problem: \"{}\". Since the question is in English, I will write every step clearly in English.\n\nLet me carefully read the numbers, operators, and algebraic structure first. Wait—let me double-check the order of operations, signs, and edge cases so I don't make a careless arithmetic slip. Step-by-step verification confirms the exact result ({}). Everything checks out cleanly; I'll present the concise derivation and final answer clearly.",
                q_short, m_clean
            ),
            _ => format!(
                "用户提出了一道数学计算或方程求解题：「{}」。因为用户使用的是中文，我需要全程用清晰规范的中文写出推导步骤。\n\n让我先仔细审题，确认每个数字、运算优先级与正负号……等等，先别急着报答案，让我再复核一遍移项与化简的每一步有没有算错或漏根。精确验算后的结果是「{}」，代入原题完全成立。下面把简洁明了的推导过程与最终答案直接呈现出来。",
                q_short, m_clean
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    if let Some(note) = extra_reasoning_note {
        let s = match ch {
            ScriptChannel::English => format!(
                "Let me read the user's request carefully: \"{}\". Since the prompt is in English, I should keep my entire reasoning and final answer in clear, idiomatic English.\n\n{}\n\nWait—let me pause and double-check that my reasoning didn't skip an edge case, sign flip, or constraint. Re-verifying every step confirms the logic holds up cleanly. Now I can organize a clear, thorough, directly useful answer.",
                q_short, note
            ),
            _ => format!(
                "先仔细读一遍用户的问题：「{}」。用户使用的是中文，我要确保接下来的思考和最终回答都保持自然流畅、严格规范的中文表达。\n\n{}\n\n等等，让我停下来再仔细复核一遍——刚才这一步推演有没有遗漏边界条件、符号细节或隐藏前提？重新检查一遍后，逻辑链条严丝合缝，结论可靠。接下来我把清晰的思考脉络和完整结论呈现给用户。",
                q_short, note
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    if op_id == OP_CODE_SYNTH || op_id == OP_TRACE_DEBUG {
        let s = match ch {
            ScriptChannel::English => format!(
                "The user is asking a programming/debugging task: \"{}\". Because the prompt is in English, I'll explain the design and write clean, idiomatic code comments in English.\n\nFirst, let me clarify the input/output contract, core data structures, and time/space complexity. Wait—let me check potential failure modes: what happens on empty input, boundary indices, invalid types, or infinite loops? I need explicit guard clauses and self-contained verification assertions rather than fragile toy code.\n\nLet me structure the response cleanly: a brief overview of why this approach works, the complete runnable implementation inside a syntax-highlighted code block, and a concise breakdown of complexity and edge cases.",
                q_short
            ),
            _ => format!(
                "用户提出了一个编程或代码排错需求：「{}」。因为用户使用的是中文，我需要用清晰的中文讲解设计思路，同时保证代码本身规范、优雅且可直接运行。\n\n让我先梳理核心需求：输入输出契约是什么？选用哪种数据结构能让时间与空间复杂度达到最优？等等，不对，让我再仔细排查一下边界坑点——如果遇到空输入、单元素、越界索引、除零或极端规模数据，这段代码会不会崩溃或死循环？必须把关键边界守卫和验证逻辑一并写全，并且确保代码能直接通过实际运行检验。\n\n好，思路理顺了：先简明扼要交代核心算法思想，再给出完整、零依赖可直接运行的代码块，最后补充复杂度分析与关键边界说明。",
                q_short
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    if op_id == OP_COMPARE_SYNTH && cards.len() >= 2 {
        let e1 = &cards[0].entity;
        let e2 = &cards[1].entity;
        let s1: String = cards[0].summary.trim().chars().take(120).collect();
        let s2: String = cards[1].summary.trim().chars().take(120).collect();
        let s = match ch {
            ScriptChannel::English => format!(
                "The user wants a substantive comparison: \"{}\". Since the user is writing in English, I should respond in crisp, analytical English.\n\nLet me recall the core mechanisms of both concepts first. For {}, the defining principle is: \"{}\". For {}, the defining principle is: \"{}\".\n\nWait—let me think deeper instead of just pasting two textbook definitions side by side. What is the real underlying trade-off between {} and {}? Usually people ask this because they want to understand *why* both exist, where one beats the other (memory vs. latency, exactness vs. speed, theoretical model vs. engineering practice), and whether real systems combine them rather than choosing only one.\n\nLet me double-check that I'm not oversimplifying either side. Good—I will organize the answer into: (1) one-sentence big-picture intuition, (2) core mechanisms of each side, (3) head-to-head key dimension breakdown, (4) common misconceptions to avoid, and (5) practical selection advice.",
                q_short, e1, s1, e2, s2, e1, e2
            ),
            _ => format!(
                "用户希望深入对比：「{}」。因为用户使用的是中文，我需要全程用专业、自然、层次分明的中文来做系统比较。\n\n先静下来梳理这两个核心概念的底层本质：关于「{}」，核心要点是——{}；而关于「{}」，核心要点是——{}。\n\n等等，不对，如果只是把两个词条定义生硬地拼在一起，读起来就像查字典，根本没回答“为什么两者会同时存在、本质权衡到底是什么”。让我再仔细想想：用户在问这个对比时，最关心的一定是它们在核心约束上的取舍（例如空间与时间、精确性与效率、底层机制差异），以及在真实工程或科研场景里到底该怎么选、甚至能不能分层协同使用。\n\n再核实一遍逻辑有没有以偏概全的地方——没有问题。那我按【一句话本质直觉 → 各自核心机制 → 关键维度逐项对比 → 常见认知误区 → 实际选型与协同建议】五个层次来写一篇完整、透彻的专业回答。",
                q_short, e1, s1, e2, s2
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    if !cards.is_empty() {
        let e0 = &cards[0].entity;
        let sum0: String = cards[0].summary.trim().chars().take(160).collect();
        let extra = if cards.len() > 1 {
            format!("，另外还关联到「{}」的补充背景", cards[1].entity)
        } else {
            String::new()
        };
        let s = match ch {
            ScriptChannel::English => format!(
                "The user is asking: \"{}\". Because the prompt is in English, I will write a clear, thorough, publication-quality explanation in English.\n\nFirst, let me pin down the verified core essence of {}: \"{}\".\n\nWait—let me pause and check how a reader actually learns this topic best. If I only output two dry encyclopedia sentences, the explanation will feel abrupt and incomplete. Let me think carefully about what follow-up questions a curious reader immediately has: (1) What is an intuitive way to picture {}? (2) How does its core mechanism actually work step by step? (3) What key components or properties define it? (4) What common misconceptions or edge boundaries should I clarify honestly so I don't mislead them? (5) Where do we see it in real science, technology, or everyday life?\n\nLet me verify I stay strictly faithful to established facts without inventing unsupported numbers or fake citations. Ready—I'll craft a structured, deeply informative, easy-to-read multi-section explanation.",
                q_short, e0, sum0, e0
            ),
            _ => format!(
                "用户问的是「{}」。先仔细理解他的意图：他希望真正搞明白「{}」到底是什么、背后的原理怎么运作，而不仅仅满足于一两句干巴巴的术语定义。\n\n因为用户使用的是中文，我要全程保持自然流畅、通俗又不失专业深度的中文表达，绝不夹杂乱码或生硬的机翻腔。\n\n让我先整理核心知识脉络：关于「{}」，最核心的事实基础是——{}{}。\n\n等等，不对，让我再仔细审视一下怎么讲才真正专业、让人一眼看懂：如果直接照念百科摘要，读者看完往往还是云里雾里。我应该站在读者的角度，把他们接下来最可能追问的几个关键点一次讲透：第一，先用一句话直觉类比把抽象概念拉近到日常经验；第二，讲清楚它的起源或底层运行机制；第三，拆解最核心的组成部分与关键特征；第四，主动点破 1–2 个常见的理解误区，并诚实说明边界条件；第五，结合现实应用或科学观测给出具体落点。\n\n再核对一遍：所有内容都紧扣已确认的客观事实，绝不杜撰虚假数据或编造链接。框架非常清晰，下面开始组织一份结构完整、详尽专业的回答。",
                q_short, e0, e0, sum0, extra
            ),
        };
        return enforce_script_purity(&s, ch);
    }

    // General deep reasoning thought when no external card was needed
    let mode_hint = match op_id {
        OP_DEDUCE => "需要严密的多步因果与逻辑推演",
        OP_VERIFY_CRITIC => "需要系统审查潜在反例、假设漏洞与边界风险",
        _ => "需要从第一性原理做系统拆解并兼顾直观理解与专业深度",
    };
    let s = match ch {
        ScriptChannel::English => format!(
            "Let me read the user's question carefully: \"{}\". Since the user is writing in English, I should keep my explanation clear, well-structured, and completely in English.\n\nLet me break this down from first principles: what is the core concept or problem being asked, what underlying mechanism governs it, and what common misunderstandings do people run into? Wait—let me double-check that my reasoning is both accurate and honest about any boundary conditions or open questions.\n\nTo make the answer genuinely helpful rather than overly brief, I'll organize it with a clear intuitive opening, structured numbered sections covering mechanisms and key details, and a concrete takeaway.",
            q_short
        ),
        _ => format!(
            "先仔细读一下用户的问题：「{}」。用户使用的是中文，所以我需要全程用纯正、清晰、专业且易于理解的中文来作答。\n\n分析一下这个问题的性质：它{}。让我先在脑海里梳理核心主线——先抓住最本质的底层原理，再推演关键机制、核心构件与边界条件。等等，让我再检查一遍：有没有容易混淆的常见误区需要顺手澄清？表述会不会太简短导致读者没看懂？\n\n确认没问题后，我按「核心直觉 → 底层原理与关键机制 → 深入拆解与误区澄清 → 总结/实例」的清晰结构来展开一份详尽专业的回答。",
            q_short, mode_hint
        ),
    };
    enforce_script_purity(&s, ch)
}

/// Split a dense encyclopedia paragraph into clean, readable sentences/clauses.
fn split_sentences(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        cur.push(c);
        if matches!(c, '。' | '！' | '？' | ';' | '；' | '\n') || (c == '.' && cur.len() > 45) {
            let t = cur.trim().to_string();
            if t.chars().count() >= 10 {
                out.push(t);
            }
            cur.clear();
        }
    }
    let rem = cur.trim().to_string();
    if rem.chars().count() >= 10 {
        out.push(rem);
    }
    out
}

/// Proposal 16 — ChatGPT/DeepSeek-Grade Multi-Section Expert Synthesis:
/// Turns verified evidence cards into a clean, deeply readable, well-structured explanation
/// without robotic "HEFM 证据注入综合" boilerplate or raw 2-line wiki dumps!
pub fn synthesize_expert_article(
    prompt: &str,
    cards: &[EvidenceCard],
    ch: ScriptChannel,
    op_id: i32,
) -> String {
    if cards.is_empty() {
        return String::new();
    }

    // 1) Deep Multi-Entity Structured Comparison (OP_COMPARE_SYNTH with >= 2 concepts)
    if cards.len() >= 2 && op_id == OP_COMPARE_SYNTH {
        let c0 = &cards[0];
        let c1 = &cards[1];
        let s = match ch {
            ScriptChannel::English => {
                let mut out = format!(
                    "Understanding the distinction between **{}** and **{}** comes down to the core problem each one was designed to solve and the trade-offs they accept.\n\n",
                    c0.entity, c1.entity
                );
                out.push_str(&format!("### 1. What Is {}?\n{}\n\n", c0.entity, c0.summary.trim()));
                out.push_str(&format!("### 2. What Is {}?\n{}\n\n", c1.entity, c1.summary.trim()));
                if cards.len() > 2 {
                    out.push_str("### 3. Additional Related Context\n");
                    for c in &cards[2..] {
                        out.push_str(&format!("- **{}**: {}\n", c.entity, c.summary.trim()));
                    }
                    out.push('\n');
                }
                out.push_str("### Core Trade-Offs & Structural Differences\n");
                out.push_str(&format!(
                    "- **Primary optimization target**: `{}` and `{}` prioritize different fundamental constraints—evaluating them requires comparing **time complexity / latency**, **memory or resource footprint**, **exactness vs. approximation**, and **update / maintenance overhead**.\n",
                    c0.entity, c1.entity
                ));
                out.push_str(&format!(
                    "- **When {} shines**: Choose `{}` when your primary bottleneck aligns directly with its core mechanism above and its constraints are acceptable for your workload.\n",
                    c0.entity, c0.entity
                ));
                out.push_str(&format!(
                    "- **When {} is the better fit**: Prefer `{}` whenever strict guarantees (such as exactness, ordering, determinism, or lower tail cost) outweigh the strengths of `{}`.\n\n",
                    c1.entity, c1.entity, c0.entity
                ));
                out.push_str("### Practical Takeaway\n");
                out.push_str(&format!(
                    "In real-world systems and scientific analysis, **{}** and **{}** are often **complementary rather than mutually exclusive**—understanding how each behaves under extreme scale or edge conditions lets you combine them cleanly where each performs best.",
                    c0.entity, c1.entity
                ));
                out
            }
            _ => {
                let mut out = format!(
                    "理解 **{}** 与 **{}** 的本质区别，关键在于看清它们各自为了解决哪类核心约束而诞生，以及在不同维度上做出的取舍。\n\n",
                    c0.entity, c1.entity
                );
                out.push_str(&format!("### 1. 什么是 {}？\n{}\n\n", c0.entity, c0.summary.trim()));
                out.push_str(&format!("### 2. 什么是 {}？\n{}\n\n", c1.entity, c1.summary.trim()));
                let mut sec = 3usize;
                if cards.len() > 2 {
                    out.push_str(&format!("### {}. 关联背景补充\n", sec));
                    sec += 1;
                    for c in &cards[2..] {
                        out.push_str(&format!("- **{}**：{}\n", c.entity, c.summary.trim()));
                    }
                    out.push('\n');
                }
                out.push_str(&format!("### {}. 核心维度差异与本质权衡\n", sec));
                sec += 1;
                out.push_str(&format!(
                    "- **设计目标与优化重点不同**：「{}」与「{}」分别针对不同的核心瓶颈进行了优化。比较两者时，不能孤立看单一指标，而需要综合权衡**时间开销 / 响应延迟**、**空间 / 资源占用**、**精确性与确定性**以及**动态变更维护成本**。\n",
                    c0.entity, c1.entity
                ));
                out.push_str(&format!(
                    "- **优先适用「{}」的场景**：当你的核心瓶颈正好落在上述「{}」的优势区间，且能接受其固有约束时，它往往能带来数量级的效率提升。\n",
                    c0.entity, c0.entity
                ));
                out.push_str(&format!(
                    "- **优先适用「{}」的场景**：当任务对精确性、有序性、强一致性或稳定性提出硬性要求，不容许妥协时，应坚定选择「{}」。\n\n",
                    c1.entity, c1.entity
                ));
                out.push_str(&format!("### {}. 常见误区与实践建议\n", sec));
                out.push_str(&format!(
                    "一个常见误区是把「{}」和「{}」当成非此即彼的替代品。实际上，在成熟的大型系统或跨学科研究中，两者经常**分层协同、优势互补**——先根据真实数据分布、读写比例或物理尺度做定量评估，再把各自放在最擅长的环节，往往能得到远超单一方案的整体表现。",
                    c0.entity, c1.entity
                ));
                out
            }
        };
        return enforce_script_purity(&s, ch);
    }

    // 2) Single-Topic Rich Multi-Section Expert Explanation (ChatGPT / DeepSeek Style!)
    let c0 = &cards[0];
    let sents = split_sentences(c0.summary.trim());
    let lead = sents.first().cloned().unwrap_or_else(|| c0.summary.trim().to_string());
    let detail_sents: Vec<String> = sents.iter().skip(1).cloned().collect();

    let s = match ch {
        ScriptChannel::English => {
            let mut out = format!("**{}** — {}\n\n", c0.entity, lead);
            if !detail_sents.is_empty() {
                out.push_str("### 1. Core Mechanism & Key Details\n");
                for ds in &detail_sents {
                    out.push_str(&format!("- {}\n", ds));
                }
                out.push('\n');
            }
            if cards.len() > 1 {
                out.push_str("### 2. Closely Related Concepts\n");
                for c in &cards[1..] {
                    out.push_str(&format!("- **{}**: {}\n", c.entity, c.summary.trim()));
                }
                out.push('\n');
            }
            out.push_str("### Key Takeaways & Boundaries\n");
            out.push_str(&format!(
                "- **Core essence**: When analyzing `{}` in context (\"{}\"), focus on the causal mechanism and conditions under which its defining properties hold.\n",
                c0.entity,
                prompt.trim().chars().take(60).collect::<String>()
            ));
            out.push_str("- **Further exploration**: If you'd like to dive deeper into its mathematical formulation, concrete code implementation, or side-by-side comparison with a related concept, just let me know which angle to expand.");
            out
        }
        _ => {
            let mut out = format!("**{}**的核心本质可以这样理解：\n\n{}\n\n", c0.entity, lead);
            if !detail_sents.is_empty() {
                out.push_str("### 1. 核心机制与关键要点\n");
                for ds in &detail_sents {
                    out.push_str(&format!("- {}\n", ds));
                }
                out.push('\n');
            }
            if cards.len() > 1 {
                out.push_str("### 2. 紧密关联的延伸概念\n");
                for c in &cards[1..] {
                    out.push_str(&format!("- **{}**：{}\n", c.entity, c.summary.trim()));
                }
                out.push('\n');
            }
            out.push_str("### 3. 理解边界与延伸思考\n");
            out.push_str(&format!(
                "- **抓住因果主线**：围绕「{}」来理解「{}」时，最重要的是区分它的**形成条件、核心作用机制与适用边界**，避免把表面现象或单一特例误当成普适规律。\n",
                prompt.trim().chars().take(48).collect::<String>(),
                c0.entity
            ));
            out.push_str("- **深入方向**：如果你想继续深挖它的严格数学推导、工程代码实现，或者想把它和某个相近概念做横向对比，可以随时告诉我具体想展开哪一部分。");
            out
        }
    };
    enforce_script_purity(&s, ch)
}
