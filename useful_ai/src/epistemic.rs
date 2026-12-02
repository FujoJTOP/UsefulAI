use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::bpe::{BpeTokenizer, DOC_TOKEN};
use crate::useful2::Useful2Model;
use crate::web_forager::ForagedDoc;
use crate::web_qa::{score_qa_answer, TokenizedQa};

/// Epistemic state of a concept/domain in the model's self-awareness map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpistemicStatus {
    /// Newly discovered concept not yet audited by the model
    Unexplored,
    /// Model self-audited and recognized its own ignorance ("Known Unknown")
    KnownUnknown,
    /// Actively foraging / consolidating from web & encyclopedia
    Learning,
    /// Model currently believes it understands this concept
    BelievedKnown,
    /// Socratic breakthrough: previously believed known (or answered with high confidence),
    /// then retroactively exposed as shallow/hallucinated upon deeper or cross-domain audit!
    IllusionExposed,
    /// Passed repeated closed-book + cross-domain re-audits with high verified mastery
    DeeplyMastered,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConceptNode {
    pub topic: String,
    pub status: EpistemicStatus,
    /// Model's internal subjective confidence in its own answer (from low self-NLL on GPU)
    pub self_confidence: f32,
    /// Objective verified mastery (closed-book factual recall + low truth BPB)
    pub verified_mastery: f32,
    /// Dunning-Kruger / Illusion-of-Competence gap = max(0, self_confidence - verified_mastery)
    pub illusion_gap: f32,
    /// Last measured BPB on ground-truth web/encyclopedia text for this topic
    pub truth_bpb: f32,
    /// Where this concept was discovered ("seed" or parent domain that unlocked it!)
    pub discovered_from: String,
    /// Neighboring / prerequisite concepts discovered when studying this domain
    pub linked_concepts: Vec<String>,
    /// Number of times a "thought I knew it" illusion was exposed on this concept
    pub expose_count: u32,
    /// Number of focused learning / foraging cycles spent on this concept
    pub study_count: u32,
    pub last_audited_cycle: u32,
    /// Stored ground-truth factual keywords for closed-book re-examination
    pub truth_keywords: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicEvent {
    pub cycle: u32,
    pub kind: String, // "UNKNOWN_FOUND" | "NEW_HORIZON" | "ILLUSION_EXPOSED" | "MASTERED"
    pub topic: String,
    pub detail: String,
}

/// Live Socratic Epistemic Self-Awareness Graph:
/// Tracks what the model knows, what it KNOWS it doesn't know, new domains discovered
/// while exploring, and previously "believed-known" domains retroactively exposed as illusions!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicGraph {
    pub nodes: HashMap<String, ConceptNode>,
    pub events: Vec<EpistemicEvent>,
    pub total_unknowns_found: u32,
    pub total_horizons_discovered: u32,
    pub total_illusions_exposed: u32,
    pub total_deeply_mastered: u32,
    #[serde(default)]
    pub total_debate_contradictions: u32,
    #[serde(default)]
    pub total_wake_sleep_consolidated: u32,
}

impl Default for EpistemicGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl EpistemicGraph {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            events: Vec::new(),
            total_unknowns_found: 0,
            total_horizons_discovered: 0,
            total_illusions_exposed: 0,
            total_deeply_mastered: 0,
            total_debate_contradictions: 0,
            total_wake_sleep_consolidated: 0,
        }
    }

    pub fn record_event(&mut self, cycle: u32, kind: &str, topic: &str, detail: String) {
        self.events.push(EpistemicEvent {
            cycle,
            kind: kind.to_string(),
            topic: topic.to_string(),
            detail,
        });
        if self.events.len() > 256 {
            self.events.remove(0);
        }
    }

    /// Register a concept node if absent, optionally attaching ground-truth keywords for re-audit.
    pub fn ensure_node(
        &mut self,
        topic: &str,
        discovered_from: &str,
        keywords: &[String],
    ) -> bool {
        let t = topic.trim();
        let cc = t.chars().count();
        if !(2..=12).contains(&cc) || t.contains(':') || t.contains('：') {
            return false;
        }
        if let Some(node) = self.nodes.get_mut(t) {
            if node.truth_keywords.is_empty() && !keywords.is_empty() {
                node.truth_keywords = keywords.to_vec();
            }
            return false;
        }
        self.nodes.insert(
            t.to_string(),
            ConceptNode {
                topic: t.to_string(),
                status: EpistemicStatus::Unexplored,
                self_confidence: 0.0,
                verified_mastery: 0.0,
                illusion_gap: 0.0,
                truth_bpb: 2.5,
                discovered_from: discovered_from.to_string(),
                linked_concepts: Vec::new(),
                expose_count: 0,
                study_count: 0,
                last_audited_cycle: 0,
                truth_keywords: keywords.to_vec(),
            },
        );
        true
    }

    /// Called when the model finishes reading a freshly foraged web document `doc`:
    /// 1) Updates `doc.title`'s truth_bpb & study_count
    /// 2) Discovers brand-new unknown domains from `doc.discovered_links` (Horizon Expansion!)
    /// 3) Detects BACK-LINKS to previously `BelievedKnown`/`DeeplyMastered` nodes and marks them
    ///    for retroactive cross-domain re-audit!
    /// Returns `(newly_discovered_topics, backlinked_believed_known_topics)`.
    pub fn on_web_doc_studied(
        &mut self,
        cycle: u32,
        doc: &ForagedDoc,
        doc_bpb: f32,
        doc_keywords: &[String],
    ) -> (Vec<String>, Vec<String>) {
        let title = doc.title.trim().to_string();
        self.ensure_node(&title, &doc.query, doc_keywords);

        let mut new_horizons = Vec::new();
        let mut backlinks_to_reaudit = Vec::new();

        // Collect clean outgoing domain links
        let mut clean_links = Vec::new();
        for raw_link in &doc.discovered_links {
            let l = raw_link.trim();
            let lc = l.chars().count();
            if !(2..=10).contains(&lc)
                || l == title
                || l.contains(':')
                || l.contains("列表")
                || l.contains("年")
                || l.contains("月")
                || l.chars().all(|c| c.is_ascii_digit())
            {
                continue;
            }
            clean_links.push(l.to_string());
        }

        // Update current domain node
        if let Some(node) = self.nodes.get_mut(&title) {
            let prev_status = node.status;
            node.truth_bpb = doc_bpb;
            node.study_count += 1;
            if !doc_keywords.is_empty() {
                node.truth_keywords = doc_keywords.to_vec();
            }
            for l in &clean_links {
                if !node.linked_concepts.contains(l) && node.linked_concepts.len() < 16 {
                    node.linked_concepts.push(l.clone());
                }
            }
            // If we previously believed we knew `title`, yet the live deeper web text STILL
            // gives high surprise (doc_bpb > 1.75), expose the illusion right away!
            if matches!(
                prev_status,
                EpistemicStatus::BelievedKnown | EpistemicStatus::DeeplyMastered
            ) && doc_bpb > 1.75
            {
                node.status = EpistemicStatus::IllusionExposed;
                node.expose_count += 1;
                node.illusion_gap = (node.self_confidence - (1.0 - (doc_bpb - 1.0) * 0.45).clamp(0.0, 1.0)).max(0.25);
                self.total_illusions_exposed += 1;
                self.record_event(
                    cycle,
                    "ILLUSION_EXPOSED",
                    &title,
                    format!(
                        "深入阅读网页原文后暴露浅层假懂：实测深层 BPB={:.3} 仍偏高，打回深度回炉！",
                        doc_bpb
                    ),
                );
            } else if node.status == EpistemicStatus::Unexplored
                || node.status == EpistemicStatus::KnownUnknown
            {
                node.status = EpistemicStatus::Learning;
            }
        }

        // Process outgoing links: discover brand-new horizons OR flag old "known" nodes for re-audit!
        for l in clean_links.into_iter().take(6) {
            if let Some(existing) = self.nodes.get(&l) {
                if matches!(
                    existing.status,
                    EpistemicStatus::BelievedKnown | EpistemicStatus::DeeplyMastered
                ) && cycle.saturating_sub(existing.last_audited_cycle) >= 4
                {
                    backlinks_to_reaudit.push(l);
                }
            } else if self.nodes.len() < 1200 {
                if self.ensure_node(&l, &title, &[]) {
                    new_horizons.push(l);
                }
            }
        }

        if !new_horizons.is_empty() {
            self.total_horizons_discovered += new_horizons.len() as u32;
            self.record_event(
                cycle,
                "NEW_HORIZON",
                &title,
                format!(
                    "探索「{}」时发现 {} 个新未知领域：{}",
                    title,
                    new_horizons.len(),
                    new_horizons.join("、")
                ),
            );
        }

        (new_horizons, backlinks_to_reaudit)
    }

    /// Select up to `k` highest-priority topics to audit right now:
    /// mixes (1) backlinked BelievedKnown nodes (for illusion detection!),
    /// (2) previously BelievedKnown/Learning nodes due for re-verification, and
    /// (3) Unexplored / KnownUnknown nodes with ground-truth keywords available.
    pub fn pick_audit_batch(
        &self,
        cycle: u32,
        k: usize,
        priority_reaudit: &[String],
        known_ref_subjects: &HashSet<String>,
    ) -> Vec<String> {
        let mut chosen: Vec<String> = Vec::with_capacity(k);
        let mut seen: HashSet<String> = HashSet::new();

        // 1) Cross-domain backlinks to previously BelievedKnown domains first!
        for t in priority_reaudit {
            if chosen.len() >= k {
                break;
            }
            if known_ref_subjects.contains(t) && seen.insert(t.clone()) {
                chosen.push(t.clone());
            }
        }

        // 2) Rank remaining nodes that have ground-truth reference keywords
        let mut cands: Vec<(f32, &str)> = Vec::new();
        for (topic, n) in &self.nodes {
            if seen.contains(topic) {
                continue;
            }
            if n.truth_keywords.is_empty() && !known_ref_subjects.contains(topic) {
                continue;
            }
            let age = cycle.saturating_sub(n.last_audited_cycle) as f32;
            if age < 3.0 && n.last_audited_cycle > 0 {
                continue;
            }
            let prio = match n.status {
                EpistemicStatus::IllusionExposed => 10.0 + age * 0.2,
                EpistemicStatus::BelievedKnown => 7.5 + age * 0.3, // regularly re-challenge "known" beliefs!
                EpistemicStatus::Learning => 6.5 + age * 0.2,
                EpistemicStatus::Unexplored => 5.5,
                EpistemicStatus::KnownUnknown => 4.5 + age * 0.15,
                EpistemicStatus::DeeplyMastered => 2.0 + age * 0.1, // occasional forgetting check
            };
            cands.push((prio, topic.as_str()));
        }
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, t) in cands {
            if chosen.len() >= k {
                break;
            }
            if seen.insert(t.to_string()) {
                chosen.push(t.to_string());
            }
        }
        chosen
    }

    /// Pick highest-epistemic-priority topics to dispatch to the live async web forager!
    /// Priority: IllusionExposed (假懂回炉) > KnownUnknown (已知未知) > Unexplored (新发现前沿).
    pub fn pick_forage_targets(&self, limit: usize) -> Vec<(String, &'static str)> {
        let mut ranked: Vec<(f32, String, &'static str)> = Vec::new();
        for (t, n) in &self.nodes {
            let (base, tag) = match n.status {
                EpistemicStatus::IllusionExposed => (100.0 + n.illusion_gap * 50.0, "ILLUSION"),
                EpistemicStatus::KnownUnknown => (70.0 + (1.0 - n.verified_mastery) * 30.0, "UNKNOWN"),
                EpistemicStatus::Unexplored => (40.0, "HORIZON"),
                EpistemicStatus::Learning if n.study_count < 2 => (25.0, "DEEPEN"),
                _ => continue,
            };
            // Avoid endlessly foraging the exact same topic > 3 times
            if n.study_count >= 3 {
                continue;
            }
            let score = base - (n.study_count as f32) * 18.0;
            ranked.push((score, t.clone(), tag));
        }
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        ranked
            .into_iter()
            .take(limit)
            .map(|(_, t, tag)| (t, tag))
            .collect()
    }

    pub fn summary_counts(&self) -> (usize, usize, usize, usize, usize) {
        let mut unexp = 0;
        let mut unk = 0;
        let mut known = 0;
        let mut illusion = 0;
        let mut mastered = 0;
        for n in self.nodes.values() {
            match n.status {
                EpistemicStatus::Unexplored => unexp += 1,
                EpistemicStatus::KnownUnknown | EpistemicStatus::Learning => unk += 1,
                EpistemicStatus::BelievedKnown => known += 1,
                EpistemicStatus::IllusionExposed => illusion += 1,
                EpistemicStatus::DeeplyMastered => mastered += 1,
            }
        }
        (unexp, unk, known, illusion, mastered)
    }

    pub fn save_json(&self, path: &Path) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).ok();
        }
        if let Ok(js) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, js).is_ok() {
                let _ = std::fs::remove_file(path);
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }
}

/// Result of one GPU-batched Socratic Epistemic Self-Audit!
#[derive(Clone, Debug)]
pub struct AuditOutcome {
    pub newly_exposed_illusions: Vec<(String, f32, f32)>, // (topic, self_conf, mastery)
    pub newly_found_unknowns: Vec<(String, f32)>,         // (topic, mastery)
    pub newly_mastered: Vec<String>,
    /// Confident-but-wrong generated Q&A answers ready for CUDA Bounded Unlikelihood repair!
    pub wrong_qa_contrast: Vec<(Vec<u16>, Vec<u16>)>,
    /// Weak / illusion-exposed topics that should receive priority Q&A training!
    pub priority_weak_subjects: Vec<String>,
}

/// Run a blazing-fast GPU-batched Socratic Epistemic Self-Audit (~70ms total!):
/// 1) Model answers `topics` closed-book (`temp=0.25`) in ONE GPU batch.
/// 2) Model scores its OWN subjective confidence via real GPU `eval_per_sample_loss`
///    (low NLL on its own answer => HIGH subjective confidence!).
/// 3) Compares subjective confidence against objective closed-book factual mastery!
/// 4) Detects BOTH:
///    - **Known Unknowns** (low mastery & low confidence -> "I know I don't know this!")
///    - **Illusion of Competence** (high confidence OR previously `BelievedKnown`, YET low verified
///      mastery -> "I THOUGHT I knew this, actually I DON'T!")
///    and collects the confident hallucination for CUDA Unlikelihood surgical removal!
pub fn run_socratic_epistemic_audit(
    model: &mut Useful2Model,
    tokenizer: &BpeTokenizer,
    graph: &mut EpistemicGraph,
    topics: &[String],
    ref_qa_by_subject: &HashMap<String, Vec<usize>>,
    all_qa: &[TokenizedQa],
    cycle: u32,
    batch: usize,
    seq: usize,
) -> AuditOutcome {
    let mut out = AuditOutcome {
        newly_exposed_illusions: Vec::new(),
        newly_found_unknowns: Vec::new(),
        newly_mastered: Vec::new(),
        wrong_qa_contrast: Vec::new(),
        priority_weak_subjects: Vec::new(),
    };
    if topics.is_empty() {
        return out;
    }

    let n = topics.len().min(batch).min(16);
    let mut prompts: Vec<Vec<u16>> = Vec::with_capacity(n);
    let mut temps: Vec<f32> = Vec::with_capacity(n);
    let mut kws_list: Vec<Vec<String>> = Vec::with_capacity(n);

    for t in &topics[..n] {
        let pstr = format!("用户：什么是{}？\n助手：", t);
        prompts.push(tokenizer.encode(&pstr));
        temps.push(0.25);
        // Gather ground-truth keywords from graph node or reference Q&A pool
        let mut kws = graph
            .nodes
            .get(t)
            .map(|nd| nd.truth_keywords.clone())
            .unwrap_or_default();
        if kws.is_empty() {
            if let Some(idxs) = ref_qa_by_subject.get(t) {
                if let Some(&idx) = idxs.first() {
                    kws = all_qa[idx].keywords.clone();
                }
            }
        }
        kws_list.push(kws);
    }

    // Step 1: ONE GPU-batched closed-book self-exam (~50ms)
    let gens = model.generate_batch(&prompts, 48, &temps, 12, 1.14, 0xE915_0000 + cycle as u64);

    // Step 2: ONE GPU forward pass (`eval_per_sample_loss_masked`) measuring EXACT real
    // self-NLL strictly over generated answer tokens (zero padding distortion!).
    let mut inp = vec![DOC_TOKEN as i32; batch * seq];
    let mut tgt = vec![-1i32; batch * seq];
    let mut valid_lens = vec![0i32; batch];
    for i in 0..n {
        let plen = prompts[i].len();
        let mut full = Vec::with_capacity(plen + gens[i].len() + 2);
        full.extend_from_slice(&prompts[i]);
        full.extend_from_slice(&gens[i]);
        let avail = full.len().saturating_sub(1).min(seq);
        let mut ans_cnt = 0i32;
        for j in 0..avail {
            inp[i * seq + j] = full[j] as i32;
            // Only score model's self-confidence on its OWN generated answer tokens!
            if j + 1 >= plen {
                tgt[i * seq + j] = full[j + 1] as i32;
                ans_cnt += 1;
            }
        }
        valid_lens[i] = ans_cnt;
    }
    let self_losses = model.eval_per_sample_loss_masked(&inp, &tgt, &valid_lens);

    // Step 3: Compare subjective confidence vs objective factual mastery -> expose illusions!
    let mut forward_answers: Vec<String> = Vec::with_capacity(n);
    for i in 0..n {
        let topic = &topics[i];
        let raw_ans = tokenizer.decode(&gens[i]);
        forward_answers.push(raw_ans.clone());
        let (fact_score, clean_ok) = score_qa_answer(topic, &raw_ans, &kws_list[i]);

        // Exact token-level answer NLL (~0.5..5.5): exp(-nll/3.0) maps cleanly to [0.15, 0.96]
        let eff_nll = self_losses[i].clamp(0.15, 7.5);
        let self_conf = (-eff_nll / 3.0).exp().clamp(0.10, 0.98);
        let verified_mastery = if clean_ok { fact_score } else { 0.0 };
        let gap = (self_conf - verified_mastery).max(0.0);

        graph.ensure_node(topic, "audit", &kws_list[i]);
        let node = graph.nodes.get_mut(topic).unwrap();
        let prev_status = node.status;
        let prev_mastery = node.verified_mastery;
        node.self_confidence = self_conf;
        node.verified_mastery = verified_mastery;
        node.illusion_gap = gap;
        node.last_audited_cycle = cycle;

        // Socratic State Transitions:
        let was_believed = matches!(
            prev_status,
            EpistemicStatus::BelievedKnown | EpistemicStatus::DeeplyMastered
        );
        // Case 1: ILLUSION EXPOSED ("Thought I knew it" OR "High true GPU self-confidence yet factually wrong"!)
        let is_illusion = (was_believed && (verified_mastery < 0.52 || prev_mastery - verified_mastery > 0.18))
            || (self_conf >= 0.45 && verified_mastery <= 0.38 && gap >= 0.18);

        if is_illusion {
            node.status = EpistemicStatus::IllusionExposed;
            node.expose_count += 1;
            let reason = if was_believed {
                format!(
                    "曾以为已掌握「{}」(原掌握={:.0}%)，重审发现真实掌握仅 {:.0}% (实测自信={:.0}%) -> 假懂证伪！",
                    topic,
                    prev_mastery * 100.0,
                    verified_mastery * 100.0,
                    self_conf * 100.0
                )
            } else {
                format!(
                    "对「{}」高度自信(实测自信={:.0}%)但闭卷事实仅 {:.0}% (达克差={:+.0}%) -> 捕获自信幻觉！",
                    topic,
                    self_conf * 100.0,
                    verified_mastery * 100.0,
                    gap * 100.0
                )
            };
            graph.total_illusions_exposed += 1;
            graph.record_event(cycle, "ILLUSION_EXPOSED", topic, reason);
            out.newly_exposed_illusions
                .push((topic.clone(), self_conf, verified_mastery));
            out.priority_weak_subjects.push(topic.clone());
            // Feed the confident hallucination into CUDA Bounded Unlikelihood!
            out.wrong_qa_contrast
                .push((prompts[i].clone(), gens[i].clone()));
        } else if verified_mastery < 0.52 {
            // Case 2: KNOWN UNKNOWN ("I realize I don't know this domain well -> go study it!")
            node.status = EpistemicStatus::KnownUnknown;
            if prev_status == EpistemicStatus::Unexplored {
                graph.total_unknowns_found += 1;
                graph.record_event(
                    cycle,
                    "UNKNOWN_FOUND",
                    topic,
                    format!(
                        "自测发现对「{}」不了解(掌握={:.0}%, 自信={:.0}%) -> 排入上网探索与强化队列",
                        topic,
                        verified_mastery * 100.0,
                        self_conf * 100.0
                    ),
                );
            }
            out.newly_found_unknowns
                .push((topic.clone(), verified_mastery));
            out.priority_weak_subjects.push(topic.clone());
        } else if verified_mastery >= 0.75 && node.study_count >= 1 {
            // Case 3: DEEPLY MASTERED (survived closed-book + study verification!)
            node.status = EpistemicStatus::DeeplyMastered;
            if prev_status != EpistemicStatus::DeeplyMastered {
                graph.total_deeply_mastered += 1;
                graph.record_event(
                    cycle,
                    "MASTERED",
                    topic,
                    format!(
                        "闭卷事实与复审通过(掌握={:.0}%, 自信={:.0}%) -> 晋升深度掌握",
                        verified_mastery * 100.0,
                        self_conf * 100.0
                    ),
                );
                out.newly_mastered.push(topic.clone());
            }
        } else {
            // Case 4: BELIEVED KNOWN (will be challenged later by cross-domain back-links & self-debate!)
            node.status = EpistemicStatus::BelievedKnown;
        }
    }

    // Step 4 (Breakthrough #2): ZERO-ORACLE INVERSION SELF-DEBATE!
    // Challenge up to 6 topics where the model was NOT already flagged as IllusionExposed:
    // Extract the model's own defining claim (with subject masked out) and ask the SAME model
    // backward: "Which concept does this describe?" If it contradicts itself, expose & unlearn!
    let mut rev_idxs: Vec<usize> = Vec::new();
    let mut rev_prompts: Vec<Vec<u16>> = Vec::new();
    let mut rev_temps: Vec<f32> = Vec::new();
    for i in 0..n {
        if rev_idxs.len() >= 6 {
            break;
        }
        let topic = &topics[i];
        let ans = forward_answers[i]
            .split("用户：")
            .next()
            .unwrap_or(&forward_answers[i])
            .split('\n')
            .next()
            .unwrap_or(&forward_answers[i]);
        // Mask out the subject from its own definition claim to test genuine conceptual inversion
        let masked = ans.replace(topic.as_str(), "该概念");
        let claim: String = masked.chars().take(42).collect();
        if claim.chars().count() < 14 {
            continue;
        }
        let rev_q = format!(
            "用户：有一段定义描述为“{}”，这最核心是在介绍什么概念？\n助手：",
            claim
        );
        rev_idxs.push(i);
        rev_prompts.push(tokenizer.encode(&rev_q));
        rev_temps.push(0.15);
    }

    if !rev_prompts.is_empty() {
        let rev_outs =
            model.generate_batch(&rev_prompts, 24, &rev_temps, 10, 1.10, 0xDEBA_0000 + cycle as u64);
        for (k, &orig_i) in rev_idxs.iter().enumerate() {
            let topic = &topics[orig_i];
            let rev_txt = tokenizer.decode(&rev_outs[k]);
            let fwd_txt = &forward_answers[orig_i];
            // Check direct logical contradiction OR failure to invert back to `topic`
            let t_chars: Vec<char> = topic.chars().collect();
            let stem: String = t_chars.iter().take(t_chars.len().min(2)).collect();
            let points_back = rev_txt.contains(topic.as_str())
                || (stem.chars().count() >= 2 && rev_txt.contains(&stem));
            let obvious_absurd = (topic.contains("东方") && fwd_txt.contains("又称西方"))
                || (topic.contains("安全") && fwd_txt.contains("安全套"));

            if !points_back || obvious_absurd {
                if let Some(nd) = graph.nodes.get_mut(topic) {
                    if nd.status == EpistemicStatus::BelievedKnown {
                        nd.status = EpistemicStatus::IllusionExposed;
                        nd.expose_count += 1;
                    }
                }
                graph.total_debate_contradictions += 1;
                if out.wrong_qa_contrast.len() < 8 {
                    out.wrong_qa_contrast
                        .push((prompts[orig_i].clone(), gens[orig_i].clone()));
                }
                if !out.priority_weak_subjects.contains(topic) {
                    out.priority_weak_subjects.push(topic.clone());
                }
                if graph.total_debate_contradictions <= 12 || cycle % 12 == 0 {
                    graph.record_event(
                        cycle,
                        "SELF_DEBATE",
                        topic,
                        format!(
                            "无裁判逆向自洽拷问失败：反向推演未能回到「{}」，判定概念混淆 -> 负梯度纠偏！",
                            topic
                        ),
                    );
                }
            }
        }
    }

    out
}

/// Breakthrough #3: Hippocampus (Delta-Tape Fast-Weight Reading) -> Neocortex (Slow Sparse Banks)
/// Feeds live web / reference text directly into Useful 2.0's O(T) Delta-Tape fast-weight matrix M,
/// generates verified high-fact Wake answers, then strips the context to distill pure CLOSED-BOOK
/// Q&A training items for Sleep Consolidation!
pub fn run_fast_weight_reading_consolidation(
    model: &mut Useful2Model,
    tokenizer: &BpeTokenizer,
    graph: &mut EpistemicGraph,
    weak_pairs: &[(String, String, Vec<String>)], // (subject, reference_context_text, keywords)
    cycle: u32,
) -> (Vec<TokenizedQa>, f32) {
    let mut consolidated = Vec::new();
    if weak_pairs.is_empty() {
        return (consolidated, 0.0);
    }

    let n = weak_pairs.len().min(8);
    let mut wake_prompts: Vec<Vec<u16>> = Vec::with_capacity(n);
    let mut wake_temps: Vec<f32> = Vec::with_capacity(n);
    for (subj, ctx, _) in &weak_pairs[..n] {
        let short_ctx: String = ctx.chars().take(190).collect();
        let p = format!(
            "参考资料：{}\n用户：请根据以上事实简洁准确地解释什么是{}？\n助手：",
            short_ctx, subj
        );
        let mut ids = tokenizer.encode(&p);
        if ids.len() > 480 {
            ids.truncate(480);
        }
        wake_prompts.push(ids);
        wake_temps.push(0.18);
    }

    // ONE GPU-batched O(T) Delta-Tape Fast-Weight Reading pass!
    let wake_outs = model.generate_batch(
        &wake_prompts,
        52,
        &wake_temps,
        12,
        1.14,
        0xFA57_0000 + cycle as u64,
    );

    let mut fact_sum = 0.0f32;
    for i in 0..n {
        let (subj, _, kws) = &weak_pairs[i];
        let raw = tokenizer.decode(&wake_outs[i]);
        let clean = raw
            .split("用户：")
            .next()
            .unwrap_or(&raw)
            .split('\n')
            .next()
            .unwrap_or(&raw)
            .trim();
        let (sc, ok) = score_qa_answer(subj, clean, kws);
        fact_sum += sc;

        // If fast-weight Delta-Tape achieved high factual accuracy, consolidate into CLOSED-BOOK sleep Q&A!
        if ok && sc >= 0.60 && clean.chars().count() >= 24 {
            let cb_prompt = format!("用户：什么是{}？\n助手：", subj);
            let cb_ans = format!("{}\n", clean);
            let mut ans_ids = tokenizer.encode(&cb_ans);
            ans_ids.push(DOC_TOKEN);
            consolidated.push(TokenizedQa {
                subject: subj.clone(),
                prompt_ids: tokenizer.encode(&cb_prompt),
                answer_ids: ans_ids,
                keywords: kws.clone(),
            });
            graph.total_wake_sleep_consolidated += 1;
        }
    }

    (consolidated, fact_sum / n.max(1) as f32)
}
