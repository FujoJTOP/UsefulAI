use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub struct NgramVerifier {
    order: usize,
    counts: std::collections::HashMap<u64, u32>,
    contexts: std::collections::HashMap<u64, u32>,
    vocab: u32,
}

fn hash_window(window: &[u32]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &x in window {
        h ^= x as u64 + 0x9e3779b97f4a7c15;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

impl NgramVerifier {
    pub fn train(tokens: &[u32], order: usize, max_tokens: usize) -> Self {
        let n = tokens.len().min(max_tokens);
        let mut counts = std::collections::HashMap::new();
        let mut contexts = std::collections::HashMap::new();
        let mut vocab = 0u32;
        for &t in &tokens[..n] {
            vocab = vocab.max(t + 1);
        }
        for w in tokens[..n].windows(order) {
            *counts.entry(hash_window(w)).or_insert(0) += 1;
            *contexts.entry(hash_window(&w[..order - 1])).or_insert(0) += 1;
        }
        Self {
            order,
            counts,
            contexts,
            vocab,
        }
    }

    pub fn score(&self, tokens: &[u32]) -> f32 {
        if tokens.len() < self.order {
            return -20.0;
        }
        let mut total = 0.0f32;
        let mut n = 0usize;
        for w in tokens.windows(self.order) {
            let c = *self.counts.get(&hash_window(w)).unwrap_or(&0) as f32;
            let ctx = *self.contexts.get(&hash_window(&w[..self.order - 1])).unwrap_or(&0) as f32;
            let p = (c + 0.1) / (ctx + 0.1 * self.vocab as f32);
            total += p.ln();
            n += 1;
        }
        total / n as f32
    }
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub unk_rate: f32,
    pub repeat_rate: f32,
    pub entropy: f32,
    pub valid_ratio: f32,
    pub score: f32,
}

fn is_valid_char(c: char) -> bool {
    if c == '\n' || c == ' ' {
        return true;
    }
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0x3000..=0x303F).contains(&u)
        || (0xFF00..=0xFFEF).contains(&u)
        || c.is_ascii_alphanumeric()
        || c.is_ascii_punctuation()
}

pub fn evaluate(samples: &[String]) -> Quality {
    let chars: Vec<char> = samples.iter().flat_map(|s| s.chars()).collect();
    let n = chars.len().max(1) as f32;

    let unk = chars.iter().filter(|&&c| c == '□').count() as f32 / n;
    let valid = chars.iter().filter(|&&c| is_valid_char(c)).count() as f32 / n;

    let mut total_ngrams = 0usize;
    let mut repeated = 0usize;
    for sample in samples {
        let cs: Vec<char> = sample.chars().collect();
        if cs.len() < 3 {
            continue;
        }
        let mut seen: HashSet<[char; 3]> = HashSet::new();
        for w in cs.windows(3) {
            total_ngrams += 1;
            let key = [w[0], w[1], w[2]];
            if !seen.insert(key) {
                repeated += 1;
            }
        }
    }
    let repeat_rate = if total_ngrams > 0 {
        repeated as f32 / total_ngrams as f32
    } else {
        1.0
    };

    let mut counts: HashMap<char, usize> = HashMap::new();
    for &c in &chars {
        *counts.entry(c).or_insert(0) += 1;
    }
    let mut h = 0.0f32;
    for &v in counts.values() {
        let p = v as f32 / n;
        h -= p * p.ln();
    }
    let max_h = (counts.len().max(2) as f32).ln();
    let entropy = if max_h > 1e-6 { h / max_h } else { 0.0 };

    let score = valid - 2.0 * unk - 0.6 * repeat_rate + 0.2 * entropy;

    Quality {
        unk_rate: unk,
        repeat_rate,
        entropy,
        valid_ratio: valid,
        score,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodeParams {
    pub temperature: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub suppress_unk: bool,
}

impl Default for DecodeParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 50,
            repeat_penalty: 1.0,
            suppress_unk: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Edit {
    Decode(DecodeParams),
    Train { lr_mult: f32, repeat_weight: f32 },
}

impl Edit {
    pub fn id(&self) -> String {
        match self {
            Edit::Decode(p) => format!(
                "d/{:.1}/{}/{:.2}/{}",
                p.temperature, p.top_k, p.repeat_penalty, p.suppress_unk
            ),
            Edit::Train {
                lr_mult,
                repeat_weight,
            } => format!("t/{:.1}/{:.2}", lr_mult, repeat_weight),
        }
    }
}

pub fn decode_candidates() -> Vec<Edit> {
    let mut out = Vec::new();
    for &temperature in &[0.6f32, 0.8, 1.0] {
        for &top_k in &[20usize, 50, 100] {
            for &repeat_penalty in &[1.0f32, 1.15] {
                out.push(Edit::Decode(DecodeParams {
                    temperature,
                    top_k,
                    repeat_penalty,
                    suppress_unk: true,
                }));
            }
        }
    }
    out
}

pub fn train_candidates() -> Vec<Edit> {
    vec![
        Edit::Train {
            lr_mult: 0.5,
            repeat_weight: 0.0,
        },
        Edit::Train {
            lr_mult: 1.0,
            repeat_weight: 0.1,
        },
        Edit::Train {
            lr_mult: 2.0,
            repeat_weight: 0.0,
        },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UseQSnapshot {
    pub best: Option<(Edit, f32)>,
    pub stats: HashMap<String, (u32, f32)>,
    pub total: u32,
}

pub struct UseQ {
    stats: HashMap<String, (u32, f32)>,
    total: u32,
    pub best: Option<(Edit, f32)>,
    pub history: Vec<(Edit, f32, Quality)>,
}

impl Default for UseQ {
    fn default() -> Self {
        Self::new()
    }
}

impl UseQ {
    pub fn new() -> Self {
        Self {
            stats: HashMap::new(),
            total: 0,
            best: None,
            history: Vec::new(),
        }
    }

    pub fn propose(&self, candidates: &[Edit]) -> Edit {
        let mut best_edit = candidates[0].clone();
        let mut best_ucb = f32::NEG_INFINITY;
        let ln_total = ((self.total as f32) + 1.0).ln();
        for edit in candidates {
            let (count, mean) = self
                .stats
                .get(&edit.id())
                .copied()
                .unwrap_or((0, 0.0));
            let ucb = if count == 0 {
                f32::INFINITY
            } else {
                mean + (2.0 * ln_total / count as f32).sqrt()
            };
            if ucb > best_ucb {
                best_ucb = ucb;
                best_edit = edit.clone();
            }
        }
        best_edit
    }

    pub fn record(&mut self, edit: Edit, reward: f32, quality: Quality) {
        self.total += 1;
        let entry = self
            .stats
            .entry(edit.id())
            .or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += (reward - entry.1) / entry.0 as f32;

        if self.best.as_ref().map(|(_, s)| reward > *s).unwrap_or(true) {
            self.best = Some((edit.clone(), reward));
        }
        self.history.push((edit, reward, quality));
    }

    pub fn best_edit(&self) -> Option<&Edit> {
        self.best.as_ref().map(|(e, _)| e)
    }

    pub fn best_score(&self) -> Option<f32> {
        self.best.as_ref().map(|(_, s)| *s)
    }

    pub fn snapshot(&self) -> UseQSnapshot {
        UseQSnapshot {
            best: self.best.clone(),
            stats: self.stats.clone(),
            total: self.total,
        }
    }

    pub fn from_snapshot(snapshot: UseQSnapshot) -> Self {
        Self {
            stats: snapshot.stats,
            total: snapshot.total,
            best: snapshot.best,
            history: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gibberish_scores_lower_than_clean() {
        let bad = vec!["□□□□□□□□□□□□".to_string(); 8];
        let good = vec!["历史是研究过去的学科，它帮助我们理解社会的变化。".to_string(); 8];
        let qb = evaluate(&bad);
        let qg = evaluate(&good);
        assert!(qb.score < qg.score);
        assert!(qb.unk_rate > qg.unk_rate);
    }

    #[test]
    fn bandit_prefers_unseen() {
        let mut uq = UseQ::new();
        let candidates = decode_candidates();
        let first = uq.propose(&candidates);
        uq.record(
            first.clone(),
            -10.0,
            Quality {
                unk_rate: 1.0,
                repeat_rate: 1.0,
                entropy: 0.0,
                valid_ratio: 0.0,
                score: -10.0,
            },
        );
        let second = uq.propose(&candidates);
        assert_ne!(first, second);
    }
}
