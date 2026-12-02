use serde::{Deserialize, Serialize};

use crate::azr::{atomic_add_steps, atomic_sub_steps, gen_task, AzrTask};
use crate::model::Rng;

// ============================================================================
// Breakthrough #5: Deterministic Rust Expression & Reasoning Micro-Sandbox
// ============================================================================

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse_expr(&mut self) -> Option<i64> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                lhs = if op == b'+' {
                    lhs.checked_add(rhs)?
                } else {
                    lhs.checked_sub(rhs)?
                };
            } else {
                break;
            }
        }
        Some(lhs)
    }
    fn parse_term(&mut self) -> Option<i64> {
        let mut lhs = self.parse_factor()?;
        while let Some(op) = self.peek() {
            if op == b'*' || op == b'/' || op == b'%' {
                self.pos += 1;
                let rhs = self.parse_factor()?;
                lhs = match op {
                    b'*' => lhs.checked_mul(rhs)?,
                    b'/' => {
                        if rhs == 0 || lhs % rhs != 0 {
                            return None;
                        }
                        lhs / rhs
                    }
                    b'%' => {
                        if rhs == 0 {
                            return None;
                        }
                        lhs % rhs
                    }
                    _ => unreachable!(),
                };
            } else {
                break;
            }
        }
        Some(lhs)
    }
    fn parse_factor(&mut self) -> Option<i64> {
        match self.peek()? {
            b'-' => {
                self.pos += 1;
                self.parse_factor()?.checked_neg()
            }
            b'+' => {
                self.pos += 1;
                self.parse_factor()
            }
            b'(' => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return None;
                }
                self.pos += 1;
                Some(v)
            }
            c if c.is_ascii_digit() => {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .ok()?
                    .parse::<i64>()
                    .ok()
            }
            _ => None,
        }
    }
}

/// Deterministically evaluate an arithmetic expression supporting +, -, *, ×, /, ÷, %, ().
pub fn eval_expr(raw: &str) -> Option<i64> {
    let norm = raw
        .replace('×', "*")
        .replace('÷', "/")
        .replace('（', "(")
        .replace('）', ")")
        .replace('－', "-");
    let mut p = ExprParser::new(&norm);
    let val = p.parse_expr()?;
    if p.peek().is_some() {
        return None;
    }
    Some(val)
}

/// Inspect intermediate equations (`lhs=rhs`) inside a model-generated Chinese CoT trace!
/// Returns `(verified_steps, wrong_steps)`.
pub fn audit_cot_steps(trace: &str) -> (usize, usize) {
    let mut ok = 0usize;
    let mut bad = 0usize;
    let head = trace.split("问题：").next().unwrap_or(trace);
    for seg in head.split(|c: char| matches!(c, '，' | '。' | '；' | '\n' | ',' | ';')) {
        if let Some(eq) = seg.find('=') {
            let left_raw = seg[..eq].trim();
            let right_raw = seg[eq + 1..].trim();
            // Extract trailing arithmetic token sequence from left_raw
            let expr_chars: String = left_raw
                .chars()
                .rev()
                .take_while(|&c| {
                    c.is_ascii_digit()
                        || matches!(c, '+' | '-' | '*' | '/' | '%' | '×' | '÷' | '(' | ')' | ' ')
                })
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let rhs_str: String = right_raw
                .chars()
                .take_while(|&c| c == '-' || c.is_ascii_digit())
                .collect();
            if expr_chars.chars().any(|c| matches!(c, '+' | '-' | '*' | '/' | '×' | '÷' | '%'))
                && !rhs_str.is_empty()
            {
                if let (Some(lhs_v), Ok(rhs_v)) = (eval_expr(&expr_chars), rhs_str.parse::<i64>()) {
                    if lhs_v == rhs_v {
                        ok += 1;
                    } else {
                        bad += 1;
                    }
                }
            }
        }
    }
    (ok, bad)
}

fn rand_range(rng: &mut Rng, lo: i64, hi: i64) -> i64 {
    lo + ((rng.next_u64() as usize) % ((hi - lo + 1) as usize)) as i64
}

/// Synthesize a fresh sandbox-verified compositional arithmetic or symbolic calculus task!
pub fn synthesize_sandbox_task(skill_id: usize, rng: &mut Rng) -> AzrTask {
    match skill_id {
        // Skill 0..=1: Tier 1 exact arithmetic & 2-var logic
        0 | 1 => gen_task(1, rng),
        // Skill 2: Tier 2 parentheses & sum of products
        2 => gen_task(2, rng),
        // Skill 3: Sandbox-invented compositional expression tree verified by `eval_expr` + atomic steps!
        3 => {
            let mode = rng.next_u64() % 2;
            let (expr_disp, reasoning, ans) = if mode == 0 {
                let a = rand_range(rng, 2, 9);
                let b = rand_range(rng, 2, 9);
                let c = rand_range(rng, 2, 9);
                let d = rand_range(rng, 1, 15);
                let s = a + b;
                let p = s * c;
                let expr = format!("({} + {}) * {} + {}", a, b, c, d);
                let v = eval_expr(&expr).unwrap();
                let r = format!(
                    "括号内：{}；算乘法 {}×{}={}；最后加 {}：{}。",
                    atomic_add_steps(a, b),
                    s,
                    c,
                    p,
                    d,
                    atomic_add_steps(p, d)
                );
                (format!("({} + {}) × {} + {}", a, b, c, d), r, v)
            } else {
                let a = rand_range(rng, 3, 9);
                let b = rand_range(rng, 6, 15);
                let c = rand_range(rng, 1, b - 2);
                let d = rand_range(rng, 2, 12);
                let diff = b - c;
                let p = a * diff;
                let expr = format!("{} * ({} - {}) - {}", a, b, c, d);
                let v = eval_expr(&expr).unwrap();
                let r = format!(
                    "括号内：{}；算乘法 {}×{}={}；最后减 {}：{}。",
                    atomic_sub_steps(b, c),
                    a,
                    diff,
                    p,
                    d,
                    atomic_sub_steps(p, d)
                );
                (format!("{} × ({} - {}) - {}", a, b, c, d), r, v)
            };
            let prompt = format!("问题：计算表达式 {} 的精确值。\n推理：", expr_disp);
            let ans_line = format!("\n答案：{}\n", ans);
            let reference_trace = format!("{}{}{}", prompt, reasoning, ans_line);
            AzrTask {
                tier: 2,
                prompt,
                reasoning,
                answer_line: ans_line,
                expected: ans.to_string(),
                reference_trace,
            }
        }
        4 => gen_task(3, rng),
        5 => gen_task(4, rng),
        6 => gen_task(5, rng),
        _ => gen_task(6, rng),
    }
}

pub const N_SKILLS: usize = 8;

/// Adaptive Goldilocks Curriculum (keeps the model training in the 30%–70% sweet spot!)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoldilocksCurriculum {
    pub skill_ema_acc: [f32; N_SKILLS],
    pub skill_trials: [u32; N_SKILLS],
    pub total_cot_steps_ok: u64,
    pub total_cot_steps_bad: u64,
}

impl Default for GoldilocksCurriculum {
    fn default() -> Self {
        Self::new()
    }
}

impl GoldilocksCurriculum {
    pub fn new() -> Self {
        Self {
            skill_ema_acc: [0.35; N_SKILLS],
            skill_trials: [0; N_SKILLS],
            total_cot_steps_ok: 0,
            total_cot_steps_bad: 0,
        }
    }

    pub fn max_unlocked_skill(frontier_tier: u8) -> usize {
        match frontier_tier {
            1 => 2, // skills 0, 1 (Tier 1)
            2 => 5, // skills 0..=1 (T1), 2..=3 (T2 + sandbox expr), AND 4 (T3 algebra/mod/gcd/deriv scaffold!)
            3 => 5, // full T1 + T2 + T3 focus!
            4 => 6,
            5 => 7,
            _ => N_SKILLS,
        }
    }

    pub fn record_outcome(&mut self, skill_id: usize, passed: bool, cot_ok: usize, cot_bad: usize) {
        let s = skill_id.min(N_SKILLS - 1);
        self.skill_trials[s] += 1;
        let y = if passed { 1.0 } else { 0.0 };
        self.skill_ema_acc[s] = 0.85 * self.skill_ema_acc[s] + 0.15 * y;
        self.total_cot_steps_ok += cot_ok as u64;
        self.total_cot_steps_bad += cot_bad as u64;
    }

    /// Sample a skill ID with explicit T1 100%-Mastery Guard + Goldilocks Zone targeting!
    pub fn pick_goldilocks_skill(&self, frontier_tier: u8, t1_acc: f32, rng: &mut Rng) -> usize {
        let n_active = Self::max_unlocked_skill(frontier_tier).min(N_SKILLS);
        let mut weights = [0.0f32; N_SKILLS];
        let mut total = 0.0f32;
        for s in 0..n_active {
            let acc = self.skill_ema_acc[s];
            let mut w = if acc > 0.90 {
                0.35
            } else if acc >= 0.15 {
                1.60 - (acc - 0.45).abs() * 1.1
            } else {
                1.00
            };
            // T1 100%-Mastery Guard: whenever T1 is not yet 100% (百发百对), keep strong T1 drill!
            if s <= 1 && t1_acc < 0.99 {
                w *= 1.85;
            }
            // In Tier 2, focus strongly on T2 (skills 2,3) while steadily building T3 (skill 4)!
            if frontier_tier == 2 {
                if s == 2 {
                    w *= 1.80; // core T2 parentheses & sum-of-products
                } else if s == 4 {
                    w *= 0.85; // steady T3 algebra/mod/gcd/deriv build-out!
                }
            } else if frontier_tier >= 3 && s == 4 {
                w *= 2.00; // heavy T3 mastery once unlocked!
            }
            weights[s] = w.max(0.15);
            total += weights[s];
        }
        let mut r = ((rng.next_u64() & 0xFFFF) as f32 / 65536.0) * total;
        for s in 0..n_active {
            if r <= weights[s] {
                return s;
            }
            r -= weights[s];
        }
        n_active.saturating_sub(1)
    }

    pub fn sample_task(&self, frontier_tier: u8, t1_acc: f32, rng: &mut Rng) -> (usize, AzrTask) {
        let skill = self.pick_goldilocks_skill(frontier_tier, t1_acc, rng);
        (skill, synthesize_sandbox_task(skill, rng))
    }
}
