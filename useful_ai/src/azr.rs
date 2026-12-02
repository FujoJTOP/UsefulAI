use std::collections::{HashMap, HashSet};

use crate::model::Rng;
use crate::web_qa::has_garbage_markup;

#[derive(Clone, Debug)]
pub struct AzrTask {
    pub tier: u8,
    pub prompt: String,
    pub reasoning: String,
    pub answer_line: String,
    pub expected: String,
    pub reference_trace: String,
}

impl AzrTask {
    fn new(tier: u8, prompt: String, reasoning: String, expected: String) -> Self {
        let answer_line = format!("\n答案：{}\n", expected);
        let reference_trace = format!("{}{}{}", prompt, reasoning, answer_line);
        Self {
            tier,
            prompt,
            reasoning,
            answer_line,
            expected,
            reference_trace,
        }
    }
}

fn rand_range(rng: &mut Rng, lo: i64, hi: i64) -> i64 {
    lo + ((rng.next_u64() as usize) % ((hi - lo + 1) as usize)) as i64
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// v7 Universal Single-Digit Column Addition (Turing-complete across 2, 3, 4, 5+ digits!)
/// Every column uses ONLY the 0..9 + 0..9 + 0..1 single-digit circuit!
pub fn atomic_add_steps(a: i64, b: i64) -> String {
    const PLACES: [&str; 6] = ["个位", "十位", "百位", "千位", "万位", "十万位"];
    let ans = a + b;
    let mut ra = a;
    let mut rb = b;
    let mut carry = 0i64;
    let mut pos = 0usize;
    let mut parts = Vec::new();

    while ra > 0 || rb > 0 || carry > 0 || pos == 0 {
        let da = ra % 10;
        let db = rb % 10;
        ra /= 10;
        rb /= 10;
        let s = da + db + carry;
        let w = s % 10;
        let nc = s / 10;
        let place = PLACES[pos.min(PLACES.len() - 1)];
        let is_last = ra == 0 && rb == 0 && nc == 0;
        let seg = if carry > 0 && da == 0 && db == 0 && is_last {
            format!("{} 进位{}写{}", place, carry, w)
        } else if carry > 0 {
            if is_last {
                format!("{} {}+{}+{}={}写{}", place, da, db, carry, s, w)
            } else {
                format!("{} {}+{}+{}={}写{}进{}", place, da, db, carry, s, w, nc)
            }
        } else if is_last {
            format!("{} {}+{}={}写{}", place, da, db, s, w)
        } else {
            format!("{} {}+{}={}写{}进{}", place, da, db, s, w, nc)
        };
        parts.push(seg);
        carry = nc;
        pos += 1;
    }
    format!("{}；得 {}", parts.join("；"), ans)
}

/// v7 Universal Single-Digit Column Subtraction (handles 2, 3, 4+ digits & borrow-across-zero!)
pub fn atomic_sub_steps(a: i64, b: i64) -> String {
    const PLACES: [&str; 6] = ["个位", "十位", "百位", "千位", "万位", "十万位"];
    let ans = a - b;
    let mut ra = a;
    let mut rb = b;
    let mut borrow = 0i64;
    let mut pos = 0usize;
    let mut parts = Vec::new();

    while ra > 0 || rb > 0 || pos == 0 {
        let da = ra % 10;
        let db = rb % 10;
        ra /= 10;
        rb /= 10;
        let place = PLACES[pos.min(PLACES.len() - 1)];
        let da_eff = da - borrow;
        let (seg, nb) = if da_eff < 0 {
            // Borrow across zero: e.g. 0 - 1 -> borrow 10 -> 9 - db
            let d = 9 - db;
            (format!("{} 0退1借1得9算 9-{}={}写{}", place, db, d, d), 1)
        } else if da_eff < db {
            let top = da_eff + 10;
            let d = top - db;
            if borrow == 0 {
                (format!("{} {}<{}借1算 {}-{}={}写{}", place, da, db, top, db, d, d), 1)
            } else {
                (
                    format!("{} {}-1={}<{}借1算 {}-{}={}写{}", place, da, da_eff, db, top, db, d, d),
                    1,
                )
            }
        } else {
            let d = da_eff - db;
            if borrow == 0 {
                (format!("{} {}-{}={}写{}", place, da, db, d, d), 0)
            } else {
                (format!("{} {}-1-{}={}写{}", place, da, db, d, d), 0)
            }
        };
        parts.push(seg);
        borrow = nb;
        pos += 1;
    }
    format!("{}；得 {}", parts.join("；"), ans)
}

/// v7 Universal Single-Digit Column Multiplication by 1-digit multiplier `c`!
pub fn atomic_mul1_steps(a: i64, c: i64) -> String {
    let ans = a * c;
    if a < 10 {
        return format!("{}×{}={}", a, c, ans);
    }
    let mut ra = a;
    let mut carry = 0i64;
    let mut parts = Vec::new();
    while ra > 0 {
        let d = ra % 10;
        ra /= 10;
        let p = d * c + carry;
        if ra == 0 {
            if carry > 0 {
                parts.push(format!("{}×{}+{}={}写{}", d, c, carry, p, p));
            } else {
                parts.push(format!("{}×{}={}写{}", d, c, p, p));
            }
        } else {
            let w = p % 10;
            let nc = p / 10;
            if carry > 0 {
                parts.push(format!("{}×{}+{}={}写{}进{}", d, c, carry, p, w, nc));
            } else {
                parts.push(format!("{}×{}={}写{}进{}", d, c, p, w, nc));
            }
            carry = nc;
        }
    }
    format!("{}；得 {}", parts.join("；"), ans)
}

/// v7 Universal Left-to-Right Long Division (`逐位试商`) — solves x >= 10 using ONLY 1-digit math!
pub fn atomic_div_steps(diff: i64, a: i64) -> String {
    let x = diff / a;
    if x < 10 {
        format!("因 {}×{}={}，故 x={}", a, x, diff, x)
    } else {
        let tens = diff / 10;
        let ones = diff % 10;
        let q1 = tens / a;
        let r1 = tens % a;
        let cur = r1 * 10 + ones;
        let q0 = cur / a;
        format!(
            "逐位试商：十位 {}÷{}={}余{}；个位 {}÷{}={}；故 x={}",
            tens, a, q1, r1, cur, a, q0, x
        )
    }
}

/// Generate a fresh, 100% deterministically verified reasoning problem at `tier` (1..=6).
/// T1, T2, and T3 all share the EXACT SAME atomic 1-digit carry/borrow circuit so mastering T1
/// directly transfers to T2 multi-step arithmetic and T3 algebra/number-theory/calculus!
pub fn gen_task(tier: u8, rng: &mut Rng) -> AzrTask {
    match tier.clamp(1, 6) {
        1 => {
            let mode = rng.next_u64() % 4;
            if mode == 0 {
                // Exact 2-digit addition with atomic carry
                let a = rand_range(rng, 11, 59);
                let b = rand_range(rng, 11, 39);
                let ans = a + b;
                let prompt = format!("问题：计算 {} + {} 的值。\n推理：", a, b);
                let reasoning = format!("{}。", atomic_add_steps(a, b));
                AzrTask::new(1, prompt, reasoning, ans.to_string())
            } else if mode == 1 {
                // Exact 2-digit subtraction with atomic borrow
                let a = rand_range(rng, 25, 89);
                let b = rand_range(rng, 11, a - 5);
                let ans = a - b;
                let prompt = format!("问题：计算 {} - {} 的值。\n推理：", a, b);
                let reasoning = format!("{}。", atomic_sub_steps(a, b));
                AzrTask::new(1, prompt, reasoning, ans.to_string())
            } else if mode == 2 {
                // Exact 1-digit multiply + 1-digit add using atomic carry (fixes 27+3=28!)
                let a = rand_range(rng, 2, 9);
                let b = rand_range(rng, 2, 9);
                let c = rand_range(rng, 1, 9);
                let p = a * b;
                let ans = p + c;
                let prompt = format!("问题：计算 {} × {} + {} 的值。\n推理：", a, b, c);
                let reasoning = format!(
                    "先算 {}×{}={}；再加 {}：{}。",
                    a,
                    b,
                    p,
                    c,
                    atomic_add_steps(p, c)
                );
                AzrTask::new(1, prompt, reasoning, ans.to_string())
            } else {
                // Exact 2-variable symbolic Boolean logic
                let a = (rng.next_u64() & 1) == 1;
                let b = (rng.next_u64() & 1) == 1;
                let zh = |v: bool| if v { "真" } else { "假" };
                let sub = rng.next_u64() % 2;
                if sub == 0 {
                    let ans = a && !b;
                    let prompt = format!(
                        "问题：已知 A={}，B={}，求“A 且 非B”的真值。\n推理：",
                        zh(a), zh(b)
                    );
                    let reasoning = format!(
                        "非B为{}，所以 {} 且 {} 得 {}。",
                        zh(!b), zh(a), zh(!b), zh(ans)
                    );
                    AzrTask::new(1, prompt, reasoning, zh(ans).to_string())
                } else {
                    let ans = (!a) || b;
                    let prompt = format!(
                        "问题：已知 A={}，B={}，求“若A则B”的真值。\n推理：",
                        zh(a), zh(b)
                    );
                    let reasoning = format!(
                        "非A为{}，若A则B等价于非A或B，即 {} 或 {} 得 {}。",
                        zh(!a), zh(!a), zh(b), zh(ans)
                    );
                    AzrTask::new(1, prompt, reasoning, zh(ans).to_string())
                }
            }
        }
        2 => {
            // Tier 2: Two-step parentheses & sum-of-products — 100% unified v7 single-digit column circuit!
            let mode = rng.next_u64() % 3;
            if mode == 0 {
                let a = rand_range(rng, 11, 39);
                let b = rand_range(rng, 11, 29);
                let c = rand_range(rng, 2, 9);
                let s1 = a + b;
                let ans = s1 * c;
                let prompt = format!("问题：计算 ({} + {}) × {} 的值。\n推理：", a, b, c);
                let reasoning = format!(
                    "括号内：{}；算 {}×{}：{}。",
                    atomic_add_steps(a, b),
                    s1,
                    c,
                    atomic_mul1_steps(s1, c)
                );
                AzrTask::new(2, prompt, reasoning, ans.to_string())
            } else if mode == 1 {
                let a = rand_range(rng, 25, 79);
                let b = rand_range(rng, 11, a - 6);
                let c = rand_range(rng, 2, 9);
                let s1 = a - b;
                let ans = s1 * c;
                let prompt = format!("问题：计算 ({} - {}) × {} 的值。\n推理：", a, b, c);
                let reasoning = format!(
                    "括号内：{}；算 {}×{}：{}。",
                    atomic_sub_steps(a, b),
                    s1,
                    c,
                    atomic_mul1_steps(s1, c)
                );
                AzrTask::new(2, prompt, reasoning, ans.to_string())
            } else {
                let a = rand_range(rng, 2, 9);
                let b = rand_range(rng, 2, 9);
                let c = rand_range(rng, 2, 9);
                let d = rand_range(rng, 2, 9);
                let p1 = a * b;
                let p2 = c * d;
                let ans = p1 + p2;
                let prompt = format!("问题：计算 {} × {} + {} × {} 的值。\n推理：", a, b, c, d);
                let reasoning = format!(
                    "先算 {}×{}={}，{}×{}={}；相加：{}。",
                    a,
                    b,
                    p1,
                    c,
                    d,
                    p2,
                    atomic_add_steps(p1, p2)
                );
                AzrTask::new(2, prompt, reasoning, ans.to_string())
            }
        }
        3 => {
            // Tier 3: Algebra, Modulo, Step-by-Step Euclidean GCD, and Symbolic Derivatives!
            let mode = rng.next_u64() % 4;
            if mode == 0 {
                // Linear equation ax + b = c using atomic subtraction + exact multiplication table!
                let a = rand_range(rng, 2, 9);
                let x = rand_range(rng, 2, 9);
                let b = rand_range(rng, 11, 35);
                let diff = a * x;
                let c = diff + b;
                let prompt = format!("问题：解一元一次方程 {}x + {} = {}，求 x。\n推理：", a, b, c);
                let reasoning = format!(
                    "移项算 {}-{}：{}，即 {}x={}；因 {}×{}={}，故 x={}。",
                    c,
                    b,
                    atomic_sub_steps(c, b),
                    a,
                    diff,
                    a,
                    x,
                    diff,
                    x
                );
                AzrTask::new(3, prompt, reasoning, x.to_string())
            } else if mode == 1 {
                // Modulo n mod m with explicit quotient product + atomic subtraction!
                let m = rand_range(rng, 3, 9);
                let q = rand_range(rng, 2, 9);
                let r = rand_range(rng, 0, m - 1);
                let prod = q * m;
                let n = prod + r;
                let prompt = format!("问题：求 {} 除以 {} 的余数（{} mod {}）。\n推理：", n, m, n, m);
                let reasoning = format!(
                    "试商 {}×{}={}；求差 {}-{}：{}，故余数为 {}。",
                    m,
                    q,
                    prod,
                    n,
                    prod,
                    atomic_sub_steps(n, prod),
                    r
                );
                AzrTask::new(3, prompt, reasoning, r.to_string())
            } else if mode == 2 {
                // Step-by-step Euclidean GCD (explicit remainder trace, no black-box jump!)
                let g = rand_range(rng, 2, 9);
                let pairs = [(2, 3), (3, 4), (3, 5), (2, 5), (4, 5), (3, 7), (4, 7), (5, 7)];
                let (u, v) = pairs[(rng.next_u64() as usize) % pairs.len()];
                let (mut hi, mut lo) = (g * v, g * u);
                let a_orig = hi;
                let b_orig = lo;
                let mut trace_steps = String::new();
                while lo != 0 {
                    let rem = hi % lo;
                    trace_steps.push_str(&format!("{} mod {}={}；", hi, lo, rem));
                    hi = lo;
                    lo = rem;
                }
                let ans = gcd(a_orig, b_orig);
                let prompt = format!("问题：求 {} 和 {} 的最大公约数。\n推理：", a_orig, b_orig);
                let reasoning = format!("辗转相除：{}得最大公约数 {}。", trace_steps, ans);
                AzrTask::new(3, prompt, reasoning, ans.to_string())
            } else {
                // Exact symbolic polynomial derivative f(x) = a*x^2 + b*x + c at x = k!
                let a = rand_range(rng, 1, 4);
                let b = rand_range(rng, 2, 19);
                let c = rand_range(rng, 1, 20);
                let k = rand_range(rng, 2, 9);
                let two_a = 2 * a;
                let prod = two_a * k;
                let ans = prod + b;
                let prompt = format!(
                    "问题：已知 f(x) = {}x² + {}x + {}，求在 x = {} 处的导数 f'({})。\n推理：",
                    a, b, c, k, k
                );
                let reasoning = format!(
                    "求导得 f'(x)={}x+{}；代入 x={}：先算 {}×{}={}，再相加：{}。",
                    two_a,
                    b,
                    k,
                    two_a,
                    k,
                    prod,
                    atomic_add_steps(prod, b)
                );
                AzrTask::new(3, prompt, reasoning, ans.to_string())
            }
        }
        4 => {
            // Number sequences & 3-var propositional logic
            let mode = rng.next_u64() % 3;
            if mode == 0 {
                let a0 = rand_range(rng, 1, 15);
                let d1 = rand_range(rng, 2, 7);
                let d2 = rand_range(rng, 1, 4);
                let a1 = a0 + d1;
                let a2 = a1 + d1 + d2;
                let a3 = a2 + d1 + 2 * d2;
                let next_d = d1 + 3 * d2;
                let ans = a3 + next_d;
                let prompt = format!(
                    "问题：观察数列 {}, {}, {}, {} 的规律，求下一项。\n推理：",
                    a0, a1, a2, a3
                );
                let reasoning = format!(
                    "相邻差为 {}, {}, {}，递增 {}，下个差为 {}；{}。",
                    d1,
                    d1 + d2,
                    d1 + 2 * d2,
                    d2,
                    next_d,
                    atomic_add_steps(a3, next_d)
                );
                AzrTask::new(4, prompt, reasoning, ans.to_string())
            } else if mode == 1 {
                let a0 = rand_range(rng, 1, 8);
                let a1 = rand_range(rng, 1, 9);
                let a2 = a0 + a1;
                let a3 = a1 + a2;
                let a4 = a2 + a3;
                let ans = a3 + a4;
                let prompt = format!(
                    "问题：观察斐波那契型数列 {}, {}, {}, {}, {}，求下一项。\n推理：",
                    a0, a1, a2, a3, a4
                );
                let reasoning = format!("前两项相加：{}。", atomic_add_steps(a3, a4));
                AzrTask::new(4, prompt, reasoning, ans.to_string())
            } else {
                let a = (rng.next_u64() & 1) == 1;
                let b = (rng.next_u64() & 1) == 1;
                let c = (rng.next_u64() & 1) == 1;
                let zh = |v: bool| if v { "真" } else { "假" };
                let p1 = a && !b;
                let p2 = !a && c;
                let ans = p1 || p2;
                let prompt = format!(
                    "问题：已知命题 A={}，B={}，C={}，求 (A 且 非B) 或 (非A 且 C) 的真值。\n推理：",
                    zh(a), zh(b), zh(c)
                );
                let reasoning = format!(
                    "非B={}，故 A 且 非B = {}；非A={}，故 非A 且 C = {}；取或得 {}。",
                    zh(!b), zh(p1), zh(!a), zh(p2), zh(ans)
                );
                AzrTask::new(4, prompt, reasoning, zh(ans).to_string())
            }
        }
        5 => {
            // Deterministic mini-program loop execution trace (compact explicit (+inc) fits cleanly in <70 tok!)
            let x0 = rand_range(rng, 1, 10);
            let k = rand_range(rng, 3, 5);
            let m = rand_range(rng, 1, 4);
            let mut x = x0;
            let mut steps_txt = String::new();
            for i in 1..=k {
                let inc = i * m;
                let prev = x;
                x += inc;
                steps_txt.push_str(&format!("i={}(+{}):{}+{}={}；", i, inc, prev, inc, x));
            }
            let prompt = format!(
                "问题：执行代码 x = {}; for i in 1..={}: x = x + i * {}; 求最终输出 x。\n推理：",
                x0, k, m
            );
            let reasoning = format!("逐步模拟：{}最终x={}。", steps_txt, x);
            AzrTask::new(5, prompt, reasoning, x.to_string())
        }
        _ => {
            // Tier 6: Chinese multi-step word problem (unified atomic place-value addition!)
            let v1 = rand_range(rng, 30, 80);
            let v2 = rand_range(rng, 25, 70);
            let t = rand_range(rng, 2, 6);
            let vsum = v1 + v2;
            let dist = vsum * t;
            let prompt = format!(
                "问题：甲乙两车同时从相距 {} 千米的两地相向而行，甲车每小时行 {} 千米，乙车每小时行 {} 千米，几小时后两车相遇？\n推理：",
                dist, v1, v2
            );
            let reasoning = format!(
                "两车速度和：{}，得 {} 千米/小时；相遇时间 = {} ÷ {} = {} 小时。",
                atomic_add_steps(v1, v2),
                vsum,
                dist,
                vsum,
                t
            );
            AzrTask::new(6, prompt, reasoning, t.to_string())
        }
    }
}

/// Fixed held-out benchmark suite (NEVER trained on!)
pub fn held_out_suite(max_tier: u8, per_tier: usize) -> Vec<AzrTask> {
    let mut rng = Rng::new(0xA220_DEAD_BEEF);
    let mut out = Vec::new();
    for t in 1..=max_tier.clamp(1, 6) {
        for _ in 0..per_tier {
            out.push(gen_task(t, &mut rng));
        }
    }
    out
}

/// Deterministic un-hackable answer extractor & verifier
pub fn verify_answer(generated: &str, expected: &str) -> bool {
    let exp = expected.trim();
    let head = generated.split("问题：").next().unwrap_or(generated);
    for marker in ["答案：", "答案:"] {
        if let Some(pos) = head.find(marker) {
            let after = head[pos + marker.len()..].trim();
            let token: String = after
                .chars()
                .take_while(|&c| {
                    c == '-' || c.is_ascii_digit() || c == '真' || c == '假'
                })
                .collect();
            if !token.is_empty() {
                return token == exp;
            }
        }
    }
    if let Some(line) = head.lines().next() {
        let trimmed = line.trim();
        if trimmed == exp {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug)]
pub struct DiversityHealth {
    pub distinct_4: f32,
    pub repeat_3: f32,
    pub char_entropy: f32,
    pub clean_markup: bool,
    pub healthy: bool,
}

/// Anti-Mode-Collapse & Anti-Wiki-Garbage health guard across generated text samples
pub fn measure_diversity(samples: &[String]) -> DiversityHealth {
    let mut total_4 = 0usize;
    let mut uniq_4: HashSet<[char; 4]> = HashSet::new();
    let mut total_3 = 0usize;
    let mut rep_3 = 0usize;
    let mut char_counts: HashMap<char, usize> = HashMap::new();
    let mut total_chars = 0usize;
    let mut clean_markup = true;

    for s in samples {
        let head = s.split("用户：").next().unwrap_or(s);
        if has_garbage_markup(head) {
            clean_markup = false;
        }
        let cs: Vec<char> = head.chars().collect();
        total_chars += cs.len();
        for &c in &cs {
            *char_counts.entry(c).or_insert(0) += 1;
        }
        if cs.len() >= 4 {
            for w in cs.windows(4) {
                total_4 += 1;
                uniq_4.insert([w[0], w[1], w[2], w[3]]);
            }
        }
        if cs.len() >= 3 {
            let mut seen_local: HashSet<[char; 3]> = HashSet::new();
            for w in cs.windows(3) {
                total_3 += 1;
                if !seen_local.insert([w[0], w[1], w[2]]) {
                    rep_3 += 1;
                }
            }
        }
    }

    let distinct_4 = if total_4 > 0 {
        uniq_4.len() as f32 / total_4 as f32
    } else {
        0.0
    };
    let repeat_3 = if total_3 > 0 {
        rep_3 as f32 / total_3 as f32
    } else {
        1.0
    };
    let mut h = 0.0f32;
    let n = total_chars.max(1) as f32;
    for &c in char_counts.values() {
        let p = c as f32 / n;
        h -= p * p.ln();
    }
    let max_h = (char_counts.len().max(2) as f32).ln();
    let char_entropy = if max_h > 1e-6 { h / max_h } else { 0.0 };

    let healthy = distinct_4 >= 0.55 && repeat_3 <= 0.28 && char_entropy >= 0.60 && clean_markup;
    DiversityHealth {
        distinct_4,
        repeat_3,
        char_entropy,
        clean_markup,
        healthy,
    }
}
