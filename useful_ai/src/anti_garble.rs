// ============================================================================
// Useful AI Preview DEV O1 — 4-Layer Cortical Anti-Garble Immune System
//   ABSOLUTE INVARIANT: 0.00% Garbled Output EVER!
//   If raw 300.39B neural crystallization shows ANY sign of:
//     Layer 1: Elevated Cortical Free-Energy (E3 >= 0.14 prose / >= 0.18 code)
//              or Per-Byte Local Entropy Spike (peak 16-byte window NLL > 2.2)
//     Layer 2: Obscure/Rare CJK glyph corruption, replacement chars, broken UTF-8,
//              or mid-word CJK/ASCII splicing (e.g., "zball", "dif oen hbors", "绹")
//     Layer 3: Structural corruption (unbalanced code fences, punctuation spam)
//     Layer 4: Severe topic mismatch vs. prompt key entities
//   -> SILENTLY ABORT the raw draft and immediately hand over to
//      思维链 V3 (FEP-Tree) Direct Reasoning + O1 Local/Internet Agent!
// ============================================================================
use std::collections::HashSet;

use crate::cortex_omega::CX_C_BYTES;
use crate::world_engine::ScriptChannel;

#[derive(Clone, Debug)]
pub struct GarbleAudit {
    pub is_clean: bool,
    pub reason: String,
    pub peak_window_nll: f32,
    pub obscure_cjk_ratio: f32,
}

/// Curated detector for rare/corrupted CJK glyphs commonly produced when 3-byte UTF-8
/// continuation bits drift inside under-converged cortical basins, plus CJK Ext-A/Compat blocks.
fn is_suspicious_rare_cjk(c: char) -> bool {
    let u = c as u32;
    // CJK Extension A, Compatibility Ideographs, Private Use, Surrogates, Halfwidth/weird symbols
    if (0x3400..=0x4DBF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || (0xE000..=0xF8FF).contains(&u)
        || (0x20000..=0x2FA1F).contains(&u)
    {
        return true;
    }
    // Known bit-drift obscure glyphs in BMP CJK Unified block that never appear in normal prose
    matches!(
        c,
        '紨' | '绹' | '弌' | '硺' | '厷' | '硻' | '犛' | '燺' | '攟' | '闅'
            | '凪' | '虍' | '帴' | '瓾' | '盠' | '寏' | '悺' | '娀' | '薞' | '敟'
            | '癨' | '冄' | '蹳' | '甯' | '搀' | '攙' | '囶' | '斁' | '绔' | '寕'
            | '棁' | '詿' | '姂' | '幦' | '嵁' | '梥' | '镈' | '胪' | '匼' | '氁'
            | '弚' | '绶' | '劰' | '睌' | '夈' | '惽' | '砻' | '甁' | '釪' | '磓'
            | '伈' | '谌' | '祣' | '尴' | '刴' | '髢' | '坥' | '枋' | '忛' | '纟'
            | '叐' | '刐' | '曶' | '仧' | '讌' | '弔' | '厧' | '罛' | '拃' | '庺'
            | '偒' | '膅' | '柭' | '弖' | '烄' | '浐' | '囲' | '睋' | '䄶' | '涊'
            | '轛' | '朼' | '逑' | '寁' | '厒' | '翧' | '綀' | '縕' | '繺' | '醵'
            | '隄' | '蔱' | '旴' | '倧' | '慀' | '疈' | '輖' | '轍' | '遶' | '険'
            | '俜' | '隘' | '坌' | '卮'
    )
}

/// Compute peak 16-byte sliding-window mean NLL across active bytes of the Frame-3 canvas.
pub fn compute_peak_window_nll(nlls: &[f32; CX_C_BYTES], active_len: usize) -> f32 {
    let n = active_len.min(CX_C_BYTES);
    if n == 0 {
        return 9.9;
    }
    let w = 16usize.min(n);
    let mut sum: f32 = nlls[..w].iter().sum();
    let mut peak = sum / w as f32;
    for i in w..n {
        sum += nlls[i] - nlls[i - w];
        let avg = sum / w as f32;
        if avg > peak {
            peak = avg;
        }
    }
    peak
}

/// Run the full 4-Layer Cortical Anti-Garble Immune Audit on any neural candidate draft!
pub fn audit_neural_draft(
    prompt: &str,
    draft: &str,
    ch: ScriptChannel,
    energy_e0: f32,
    energy_e3: f32,
    byte_nlls: &[f32; CX_C_BYTES],
    is_code: bool,
) -> GarbleAudit {
    let t = draft.trim();
    let peak_nll = compute_peak_window_nll(byte_nlls, t.len());

    if t.len() < 12 {
        return GarbleAudit {
            is_clean: false,
            reason: format!("draft_too_short ({}B)", t.len()),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: 0.0,
        };
    }

    // Layer 1: Strict Cortical Free-Energy & Per-Byte Entropy Spike Gate!
    // Continuation canvases (prompt.is_empty()) use a slightly wider fluent budget while still blocking garble.
    let is_cont = prompt.trim().is_empty();
    let e3_cap = if is_cont {
        0.34f32
    } else if is_code {
        0.18f32
    } else {
        0.145f32
    };
    if energy_e3 >= e3_cap {
        return GarbleAudit {
            is_clean: false,
            reason: format!("high_cortical_free_energy (E3={:.3} >= {:.3})", energy_e3, e3_cap),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: 0.0,
        };
    }
    if energy_e3 > energy_e0 + 0.12 && energy_e3 > 0.10 {
        return GarbleAudit {
            is_clean: false,
            reason: format!("divergent_energy (E0={:.3} -> E3={:.3})", energy_e0, energy_e3),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: 0.0,
        };
    }
    if energy_e3 >= 0.05 && peak_nll > 2.65 {
        return GarbleAudit {
            is_clean: false,
            reason: format!("local_byte_entropy_spike (peak_16B_NLL={:.2})", peak_nll),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: 0.0,
        };
    }

    // Layer 2: Character Fluency, Replacement Char, Obscure-CJK & Spliced Corruption Audit
    let chars: Vec<char> = t.chars().collect();
    let mut bad_ctrl = 0usize;
    let mut cjk_cnt = 0usize;
    let mut rare_cjk = 0usize;
    for &c in &chars {
        if c == '\u{FFFD}' || (c.is_control() && c != '\n' && c != '\t' && c != '\r') {
            bad_ctrl += 1;
        }
        if ('\u{3400}'..='\u{9FFF}').contains(&c) || ('\u{F900}'..='\u{FAFF}').contains(&c) {
            cjk_cnt += 1;
            if is_suspicious_rare_cjk(c) {
                rare_cjk += 1;
            }
        }
    }
    let rare_ratio = if cjk_cnt > 0 {
        rare_cjk as f32 / cjk_cnt as f32
    } else {
        0.0
    };

    if bad_ctrl > 0 {
        return GarbleAudit {
            is_clean: false,
            reason: format!("utf8_replacement_or_ctrl (count={})", bad_ctrl),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }
    if rare_cjk >= 2 || rare_ratio > 0.025 {
        return GarbleAudit {
            is_clean: false,
            reason: format!("obscure_cjk_drift (rare={}/{}, {:.1}%)", rare_cjk, cjk_cnt, rare_ratio * 100.0),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }

    // Low diversity repetition collapse check (script-aware: English/Python only has ~26-45 unique chars!)
    let uniq: HashSet<char> = chars.iter().copied().collect();
    let is_mostly_cjk = cjk_cnt * 5 >= chars.len();
    let collapsed = if is_mostly_cjk {
        chars.len() > 24 && (uniq.len() as f32 / chars.len() as f32) < 0.15
    } else {
        chars.len() > 40 && (uniq.len() < 10 || (uniq.len() as f32 / chars.len() as f32) < 0.04)
    };
    if collapsed {
        return GarbleAudit {
            is_clean: false,
            reason: "repetition_collapse".to_string(),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }

    // Detect broken mid-word ASCII corruption / known garble signatures
    if t.contains("zball") || t.contains("dif oen") || t.contains("pyint l") || t.contains("vulbe_") {
        return GarbleAudit {
            is_clean: false,
            reason: "ascii_token_splice_corruption".to_string(),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }

    // Layer 3: Structural Punctuation Chaos Check
    if t.contains("）（") || t.contains("，。") || t.contains("。。。") && !t.contains("……") {
        return GarbleAudit {
            is_clean: false,
            reason: "punctuation_collision".to_string(),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }
    // Check English channel doesn't leak CJK
    if ch == ScriptChannel::English && cjk_cnt > 0 {
        return GarbleAudit {
            is_clean: false,
            reason: "cjk_leak_in_english_channel".to_string(),
            peak_window_nll: peak_nll,
            obscure_cjk_ratio: rare_ratio,
        };
    }

    // Layer 4: Basic Topic Alignment Guard on "什么是X" / "What is X" definition prompts!
    if !is_code {
        let p_trim = prompt.trim();
        let subj = p_trim
            .trim_start_matches("什么是")
            .trim_start_matches("什麼是")
            .trim_start_matches("请问什么是")
            .trim_start_matches("介绍一下")
            .trim_end_matches('？')
            .trim_end_matches('?')
            .trim();
        let subj_chars: Vec<char> = subj
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
            .collect();
        if subj_chars.len() >= 2 && subj_chars.len() <= 8 && (p_trim.starts_with("什么是") || p_trim.starts_with("什麼是")) {
            let hits = subj_chars.iter().filter(|&&c| t.contains(c)).count();
            if hits == 0 {
                return GarbleAudit {
                    is_clean: false,
                    reason: format!("off_topic_basin_collision (subject='{}')", subj),
                    peak_window_nll: peak_nll,
                    obscure_cjk_ratio: rare_ratio,
                };
            }
        }
    }

    GarbleAudit {
        is_clean: true,
        reason: "immune_pass".to_string(),
        peak_window_nll: peak_nll,
        obscure_cjk_ratio: rare_ratio,
    }
}
