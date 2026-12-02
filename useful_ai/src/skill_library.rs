use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Engine #4: DreamCoder-Style Wake-Sleep Recursive Skill & Theorem Library!
/// Dynamically abstracts recurring winning reasoning skeletons from MCTS/Sandbox traces
/// into reusable high-level cognitive macros that compound across generations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearnedMacro {
    pub id: String,
    pub domain: String,
    pub skeleton: String,
    pub rule_summary: String,
    pub discovered_cycle: u32,
    pub verified_uses: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkillLibrary {
    pub macros: Vec<LearnedMacro>,
    /// Counts how many distinct winning trajectories exhibited each abstract skeleton before promotion
    pub candidate_skeletons: HashMap<String, (u32, String, String)>, // skeleton -> (hits, domain, sample)
    pub total_discovered: u32,
    pub total_macro_reuses: u64,
}

impl Default for SkillLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillLibrary {
    pub fn new() -> Self {
        let base_macros = vec![
            LearnedMacro {
                id: "THM_01_CARRY".into(),
                domain: "算术进借位".into(),
                skeleton: "个位 N+N=N进N剩N，十位 N+N+N=N，得 N".into(),
                rule_summary: "两位数加减拆分为个位进借位与十位合并，消除跨位心算误差".into(),
                discovered_cycle: 0,
                verified_uses: 1,
            },
            LearnedMacro {
                id: "THM_02_DISTRIB".into(),
                domain: "分配律拆乘".into(),
                skeleton: "拆分 N×N=N，N×N=N；合并".into(),
                rule_summary: "将多位数乘法按位值拆为整十数与个位数分别相乘后再按位相加".into(),
                discovered_cycle: 0,
                verified_uses: 1,
            },
            LearnedMacro {
                id: "THM_03_EUCLID".into(),
                domain: "欧几里得降阶".into(),
                skeleton: "辗转相除：N mod N=N；N mod N=N".into(),
                rule_summary: "用 gcd(a,b)=gcd(b, a mod b) 迭代降阶直至余数为 0".into(),
                discovered_cycle: 0,
                verified_uses: 1,
            },
            LearnedMacro {
                id: "THM_04_INVERSE_EQ".into(),
                domain: "移项逆运算".into(),
                skeleton: "移项算 N-N；因 N×N=N，故 x=N".into(),
                rule_summary: "解 ax+b=c 先移项做原子减法 c-b，再通过乘法逆运算检验 x".into(),
                discovered_cycle: 0,
                verified_uses: 1,
            },
        ];
        Self {
            macros: base_macros,
            candidate_skeletons: HashMap::new(),
            total_discovered: 0,
            total_macro_reuses: 0,
        }
    }

    /// Abstract concrete numbers in a winning reasoning trace into canonical variable skeleton `N`
    pub fn abstract_skeleton(reasoning: &str) -> String {
        let head = reasoning
            .split("答案：")
            .next()
            .unwrap_or(reasoning)
            .split("问题：")
            .next()
            .unwrap_or(reasoning)
            .split("用户：")
            .next()
            .unwrap_or(reasoning)
            .split("助手：")
            .next()
            .unwrap_or(reasoning)
            .trim();
        let mut out = String::with_capacity(head.len());
        let mut in_num = false;
        for c in head.chars() {
            if c.is_ascii_digit() {
                if !in_num {
                    out.push('N');
                    in_num = true;
                }
            } else {
                in_num = false;
                if !c.is_whitespace() {
                    out.push(c);
                }
            }
        }
        // Keep canonical prefix up to 48 chars so structurally identical traces cluster cleanly
        out.chars().take(48).collect()
    }

    /// Infer the cognitive domain tag of a reasoning problem
    pub fn classify_domain(prompt: &str) -> &'static str {
        if prompt.contains("方程") || prompt.contains("求 x") {
            "代数方程"
        } else if prompt.contains("导数") || prompt.contains("f'(") {
            "符号微积分"
        } else if prompt.contains("最大公约数") || prompt.contains("mod") || prompt.contains("余数") {
            "数论同余"
        } else if prompt.contains("数列") || prompt.contains("斐波那契") {
            "递推数列"
        } else if prompt.contains("命题") || prompt.contains("真值") {
            "形式逻辑"
        } else if prompt.contains("for i") || prompt.contains("执行代码") {
            "程序状态模拟"
        } else if prompt.contains("实验数据") || prompt.contains("猜想") || prompt.contains("公式") {
            "科学规律发现"
        } else if prompt.contains("相向而行") || prompt.contains("千米") {
            "物理应用题"
        } else if prompt.contains("(") || prompt.contains("×") {
            "复合位值运算"
        } else {
            "基础算术"
        }
    }

    /// Wake/Sleep Abstraction: observe a verified winning trajectory (from MCTS, Red-Blue, or Sci-Discovery).
    /// When an unseen abstract reasoning skeleton succeeds >= 2 times, formally promote it into a
    /// named persistent Theorem/Macro in the compounding Skill Library!
    pub fn observe_winning_trace(
        &mut self,
        cycle: u32,
        prompt: &str,
        winning_trace: &str,
    ) -> Option<String> {
        let skel = Self::abstract_skeleton(winning_trace);
        if skel.chars().count() < 10 {
            return None;
        }
        // If matches an existing macro, increment its verified reuse count
        for m in &mut self.macros {
            if m.skeleton == skel || skel.contains(&m.skeleton) || m.skeleton.contains(&skel) {
                m.verified_uses += 1;
                self.total_macro_reuses += 1;
                return None;
            }
        }
        let domain = Self::classify_domain(prompt).to_string();
        let clean_sample: String = winning_trace
            .split("用户：")
            .next()
            .unwrap_or(winning_trace)
            .split("问题：")
            .next()
            .unwrap_or(winning_trace)
            .trim()
            .replace('\n', " ")
            .chars()
            .take(72)
            .collect();
        let entry = self
            .candidate_skeletons
            .entry(skel.clone())
            .or_insert_with(|| (0, domain.clone(), clean_sample));
        entry.0 += 1;

        if entry.0 >= 2 && self.macros.len() < 48 {
            self.total_discovered += 1;
            let id = format!("MACRO_{:02}_{}", self.total_discovered, domain);
            let sample = entry.2.clone();
            let macro_item = LearnedMacro {
                id: id.clone(),
                domain: domain.clone(),
                skeleton: skel.clone(),
                rule_summary: format!("自主归纳定理 [{}]: {}", domain, sample),
                discovered_cycle: cycle,
                verified_uses: entry.0,
            };
            self.macros.push(macro_item);
            self.candidate_skeletons.remove(&skel);
            return Some(id);
        }
        None
    }

    /// Retrieve the best matching abstract theorem/macro as a Delta-Tape fast-weight hint for a hard task!
    pub fn retrieve_hint(&mut self, prompt: &str) -> Option<String> {
        let dom = Self::classify_domain(prompt);
        let mut best_idx = None;
        let mut best_score = 0u32;
        for (i, m) in self.macros.iter().enumerate() {
            let match_bonus = if m.domain == dom {
                100
            } else if dom == "复合位值运算" && m.id.contains("DISTRIB") {
                80
            } else if dom == "物理应用题" && m.id.contains("CARRY") {
                60
            } else {
                0
            };
            let sc = match_bonus + m.verified_uses.min(50);
            if sc > best_score && match_bonus > 0 {
                best_score = sc;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            self.total_macro_reuses += 1;
            Some(self.macros[idx].rule_summary.clone())
        } else {
            None
        }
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
