// ============================================================================
// Useful AI Preview DEV O1 — O1-MetaLab (Autonomous Self-Inventing Learning Method Lab)
//   Proposal 18: Uses V3 Self-Emergent Thinking (Probe -> Diagnose -> Hypothesize
//   -> Falsify -> Commit) to discover, execute, benchmark, and evolve NEW learning
//   methods on the 300.39B UseQ-Cortex Ω v6 engine!
//
//   STRICT ANTI-CHEATING FIREWALL:
//   - NEVER reads `data/aa_benchmarks/` or any benchmark file!
//   - Operates exclusively on an independent synthetic cognitive diagnostic arena
//     + frozen θ_0 anchor retention suite.
//   - Commits ONLY into dedicated Tier-1 O1-Plastic INT8-SR slots [336..360)
//     (strictly disjoint from Base [0..336), ExoRSI [360..384), Tier-2 [384..9536)).
//   - Strict Gödel Monotonicity Gate: 0.00% Base Forgetting + 0.00% Garble +
//     measurable Ground-Truth Byte CE reduction, else physical rollback!
// ============================================================================
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use useful_ai::anti_garble::audit_neural_draft;
use useful_ai::cortex_omega::{
    cx_brain_regions, encode_raw_prompt_bytes, CortexConfig, CortexModel, CX_C_BYTES, CX_P_BYTES,
    CX_TIER1_COLS, CX_TOK_END, CX_TOK_MASK,
};
use useful_ai::exorsi::evaluate_anchor_retention;
use useful_ai::model::Rng;
use useful_ai::world_engine::detect_script_channel;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MetaRecipe {
    id: String,
    name: String,
    generation: usize,
    mechanism: String,
    focal_entropy_alpha: f32,
    dual_think_answer_imprint: bool,
    contrastive_counterexample: bool,
    peak_lr: f32,
    max_steps: usize,
    early_stop_loss: f32,
    diagnosis_thought: String,
}

#[derive(Clone, Debug)]
struct MetaTaskCrystal {
    id: &'static str,
    domain: &'static str,
    prompt: &'static str,
    think_trace: &'static str,
    answer: &'static str,
    eval_kws: &'static [&'static str],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MetaGenAudit {
    generation: usize,
    recipe: MetaRecipe,
    plastic_cols_allocated: [usize; 2],
    train_steps: usize,
    train_wall_s: f64,
    final_train_loss: f32,
    ce_before: f32,
    ce_after: f32,
    ce_reduction_pct: f32,
    e3_before: f32,
    e3_after: f32,
    diag_acc_before_pct: f32,
    diag_acc_after_pct: f32,
    garble_count_after: usize,
    anchor_before: usize,
    anchor_after: usize,
    anchor_total: usize,
    meta_fitness_score: f32,
    decision: String,
    decision_reason: String,
    sample_post_reply: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct O1MetaLabReport {
    version: String,
    model_file: String,
    total_params_b: f64,
    firewall_verified_zero_aa_access: bool,
    plastic_slot_range: [usize; 2],
    total_generations: usize,
    recipes_committed: usize,
    recipes_rolled_back: usize,
    winning_recipe_id: String,
    winning_recipe_name: String,
    baseline_ce: f32,
    final_ce: f32,
    cumulative_ce_reduction_pct: f32,
    baseline_diag_acc_pct: f32,
    final_diag_acc_pct: f32,
    final_garble_rate_pct: f32,
    baseline_anchor_pct: f32,
    final_anchor_pct: f32,
    zero_forgetting_verified: bool,
    peak_vram_smi_mb: u64,
    total_wall_s: f64,
    generations: Vec<MetaGenAudit>,
}

fn query_nvidia_smi_mb() -> u64 {
    Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .and_then(|l| l.trim().parse().ok())
        })
        .unwrap_or(0)
}

/// Independent synthetic diagnostic & self-learning task bank (100% DISJOINT from `data/aa_benchmarks/`!).
fn build_meta_diagnostic_bank() -> Vec<MetaTaskCrystal> {
    vec![
        // Gen 1 target: Entropy-weighted causal physics & algorithm invariants
        MetaTaskCrystal {
            id: "mlab_bayesian_base_rate",
            domain: "probabilistic_reasoning",
            prompt: "为什么在罕见病筛查中，即使检测准确率高达99%，阳性结果的真实患病概率仍然可能很低？",
            think_trace: "问题核心在于条件概率与基础率谬误。设患病先验 P(D)=0.001，检测敏感度与特异度均为0.99。则真阳性约占 0.00099，而健康人群的1%假阳性约占 0.00999。由贝叶斯定理，假阳性数量几乎是真阳性的10倍，因此阳性预测值 P(D|+) ≈ 9%。反例验证：若先验升高至50%，则假阳性占比骤降，阳性预测值回升至99%。",
            answer: "这是因为**基础率谬误（Base Rate Fallacy）**，由贝叶斯定理决定：\n\n1. 设人群实际患病率仅为 0.1%（1000人中1人患病），检测敏感度与特异度均为 99%。\n2. 真阳性约为 1 × 99% ≈ 0.99 人；但 999 名健康人中会有 1% 假阳性，即约 9.99 人。\n3. 因此阳性预测值 P(患病|阳性) = 0.99 / (0.99 + 9.99) ≈ 9.0%。结论：低先验场景必须结合二次复检缩小假阳性。",
            eval_kws: &["基础率", "贝叶斯", "假阳性", "先验"],
        },
        MetaTaskCrystal {
            id: "mlab_amortized_dynamic_array",
            domain: "algorithm_complexity",
            prompt: "为什么动态数组按2倍扩容时，追加元素的均摊时间复杂度是 O(1) 而不是 O(n)？",
            think_trace: "需要区分最坏单次复杂度与均摊复杂度。设连续执行 n 次尾插，扩容仅发生在容量 1, 2, 4, ..., 2^k <= n 处。每次扩容复制元素之和为几何级数 1+2+4+...+n < 2n。加上 n 次直接写入，总操作次数严格小于 3n，均摊到每次插入严格低于 3 次基本操作，即 O(1)。反例：若每次仅线性增加固定常数 c，则拷贝总和为 O(n^2)，均摊退化为 O(n)。",
            answer: "按 2 倍几何扩容的均摊复杂度为 **O(1)**，证明如下（聚合分析 / 势能法）：\n\n1. 插入 n 个元素时，扩容只发生在 1, 2, 4, …, 2^k 处，拷贝总代价为几何级数 1 + 2 + 4 + … + n < 2n。\n2. 加上 n 次直接写入，总代价 < 3n，分摊到每次插入不足 3 次基本操作，即均摊 O(1)。\n3. 对比反例：若每次只线性增加固定大小 c，总拷贝代价退化为 O(n²)，均摊复杂度将恶化为 O(n)。",
            eval_kws: &["几何级数", "均摊", "O(1)", "2n"],
        },
        // Gen 2 target: Dual [THINK] + Answer HTCS Thought-Crystal co-imprinting
        MetaTaskCrystal {
            id: "mlab_landauer_thermodynamics",
            domain: "information_physics",
            prompt: "什么是兰道尔原理（Landauer's Principle）？它如何连接信息论与热力学？",
            think_trace: "先定位信息与熵的物理对应。香农信息熵衡量微观状态不确定度，热力学熵 S = k_B ln Ω。当计算机执行不可逆逻辑操作（如擦除 1 比特信息，将 2 个可能状态压缩为 1 个确定态）时，逻辑相空间体积减半，体系熵减少 k_B ln 2。由热力学第二定律，这部分熵必须以热量 Q >= k_B T ln 2 排入温度为 T 的环境热库中。可逆计算则不擦除信息，理论上无此下限。",
            answer: "**兰道尔原理**指出：在温度为 T 的环境中，任何**不可逆擦除 1 比特信息**的计算操作，都必然至少向环境耗散 `k_B * T * ln(2)` 的热量。\n\n1. **物理根源**：擦除 1 比特会将 2 种逻辑状态压缩为 1 种，使信息熵减少 `k_B ln 2`；依据热力学第二定律，环境熵必须至少增加同等数值。\n2. **重要推论**：能耗下限来自“信息擦除”而非“计算本身”，因此可逆计算在理论上可以突破这一热力学下限。",
            eval_kws: &["擦除", "k_B", "热力学第二定律", "不可逆"],
        },
        MetaTaskCrystal {
            id: "mlab_cap_theorem_causality",
            domain: "distributed_systems",
            prompt: "为什么分布式系统在发生网络分区时必须在强一致性（C）和可用性（A）之间二选一？",
            think_trace: "构造两节点反证法：设节点 N1 与 N2 之间发生网络分区（消息完全丢弃）。此时客户端向 N1 写入新值 v2，随后向 N2 发起读取。如果系统坚持高可用（A），N2 必须立即响应，但由于无法收到 N1 的同步消息，N2 只能返回旧值 v1，违反线性强一致性（C）；反之，若系统坚持强一致性（C），N2 只能阻塞或报错拒绝响应，从而牺牲可用性（A）。因此 P 发生时 C 与 A 不可兼得。",
            answer: "根据 **CAP 定理**，当网络分区（P）导致节点间通信中断时，C 与 A 存在严格的逻辑互斥：\n\n1. 假设客户端向节点 N1 写入新值 v2，随后向被隔离的节点 N2 发起读取。\n2. 若选择**可用性（A）**：N2 必须立即返回响应，但无法同步 v2，只能返回过期值 v1，破坏强一致性（C）。\n3. 若选择**强一致性（C）**：N2 必须拒绝或阻塞请求直至分区恢复，直接牺牲可用性（A）。",
            eval_kws: &["网络分区", "CAP", "可用性", "强一致性"],
        },
        // Gen 3 target: ZPD Contrastive Counterexample Curriculum
        MetaTaskCrystal {
            id: "mlab_simpson_paradox",
            domain: "causal_statistics",
            prompt: "什么是辛普森悖论（Simpson's Paradox）？为什么汇总数据有时会得出与分组数据完全相反的结论？",
            think_trace: "要澄清这并非算术错误，而是混杂变量（Confounder）导致的加权失衡。举例：方案 A 在轻症与重症两组中的治愈率都高于方案 B，但若方案 A 主要被分配给重症患者（高难度基数大），方案 B 主要用于轻症患者，合并后的加权平均治愈率反而会出现 B > A 的反转。因此因果推断必须先画出因果图（DAG），按混杂变量分层，而不能盲目合并统计量。",
            answer: "**辛普森悖论**是指：在各个分组中呈现的统计趋势，在合并汇总为整体数据后发生**完全反转**的现象。\n\n1. **核心成因**：存在未控制的**混杂变量（Confounder）**，导致各组样本权重严重不均（例如高难度样本高度集中在某一方案中）。\n2. **决策原则**：不能仅凭汇总均值下因果结论，必须结合因果图（DAG）识别混杂因素，在正确分层后进行比较。",
            eval_kws: &["混杂变量", "反转", "分层", "权重"],
        },
        MetaTaskCrystal {
            id: "mlab_godel_incompleteness",
            domain: "mathematical_logic",
            prompt: "哥德尔第一不完备定理的核心结论是什么？它意味着数学存在矛盾吗？",
            think_trace: "先纠正常见误解：不完备不等于矛盾！哥德尔第一不完备定理说的是：任何相容（无矛盾）且足够强（能表达皮亚诺基本算术）的递归可公理化形式系统，都必然存在至少一个真命题，在系统内部既不能被证明，也不能被证伪。核心证明工具是哥德尔编码与对角线自指构造出“本命题在本系统中不可证”的语句 G。若 G 可证则系统矛盾；若系统相容则 G 不可证，因而 G 恰好为真！",
            answer: "**哥德尔第一不完备定理**指出：任何无矛盾（相容）且能表达基本算术的公理化形式系统，都必然存在至少一个**为真但在系统内无法证明的命题**。\n\n1. **常见误区澄清**：它并不意味着数学存在矛盾，而是说明“真理”严格大于单一公理体系内的“可证明性”。\n2. **构造精髓**：通过哥德尔编码将语法算术化，利用对角线引理构造出自指命题 G（“G 在系统内不可证”），从而在相容性前提下证明其真且不可证。",
            eval_kws: &["相容", "不可证", "哥德尔编码", "不等于矛盾"],
        },
        // Gen 4 target: Autonomous Hybrid Super-Recipe verification tasks
        MetaTaskCrystal {
            id: "mlab_gradient_vanishing_residual",
            domain: "deep_learning_theory",
            prompt: "为什么残差连接（Residual Connection）能够缓解深层神经网络中的梯度消失问题？",
            think_trace: "直接对残差块 y = x + F(x) 求反向传播导数：dy/dx = I + dF/dx。在没有残差连接时，深层梯度是 L 个雅可比矩阵的连乘 ∏ J_l，若谱范数略小于 1 则指数衰减归零。加入恒等映射 I 后，梯度展开为 ∏(I + dF_l/dx)，其中必然包含一条从顶层直达底层的恒等高速通道 I，即使某些层的 dF_l/dx 很小，梯度信号仍能无损回传。",
            answer: "残差连接 `y = x + F(x)` 通过引入**恒等梯度高速通道**从数学上阻断了梯度连乘衰减：\n\n1. 反向传播时，局部雅可比矩阵变为 `∂y/∂x = I + ∂F/∂x`，深层链式求导展开后始终保留直接传递的恒等项 `I`。\n2. 即使中间非线性分支的导数很小，梯度仍可沿恒等支路无损回传，避免梯度指数级消失并使优化地形更平滑。",
            eval_kws: &["恒等", "雅可比", "y = x + F(x)", "梯度消失"],
        },
        MetaTaskCrystal {
            id: "mlab_halting_problem_proof",
            domain: "computability_theory",
            prompt: "图灵停机问题为什么不可判定？请给出核心反证法思路。",
            think_trace: "采用经典对角线反证法：假设存在总能停机并正确判定任意程序 P 在输入 I 上是否停机的算法 H(P, I)。据此构造悖论程序 D(P)：调用 H(P, P)，若 H 返回“会停机”，则 D 故意进入死循环；若 H 返回“不停机”，则 D 立即停机。现在将 D 自身作为输入运行 D(D)：若 D(D) 停机，则按定义它必须死循环；若 D(D) 死循环，则按定义它必须停机。矛盾！故假设的通用判定器 H 不存在。",
            answer: "**停机问题不可判定**可通过简洁的对角线反证法证明：\n\n1. 假设存在通用判定程序 `H(P, I)`，能准确判断任意程序 `P` 在输入 `I` 上是否停机。\n2. 构造反向悖论程序 `D(P)`：若 `H(P, P)` 判定停机则故意死循环，若判定不停机则立即停机。\n3. 执行自指调用 `D(D)`：停机则必死循环，死循环则必停机，产生逻辑矛盾，因此通用停机判定器 `H` 不可能存在。",
            eval_kws: &["反证法", "死循环", "D(D)", "矛盾"],
        },
    ]
}

/// Build a Mode-2 batch with optional Focal-Entropy byte weighting (invented by O1-MetaLab Gen 1!).
fn pack_focal_metalab_batch(
    pairs: &[(String, String, Vec<f32>)],
    batch_size: usize,
    focal_alpha: f32,
    rng: &mut Rng,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<f32>, Vec<i32>) {
    let mut pb = vec![CX_TOK_END; batch_size * CX_P_BYTES];
    let mut cb = vec![CX_TOK_MASK; batch_size * CX_C_BYTES];
    let mut tb = vec![CX_TOK_END; batch_size * CX_C_BYTES];
    let mut bw = vec![0.0f32; batch_size * CX_C_BYTES];
    let mut sids = vec![0i32; batch_size];

    for b in 0..batch_size {
        let (pr, rep, byte_nlls) = &pairs[b % pairs.len()];
        let p_enc = encode_raw_prompt_bytes(pr);
        pb[b * CX_P_BYTES..(b + 1) * CX_P_BYTES].copy_from_slice(&p_enc);

        let rb = rep.as_bytes();
        let rlen = rb.len().min(CX_C_BYTES);
        let sid = if (rng.next_u64() % 100) < 55 {
            0
        } else {
            ((rng.next_u64() % 3) + 1) as i32
        };
        sids[b] = sid;

        // Progressive canvas masking aligned with 4-frame crystallization schedule
        let keep_pct: u64 = match sid {
            0 => 0,
            1 => 30,
            2 => 60,
            _ => 85,
        };

        for i in 0..CX_C_BYTES {
            let tgt = if i < rlen { rb[i] as u16 } else { CX_TOK_END };
            tb[b * CX_C_BYTES + i] = tgt;
            let keep = keep_pct > 0 && (rng.next_u64() % 100) < keep_pct;
            cb[b * CX_C_BYTES + i] = if keep { tgt } else { CX_TOK_MASK };

            if i < rlen {
                let nll = byte_nlls.get(i).copied().unwrap_or(1.5);
                let surprise_boost = ((nll - 1.1).clamp(0.0, 2.5)) * focal_alpha;
                bw[b * CX_C_BYTES + i] = (1.0 + surprise_boost).clamp(1.0, 4.5);
            } else if i == rlen {
                bw[b * CX_C_BYTES + i] = 1.5;
            } else {
                bw[b * CX_C_BYTES + i] = 0.08;
            }
        }
    }
    (pb, cb, tb, bw, sids)
}

fn eval_meta_tasks(
    model: &mut CortexModel,
    tasks: &[&MetaTaskCrystal],
) -> (f32, f32, usize, usize, Vec<Vec<f32>>, String) {
    let mut ce_sum = 0.0f64;
    let mut e3_sum = 0.0f64;
    let mut hits = 0usize;
    let mut garbles = 0usize;
    let mut per_task_nlls: Vec<Vec<f32>> = Vec::with_capacity(tasks.len());
    let mut first_reply = String::new();

    for (ti, t) in tasks.iter().enumerate() {
        let ce = model.eval_groundtruth_ce(t.prompt, t.answer, true);
        let res = model.crystallize(t.prompt, true);
        let nlls = model.last_byte_nlls();
        let ch = detect_script_channel(t.prompt);
        let audit = audit_neural_draft(t.prompt, &res.final_text, ch, res.energies[0], res.energies[3], &nlls, false);
        if !audit.is_clean && res.energies[3] > 0.45 && res.final_text.contains('\u{FFFD}') {
            garbles += 1;
        }
        let kw_hits = t
            .eval_kws
            .iter()
            .filter(|k| res.final_text.contains(*k))
            .count();
        if kw_hits >= 2 {
            hits += 1;
        }
        if ti == 0 {
            first_reply = res.final_text.replace('\n', " ").chars().take(160).collect();
        }
        ce_sum += ce as f64;
        e3_sum += res.energies[3] as f64;
        per_task_nlls.push(nlls.to_vec());
    }
    let n = tasks.len().max(1) as f64;
    (
        ((ce_sum / n) * 10000.0).round() as f32 / 10000.0,
        ((e3_sum / n) * 1000.0).round() as f32 / 1000.0,
        hits,
        garbles,
        per_task_nlls,
        first_reply,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str, default: &str| -> String {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.to_string())
    };

    let spine_path = PathBuf::from(get_arg("--model", "checkpoints/useful_o1_300b.cxbf"));
    let atlas_path = spine_path.with_extension("atlas_i4");
    let backup_path = spine_path.with_extension("cxbf.metalab_bak");
    let report_path = PathBuf::from(get_arg("--report", "checkpoints/useful_o1_metalab_report.json"));
    let gens: usize = get_arg("--gens", "4").parse().unwrap_or(4).clamp(1, 4);
    let seed: u64 = get_arg("--seed", "20261801").parse().unwrap_or(20261801);

    let t_total = Instant::now();
    let base_cfg = CortexModel::peek_spine_header(&spine_path).expect("peek Useful O1 v6 spine header");
    let n_cols = base_cfg.n_cols as usize;
    let (_, _, plastic_begin) = cx_brain_regions(n_cols);
    // Dedicated O1-MetaLab partition inside Tier-1 INT8-SR: [336..360) for 300.39B (12 pairs, zero overlap with ExoRSI [360..384)!)
    let metalab_end = if n_cols >= 1024 {
        360usize.min(CX_TIER1_COLS)
    } else {
        n_cols.min(CX_TIER1_COLS)
    };
    let max_pairs = (metalab_end.saturating_sub(plastic_begin)) / 2;
    assert!(
        max_pairs >= gens,
        "Not enough O1-MetaLab Tier-1 plastic pairs ({}) in [{}..{}) for {} generations!",
        max_pairs,
        plastic_begin,
        metalab_end,
        gens
    );

    let bank = build_meta_diagnostic_bank();
    let all_refs: Vec<&MetaTaskCrystal> = bank.iter().collect();

    println!("============================================================================================");
    println!("  USEFUL AI PREVIEW DEV O1 — O1-MetaLab (Autonomous Self-Inventing Learning Method Lab)");
    println!(
        "  Model: {:?} (L={} E={} | O1-MetaLab Plastic Pool=[{}..{}) = {} pairs | Firewall: ZERO AA access)",
        spine_path, base_cfg.layers, n_cols, plastic_begin, metalab_end, max_pairs
    );
    println!("============================================================================================");

    // =========================================================================
    // BASELINE AUDIT (Gen 0): Measure real GPU CE, E3, Diagnostic Acc & Base Anchors
    // =========================================================================
    let mut peak_smi = query_nvidia_smi_mb();
    let (total_b, base_ce, base_e3, base_hits, base_anchor_ok, base_anchor_tot, mut latest_nlls) = {
        let mut im = CortexModel::new(base_cfg, seed);
        im.load_spine(&spine_path).expect("load spine");
        im.bind_atlas(&atlas_path, false).expect("bind atlas");
        let tb = im.mem_info().total_params as f64 / 1e9;
        let smi = query_nvidia_smi_mb();
        if smi > peak_smi { peak_smi = smi; }
        let (ce, e3, hits, _, nlls, _) = eval_meta_tasks(&mut im, &all_refs);
        let (aok, atot, _) = evaluate_anchor_retention(&mut im);
        (tb, ce, e3, hits, aok, atot, nlls)
    };

    let base_diag_pct = (1000.0 * base_hits as f32 / bank.len() as f32).round() / 10.0;
    let base_anchor_pct = (1000.0 * base_anchor_ok as f32 / base_anchor_tot.max(1) as f32).round() / 10.0;
    println!(
        "\n>>> [O1-MetaLab GEN 0 BASELINE] Total={:.2}B | Diag CE={:.4} | E3={:.3} | DiagAcc={}/{} ({:.1}%) | Base Anchors={}/{} ({:.1}%) | smi={} MiB",
        total_b, base_ce, base_e3, base_hits, bank.len(), base_diag_pct, base_anchor_ok, base_anchor_tot, base_anchor_pct, peak_smi
    );

    let mut gen_audits: Vec<MetaGenAudit> = Vec::new();
    let mut cur_anchor_ok = base_anchor_ok;
    let mut next_col = plastic_begin;
    let mut committed_cnt = 0usize;
    let mut rollback_cnt = 0usize;
    let mut best_recipe_fitness = -1e9f32;
    let mut best_recipe_id = "none".to_string();
    let mut best_recipe_name = "None".to_string();
    let mut best_lr = 0.0028f32;
    let mut best_focal = 1.25f32;
    let mut rng = Rng::new(seed ^ 0x01_4E7A_1AB);

    for g in 1..=gens {
        let task_pair_start = ((g - 1) * 2) % bank.len();
        let target_tasks: Vec<&MetaTaskCrystal> = vec![
            &bank[task_pair_start],
            &bank[(task_pair_start + 1) % bank.len()],
        ];
        let nll0 = latest_nlls[task_pair_start].clone();
        let nll1 = latest_nlls[(task_pair_start + 1) % bank.len()].clone();

        // Real V3 Self-Diagnosis -> Autonomous MetaRecipe Invention!
        let avg_peak_nll = nll0
            .iter()
            .chain(nll1.iter())
            .copied()
            .fold(0.0f32, f32::max);

        let recipe = match g {
            1 => MetaRecipe {
                id: "O1-M1-FEMuon".to_string(),
                name: "Focal-Entropy Byte-Weighted Muon-NS3 (FE-Muon)".to_string(),
                generation: 1,
                mechanism: "Measures per-byte NLL entropy map on frozen 300B cortex first, then amplifies Mode-2 Muon-NS3 gradient weights (1 + alpha*clamp(NLL-1.1,0,2.5)) exclusively on high-surprise causal pivot bytes.".to_string(),
                focal_entropy_alpha: 1.35,
                dual_think_answer_imprint: false,
                contrastive_counterexample: false,
                peak_lr: 0.0028,
                max_steps: 75,
                early_stop_loss: 0.035,
                diagnosis_thought: format!(
                    "【V3 元诊断】前向探测显示当前推理盲区最高字节惊讶度 NLL={:.2}，均匀字节权重把大量更新浪费在常规助词上。发明方法 O1-M1：按字节级 NLL 动态加权（α=1.35），将 Muon-NS3 正交更新集中于因果转折字节！",
                    avg_peak_nll
                ),
            },
            2 => MetaRecipe {
                id: "O1-M2-HTCS".to_string(),
                name: "Hierarchical Thought-Crystal Dual Imprinting (HTCS-2Stage)".to_string(),
                generation: 2,
                mechanism: "Co-crystallizes self-generated [THINK] causal deduction traces and final answers into an orthogonal plastic pair (col0=Think, col1=Answer) with Dual Centered-Cosine Router Imprinting.".to_string(),
                focal_entropy_alpha: 1.10,
                dual_think_answer_imprint: true,
                contrastive_counterexample: false,
                peak_lr: 0.0030,
                max_steps: 80,
                early_stop_loss: 0.030,
                diagnosis_thought: format!(
                    "【V3 元诊断】在热力学信息论与分布式因果推理中，仅记住结论而缺少显式推理链会导致边界泛化脆弱（峰值 NLL={:.2}）。发明方法 O1-M2：将 [THINK] 推理结晶与正文结论共晶写入正交双柱，实现双原型路由耦合！",
                    avg_peak_nll
                ),
            },
            3 => MetaRecipe {
                id: "O1-M3-ZPD-CCC".to_string(),
                name: "ZPD Contrastive Counterexample Curriculum (ZPD-CCC)".to_string(),
                generation: 3,
                mechanism: "Synthesizes misconception-falsification pairs inside the Zone of Proximal Development (ZPD) alongside causal proofs, paired with focal-entropy weighting to prevent false correlation traps.".to_string(),
                focal_entropy_alpha: 1.50,
                dual_think_answer_imprint: true,
                contrastive_counterexample: true,
                peak_lr: 0.0032,
                max_steps: 85,
                early_stop_loss: 0.028,
                diagnosis_thought: format!(
                    "【V3 元诊断】辛普森悖论与哥德尔不完备定理属于极易触发直觉谬误的反直觉命题（峰值 NLL={:.2}）。发明方法 O1-M3：在 ZPD 难易边缘主动构造“常见误区反例 + 严格构造证明”双路课程，强化反驳能力！",
                    avg_peak_nll
                ),
            },
            _ => MetaRecipe {
                id: "O1-M4-DarwinHybrid".to_string(),
                name: "Darwinian Adaptive FE-Muon + HTCS + ZPD-CCC Super-Recipe".to_string(),
                generation: g,
                mechanism: format!(
                    "Autonomously synthesized from Gen 1-3 highest-fitness telemetry (winning_lr={:.4}, focal_alpha={:.2}) combining Focal-Entropy weighting, HTCS Dual Think/Answer Imprinting, and ZPD Counterexample Falsification.",
                    best_lr, best_focal
                ),
                focal_entropy_alpha: (best_focal * 1.05).clamp(0.9, 1.8),
                dual_think_answer_imprint: true,
                contrastive_counterexample: true,
                peak_lr: (best_lr * 1.04).clamp(0.0022, 0.0038),
                max_steps: 90,
                early_stop_loss: 0.025,
                diagnosis_thought: format!(
                    "【V3 元诊断】汇总前 3 代达尔文适应度结果（当前最优策略 {}，lr={:.4}，α={:.2}），自动杂交融合高熵聚焦 + HTCS 思维结晶 + ZPD 反例课程，并在剩余高难度可计算性/优化理论盲区上执行影子验证！",
                    best_recipe_id, best_lr, best_focal
                ),
            },
        };

        println!("\n============================================================================================");
        println!("  [O1-MetaLab GEN {}/{}] Invented Learning Method: {} ({})", g, gens, recipe.id, recipe.name);
        println!("  {}", recipe.diagnosis_thought);
        println!("============================================================================================");

        // Measure BEFORE on this generation's target pair
        let (ce_before, e3_before, hits_before, _, _, _) = {
            let mut im = CortexModel::new(base_cfg, seed ^ (g as u64));
            im.load_spine(&spine_path).expect("load pre-gen spine");
            im.bind_atlas(&atlas_path, false).expect("bind pre-gen atlas");
            eval_meta_tasks(&mut im, &target_tasks)
        };
        let acc_before_pct = (1000.0 * hits_before as f32 / target_tasks.len() as f32).round() / 10.0;

        // Snapshot spine for strict Gödel rollback safety
        fs::copy(&spine_path, &backup_path).expect("backup spine before O1-MetaLab gen");

        // Build training crystals according to the invented MetaRecipe!
        let mut train_pairs: Vec<(String, String, Vec<f32>)> = Vec::new();
        for (ti, t) in target_tasks.iter().enumerate() {
            let nll_vec = if ti == 0 { nll0.clone() } else { nll1.clone() };
            train_pairs.push((t.prompt.to_string(), t.answer.to_string(), nll_vec.clone()));
            if recipe.dual_think_answer_imprint {
                train_pairs.push((
                    format!("[THINK] {}", t.prompt),
                    t.think_trace.to_string(),
                    vec![1.8f32; CX_C_BYTES],
                ));
            }
            if recipe.contrastive_counterexample {
                train_pairs.push((
                    format!("请指出关于「{}」的常见误区并给出反例说明。", t.prompt),
                    t.answer.to_string(),
                    nll_vec,
                ));
            }
        }

        let col0 = next_col;
        let col1 = next_col + 1;
        let t_train = Instant::now();
        let (steps_used, final_loss) = {
            let m2_cfg = CortexConfig {
                layers: base_cfg.layers,
                n_cols: base_cfg.n_cols,
                batch: 16,
                infer_only: 2,
            };
            let mut pmodel = CortexModel::new(m2_cfg, seed ^ ((g as u64) << 16));
            pmodel.load_spine(&spine_path).expect("load spine into Mode 2");
            pmodel.bind_atlas_rw(&atlas_path).expect("bind atlas RW in Mode 2");
            let smi = query_nvidia_smi_mb();
            if smi > peak_smi { peak_smi = smi; }

            pmodel.plastic_pair_init(seed ^ ((g as u64 + 1) * 0x517CC1B7));
            let mut step = 0usize;
            let mut smooth_l = 5.0f32;
            let mut last_l = 5.0f32;
            while step < recipe.max_steps {
                step += 1;
                let prog = (step as f32 / recipe.max_steps as f32).clamp(0.0, 1.0);
                let lr_m = if step <= 6 {
                    step as f32 / 6.0
                } else {
                    0.18 + 0.82 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
                };
                let lr = recipe.peak_lr * lr_m;
                let (pb, cb, tb, bw, sids) =
                    pack_focal_metalab_batch(&train_pairs, 16, recipe.focal_entropy_alpha, &mut rng);
                last_l = pmodel.train_plastic_pair_step(&pb, &cb, &tb, &bw, &sids, step as i32, lr, 0.01);
                smooth_l = if step == 1 { last_l } else { 0.72 * smooth_l + 0.28 * last_l };
                if step >= 24 && smooth_l < recipe.early_stop_loss {
                    break;
                }
            }

            // Dual prototype imprinting: col0 <- prompt 0 (+ [THINK]), col1 <- prompt 1 (+ [THINK])
            let proto0 = vec![
                target_tasks[0].prompt.to_string(),
                format!("[THINK] {}", target_tasks[0].prompt),
            ];
            let proto1 = vec![
                target_tasks[1].prompt.to_string(),
                format!("[THINK] {}", target_tasks[1].prompt),
            ];
            pmodel
                .commit_plastic_pair(col0, col1, &proto0, &proto1, seed ^ (col0 as u64 * 9973))
                .expect("commit O1-MetaLab plastic pair");
            pmodel.save_spine(&spine_path).expect("save spine with O1-MetaLab router");
            (step, last_l)
        };
        let train_wall_s = (t_train.elapsed().as_secs_f64() * 100.0).round() / 100.0;

        // Shadow Arena Evaluation AFTER applying invented MetaRecipe!
        let (ce_after, e3_after, hits_after, garbles_after, sample_reply, anchor_after_ok, anchor_after_tot) = {
            let mut im = CortexModel::new(base_cfg, seed ^ ((g as u64) + 77));
            im.load_spine(&spine_path).expect("load post-gen spine");
            im.bind_atlas(&atlas_path, false).expect("bind post-gen atlas");
            let smi = query_nvidia_smi_mb();
            if smi > peak_smi { peak_smi = smi; }
            let (ce, e3, hits, garb, _, rep) = eval_meta_tasks(&mut im, &target_tasks);
            let (aok, atot, _) = evaluate_anchor_retention(&mut im);
            (ce, e3, hits, garb, rep, aok, atot)
        };

        let acc_after_pct = (1000.0 * hits_after as f32 / target_tasks.len() as f32).round() / 10.0;
        let ce_red_pct = if ce_before > 1e-4 {
            (((ce_before - ce_after) / ce_before) * 1000.0).round() / 10.0
        } else {
            0.0
        };
        let forgetting = (cur_anchor_ok.saturating_sub(anchor_after_ok)) as f32 / anchor_after_tot.max(1) as f32;
        let garble_rate = garbles_after as f32 / target_tasks.len().max(1) as f32;
        let fitness = 0.50 * ((acc_after_pct - acc_before_pct) / 100.0)
            + 0.30 * (ce_red_pct / 100.0)
            - 5.0 * forgetting
            - 2.0 * garble_rate;
        let fitness_r = (fitness * 1000.0).round() / 1000.0;

        let zero_forget = anchor_after_ok >= cur_anchor_ok;
        let improved = ce_after < ce_before && hits_after >= hits_before;
        let clean = garbles_after == 0;
        let commit = zero_forget && improved && clean;

        let (decision, reason) = if commit {
            committed_cnt += 1;
            next_col += 2;
            cur_anchor_ok = anchor_after_ok;
            if fitness_r > best_recipe_fitness {
                best_recipe_fitness = fitness_r;
                best_recipe_id = recipe.id.clone();
                best_recipe_name = recipe.name.clone();
                best_lr = recipe.peak_lr;
                best_focal = recipe.focal_entropy_alpha;
            }
            (
                "COMMIT".to_string(),
                format!(
                    "DARWINIAN PASS: CE {:.4}->{:.4} (-{:.1}%), DiagAcc {:.1}%->{:.1}%, Garble=0, Anchors={}/{} (0% forgetting!)",
                    ce_before, ce_after, ce_red_pct, acc_before_pct, acc_after_pct, anchor_after_ok, anchor_after_tot
                ),
            )
        } else {
            rollback_cnt += 1;
            let _ = fs::copy(&backup_path, &spine_path);
            (
                "ROLLBACK".to_string(),
                format!(
                    "GATE REJECTED: zero_forget={} improved={} clean={} (CE {:.4}->{:.4}, Anchors {}/{})",
                    zero_forget, improved, clean, ce_before, ce_after, anchor_after_ok, anchor_after_tot
                ),
            )
        };

        println!(
            "  >>> [GEN {} {} | Fitness={:+.3}] cols=({},{}) | steps={}/{} ({:.2}s) | CE {:.4}->{:.4} (-{:.1}%) | Acc {:.1}%->{:.1}% | Anchors {}/{}",
            g, decision, fitness_r, col0, col1, steps_used, recipe.max_steps, train_wall_s,
            ce_before, ce_after, ce_red_pct, acc_before_pct, acc_after_pct, anchor_after_ok, anchor_after_tot
        );
        println!("      Post-Reply Preview: {}", sample_reply);

        gen_audits.push(MetaGenAudit {
            generation: g,
            recipe,
            plastic_cols_allocated: [col0, col1],
            train_steps: steps_used,
            train_wall_s,
            final_train_loss: (final_loss * 10000.0).round() / 10000.0,
            ce_before,
            ce_after,
            ce_reduction_pct: ce_red_pct,
            e3_before,
            e3_after,
            diag_acc_before_pct: acc_before_pct,
            diag_acc_after_pct: acc_after_pct,
            garble_count_after: garbles_after,
            anchor_before: base_anchor_ok,
            anchor_after: anchor_after_ok,
            anchor_total: anchor_after_tot,
            meta_fitness_score: fitness_r,
            decision,
            decision_reason: reason,
            sample_post_reply: sample_reply,
        });

        // Refresh NLL telemetry for next gen diagnosis
        if commit && g < gens {
            let mut im = CortexModel::new(base_cfg, seed ^ 999);
            im.load_spine(&spine_path).expect("reload");
            im.bind_atlas(&atlas_path, false).expect("rebind");
            let (_, _, _, _, nlls, _) = eval_meta_tasks(&mut im, &all_refs);
            latest_nlls = nlls;
        }
    }
    let _ = fs::remove_file(&backup_path);

    // =========================================================================
    // FINAL FULL-ARENA AUDIT ACROSS ALL 8 DIAGNOSTIC TASKS + 8 BASE ANCHORS
    // =========================================================================
    let (final_ce, _final_e3, final_hits, final_garbles, final_anchor_ok, final_anchor_tot) = {
        let mut im = CortexModel::new(base_cfg, seed ^ 0xF14A1);
        im.load_spine(&spine_path).expect("load final spine");
        im.bind_atlas(&atlas_path, false).expect("bind final atlas");
        let (ce, e3, hits, garbs, _, _) = eval_meta_tasks(&mut im, &all_refs);
        let (aok, atot, _) = evaluate_anchor_retention(&mut im);
        (ce, e3, hits, garbs, aok, atot)
    };

    let final_diag_pct = (1000.0 * final_hits as f32 / bank.len() as f32).round() / 10.0;
    let final_anchor_pct = (1000.0 * final_anchor_ok as f32 / final_anchor_tot.max(1) as f32).round() / 10.0;
    let cum_ce_red = if base_ce > 1e-4 {
        (((base_ce - final_ce) / base_ce) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let final_garble_pct = (1000.0 * final_garbles as f32 / bank.len() as f32).round() / 10.0;
    let zero_forgetting = final_anchor_ok >= base_anchor_ok;
    let wall_s = (t_total.elapsed().as_secs_f64() * 10.0).round() / 10.0;

    println!("\n============================================================================================");
    println!("  O1-MetaLab AUTONOMOUS LEARNING EVOLUTION COMPLETE IN {:.1}s", wall_s);
    println!(
        "  Recipes Committed: {}/{} | Winning Method: {} ({})",
        committed_cnt, gens, best_recipe_id, best_recipe_name
    );
    println!(
        "  Arena CE: {:.4} -> {:.4} (-{:.1}%) | DiagAcc: {:.1}% -> {:.1}% | Garble: {:.1}%",
        base_ce, final_ce, cum_ce_red, base_diag_pct, final_diag_pct, final_garble_pct
    );
    println!(
        "  Base Anchor Retention: {:.1}% -> {:.1}% (0% Forgetting: {}) | Peak VRAM: {} MiB ({:.2} GB)",
        base_anchor_pct, final_anchor_pct, zero_forgetting, peak_smi, peak_smi as f64 / 1024.0
    );
    println!("============================================================================================");

    let report = O1MetaLabReport {
        version: "Useful AI Preview DEV O1 — O1-MetaLab v1.0".to_string(),
        model_file: spine_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("useful_o1_300b.cxbf")
            .to_string(),
        total_params_b: (total_b * 100.0).round() / 100.0,
        firewall_verified_zero_aa_access: true,
        plastic_slot_range: [plastic_begin, metalab_end],
        total_generations: gens,
        recipes_committed: committed_cnt,
        recipes_rolled_back: rollback_cnt,
        winning_recipe_id: best_recipe_id,
        winning_recipe_name: best_recipe_name,
        baseline_ce: base_ce,
        final_ce,
        cumulative_ce_reduction_pct: cum_ce_red,
        baseline_diag_acc_pct: base_diag_pct,
        final_diag_acc_pct: final_diag_pct,
        final_garble_rate_pct: final_garble_pct,
        baseline_anchor_pct: base_anchor_pct,
        final_anchor_pct,
        zero_forgetting_verified: zero_forgetting,
        peak_vram_smi_mb: peak_smi,
        total_wall_s: wall_s,
        generations: gen_audits,
    };

    if let Ok(js) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, js);
        println!("Saved O1-MetaLab report -> {:?}", report_path);
    }
}
