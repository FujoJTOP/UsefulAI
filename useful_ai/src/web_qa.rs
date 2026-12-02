use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::bpe::{BpeTokenizer, DOC_TOKEN};
use crate::web_forager::ForagedDoc;

/// A single clean, zero-human-label Q&A training/evaluation pair synthesized
/// directly from open encyclopedias and live-foraged web knowledge.
#[derive(Clone, Debug)]
pub struct QaPair {
    pub subject: String,
    pub prompt: String,
    pub answer: String,
    pub keywords: Vec<String>,
    pub from_live_web: bool,
}

#[derive(Clone, Debug)]
pub struct TokenizedQa {
    pub subject: String,
    pub prompt_ids: Vec<u16>,
    pub answer_ids: Vec<u16>,
    pub keywords: Vec<String>,
}

/// Hard hygiene check: detects raw Wikipedia markup, broken links, citation blocks,
/// or boilerplate directory fragments that make answers look ugly.
pub fn has_garbage_markup(text: &str) -> bool {
    const BAD_PATTERNS: &[&str] = &[
        "File:",
        "Image:",
        "Category:",
        "Template:",
        "Wikipedia:",
        "相關條目",
        "相关条目",
        "參考文獻",
        "参考文献",
        "外部連結",
        "外部链接",
        "延伸閱讀",
        "延伸阅读",
        "註釋",
        "注释",
        "]]",
        "[[",
        "|alt=",
        "|thumb",
        "http://",
        "https://",
        "ISBN",
        "ISSN",
        "doi:",
        "分類:",
        "分类:",
        "模板:",
    ];
    for pat in BAD_PATTERNS {
        if text.contains(pat) {
            return true;
        }
    }
    false
}

/// Returns true if a string is predominantly clean Chinese prose suitable for Q&A answers.
pub fn is_clean_chinese_prose(text: &str) -> bool {
    if has_garbage_markup(text) {
        return false;
    }
    let mut cjk = 0usize;
    let mut total = 0usize;
    let mut bad_punct = 0usize;
    for c in text.chars() {
        if c.is_whitespace() {
            continue;
        }
        total += 1;
        if is_cjk(c) {
            cjk += 1;
        }
        if matches!(c, '{' | '}' | '[' | ']' | '|' | '<' | '>' | '\\' | '*' | '#') {
            bad_punct += 1;
        }
    }
    if total < 20 {
        return false;
    }
    if bad_punct * 25 > total {
        return false;
    }
    // Require >= 45% CJK characters for Chinese Q&A answers
    cjk * 100 >= total * 45
}

#[inline]
fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// Truncate text cleanly at a sentence boundary ("。" / "！" / "？") within `max_chars`.
fn truncate_clean_sentences(text: &str, min_chars: usize, max_chars: usize) -> Option<String> {
    let trimmed = text.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() < min_chars {
        return None;
    }
    if chars.len() <= max_chars {
        if let Some(last) = chars.last() {
            if matches!(last, '。' | '！' | '？' | '.') {
                return Some(trimmed.to_string());
            }
        }
    }
    let limit = chars.len().min(max_chars);
    // Find last clean sentence ender within [min_chars, limit]
    let mut cut = None;
    for i in (min_chars..limit).rev() {
        if matches!(chars[i], '。' | '！' | '？') {
            cut = Some(i + 1);
            break;
        }
    }
    let end = cut?;
    let s: String = chars[..end].iter().collect();
    Some(s.trim().to_string())
}

/// Deterministic FNV-1a hash of a subject string for disjoint train/val splitting.
pub fn subject_hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Extract 3-6 informative 2-4 char CJK domain keywords from a clean answer
/// (excluding generic Chinese glue words and the subject itself) for closed-book fact scoring.
pub fn extract_fact_keywords(subject: &str, answer: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "是指", "一种", "一个", "以及", "可以", "通过", "主要", "包括", "具有", "用于", "称为",
        "研究", "学科", "概念", "理论", "方法", "系统", "问题", "应用", "领域", "发展", "重要",
        "基本", "一般", "通常", "其中", "同时", "并且", "因此", "所以", "如果", "但是", "然而",
        "这些", "那些", "这种", "这个", "它们", "他们", "人们", "人类", "世界", "中国", "现代",
        "历史", "世纪", "年代", "时间", "过程", "关系", "形式", "内容", "结构", "性质", "条件",
        "结果", "作用", "方面", "部分", "基础", "核心", "特点", "特征", "不同", "相同", "之间",
        "进行", "实现", "表示", "描述", "解释", "定义", "提出", "建立", "形成", "构成", "组成",
        "存在", "产生", "出现", "成为", "作为", "属于", "简称", "又称", "英语", "英語", "拉丁",
        "拉丁语", "希腊语", "物理學", "數學", "科學", "分支", "之一", "其他", "许多", "各种",
    ];
    let stop: HashSet<&str> = STOPWORDS.iter().copied().collect();

    // Split answer on punctuation & collect clean CJK runs
    let mut cands: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for seg in answer.split(|c: char| !is_cjk(c)) {
        let cs: Vec<char> = seg.chars().collect();
        if cs.len() < 2 {
            continue;
        }
        // Prefer 2-4 char chunks inside CJK clauses that do not contain subject or stopwords
        let len = cs.len();
        if (2..=4).contains(&len) {
            let w: String = cs.iter().collect();
            if !stop.contains(w.as_str()) && !subject.contains(&w) && !w.contains(subject) {
                if seen.insert(w.clone()) {
                    cands.push(w);
                }
            }
        } else {
            // Take head 2-3 char and tail 2-3 char informative sub-terms
            let step = if len >= 8 { 3 } else { 2 };
            let mut i = 0;
            while i + 2 <= len {
                let wlen = if i + 3 <= len && (len - i) % 2 == 1 { 3 } else { 2 };
                let w: String = cs[i..i + wlen].iter().collect();
                if !stop.contains(w.as_str())
                    && !subject.contains(&w)
                    && !w.contains(subject)
                    && !w.contains('的')
                    && !w.contains('了')
                    && !w.contains('和')
                    && !w.contains('与')
                    && !w.contains('與')
                    && !w.contains('在')
                    && !w.contains('是')
                    && !w.contains('为')
                    && !w.contains('為')
                    && !w.contains('以')
                    && !w.contains('及')
                    && !w.contains('或')
                    && !w.contains('之')
                    && !w.contains('中')
                    && !w.contains('对')
                    && !w.contains('對')
                    && !w.contains('被')
                    && !w.contains('由')
                    && !w.contains('其')
                    && !w.contains('将')
                    && !w.contains('將')
                    && !w.contains('从')
                    && !w.contains('從')
                {
                    if seen.insert(w.clone()) {
                        cands.push(w);
                    }
                }
                i += step;
            }
        }
        if cands.len() >= 8 {
            break;
        }
    }
    cands.truncate(6);
    cands
}

/// Format a prompt template deterministically based on subject hash & variant index
fn make_prompt(subject: &str, variant: u64) -> String {
    match variant % 4 {
        0 => format!("用户：什么是{}？\n助手：", subject),
        1 => format!("用户：请简要介绍一下{}。\n助手：", subject),
        2 => format!("用户：请解释一下{}的概念。\n助手：", subject),
        _ => format!("用户：{}是什么意思？\n助手：", subject),
    }
}

/// Synthesize clean Chinese Q&A pairs from a single live-foraged web document (`zhwiki` / `baike`).
pub fn synthesize_qa_from_doc(doc: &ForagedDoc) -> Vec<QaPair> {
    let mut out = Vec::new();
    if doc.source != "zhwiki" && doc.source != "baike" {
        return out;
    }
    let title = doc.title.trim();
    let t_chars = title.chars().count();
    if !(2..=14).contains(&t_chars)
        || title.contains('：')
        || title.contains(':')
        || title.contains("列表")
        || title.contains("消歧义")
        || has_garbage_markup(title)
    {
        return out;
    }

    // Collect clean non-empty paragraphs
    let mut paras: Vec<String> = Vec::new();
    let mut kv_facts: Vec<(String, String)> = Vec::new();

    for raw_line in doc.text.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || has_garbage_markup(line) {
            continue;
        }
        // Baike lead starts with "{title}：{abstract}"
        if doc.source == "baike" {
            let prefix = format!("{}：", title);
            if let Some(rest) = line.strip_prefix(&prefix) {
                line = rest.trim();
            } else if let Some(colon) = line.find('：') {
                let k = line[..colon].trim();
                let v = line[colon + '：'.len_utf8()..].trim();
                let kc = k.chars().count();
                let vc = v.chars().count();
                if (2..=8).contains(&kc)
                    && (2..=80).contains(&vc)
                    && !matches!(k, "ISBN" | "定价" | "开本" | "外文名" | "中文名")
                    && !has_garbage_markup(v)
                {
                    kv_facts.push((k.to_string(), v.to_string()));
                }
                continue;
            }
        }
        if is_clean_chinese_prose(line) {
            paras.push(line.to_string());
        }
    }

    if paras.is_empty() {
        return out;
    }

    // 1) Primary definition Q&A from lead paragraph(s)
    let mut lead = paras[0].clone();
    if lead.chars().count() < 110 && paras.len() > 1 {
        lead.push_str(&paras[1]);
    }
    if let Some(ans) = truncate_clean_sentences(&lead, 40, 260) {
        let h = subject_hash(title);
        let keywords = extract_fact_keywords(title, &ans);
        // Generate two clean prompt styles for rich live-web articles
        out.push(QaPair {
            subject: title.to_string(),
            prompt: format!("用户：什么是{}？\n助手：", title),
            answer: format!("{}\n", ans),
            keywords: keywords.clone(),
            from_live_web: true,
        });
        if paras.len() >= 2 {
            let mut body = paras[0].clone();
            if body.chars().count() < 180 {
                body.push('\n');
                body.push_str(&paras[1]);
            }
            if let Some(ans2) = truncate_clean_sentences(&body, 60, 320) {
                if ans2 != ans {
                    out.push(QaPair {
                        subject: title.to_string(),
                        prompt: make_prompt(title, h.wrapping_add(1)),
                        answer: format!("{}\n", ans2),
                        keywords,
                        from_live_web: true,
                    });
                }
            }
        }
    }

    // 2) Deeper section Q&A from zhwiki subheadings (teaches deep principles beyond 1-line lead!)
    if doc.source == "zhwiki" {
        let raw_lines: Vec<&str> = doc.text.lines().map(|l| l.trim()).collect();
        let mut sec_added = 0usize;
        for idx in 0..raw_lines.len() {
            if sec_added >= 3 {
                break;
            }
            let h = raw_lines[idx];
            let hc = h.chars().count();
            // Short clean Chinese subheading followed by a clean body paragraph
            if (2..=10).contains(&hc)
                && !h.contains('。')
                && !h.contains('，')
                && !h.contains('：')
                && !has_garbage_markup(h)
                && h.chars().all(|c| is_cjk(c) || c == '与' || c == '和')
                && !matches!(h, "历史" | "歷史" | "简述" | "概述" | "简介" | "簡介" | "注释" | "参见")
            {
                if let Some(body) = raw_lines
                    .iter()
                    .skip(idx + 1)
                    .find(|l| !l.is_empty() && l.chars().count() >= 45)
                {
                    if is_clean_chinese_prose(body) {
                        if let Some(ans) = truncate_clean_sentences(body, 40, 240) {
                            let kws = extract_fact_keywords(title, &ans);
                            out.push(QaPair {
                                subject: title.to_string(),
                                prompt: format!("用户：请介绍一下{}中的{}。\n助手：", title, h),
                                answer: format!("{}\n", ans),
                                keywords: kws,
                                from_live_web: true,
                            });
                            sec_added += 1;
                        }
                    }
                }
            }
        }

        // 3) Cross-domain bridge Q&A: if body connects `title` to an outgoing linked concept!
        let mut bridge_added = 0usize;
        for link in &doc.discovered_links {
            if bridge_added >= 2 {
                break;
            }
            let lt = link.trim();
            let lc = lt.chars().count();
            if !(2..=8).contains(&lc) || lt == title || !lt.chars().all(is_cjk) {
                continue;
            }
            if let Some(p) = paras.iter().find(|p| p.contains(lt) && p.chars().count() >= 40) {
                if let Some(ans) = truncate_clean_sentences(p, 35, 220) {
                    let kws = extract_fact_keywords(title, &ans);
                    out.push(QaPair {
                        subject: title.to_string(),
                        prompt: format!("用户：{}与{}有什么关系？\n助手：", title, lt),
                        answer: format!("{}\n", ans),
                        keywords: kws,
                        from_live_web: true,
                    });
                    bridge_added += 1;
                }
            }
        }
    }

    // 4) Structured Baike attribute Q&A (teaches crisp factual answers!)
    if !kv_facts.is_empty() {
        let mut summary_parts = Vec::new();
        for (k, v) in kv_facts.iter().take(4) {
            summary_parts.push(format!("{}为{}", k, v));
        }
        let ans = format!("关于{}的主要信息如下：{}。\n", title, summary_parts.join("；"));
        if is_clean_chinese_prose(&ans) {
            out.push(QaPair {
                subject: title.to_string(),
                prompt: format!("用户：{}有哪些主要特点和信息？\n助手：", title),
                answer: ans,
                keywords: kv_facts
                    .iter()
                    .take(4)
                    .map(|(_, v)| v.chars().take(4).collect())
                    .collect(),
                from_live_web: true,
            });
        }
    }

    out
}

/// Parse existing deduplicated `data/useq_omega/web_knowledge.txt` into clean `ForagedDoc`s + `QaPair`s.
pub fn load_deduped_web_kb(path: &Path) -> (Vec<ForagedDoc>, Vec<QaPair>, HashSet<String>) {
    let mut docs = Vec::new();
    let mut pairs = Vec::new();
    let mut seen_titles: HashSet<String> = HashSet::new();

    let Ok(txt) = std::fs::read_to_string(path) else {
        return (docs, pairs, seen_titles);
    };

    let mut cur_source = String::new();
    let mut cur_title = String::new();
    let mut cur_query = String::new();
    let mut cur_body = String::new();

    let flush = |src: &str,
                 title: &str,
                 query: &str,
                 body: &str,
                 seen: &mut HashSet<String>,
                 docs: &mut Vec<ForagedDoc>,
                 pairs: &mut Vec<QaPair>| {
        if src.is_empty() || title.is_empty() || body.trim().len() < 60 {
            return;
        }
        let key = format!("{}:{}", src, title.trim());
        if !seen.insert(key) {
            return;
        }
        let d = ForagedDoc {
            source: src.to_string(),
            query: query.to_string(),
            title: title.trim().to_string(),
            text: body.trim().to_string(),
            discovered_links: Vec::new(),
        };
        let mut qs = synthesize_qa_from_doc(&d);
        pairs.append(&mut qs);
        docs.push(d);
    };

    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("### [") {
            flush(
                &cur_source,
                &cur_title,
                &cur_query,
                &cur_body,
                &mut seen_titles,
                &mut docs,
                &mut pairs,
            );
            cur_source.clear();
            cur_title.clear();
            cur_query.clear();
            cur_body.clear();
            if let Some(close_br) = rest.find("] ") {
                cur_source = rest[..close_br].to_string();
                let after = &rest[close_br + 2..];
                if let Some(qpos) = after.rfind(" (query=") {
                    cur_title = after[..qpos].trim().to_string();
                    let qpart = &after[qpos + 8..];
                    cur_query = qpart.split(',').next().unwrap_or("").to_string();
                } else {
                    cur_title = after.trim().to_string();
                }
            }
        } else {
            cur_body.push_str(line);
            cur_body.push('\n');
        }
    }
    flush(
        &cur_source,
        &cur_title,
        &cur_query,
        &cur_body,
        &mut seen_titles,
        &mut docs,
        &mut pairs,
    );

    (docs, pairs, seen_titles)
}

/// Extract clean, noise-free Chinese encyclopedic Q&A pairs directly from `zhwiki_100m.txt`
/// (zero manual labeling: automatically finds crisp `<Subject>是...` / `<Subject>（...）是...`
/// definition paragraphs, strips all wiki markup, and formats them into assistant Q&A!).
pub fn mine_clean_qa_from_wiki(path: &Path, max_pairs: usize) -> Vec<QaPair> {
    let mut out = Vec::with_capacity(max_pairs.min(32_000));
    let Ok(file) = File::open(path) else {
        return out;
    };
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut seen_subjects: HashSet<String> = HashSet::new();

    for line_res in reader.lines() {
        if out.len() >= max_pairs {
            break;
        }
        let Ok(raw) = line_res else { continue };
        let line = raw.trim();
        if line.len() < 90 || line.len() > 2400 {
            continue;
        }
        if has_garbage_markup(line) {
            continue;
        }
        // Check if line begins with a clean Chinese concept definition:
        // e.g. "数学是研究..." or "量子力学（...）是..." or "人工智能指..."
        let Some((subject, clean_def)) = extract_definition_pair(line) else {
            continue;
        };
        if !seen_subjects.insert(subject.clone()) {
            continue;
        }
        if !is_clean_chinese_prose(&clean_def) {
            continue;
        }
        let h = subject_hash(&subject);
        let keywords = extract_fact_keywords(&subject, &clean_def);
        if keywords.len() < 2 {
            continue;
        }
        out.push(QaPair {
            subject: subject.clone(),
            prompt: make_prompt(&subject, h),
            answer: format!("{}\n", clean_def),
            keywords,
            from_live_web: false,
        });
    }
    out
}

/// Try to parse a clean encyclopedic lead line into `(subject, clean_answer)`.
fn extract_definition_pair(line: &str) -> Option<(String, String)> {
    let chars: Vec<char> = line.chars().collect();
    if chars.len() < 45 {
        return None;
    }
    // Subject must start with a CJK character (no quotes, punctuation, numbers, list bullets)
    if !is_cjk(chars[0]) {
        return None;
    }

    // Find end of subject: either '是' / '指' directly, or '（' / '(' followed by matching close + optional alias + '是'
    let mut subj_end = 0usize;
    let mut i = 0usize;
    let max_subj = chars.len().min(10);
    while i < max_subj {
        let c = chars[i];
        if c == '是' || c == '指' || c == '（' || c == '(' || c == '，' {
            subj_end = i;
            break;
        }
        if !is_cjk(c) {
            return None;
        }
        i += 1;
    }
    if !(2..=8).contains(&subj_end) {
        return None;
    }

    let subject: String = chars[..subj_end].iter().collect();
    // Reject pronouns, dates, generic sentence starters
    const BAD_PREFIXES: &[&str] = &[
        "这", "那", "他", "她", "它", "我", "你", "此", "该", "本", "其", "在", "由", "因", "为",
        "但", "虽", "若", "当", "对", "从", "与", "和", "及", "或", "并", "且", "而", "也", "又",
        "很", "最", "更", "都", "已", "曾", "将", "可", "能", "应", "须", "不", "无", "非", "未",
        "其中", "此外", "另外", "同时", "因此", "所以", "然而", "但是", "不过", "虽然", "如果",
        "通常", "一般", "目前", "现在", "现代", "古代", "后来", "最初", "最终", "主要", "例如",
        "比如", "根据", "按照", "随着", "通过", "利用", "使用", "由于", "关于", "对于", "直到",
    ];
    for bp in BAD_PREFIXES {
        if subject.starts_with(bp) {
            return None;
        }
    }

    // Verify a definition copula ('是' or '指' or '為' or '为') occurs shortly after subject (within 40 chars)
    let search_end = chars.len().min(subj_end + 42);
    let mut found_copula = false;
    let mut paren_depth = 0i32;
    for &c in &chars[subj_end..search_end] {
        if c == '（' || c == '(' {
            paren_depth += 1;
        } else if c == '）' || c == ')' {
            paren_depth = (paren_depth - 1).max(0);
        } else if paren_depth == 0 {
            if matches!(c, '是' | '指' | '为' | '為') {
                found_copula = true;
                break;
            }
            if matches!(c, '。' | '？' | '！' | '：') {
                break;
            }
        }
    }
    if !found_copula {
        return None;
    }

    // Reject empty parentheses artifacts like "“數學”（）一詞"
    if line.contains("（）") || line.contains("()") {
        return None;
    }

    let clean_ans = truncate_clean_sentences(line, 40, 260)?;
    Some((subject, clean_ans))
}

/// Tokenize a QaPair into prompt_ids and answer_ids (with DOC_TOKEN terminating the answer).
pub fn tokenize_qa(tok: &BpeTokenizer, qa: &QaPair) -> TokenizedQa {
    let prompt_ids = tok.encode(&qa.prompt);
    let mut answer_ids = tok.encode(&qa.answer);
    answer_ids.push(DOC_TOKEN);
    TokenizedQa {
        subject: qa.subject.clone(),
        prompt_ids,
        answer_ids,
        keywords: qa.keywords.clone(),
    }
}

/// Deterministic Closed-Book Fact & Coherence Scorer for a generated Chinese Q&A answer!
/// Returns a score in [0.0, 1.0]:
///   - 0.0 immediately if wiki garbage markup or extreme repetition is detected
///   - Up to 0.35 for clean Chinese answer fluency + length + stopping cleanly
///   - Up to 0.65 for factual keyword recall & topical alignment (no hallucinated off-topic drift)
pub fn score_qa_answer(subject: &str, generated: &str, keywords: &[String]) -> (f32, bool) {
    // Stop at first next-turn marker if model starts a second question
    let ans = generated
        .split("用户：")
        .next()
        .unwrap_or(generated)
        .split('\n')
        .next()
        .unwrap_or(generated)
        .trim();

    if has_garbage_markup(ans) || has_garbage_markup(generated) {
        return (0.0, false);
    }

    let cs: Vec<char> = ans.chars().collect();
    if cs.len() < 10 {
        return (0.05, true);
    }

    // Local 3-gram repetition guard + 2-gram stutter penalty (catches "存储、存储" / "起源和起源")
    let mut rep3 = 0usize;
    let mut tot3 = 0usize;
    let mut rep2 = 0usize;
    let mut tot2 = 0usize;
    if cs.len() >= 4 {
        let mut seen3: HashSet<[char; 3]> = HashSet::new();
        for w in cs.windows(3) {
            tot3 += 1;
            if !seen3.insert([w[0], w[1], w[2]]) {
                rep3 += 1;
            }
        }
        let mut seen2: HashSet<[char; 2]> = HashSet::new();
        for w in cs.windows(2) {
            if is_cjk(w[0]) && is_cjk(w[1]) {
                tot2 += 1;
                if !seen2.insert([w[0], w[1]]) {
                    rep2 += 1;
                }
            }
        }
    }
    let rep_ratio = rep3 as f32 / tot3.max(1) as f32;
    let rep2_ratio = rep2 as f32 / tot2.max(1) as f32;
    if rep_ratio > 0.30 {
        return (0.0, false);
    }

    let mut score = 0.0f32;
    // 1) Fluency & clean Chinese prose structure (0.35 max)
    if is_clean_chinese_prose(ans) {
        score += 0.15;
    }
    if ans.contains('。') {
        score += 0.10;
    }
    // Directly defines/addresses subject
    let defines = ans.contains(subject)
        || ans.contains("是")
        || ans.contains("指")
        || ans.contains("又称")
        || ans.contains("属于");
    if defines {
        score += 0.10;
    }

    // 2) Closed-book factual recall (0.65 max):
    if !keywords.is_empty() {
        let mut hits = 0usize;
        for kw in keywords {
            if !kw.is_empty() && ans.contains(kw.as_str()) {
                hits += 1;
            }
        }
        let denom = keywords.len().min(3) as f32;
        let recall = (hits as f32 / denom).min(1.0);
        score += 0.65 * recall;
    } else if ans.contains(subject) {
        score += 0.30;
    }

    // Deduct stutter repetition penalty if CJK 2-gram reuse > 22%
    if rep2_ratio > 0.22 {
        score -= (rep2_ratio - 0.22) * 0.90;
    }

    (score.clamp(0.0, 1.0), true)
}

/// Curated canonical STEM & knowledge probe questions for consistent live showcase & fact verification.
/// Keywords are purely factual ground-truth domain terms (never trained directly as a cheat list).
pub fn core_showcase_probes() -> Vec<(&'static str, &'static str, Vec<String>)> {
    vec![
        (
            "量子力学",
            "用户：什么是量子力学？\n助手：",
            vec!["物理", "微观", "原子", "粒子", "波函数", "普朗克", "能量", "相对论"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "人工智能",
            "用户：什么是人工智能？\n助手：",
            vec!["计算机", "智能", "学习", "算法", "机器", "系统", "科学", "模拟"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "信息论",
            "用户：什么是信息论？\n助手：",
            vec!["香农", "数学", "通信", "熵", "压缩", "编码", "存储", "传输"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "微积分",
            "用户：请简要介绍一下微积分。\n助手：",
            vec!["微分", "积分", "极限", "变化", "数学", "导数", "函数", "牛顿"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
    ]
}
