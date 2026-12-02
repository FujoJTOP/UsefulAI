use std::collections::{HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct ForagedDoc {
    pub source: String,
    pub query: String,
    pub title: String,
    pub text: String,
    pub discovered_links: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForagerState {
    pub queue: VecDeque<String>,
    pub visited: HashSet<String>,
    #[serde(default)]
    pub seen_titles: HashSet<String>,
    pub total_docs_fetched: usize,
    pub total_chars_accepted: usize,
}

impl Default for ForagerState {
    fn default() -> Self {
        Self::new()
    }
}

impl ForagerState {
    pub fn new() -> Self {
        let seeds = [
            "人工智能",
            "机器学习",
            "深度学习",
            "神经网络",
            "算法",
            "计算机科学",
            "信息论",
            "量子力学",
            "微积分",
            "线性代数",
            "图灵机",
            "计算复杂性理论",
            "动态规划",
            "博弈论",
            "概率论",
            "数论",
            "贝叶斯定理",
            "傅里叶变换",
            "编译原理",
            "操作系统",
            "密码学",
            "神经科学",
            "演化生物学",
            "狭义相对论",
            "广义相对论",
            "热力学第二定律",
            "梯度下降",
            "状态空间模型",
            "循环神经网络",
            "强化学习",
            "逻辑学",
            "形式语言",
            "数据结构",
            "计算机体系结构",
            "非欧几里得几何",
            "拓扑学",
            "统计力学",
            "天体物理学",
            "中国哲学史",
            "分子生物学",
            "基因编辑",
            "电磁学",
            "光学",
            "化学键",
            "有机化学",
            "经济学",
            "宏观经济学",
            "心理学",
            "语言学",
            "天文学",
            "黑洞",
            "量子纠缠",
            "区块链",
            "分布式系统",
            "数据库",
            "图形学",
        ];
        let mut queue = VecDeque::new();
        for s in seeds {
            queue.push_back(s.to_string());
        }
        Self {
            queue,
            visited: HashSet::new(),
            seen_titles: HashSet::new(),
            total_docs_fetched: 0,
            total_chars_accepted: 0,
        }
    }

    pub fn seed_seen_titles(&mut self, seen: &HashSet<String>) {
        for k in seen {
            self.seen_titles.insert(k.clone());
            // Also mark the bare title as visited so we forage fresh concepts immediately!
            if let Some(pos) = k.find(':') {
                let title = &k[pos + 1..];
                if !title.is_empty() {
                    self.visited.insert(title.to_string());
                }
            }
        }
    }

    pub fn push_curiosity(&mut self, topic: String) {
        let clean = topic.trim().to_string();
        if clean.chars().count() < 2 || clean.chars().count() > 24 {
            return;
        }
        if clean.contains(':') || clean.contains("File") || clean.contains("Wikipedia") {
            return;
        }
        if !self.visited.contains(&clean) && !self.queue.iter().any(|x| x == &clean) {
            if self.queue.len() < 512 {
                self.queue.push_back(clean);
            }
        }
    }

    /// Priority-front injection for Socratic Epistemic targets (IllusionExposed / KnownUnknown)!
    pub fn push_priority_front(&mut self, topic: String, allow_deepen: bool) {
        let clean = topic.trim().to_string();
        if clean.chars().count() < 2 || clean.chars().count() > 24 {
            return;
        }
        if clean.contains(':') || clean.contains("File") || clean.contains("Wikipedia") {
            return;
        }
        if !self.visited.contains(&clean) {
            self.queue.retain(|x| x != &clean);
            self.queue.push_front(clean);
            return;
        }
        // If base topic was already visited, search a deeper aspect/principle query!
        if allow_deepen {
            let deep_q = format!("{} 原理", clean);
            if !self.visited.contains(&deep_q) && !self.queue.iter().any(|x| x == &deep_q) {
                self.queue.push_front(deep_q);
            }
        }
    }

    pub fn pop_next_query(&mut self) -> Option<String> {
        while let Some(q) = self.queue.pop_front() {
            if self.visited.insert(q.clone()) {
                return Some(q);
            }
        }
        None
    }
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn http_get(url: &str, timeout_secs: u32) -> Option<String> {
    let output = Command::new("curl.exe")
        .args([
            "-sS",
            "-L",
            "--max-time",
            &timeout_secs.to_string(),
            "-A",
            "UsefulAI-UseQOmega/2.0 (Autonomous Open Research Engine)",
            url,
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn clean_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_nl = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            if !prev_nl && !out.is_empty() {
                out.push('\n');
                prev_nl = true;
            }
            continue;
        }
        // Skip Wikipedia boilerplate headings & references
        if t.starts_with("== 参见")
            || t.starts_with("== 參見")
            || t.starts_with("== 参考")
            || t.starts_with("== 參考")
            || t.starts_with("== 外部")
        {
            break;
        }
        let cleaned = t.replace("===", "").replace("==", "");
        let cleaned = cleaned.trim();
        if !cleaned.is_empty() {
            out.push_str(cleaned);
            out.push('\n');
            prev_nl = false;
        }
    }
    out.trim().to_string()
}

/// Source 1: Chinese Wikipedia open API (search + clean full extract + outgoing links for curiosity graph!)
pub fn fetch_zhwiki(query: &str) -> Option<ForagedDoc> {
    let q_enc = percent_encode(query);
    let search_url = format!(
        "https://zh.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&srlimit=3",
        q_enc
    );
    let sbody = http_get(&search_url, 8)?;
    let sval: Value = serde_json::from_str(&sbody).ok()?;
    let title = sval["query"]["search"][0]["title"].as_str()?.to_string();

    let t_enc = percent_encode(&title);
    let ext_url = format!(
        "https://zh.wikipedia.org/w/api.php?action=query&prop=extracts|links&explaintext=1&exchars=6000&pllimit=16&plnamespace=0&titles={}&format=json",
        t_enc
    );
    let ebody = http_get(&ext_url, 10)?;
    let eval: Value = serde_json::from_str(&ebody).ok()?;
    let pages = eval["query"]["pages"].as_object()?;
    let page = pages.values().next()?;
    let extract = page["extract"].as_str().unwrap_or("");
    let text = clean_text(extract);
    if text.chars().count() < 120 {
        return None;
    }

    let mut links = Vec::new();
    if let Some(arr) = page["links"].as_array() {
        for item in arr {
            if let Some(lt) = item["title"].as_str() {
                links.push(lt.to_string());
            }
        }
    }

    Some(ForagedDoc {
        source: "zhwiki".to_string(),
        query: query.to_string(),
        title,
        text,
        discovered_links: links,
    })
}

/// Source 2: Baidu Baike OpenAPI (structured Chinese encyclopedia summary)
pub fn fetch_baike(query: &str) -> Option<ForagedDoc> {
    let q_enc = percent_encode(query);
    let url = format!(
        "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?scope=103&format=json&appid=379020&bk_key={}&bk_length=1200",
        q_enc
    );
    let body = http_get(&url, 8)?;
    let val: Value = serde_json::from_str(&body).ok()?;
    let title = val["title"].as_str()?.to_string();
    let abstract_txt = val["abstract"].as_str().unwrap_or("");
    let mut text = format!("{}：{}", title, abstract_txt);
    if let Some(cards) = val["card"].as_array() {
        for card in cards.iter().take(12) {
            if let (Some(k), Some(arr)) = (card["name"].as_str(), card["value"].as_array()) {
                let vals: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                if !vals.is_empty() {
                    text.push_str(&format!("\n{}：{}", k, vals.join("、")));
                }
            }
        }
    }
    // Strip any inline HTML tags from baike values
    let mut clean = String::with_capacity(text.len());
    let mut in_tag = false;
    for c in text.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => clean.push(c),
            _ => {}
        }
    }
    if clean.chars().count() < 80 {
        return None;
    }
    Some(ForagedDoc {
        source: "baike".to_string(),
        query: query.to_string(),
        title,
        text: clean,
        discovered_links: Vec::new(),
    })
}

/// Source 3: arXiv Open API (cutting-edge STEM/AI/Math abstracts & concepts)
pub fn fetch_arxiv(query: &str) -> Option<ForagedDoc> {
    let q_enc = percent_encode(query);
    let url = format!(
        "https://export.arxiv.org/api/query?search_query=all:{}&start=0&max_results=2",
        q_enc
    );
    let xml = http_get(&url, 10)?;
    let mut combined = String::new();
    let mut first_title = String::new();
    for entry in xml.split("<entry>").skip(1) {
        let title = extract_xml_tag(entry, "title").unwrap_or_default();
        let summary = extract_xml_tag(entry, "summary").unwrap_or_default();
        let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
        let summary = summary.split_whitespace().collect::<Vec<_>>().join(" ");
        if title.is_empty() || summary.len() < 80 {
            continue;
        }
        if first_title.is_empty() {
            first_title = title.clone();
        }
        combined.push_str(&format!("论文标题：{}\n摘要：{}\n\n", title, summary));
    }
    if combined.len() < 120 {
        return None;
    }
    Some(ForagedDoc {
        source: "arxiv".to_string(),
        query: query.to_string(),
        title: first_title,
        text: combined.trim().to_string(),
        discovered_links: Vec::new(),
    })
}

fn extract_xml_tag(src: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let s = src.find(&open)? + open.len();
    let e = src[s..].find(&close)? + s;
    Some(src[s..e].to_string())
}

/// Extract clean Chinese concept phrases from model-generated text or high-loss segments
/// so the AI autonomously discovers what concepts to search the web for next!
pub fn extract_curiosity_phrases(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    // 1) Look for quoted book/concept titles like 《...》 or “...” or 「...」
    for (open, close) in [('《', '》'), ('「', '」'), ('“', '”')] {
        let mut rest = text;
        while let Some(i) = rest.find(open) {
            let after = &rest[i + open.len_utf8()..];
            if let Some(j) = after.find(close) {
                let inner = after[..j].trim();
                let cc = inner.chars().count();
                if (2..=12).contains(&cc) && inner.chars().all(|c| !c.is_control()) {
                    out.push(inner.to_string());
                }
                rest = &after[j + close.len_utf8()..];
            } else {
                break;
            }
        }
    }
    // 2) Extract 2-5 char CJK phrases before "是" / "的" as secondary concepts
    for clause in text.split(|c: char| matches!(c, '，' | '。' | '、' | '\n' | '：' | '；')) {
        if let Some(pos) = clause.find('是') {
            let prefix = clause[..pos].trim();
            let cc = prefix.chars().count();
            if (2..=6).contains(&cc)
                && prefix.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            {
                out.push(prefix.to_string());
            }
        }
    }
    out
}

/// Run one autonomous web foraging burst (fetches `n_queries` topics in parallel across Wikipedia + Baike + arXiv!)
pub fn forage_burst(state: &mut ForagerState, n_queries: usize, arxiv_topic: Option<&str>) -> Vec<ForagedDoc> {
    let mut queries = Vec::new();
    for _ in 0..n_queries {
        if let Some(q) = state.pop_next_query() {
            queries.push(q);
        }
    }
    let arxiv_q = arxiv_topic.and_then(|s| {
        let key = format!("arxiv_q:{}", s);
        if state.visited.insert(key) {
            Some(s.to_string())
        } else {
            None
        }
    });

    let docs: Vec<ForagedDoc> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for q in queries {
            handles.push(s.spawn(move || {
                let mut found = Vec::new();
                if let Some(d) = fetch_zhwiki(&q) {
                    found.push(d);
                } else if let Some(d) = fetch_baike(&q) {
                    found.push(d);
                }
                found
            }));
        }
        if let Some(aq) = arxiv_q {
            handles.push(s.spawn(move || {
                fetch_arxiv(&aq).into_iter().collect::<Vec<_>>()
            }));
        }
        let mut all = Vec::new();
        for h in handles {
            if let Ok(mut v) = h.join() {
                all.append(&mut v);
            }
        }
        all
    });

    let mut fresh = Vec::new();
    for d in docs {
        let key = format!("{}:{}", d.source, d.title.trim());
        for link in &d.discovered_links {
            state.push_curiosity(link.clone());
        }
        if state.seen_titles.insert(key) {
            state.total_docs_fetched += 1;
            fresh.push(d);
        }
    }
    fresh
}

pub fn append_web_knowledge(path: &Path, doc: &ForagedDoc, bpb: f32) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(
            f,
            "\n\n### [{}] {} (query={}, bpb={:.3})\n{}",
            doc.source, doc.title, doc.query, bpb, doc.text
        );
    }
}
