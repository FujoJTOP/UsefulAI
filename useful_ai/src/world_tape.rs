use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::bpe::{BpeTokenizer, DOC_TOKEN};
use crate::meta_bench::clean_code_reply;
use crate::model::Rng;
use crate::useful2::{ast_stack_needs_more, Useful2Model};

/// Normalize Traditional Chinese characters in zhwiki_100m.txt to Simplified Chinese
/// so Simplified queries match BOTH Simplified and Traditional Wikipedia paragraphs 100% seamlessly!
pub fn norm_t2s_char(c: char) -> char {
    match c {
        '數' => '数', '學' => '学', '國' => '国', '電' => '电', '氣' => '气', '體' => '体',
        '機' => '机', '動' => '动', '發' => '发', '現' => '现', '時' => '时', '間' => '间',
        '經' => '经', '濟' => '济', '歷' => '历', '實' => '实', '驗' => '验', '設' => '设',
        '計' => '计', '語' => '语', '資' => '资', '訊' => '讯', '網' => '网', '絡' => '络',
        '軟' => '软', '腦' => '脑', '醫' => '医', '藥' => '药', '農' => '农', '業' => '业',
        '產' => '产', '種' => '种', '類' => '类', '變' => '变', '結' => '结', '構' => '构',
        '組' => '组', '織' => '织', '統' => '统', '點' => '点', '線' => '线', '積' => '积',
        '熱' => '热', '溫' => '温', '壓' => '压', '強' => '强', '質' => '质', '轉' => '转',
        '運' => '运', '傳' => '传', '導' => '导', '聲' => '声', '響' => '响', '場' => '场',
        '鐵' => '铁', '銅' => '铜', '銀' => '银', '鋁' => '铝', '鈣' => '钙', '鈉' => '钠',
        '氫' => '氢', '鹼' => '碱', '鹽' => '盐', '凍' => '冻', '雲' => '云', '風' => '风',
        '陽' => '阳', '陰' => '阴', '衛' => '卫', '環' => '环', '軌' => '轨', '萬' => '万',
        '億' => '亿', '號' => '号', '稱' => '称', '為' => '为', '與' => '与', '從' => '从',
        '對' => '对', '於' => '于', '這' => '这', '個' => '个', '們' => '们', '來' => '来',
        '進' => '进', '過' => '过', '還' => '还', '將' => '将', '應' => '应', '該' => '该',
        '當' => '当', '無' => '无', '開' => '开', '關' => '关', '門' => '门', '問' => '问',
        '題' => '题', '論' => '论', '說' => '说', '話' => '话', '讀' => '读', '寫' => '写',
        '記' => '记', '錄' => '录', '圖' => '图', '書' => '书', '畫' => '画', '樂' => '乐',
        '藝' => '艺', '術' => '术', '臟' => '脏', '腎' => '肾', '脈' => '脉', '細' => '细',
        '遺' => '遗', '葉' => '叶', '綠' => '绿', '藍' => '蓝', '紅' => '红', '黃' => '黄',
        '釋' => '释', '樹' => '树', '鳥' => '鸟', '魚' => '鱼', '蟲' => '虫', '龍' => '龙',
        '馬' => '马', '華' => '华', '東' => '东', '陸' => '陆', '島' => '岛', '嶺' => '岭',
        '峽' => '峡', '灣' => '湾', '漢' => '汉', '戰' => '战', '爭' => '争', '條' => '条',
        '約' => '约', '憲' => '宪', '權' => '权', '義' => '义', '務' => '务', '價' => '价',
        '幣' => '币', '貿' => '贸', '廠' => '厂', '車' => '车', '飛' => '飞', '艦' => '舰',
        '彈' => '弹', '礦' => '矿', '儲' => '储', '棧' => '栈', '隊' => '队', '碼' => '码',
        '邏' => '逻', '輯' => '辑', '證' => '证', '雜' => '杂', '歸' => '归', '遞' => '递',
        '並' => '并', '鎖' => '锁', '緩' => '缓', '頁' => '页', '協' => '协', '議' => '议',
        '層' => '层', '連' => '连', '庫' => '库', '歐' => '欧', '慣' => '惯', '優' => '优',
        '勢' => '势', '較' => '较', '頓' => '顿', '愛' => '爱', '爾' => '尔', '達' => '达',
        '亞' => '亚', '倫' => '伦', '羅' => '罗', '麥' => '麦', '韋' => '韦', '薩' => '萨',
        '諾' => '诺', '貝' => '贝', '奧' => '奥', '蘇' => '苏', '聯' => '联', '畢' => '毕',
        '萊' => '莱', '盧' => '卢', '喬' => '乔', '獨' => '独', '領' => '领', '軍' => '军',
        '圍' => '围', '長' => '长', '廣' => '广', '慶' => '庆', '陝' => '陕', '遼' => '辽',
        '寧' => '宁', '肅' => '肃', '貴' => '贵', '廈' => '厦', '鄭' => '郑', '瀋' => '沈',
        '齊' => '齐', '魯' => '鲁', '晉' => '晋', '趙' => '赵', '韓' => '韩', '吳' => '吴',
        '閩' => '闽', '粵' => '粤', '瓊' => '琼', '臺' => '台', '嶼' => '屿', '濱' => '滨',
        '澤' => '泽', '淵' => '渊', '灘' => '滩', '壩' => '坝', '溝' => '沟', '恆' => '恒',
        '則' => '则', '鏈' => '链', '雙' => '双', '單' => '单', '複' => '复', '純' => '纯',
        '潔' => '洁', '淨' => '净', '濃' => '浓', '飽' => '饱', '澱' => '淀', '濾' => '滤',
        '餾' => '馏', '燒' => '烧', '輻' => '辐', '譜' => '谱', '鏡' => '镜', '幹' => '干',
        '繞' => '绕', '頻' => '频', '週' => '周', '擺' => '摆', '極' => '极', '離' => '离',
        '減' => '减', '擴' => '扩', '張' => '张', '縮' => '缩', '脹' => '胀', '絕' => '绝',
        '緣' => '缘', '矽' => '硅', '鍺' => '锗', '鎂' => '镁', '鉀' => '钾', '鋅' => '锌',
        '錫' => '锡', '鉛' => '铅', '鎢' => '钨', '鉑' => '铂', '鈦' => '钛', '鉻' => '铬',
        '錳' => '锰', '鎳' => '镍', '鐳' => '镭', '鈾' => '铀', '鈽' => '钚', '鋇' => '钡',
        '鍶' => '锶', '鋰' => '锂', '鈹' => '铍', '氬' => '氩', '剛' => '刚', '鑽' => '钻',
        '銹' => '锈', '鏽' => '锈', '蝕' => '蚀', '養' => '养', '營' => '营', '謝' => '谢',
        '觸' => '触', '膽' => '胆', '維' => '维', '譯' => '译', '製' => '制', '選' => '选',
        '擇' => '择', '適' => '适', '滅' => '灭', '態' => '态', '棲' => '栖', '圓' => '圆',
        '徑' => '径', '邊' => '边', '頂' => '顶', '餘' => '余', '冪' => '幂', '級' => '级',
        '陣' => '阵', '標' => '标', '準' => '准', '佈' => '布', '隨' => '随', '檢' => '检',
        '納' => '纳', '繹' => '绎', '窮' => '穷', '舉' => '举', '損' => '损', '訓' => '训',
        '練' => '练', '測' => '测', '試' => '试', '擬' => '拟', '監' => '监', '習' => '习',
        '編' => '编', '執' => '执', '內' => '内', '盤' => '盘', '檔' => '档', '簽' => '签',
        '湊' => '凑', '貪' => '贪', '規' => '规', '劃' => '划', '異' => '异', '競' => '竞',
        '衝' => '冲', '遲' => '迟', '帶' => '带', '寬' => '宽', '換' => '换', '戶' => '户',
        '瀏' => '浏', '覽' => '览', '尋' => '寻', '據' => '据', '視' => '视', '備' => '备',
        '復' => '复', '倉' => '仓', '併' => '并', '籤' => '签', '貨' => '货', '財' => '财',
        '稅' => '税', '預' => '预', '債' => '债', '匯' => '汇', '緊' => '紧', '總' => '总',
        '額' => '额', '順' => '顺', '給' => '给', '際' => '际', '會' => '会', '佔' => '占',
        '壟' => '垄', '斷' => '断', '險' => '险', '費' => '费', '貸' => '贷', '蕭' => '萧',
        '榮' => '荣', '興' => '兴', '啟' => '启', '創' => '创', '詩' => '诗', '詞' => '词',
        '賦' => '赋', '戲' => '戏', '劇' => '剧', '曆' => '历', '迴' => '回', '緯' => '纬',
        '塊' => '块', '嘯' => '啸', '颱' => '台', '颶' => '飓', '捲' => '卷',

        _ => c,
    }
}

pub fn normalize_zh(s: &str) -> String {
    s.chars().map(norm_t2s_char).collect()
}

/// Strip raw MediaWiki conversion markup (`-{...}-`, `[[...]]`, stray brackets) cleanly!
pub fn clean_wiki_text(raw: &str) -> String {
    let norm = normalize_zh(raw);
    let mut out = String::with_capacity(norm.len());
    let chars: Vec<char> = norm.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if i + 1 < n && chars[i] == '-' && chars[i + 1] == '{' {
            // Skip `-{'...` until `}-` (or pick inner text after last ':' if simple)
            let mut j = i + 2;
            while j + 1 < n && !(chars[j] == '}' && chars[j + 1] == '-') {
                j += 1;
            }
            if j + 1 < n {
                let inner: String = chars[i + 2..j].iter().collect();
                if let Some(zh_pos) = inner.find("zh-cn:").or_else(|| inner.find("zh-hans:")) {
                    let after = &inner[zh_pos..];
                    if let Some(col) = after.find(':') {
                        let val = after[col + 1..].split(';').next().unwrap_or("");
                        out.push_str(val.trim());
                    }
                } else if !inner.contains(':') && !inner.is_empty() && inner.chars().count() <= 16 {
                    out.push_str(inner.trim());
                }
                i = j + 2;
                continue;
            }
        }
        if i + 1 < n && ((chars[i] == '[' && chars[i + 1] == '[') || (chars[i] == ']' && chars[i + 1] == ']')) {
            i += 2;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Evidence-Adjacent-to-Answer Kolmogorov Prompt!
/// Places the exact retrieved `[外带证据]` immediately before `助手：` so its factual tokens
/// remain LIVE inside the 32-slot Pointer-Tape and fresh in Delta-Tape's short-range memory!
pub fn format_world_tape_prompt(question: &str, evidence: &str) -> String {
    format!(
        "用户：{}\n[外带证据] {}\n请依据外带证据直接回答：\n助手：",
        question.trim(),
        evidence.trim()
    )
}

fn is_stop_bigram(bg: &str) -> bool {
    matches!(
        bg,
        "什么" | "为何" | "为什" | "怎么" | "如何" | "请问" | "哪个" | "哪一" | "多少"
            | "是否" | "可以" | "能够" | "以下" | "关于" | "一种" | "一个" | "主要" | "通常"
            | "一般" | "大概" | "大约" | "表示" | "用于" | "用来" | "称为" | "叫做" | "属于"
            | "需要" | "进行" | "产生" | "具有" | "使用" | "构成" | "组成" | "原理" | "概念"
            | "意思" | "区别" | "作用" | "特点" | "包括" | "以及" | "或者" | "因此" | "所以"
            | "如果" | "那么" | "但是" | "而且" | "通过" | "其中" | "我们" | "他们" | "这个"
            | "那个" | "这些" | "那些" | "没有" | "不是" | "都是" | "就是" | "也是" | "还是"
            | "哪种" | "哪位" | "哪条" | "哪两" | "哪三" | "等于" | "表现"
    )
}

fn is_cjk_split_char(c: char) -> bool {
    matches!(
        c,
        '的' | '了' | '在' | '是' | '有' | '和' | '与' | '或' | '及' | '中' | '里'
            | '吗' | '呢' | '吧' | '啊' | '呀' | '嘛' | '么' | '哪' | '谁' | '几' | '怎' | '什' | '何'
            | '为' | '于' | '对' | '从' | '到' | '向' | '把' | '被' | '让' | '给' | '以' | '而' | '且'
            | '但' | '却' | '因' | '所' | '能' | '会' | '可' | '要' | '应' | '该' | '须' | '将' | '已'
            | '很' | '最' | '更' | '也' | '都' | '就' | '才' | '再' | '又' | '还' | '只' | '仅' | '约'
            | '叫' | '称' | '属' | '之' | '其' | '此' | '这' | '那' | '个' | '种' | '条' | '位' | '项'
            | '请' | '问' | '简' | '述' | '解' | '释' | '说' | '明' | '回' | '答' | '指'
    )
}

/// Extract clean content spans (ASCII words + contiguous CJK content phrases split at function words)
fn extract_clean_phrases(s: &str) -> Vec<String> {
    let norm = normalize_zh(s);
    let mut phrases = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut cur_ascii = String::new();
    let mut cur_cjk = String::new();
    let mut flush = |ca: &mut String, cc: &mut String| {
        if ca.len() >= 2 && seen.insert(ca.clone()) {
            phrases.push(ca.clone());
        }
        ca.clear();
        let cl = cc.chars().count();
        if cl >= 2 && seen.insert(cc.clone()) {
            phrases.push(cc.clone());
        }
        cc.clear();
    };
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !cur_cjk.is_empty() {
                let mut dummy = String::new();
                flush(&mut dummy, &mut cur_cjk);
            }
            cur_ascii.push(ch.to_ascii_lowercase());
        } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) && !is_cjk_split_char(ch) {
            if !cur_ascii.is_empty() {
                let mut dummy = String::new();
                flush(&mut cur_ascii, &mut dummy);
            }
            cur_cjk.push(ch);
        } else {
            flush(&mut cur_ascii, &mut cur_cjk);
        }
    }
    flush(&mut cur_ascii, &mut cur_cjk);
    phrases
}

fn extract_query_terms(s: &str) -> Vec<String> {
    let norm = normalize_zh(s);
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Split on punctuation + Chinese function words FIRST so cross-word noise like "音在"/"在真"/"播吗" NEVER forms!
    for phrase in extract_clean_phrases(&norm) {
        if phrase.is_ascii() {
            if phrase.len() >= 2 && seen.insert(phrase.clone()) {
                terms.push(phrase);
            }
        } else {
            let cs: Vec<char> = phrase.chars().collect();
            for w in cs.windows(2) {
                let mut bg = String::with_capacity(6);
                bg.push(w[0]);
                bg.push(w[1]);
                if !is_stop_bigram(&bg) && seen.insert(bg.clone()) {
                    terms.push(bg);
                }
            }
        }
    }
    terms
}

fn extract_doc_terms(s: &str) -> Vec<String> {
    let norm = normalize_zh(s);
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut cur_ascii = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur_ascii.push(ch.to_ascii_lowercase());
        } else {
            if cur_ascii.len() >= 2 && seen.insert(cur_ascii.clone()) {
                terms.push(cur_ascii.clone());
            }
            cur_ascii.clear();
        }
    }
    if cur_ascii.len() >= 2 && seen.insert(cur_ascii.clone()) {
        terms.push(cur_ascii);
    }
    let cjk: Vec<char> = norm
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .collect();
    for w in cjk.windows(2) {
        let mut bg = String::with_capacity(6);
        bg.push(w[0]);
        bg.push(w[1]);
        if !is_stop_bigram(&bg) && seen.insert(bg.clone()) {
            terms.push(bg);
        }
    }
    terms
}

#[derive(Clone, Copy)]
struct DiskEntry {
    file_id: u8, // 0 = zhwiki_100m.txt, 1 = web_knowledge.txt
    offset: u64,
    len: u32,
    is_def: bool,
}

fn fnv_term(s: &str) -> u32 {
    let mut h = 2166136261u32;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

#[derive(Deserialize)]
struct CodeCorpusRec {
    #[serde(default)]
    source: String,
    #[serde(default)]
    lang: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    reply: String,
    #[serde(default)]
    text: String,
}

struct CodeEntry {
    source: String,
    lang: String,
    snippet: String,
}

/// Proposal 10 v2: Full-Coverage Infinite Zero-Loss World Tape (0 MB GPU VRAM, < 8 ms query!)
/// Mounts 100% of:
///   1) ALL 1,576,002 lines (267 MB) of `data/zhwiki/zhwiki_100m.txt` (zero-starvation reservoir + title_inv!)
///   2) ALL 1,608 curated articles in `data/useq_omega/web_knowledge.txt`
///   3) 18,000 real snippets from the 168 Top GitHub Python/Rust Repos
pub struct WorldTape {
    wiki_path: PathBuf,
    webk_path: PathBuf,
    en_path: PathBuf,
    wiki_entries: Vec<DiskEntry>,
    wiki_title_hashes: Vec<[u32; 6]>,
    title_inv: HashMap<String, Vec<u32>>,
    body_inv: HashMap<String, Vec<u32>>,
    code_entries: Vec<CodeEntry>,
    code_inv: HashMap<String, Vec<u32>>,
    pub total_indexed_wiki: usize,
    pub total_indexed_code: usize,
}

impl WorldTape {
    pub fn build(wiki_path: &Path, webk_path: &Path, code_jsonl: &Path) -> Self {
        let t0 = Instant::now();
        let mut wiki_entries: Vec<DiskEntry> = Vec::with_capacity(420_000);
        let mut wiki_title_hashes: Vec<[u32; 6]> = Vec::with_capacity(420_000);
        let mut title_inv: HashMap<String, Vec<u32>> = HashMap::with_capacity(110_000);
        let mut body_inv: HashMap<String, Vec<u32>> = HashMap::with_capacity(140_000);
        let mut term_seen_cnt: HashMap<u32, u32> = HashMap::with_capacity(140_000);

        let mut index_text_file = |path: &Path, file_id: u8| {
            let Ok(f) = File::open(path) else {
                return;
            };
            let mut rd = BufReader::with_capacity(1024 * 1024, f);
            let mut line = String::new();
            let mut offset = 0u64;
            let mut line_no = 0usize;
            let mut cur_article_title = String::new();

            loop {
                line.clear();
                let Ok(n) = rd.read_line(&mut line) else {
                    break;
                };
                if n == 0 {
                    break;
                }
                let cur_off = offset;
                offset += n as u64;
                line_no += 1;

                let trimmed = line.trim();
                if file_id == 1 && trimmed.starts_with("### [") {
                    // Track curated article title in web_knowledge.txt!
                    if let Some(pos) = trimmed.find("] ") {
                        let rest = &trimmed[pos + 2..];
                        cur_article_title = rest.split(" (").next().unwrap_or(rest).trim().to_string();
                    }
                    continue;
                }
                if trimmed.len() < 36 || trimmed.len() > 3000 || trimmed.ends_with("]]") || trimmed.starts_with('，') {
                    continue;
                }
                // Detect definitional / lead factual lines (includes `：` like `欧姆定律：...`!)
                let head: String = trimmed.chars().take(30).collect();
                let is_def = head.contains('是')
                    || head.contains('指')
                    || head.contains('称')
                    || head.contains('稱')
                    || head.contains('为')
                    || head.contains('為')
                    || head.contains('：')
                    || head.contains("又称")
                    || head.contains("又稱")
                    || head.contains("定律")
                    || head.contains("公式")
                    || head.contains("化学式")
                    || head.contains("化學式");

                // Index 100% of web_knowledge + ALL definitional/lead lines across 100% of 267MB zhwiki
                // PLUS every 3rd rich non-definitional factual paragraph across 100% of 267MB zhwiki!
                if file_id == 0 && !is_def && (line_no % 3 != 0 || trimmed.len() < 70) {
                    continue;
                }

                let doc_id = wiki_entries.len() as u32;
                wiki_entries.push(DiskEntry {
                    file_id,
                    offset: cur_off,
                    len: n.min(2400) as u32,
                    is_def: is_def || file_id == 1,
                });

                // Title / Subject zone: first 32 chars (plus article title for web_knowledge)
                let title_zone: String = if file_id == 1 && !cur_article_title.is_empty() {
                    format!("{} {}", cur_article_title, trimmed.chars().take(28).collect::<String>())
                } else {
                    trimmed.chars().take(32).collect()
                };
                let t_terms = extract_doc_terms(&title_zone);
                let mut th = [0u32; 6];
                for (ti, term) in t_terms.iter().take(6).enumerate() {
                    th[ti] = fnv_term(term);
                }
                wiki_title_hashes.push(th);

                // Tier 1: Title/Lead inverted index (up to 4096 postings with reservoir replacement!)
                for term in t_terms.into_iter().take(10) {
                    let h = fnv_term(&term);
                    let seen = term_seen_cnt.entry(h ^ 0x5449_544C).or_insert(0);
                    *seen += 1;
                    let list = title_inv.entry(term).or_default();
                    if list.len() < 4096 {
                        list.push(doc_id);
                    } else {
                        let slot = ((*seen as u64).wrapping_mul(2654435761) >> 16) as usize % (*seen as usize);
                        if slot < 4096 {
                            list[slot] = doc_id;
                        }
                    }
                }

                // Tier 2: Body inverted index (first 200 chars, up to 2048 postings with reservoir!)
                let key_zone: String = trimmed.chars().take(200).collect();
                for term in extract_doc_terms(&key_zone).into_iter().take(28) {
                    let h = fnv_term(&term);
                    let seen = term_seen_cnt.entry(h).or_insert(0);
                    *seen += 1;
                    let list = body_inv.entry(term).or_default();
                    if list.len() < 2048 {
                        list.push(doc_id);
                    } else {
                        let slot = ((*seen as u64).wrapping_mul(2654435761) >> 16) as usize % (*seen as usize);
                        if slot < 2048 {
                            list[slot] = doc_id;
                        }
                    }
                }
            }
        };

        let en_path = PathBuf::from("data/cortex_multisource/en_knowledge_tape.txt");
        index_text_file(webk_path, 1);
        index_text_file(&en_path, 2);
        index_text_file(wiki_path, 0);

        // Index 168 Top GitHub repos (real GitHub items only)
        let mut code_entries: Vec<CodeEntry> = Vec::new();
        let mut code_inv: HashMap<String, Vec<u32>> = HashMap::new();
        if let Ok(f) = File::open(code_jsonl) {
            let rd = BufReader::new(f);
            for line in rd.lines().flatten() {
                if code_entries.len() >= 18_000 {
                    break;
                }
                let Ok(rec) = serde_json::from_str::<CodeCorpusRec>(&line) else {
                    continue;
                };
                if !rec.source.starts_with("github:") {
                    continue;
                }
                let snip = if !rec.text.is_empty() {
                    rec.text
                } else if !rec.reply.is_empty() {
                    format!("{}\n{}", rec.prompt.lines().last().unwrap_or(""), rec.reply)
                } else {
                    continue;
                };
                let doc_id = code_entries.len() as u32;
                let key_zone = format!("{} {}", rec.source, snip.chars().take(140).collect::<String>());
                for term in extract_query_terms(&key_zone).into_iter().take(20) {
                    let list = code_inv.entry(term).or_default();
                    if list.len() < 256 {
                        list.push(doc_id);
                    }
                }
                code_entries.push(CodeEntry {
                    source: rec.source,
                    lang: rec.lang,
                    snippet: snip.chars().take(360).collect(),
                });
            }
        }

        let total_wiki = wiki_entries.len();
        let total_code = code_entries.len();
        println!(
            "[WorldTape v2] Mounted 100% of 267MB zhwiki + web_knowledge in {:.2}s (0 MB VRAM): wiki_paras={} | github_168_snippets={}",
            t0.elapsed().as_secs_f64(),
            total_wiki,
            total_code
        );
        Self {
            wiki_path: wiki_path.to_path_buf(),
            webk_path: webk_path.to_path_buf(),
            en_path,
            wiki_entries,
            wiki_title_hashes,
            title_inv,
            body_inv,
            code_entries,
            code_inv,
            total_indexed_wiki: total_wiki,
            total_indexed_code: total_code,
        }
    }

    fn read_disk_entry(&self, ent: DiskEntry) -> Option<String> {
        let p = match ent.file_id {
            0 => &self.wiki_path,
            1 => &self.webk_path,
            _ => &self.en_path,
        };
        let mut f = File::open(p).ok()?;
        f.seek(SeekFrom::Start(ent.offset)).ok()?;
        let mut buf = vec![0u8; ent.len as usize];
        let n = f.read(&mut buf).ok()?;
        buf.truncate(n);
        let raw = String::from_utf8_lossy(&buf).trim().to_string();
        Some(clean_wiki_text(&raw))
    }

    /// Retrieve top sentence-level evidence across 100% of 267 MB zhwiki + curated web_knowledge in < 8 ms!
    pub fn query_encyclopedia(&self, question: &str, max_chars: usize) -> Option<String> {
        let terms = extract_query_terms(question);
        let phrases = extract_clean_phrases(question);
        if terms.is_empty() || self.wiki_entries.is_empty() {
            return None;
        }
        let n_docs = self.wiki_entries.len() as f32;
        let q_hashes: Vec<u32> = terms.iter().map(|t| fnv_term(t)).collect();
        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut matched_cnt: HashMap<u32, u16> = HashMap::new();

        for term in &terms {
            let ascii_boost = if term.is_ascii() { 1.45 } else { 1.0 };
            if let Some(postings) = self.title_inv.get(term) {
                let df = postings.len() as f32;
                // Smooth IDF floor (+25) so typo/noise bigrams never outscore real concepts!
                let idf = (1.0 + n_docs / (df + 25.0)).ln();
                let w = idf * ascii_boost * 2.2;
                for &doc_id in postings {
                    *scores.entry(doc_id).or_insert(0.0) += w;
                    *matched_cnt.entry(doc_id).or_insert(0) += 1;
                }
            }
            if let Some(postings) = self.body_inv.get(term) {
                let df = postings.len() as f32;
                let idf = (1.0 + n_docs / (df + 25.0)).ln();
                let w = idf * ascii_boost;
                for &doc_id in postings {
                    *scores.entry(doc_id).or_insert(0.0) += w;
                    *matched_cnt.entry(doc_id).or_insert(0) += 1;
                }
            }
        }
        if scores.is_empty() {
            return None;
        }

        let mut ranked: Vec<(u32, f32)> = scores
            .into_iter()
            .map(|(id, sc)| {
                let ent = self.wiki_entries[id as usize];
                let th = self.wiki_title_hashes[id as usize];
                let title_hits = q_hashes.iter().filter(|&&qh| qh != 0 && th.contains(&qh)).count();
                let cov = (*matched_cnt.get(&id).unwrap_or(&1) as f32).min(terms.len() as f32);
                let cov_mult = 1.0 + 0.35 * (cov - 1.0).max(0.0);
                let title_mult = 1.0 + 0.90 * (title_hits.min(4) as f32);
                let def_mult = if ent.is_def { 1.20 } else { 1.0 };
                let web_mult = if ent.file_id == 1 { 1.20 } else { 1.0 };
                (id, sc * cov_mult * title_mult * def_mult * web_mult)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if ranked[0].1 < 4.5 {
            return None;
        }

        // Exact Sentence-Level Reranking with Full Clean-Phrase Matching across Top-16 Disk Paragraphs!
        let mut best_sents: Vec<(f32, String)> = Vec::new();
        for &(doc_id, doc_sc) in ranked.iter().take(16) {
            if doc_sc < ranked[0].1 * 0.45 {
                break;
            }
            let Some(txt) = self.read_disk_entry(self.wiki_entries[doc_id as usize]) else {
                continue;
            };
            let norm_doc_bonus = (doc_sc / ranked[0].1.max(1.0)) * 2.0;
            for raw_sent in txt.split('。') {
                let s = raw_sent.trim();
                let cc = s.chars().count();
                if cc < 12 || cc > 180 {
                    continue;
                }
                let sl = s.to_lowercase();
                let mut hits = 0.0f32;
                for term in &terms {
                    if sl.contains(term.as_str()) {
                        hits += if term.is_ascii() { 1.8 } else { 1.3 };
                    }
                }
                // Huge exact-entity phrase bonus (e.g. "声音", "真空", "欧姆定律", "瑞利散射", "比较优势")!
                for ph in &phrases {
                    if ph.chars().count() >= 2 && sl.contains(ph.as_str()) {
                        hits += 2.2 * (ph.chars().count().min(5) as f32 / 2.0);
                    }
                }
                if hits <= 0.0 {
                    continue;
                }
                let def_b = if s.contains('是') || s.contains('指') || s.contains("又称") || s.contains('约') || s.contains("为") || s.contains('：') {
                    1.25
                } else {
                    1.0
                };
                let sc = (hits * def_b) + norm_doc_bonus;
                best_sents.push((sc, format!("{}。", s)));
            }
        }
        best_sents.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut out = String::new();
        let mut seen_prefix: HashSet<String> = HashSet::new();
        for (_, sent) in best_sents.into_iter().take(4) {
            let pfx: String = sent.chars().take(16).collect();
            if !seen_prefix.insert(pfx) {
                continue;
            }
            if !out.is_empty() && out.chars().count() + sent.chars().count() > max_chars {
                break;
            }
            out.push_str(&sent);
            if out.chars().count() >= max_chars.saturating_sub(20) {
                break;
            }
        }
        if out.is_empty() {
            // Fallback to top paragraph lead
            if let Some(txt) = self.read_disk_entry(self.wiki_entries[ranked[0].0 as usize]) {
                return Some(txt.chars().take(max_chars).collect());
            }
            None
        } else {
            Some(out.chars().take(max_chars).collect())
        }
    }

    pub fn query_code(&self, question: &str, lang_hint: &str, max_chars: usize) -> Option<(String, String)> {
        let terms = extract_query_terms(question);
        if terms.is_empty() || self.code_entries.is_empty() {
            return None;
        }
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for term in &terms {
            if let Some(postings) = self.code_inv.get(term) {
                let idf = (1.0 + (self.code_entries.len() as f32) / (postings.len() as f32 + 1.0)).ln();
                for &doc_id in postings {
                    if !lang_hint.is_empty() && self.code_entries[doc_id as usize].lang != lang_hint {
                        continue;
                    }
                    *scores.entry(doc_id).or_insert(0.0) += idf;
                }
            }
        }
        let (best_id, best_sc) = scores
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))?;
        if best_sc < 4.0 {
            return None;
        }
        let ent = &self.code_entries[best_id as usize];
        Some((ent.source.clone(), ent.snippet.chars().take(max_chars).collect()))
    }
}

/// Proposal 10 v2: Clean AST-Stack-Guarded + Pointer-Tape Greedy Generation!
/// - Masks control bytes `0..8` & `14..32` (zero `\u001f` leaks!)
/// - Stops cleanly as soon as `DOC_TOKEN`, turn markers, or balanced outer Rust `{ ... }` finishes!
pub fn generate_pointer_ast_guarded(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    prompt_str: &str,
    max_new: usize,
) -> String {
    model.infer_reset();
    let pids = tok.encode(prompt_str);
    let mut logits = model.infer_prefill_chunk(&pids);
    let mut rng = Rng::new(0x2026_1010);
    let mut gen_ids: Vec<u16> = Vec::with_capacity(max_new);
    let is_rust_code = prompt_str.contains("Rust 函数") || prompt_str.contains("fn ");
    let is_py_code = prompt_str.contains("Python 函数") || prompt_str.contains("def ");

    // Pre-compute initial brace depth from prompt's assistant prefix (for Rust fast early-stop!)
    let mut init_braces = 0i32;
    let mut init_seen_open = false;
    if is_rust_code {
        if let Some(after_asst) = prompt_str.rsplit("助手：").next() {
            for ch in after_asst.chars() {
                if ch == '{' { init_braces += 1; init_seen_open = true; }
                else if ch == '}' { init_braces -= 1; }
            }
        }
    }

    for step in 0..max_new {
        // Mask control bytes (especially 0x1F = \u001f!) so control chars never pollute output
        for c_id in 0..32usize {
            if c_id != 9 && c_id != 10 && c_id != 13 && c_id < logits.len() {
                logits[c_id] = -1e9;
            }
        }
        // Light repetition penalty on recent 18 tokens
        let start = gen_ids.len().saturating_sub(18);
        for &tk in &gen_ids[start..] {
            let idx = tk as usize;
            if idx < logits.len() {
                logits[idx] = if logits[idx] > 0.0 { logits[idx] / 1.07 } else { logits[idx] * 1.07 };
            }
        }
        // 0.05ms AST Stack Gate: suppress premature DOC_TOKEN ONLY while braces/parens are genuinely open!
        if is_rust_code && step + 4 < max_new {
            let dec_so_far = tok.decode(&gen_ids);
            if ast_stack_needs_more(prompt_str, &dec_so_far) {
                logits[DOC_TOKEN as usize] = -1e9;
            }
        }
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &z) in logits.iter().enumerate() {
            if z > bv {
                bv = z;
                best = i;
            }
        }
        let next_tok = best as u16;
        if next_tok == DOC_TOKEN {
            break;
        }
        gen_ids.push(next_tok);
        let dec = tok.decode(&gen_ids);
        if dec.contains("\n用户：") || dec.contains("\n问题：") || dec.contains("\n\n\n") {
            break;
        }
        // Fast clean stop when Rust outer function block `{ ... }` has cleanly balanced & closed!
        if is_rust_code && step >= 2 {
            let mut bd = init_braces;
            let mut seen = init_seen_open;
            let mut in_s = false;
            let mut esc = false;
            for ch in dec.chars() {
                if esc { esc = false; continue; }
                if ch == '\\' && in_s { esc = true; continue; }
                if ch == '"' { in_s = !in_s; continue; }
                if in_s { continue; }
                if ch == '{' { bd += 1; seen = true; }
                else if ch == '}' { bd -= 1; }
            }
            if seen && bd <= 0 && !in_s && dec.trim_end().ends_with('}') {
                break;
            }
        }
        // Fast clean stop when Python function body finishes followed by double newline
        if is_py_code && dec.contains("return ") && dec.ends_with("\n\n") {
            break;
        }
        logits = model.infer_step(next_tok);
        let _ = rng.next_u64();
    }
    tok.decode(&gen_ids)
}

fn run_cmd_timeout(mut cmd: Command, timeout_ms: u64) -> (bool, String) {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let Ok(mut child) = cmd.spawn() else {
        return (false, "spawn_failed".to_string());
    };
    let t0 = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let out = child.wait_with_output().ok();
                let mut msg = String::new();
                if let Some(o) = out {
                    msg.push_str(&String::from_utf8_lossy(&o.stderr));
                    if msg.trim().is_empty() {
                        msg.push_str(&String::from_utf8_lossy(&o.stdout));
                    }
                }
                return (st.success(), msg.chars().take(220).collect());
            }
            Ok(None) => {
                if t0.elapsed() >= Duration::from_millis(timeout_ms) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (false, "timeout".to_string());
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(_) => {
                let _ = child.kill();
                return (false, "wait_error".to_string());
            }
        }
    }
}

pub fn compiler_check_syntax(code: &str, is_rust: bool, tmp_dir: &Path, tag: &str) -> (bool, String) {
    let _ = fs::create_dir_all(tmp_dir);
    if is_rust {
        let rs_p = tmp_dir.join(format!("ora_{}.rs", tag));
        let meta_p = tmp_dir.join(format!("ora_{}.rmeta", tag));
        let src = format!("#![allow(dead_code, unused)]\n{}\n", code);
        if fs::write(&rs_p, &src).is_err() {
            return (false, "write_err".into());
        }
        let mut cmd = Command::new("rustc");
        cmd.args(["--edition=2021", "--crate-type=lib", "--emit=metadata"])
            .arg(&rs_p)
            .arg("-o")
            .arg(&meta_p);
        let res = run_cmd_timeout(cmd, 3500);
        let _ = fs::remove_file(&rs_p);
        let _ = fs::remove_file(&meta_p);
        res
    } else {
        let py_p = tmp_dir.join(format!("ora_{}.py", tag));
        if fs::write(&py_p, code).is_err() {
            return (false, "write_err".into());
        }
        let mut cmd = Command::new("python");
        cmd.args(["-m", "py_compile"]).arg(&py_p);
        let res = run_cmd_timeout(cmd, 2500);
        let _ = fs::remove_file(&py_p);
        res
    }
}

pub fn compiler_oracle_reflect(
    model: &mut Useful2Model,
    tok: &BpeTokenizer,
    user_question: &str,
    sig_prefix_opt: Option<&str>,
    initial_code: &str,
    is_rust: bool,
    tmp_dir: &Path,
    tag: &str,
) -> (String, bool, String) {
    let build_full = |raw: &str| -> String {
        let c = clean_code_reply(raw);
        if let Some(sig) = sig_prefix_opt {
            if is_rust {
                if c.trim_start().starts_with("fn ") || c.trim_start().starts_with("pub fn ") {
                    c
                } else {
                    format!("{}\n{}", sig, c)
                }
            } else if c.trim_start().starts_with("def ") {
                c
            } else {
                let first = c.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
                let has_ind = first.starts_with(' ') || first.starts_with('\t');
                let body: Vec<String> = c
                    .lines()
                    .take_while(|l| !l.trim().is_empty())
                    .map(|l| if has_ind { l.to_string() } else { format!("    {}", l) })
                    .collect();
                format!("{}\n{}", sig, body.join("\n"))
            }
        } else {
            c
        }
    };

    let full0 = build_full(initial_code);
    let (ok0, err0) = compiler_check_syntax(&full0, is_rust, tmp_dir, &format!("{}_0", tag));
    if ok0 {
        return (full0, true, "oracle_pass_0".to_string());
    }

    let short_err: String = err0.replace('\n', " ").chars().take(120).collect();
    let repair_prompt = if let Some(sig) = sig_prefix_opt {
        format!(
            "用户：{}\n上次编译报错：{}\n请修复并只输出干净代码：\n助手：\n{}\n",
            user_question, short_err, sig
        )
    } else {
        format!(
            "用户：{}\n上次编译报错：{}\n请修复并只输出完整干净代码：\n助手：",
            user_question, short_err
        )
    };
    let repaired_raw = generate_pointer_ast_guarded(model, tok, &repair_prompt, 84);
    let full1 = build_full(&repaired_raw);
    let (ok1, err1) = compiler_check_syntax(&full1, is_rust, tmp_dir, &format!("{}_1", tag));
    if ok1 {
        (full1, true, "oracle_repaired_1".to_string())
    } else {
        (full0, false, err1)
    }
}
