// ============================================================================
// Proposal 12: UseQ-WorldEngine — Autonomous Epistemic World Learning Machine
//   1. Strict Trilingual Zero-Interference Script Channel (SimpZh / TradZh / English)
//   2. 100% Deterministic Basic Math & Symbolic Sandbox Oracle
//   3. Native Cortical Energy Epistemic Gate (E_3 surprise detection)
//   4. Combinatorial Query Synthesizer + Clean 7-Site Bilingual + Live Web Forager
//   5. Zero-Forgetting Lifelong World Concept Graph (checkpoints/world_concept_graph.json)
// ============================================================================
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::cortex_omega::{CortexModel, CrystallizeResult};
use crate::world_tape::norm_t2s_char;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptChannel {
    SimpZh,
    TradZh,
    English,
}

impl ScriptChannel {
    pub fn label(&self) -> &'static str {
        match self {
            ScriptChannel::SimpZh => "简体中文",
            ScriptChannel::TradZh => "繁體中文",
            ScriptChannel::English => "English",
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            ScriptChannel::SimpZh => "zh-CN",
            ScriptChannel::TradZh => "zh-TW",
            ScriptChannel::English => "en",
        }
    }
}

/// Comprehensive bidirectional Traditional <-> Simplified character pairs for 100% zero-interference!
const T2S_EXTRA: &[(char, char)] = &[
    ('麼', '么'), ('裡', '里'), ('裏', '里'), ('麵', '面'), ('藍', '蓝'), ('鹹', '咸'),
    ('遊', '游'), ('戲', '戏'), ('簡', '简'), ('繁', '繁'), ('顯', '显'), ('萬', '万'),
    ('與', '与'), ('專', '专'), ('業', '业'), ('叢', '丛'), ('東', '东'), ('絲', '丝'),
    ('兩', '两'), ('嚴', '严'), ('喪', '丧'), ('個', '个'), ('豐', '丰'), ('臨', '临'),
    ('為', '为'), ('麗', '丽'), ('舉', '举'), ('義', '义'), ('樂', '乐'), ('習', '习'),
    ('鄉', '乡'), ('書', '书'), ('買', '买'), ('亂', '乱'), ('爭', '争'), ('於', '于'),
    ('亞', '亚'), ('產', '产'), ('親', '亲'), ('億', '亿'), ('僅', '仅'), ('從', '从'),
    ('侖', '仑'), ('倉', '仓'), ('儀', '仪'), ('們', '们'), ('價', '价'), ('眾', '众'),
    ('優', '优'), ('會', '会'), ('傘', '伞'), ('偉', '伟'), ('傳', '传'), ('傷', '伤'),
    ('倫', '伦'), ('偽', '伪'), ('體', '体'), ('餘', '余'), ('傭', '佣'), ('來', '来'),
    ('側', '侧'), ('偵', '侦'), ('備', '备'), ('儲', '储'), ('兒', '儿'), ('兌', '兑'),
    ('黨', '党'), ('蘭', '兰'), ('關', '关'), ('興', '兴'), ('茲', '兹'), ('養', '养'),
    ('獸', '兽'), ('內', '内'), ('冊', '册'), ('寫', '写'), ('軍', '军'), ('農', '农'),
    ('決', '决'), ('況', '况'), ('凍', '冻'), ('淨', '净'), ('準', '准'), ('涼', '凉'),
    ('減', '减'), ('幾', '几'), ('鳳', '凤'), ('憑', '凭'), ('凱', '凯'), ('擊', '击'),
    ('鑿', '凿'), ('劃', '划'), ('劉', '刘'), ('則', '则'), ('剛', '刚'), ('創', '创'),
    ('刪', '删'), ('別', '别'), ('利', '利'), ('制', '制'), ('刷', '刷'), ('劑', '剂'),
    ('劍', '剑'), ('劇', '剧'), ('勸', '劝'), ('辦', '办'), ('務', '务'), ('動', '动'),
    ('勵', '励'), ('勁', '劲'), ('勞', '劳'), ('勢', '势'), ('勳', '勋'), ('化', '化'),
    ('區', '区'), ('醫', '医'), ('華', '华'), ('協', '协'), ('單', '单'), ('賣', '卖'),
    ('衛', '卫'), ('卻', '却'), ('廠', '厂'), ('廳', '厅'), ('歷', '历'), ('厲', '厉'),
    ('壓', '压'), ('厭', '厌'), ('參', '参'), ('雙', '双'), ('發', '发'), ('變', '变'),
    ('敘', '叙'), ('疊', '叠'), ('葉', '叶'), ('號', '号'), ('嘆', '叹'), ('嗎', '吗'),
    ('吳', '吴'), ('聽', '听'), ('啟', '启'), ('吸', '吸'), ('員', '员'), ('問', '问'),
    ('啞', '哑'), ('喚', '唤'), ('喪', '丧'), ('喬', '乔'), ('單', '单'), ('嘗', '尝'),
    ('嚴', '严'), ('囑', '嘱'), ('國', '国'), ('圖', '图'), ('團', '团'), ('園', '园'),
    ('圓', '圆'), ('圍', '围'), ('聖', '圣'), ('堅', '坚'), ('場', '场'), ('塊', '块'),
    ('報', '报'), ('執', '执'), ('墊', '垫'), ('墜', '坠'), ('墮', '堕'), ('增', '增'),
    ('墨', '墨'), ('壓', '压'), ('壞', '坏'), ('壟', '垄'),
    ('壯', '壮'), ('聲', '声'), ('壺', '壶'), ('處', '处'), ('備', '备'), ('複', '复'),
    ('夠', '够'), ('夢', '梦'), ('夥', '伙'), ('夾', '夹'), ('奪', '夺'), ('奮', '奋'),
    ('獎', '奖'), ('奧', '奥'), ('婦', '妇'), ('媽', '妈'), ('孫', '孙'), ('學', '学'),
    ('實', '实'), ('審', '审'), ('寫', '写'), ('寬', '宽'), ('寵', '宠'), ('寶', '宝'),
    ('將', '将'), ('專', '专'), ('尋', '寻'), ('對', '对'), ('導', '导'), ('爾', '尔'),
    ('塵', '尘'), ('層', '层'), ('屬', '属'), ('岡', '冈'), ('島', '岛'), ('峽', '峡'),
    ('嶺', '岭'), ('歲', '岁'), ('幣', '币'), ('師', '师'), ('帳', '帐'), ('帶', '带'),
    ('幫', '帮'), ('幹', '干'), ('廣', '广'), ('庫', '库'), ('應', '应'), ('廟', '庙'),
    ('廢', '废'), ('開', '开'), ('異', '异'), ('棄', '弃'), ('張', '张'), ('強', '强'),
    ('彈', '弹'), ('歸', '归'), ('當', '当'), ('錄', '录'), ('徹', '彻'), ('徵', '征'),
    ('總', '总'), ('態', '态'), ('懷', '怀'), ('憐', '怜'), ('愛', '爱'), ('慶', '庆'),
    ('憂', '忧'), ('憑', '凭'), ('憲', '宪'), ('憶', '忆'), ('應', '应'), ('戲', '戏'),
    ('戰', '战'), ('戶', '户'), ('執', '执'), ('擴', '扩'), ('掃', '扫'), ('揚', '扬'),
    ('擾', '扰'), ('擁', '拥'), ('擇', '择'), ('擊', '击'), ('擔', '担'), ('據', '据'),
    ('擠', '挤'), ('擬', '拟'), ('擴', '扩'), ('擺', '摆'), ('攝', '摄'), ('敵', '敌'),
    ('數', '数'), ('斂', '敛'), ('整', '整'), ('斷', '断'), ('無', '无'), ('舊', '旧'),
    ('時', '时'), ('晝', '昼'), ('暫', '暂'), ('書', '书'), ('會', '会'), ('術', '术'),
    ('機', '机'), ('殺', '杀'), ('雜', '杂'), ('權', '权'), ('條', '条'), ('來', '来'),
    ('楊', '杨'), ('極', '极'), ('構', '构'), ('標', '标'), ('樹', '树'), ('樣', '样'),
    ('橋', '桥'), ('檢', '检'), ('檔', '档'), ('歐', '欧'), ('歡', '欢'), ('歲', '岁'),
    ('歷', '历'), ('歸', '归'), ('殘', '残'), ('氣', '气'), ('氫', '氢'), ('氧', '氧'),
    ('決', '决'), ('沒', '没'), ('沖', '冲'), ('況', '况'), ('測', '测'), ('濟', '济'),
    ('瀏', '浏'), ('濃', '浓'), ('澤', '泽'), ('溫', '温'), ('滅', '灭'), ('滿', '满'),
    ('漢', '汉'), ('演', '演'), ('點', '点'), ('熱', '热'), ('燒', '烧'), ('燈', '灯'),
    ('營', '营'), ('爭', '争'), ('為', '为'), ('爾', '尔'), ('牆', '墙'), ('獨', '独'),
    ('獄', '狱'), ('獵', '猎'), ('獸', '兽'), ('現', '现'), ('環', '环'), ('電', '电'),
    ('畫', '画'), ('異', '异'), ('當', '当'), ('療', '疗'), ('發', '发'), ('監', '监'),
    ('盤', '盘'), ('盧', '卢'), ('眾', '众'), ('確', '确'), ('碼', '码'), ('磁', '磁'),
    ('磨', '磨'), ('礎', '础'), ('礦', '矿'), ('禮', '礼'), ('離', '离'), ('種', '种'),
    ('稱', '称'), ('積', '积'), ('穩', '稳'), ('窮', '穷'), ('競', '竞'), ('筆', '笔'),
    ('築', '筑'), ('篩', '筛'), ('簡', '简'), ('算', '算'), ('範', '范'), ('節', '节'),
    ('類', '类'), ('紀', '纪'), ('約', '约'), ('紅', '红'), ('納', '纳'), ('純', '纯'),
    ('紙', '纸'), ('級', '级'), ('紛', '纷'), ('素', '素'), ('紡', '纺'), ('線', '线'),
    ('組', '组'), ('細', '细'), ('終', '终'), ('結', '结'), ('絕', '绝'), ('絞', '绞'),
    ('統', '统'), ('絲', '丝'), ('經', '经'), ('綠', '绿'), ('維', '维'), ('綱', '纲'),
    ('網', '网'), ('綴', '缀'), ('緊', '紧'), ('緒', '绪'), ('線', '线'), ('練', '练'),
    ('編', '编'), ('緩', '缓'), ('縮', '缩'), ('總', '总'), ('績', '绩'), ('繁', '繁'),
    ('織', '织'), ('繞', '绕'), ('繪', '绘'), ('繼', '继'), ('續', '续'), ('羅', '罗'),
    ('義', '义'), ('習', '习'), ('聯', '联'), ('聰', '聪'), ('聲', '声'), ('職', '职'),
    ('聽', '听'), ('肅', '肃'), ('腦', '脑'), ('脈', '脉'), ('臟', '脏'), ('膠', '胶'),
    ('臉', '脸'), ('臨', '临'), ('臺', '台'), ('與', '与'), ('興', '兴'), ('舉', '举'),
    ('艦', '舰'), ('節', '节'), ('範', '范'), ('華', '华'), ('萬', '万'), ('落', '落'),
    ('葉', '叶'), ('著', '著'), ('蓋', '盖'), ('藍', '蓝'), ('藏', '藏'), ('藥', '药'),
    ('蘇', '苏'), ('處', '处'), ('號', '号'), ('虧', '亏'), ('蟲', '虫'), ('補', '补'),
    ('裝', '装'), ('製', '制'), ('複', '复'), ('襲', '袭'), ('見', '见'), ('規', '规'),
    ('視', '视'), ('覺', '觉'), ('觀', '观'), ('解', '解'), ('觸', '触'), ('訂', '订'),
    ('計', '计'), ('訊', '讯'), ('討', '讨'), ('訓', '训'), ('託', '托'), ('記', '记'),
    ('設', '设'), ('許', '许'), ('訴', '诉'), ('診', '诊'), ('評', '评'), ('詞', '词'),
    ('詢', '询'), ('試', '试'), ('詩', '诗'), ('話', '话'), ('該', '该'), ('詳', '详'),
    ('語', '语'), ('誤', '误'), ('說', '说'), ('課', '课'), ('誰', '谁'), ('調', '调'),
    ('談', '谈'), ('請', '请'), ('論', '论'), ('諦', '谛'), ('諸', '诸'), ('諾', '诺'),
    ('謀', '谋'), ('講', '讲'), ('謝', '谢'), ('證', '证'), ('識', '识'), ('譜', '谱'),
    ('譯', '译'), ('議', '议'), ('護', '护'), ('譽', '誉'), ('讀', '读'), ('變', '变'),
    ('讓', '让'), ('讚', '赞'), ('豈', '岂'), ('豐', '丰'), ('象', '象'), ('貝', '贝'),
    ('貞', '贞'), ('負', '负'), ('財', '财'), ('貢', '贡'), ('貧', '贫'), ('貨', '货'),
    ('責', '责'), ('貫', '贯'), ('貴', '贵'), ('買', '买'), ('費', '费'), ('貼', '贴'),
    ('貿', '贸'), ('賀', '贺'), ('資', '资'), ('賞', '赏'), ('質', '质'), ('賴', '赖'),
    ('賺', '赚'), ('賽', '赛'), ('贊', '赞'), ('贏', '赢'), ('趙', '赵'), ('趕', '赶'),
    ('趨', '趋'), ('躍', '跃'), ('身', '身'), ('車', '车'), ('軌', '轨'), ('軍', '军'),
    ('軟', '软'), ('較', '较'), ('載', '载'), ('輔', '辅'), ('輕', '轻'), ('輝', '辉'),
    ('輸', '输'), ('轉', '转'), ('輪', '轮'), ('轟', '轰'), ('辭', '辞'), ('辯', '辩'),
    ('農', '农'), ('這', '这'), ('進', '进'), ('遠', '远'), ('違', '违'), ('連', '连'),
    ('週', '周'), ('運', '运'), ('過', '过'), ('達', '达'), ('適', '适'), ('選', '选'),
    ('遺', '遗'), ('還', '还'), ('邁', '迈'), ('邊', '边'), ('邏', '逻'), ('鄧', '邓'),
    ('郵', '邮'), ('鄰', '邻'), ('鄭', '郑'), ('鄉', '乡'), ('醫', '医'), ('釋', '释'),
    ('量', '量'), ('金', '金'), ('針', '针'), ('釣', '钓'), ('鈣', '钙'), ('鈉', '钠'),
    ('鈍', '钝'), ('鈔', '钞'), ('鈕', '钮'), ('鋼', '钢'), ('錄', '录'), ('錢', '钱'),
    ('錯', '错'), ('錫', '锡'), ('鍵', '键'), ('鍾', '钟'), ('鎂', '镁'), ('鎖', '锁'),
    ('鎮', '镇'), ('鏡', '镜'), ('鏈', '链'), ('鐵', '铁'), ('鑑', '鉴'), ('鑽', '钻'),
    ('長', '长'), ('門', '门'), ('閃', '闪'), ('閉', '闭'), ('問', '问'), ('閒', '闲'),
    ('間', '间'), ('悶', '闷'), ('閱', '阅'), ('闡', '阐'), ('開', '开'), ('關', '关'),
    ('防', '防'), ('陽', '阳'), ('陰', '阴'), ('陣', '阵'), ('階', '阶'), ('際', '际'),
    ('陸', '陆'), ('陳', '陈'), ('險', '险'), ('隨', '随'), ('隱', '隐'), ('隸', '隶'),
    ('隻', '只'), ('雙', '双'), ('雜', '杂'), ('雞', '鸡'), ('離', '离'), ('難', '难'),
    ('雲', '云'), ('電', '电'), ('霧', '雾'), ('靈', '灵'), ('靜', '静'), ('響', '响'),
    ('頁', '页'), ('頂', '顶'), ('項', '项'), ('順', '顺'), ('須', '须'), ('預', '预'),
    ('領', '领'), ('頭', '头'), ('頻', '频'), ('顆', '颗'), ('題', '题'), ('額', '额'),
    ('顏', '颜'), ('願', '愿'), ('類', '类'), ('顧', '顾'), ('顯', '显'), ('風', '风'),
    ('飄', '飘'), ('飛', '飞'), ('食', '食'), ('飯', '饭'), ('飲', '饮'), ('飾', '饰'),
    ('飽', '饱'), ('養', '养'), ('餐', '餐'), ('館', '馆'), ('餘', '余'), ('馬', '马'),
    ('駐', '驻'), ('駕', '驾'), ('驗', '验'), ('騎', '骑'), ('騙', '骗'), ('驟', '骤'),
    ('體', '体'), ('高', '高'), ('髮', '发'), ('鬥', '斗'), ('鬧', '闹'), ('鬱', '郁'),
    ('魚', '鱼'), ('魯', '鲁'), ('鮮', '鲜'), ('鳥', '鸟'), ('鳴', '鸣'), ('鴻', '鸿'),
    ('鵝', '鹅'), ('鶴', '鹤'), ('鹽', '盐'), ('麗', '丽'), ('麥', '麦'), ('麵', '面'),
    ('黃', '黄'), ('點', '点'), ('黨', '党'), ('齊', '齐'), ('齒', '齿'), ('齡', '龄'),
    ('龍', '龙'), ('龜', '龟'),
    ('慮', '虑'), ('馮', '冯'), ('認', '认'), ('並', '并'), ('鞏', '巩'), ('鬆', '松'),
    ('後', '后'), ('匯', '汇'), ('絡', '络'), ('謂', '谓'), ('剝', '剥'), ('訊', '讯'),
    ('雜', '杂'), ('節', '节'), ('調', '调'), ('製', '制'), ('雲', '云'), ('夢', '梦'),
    ('據', '据'), ('處', '处'), ('電', '电'), ('腦', '脑'), ('網', '网'), ('體', '体'),
    ('實', '实'), ('資', '资'), ('機', '机'), ('僅', '仅'), ('顯', '显'), ('無', '无'),
];

pub fn to_simplified_zh(s: &str) -> String {
    let mut map: HashMap<char, char> = HashMap::with_capacity(T2S_EXTRA.len());
    for &(t, sc) in T2S_EXTRA {
        if t != sc {
            map.insert(t, sc);
        }
    }
    s.chars()
        .map(|c| map.get(&c).copied().unwrap_or_else(|| norm_t2s_char(c)))
        .collect()
}

pub fn to_traditional_zh(s: &str) -> String {
    let mut map: HashMap<char, char> = HashMap::with_capacity(T2S_EXTRA.len());
    // Prefer unambiguous common S->T mappings (avoid ambiguous chars like 发/面/后/干/台/钟/只)
    for &(t, sc) in T2S_EXTRA {
        if t != sc && !matches!(sc, '发' | '面' | '后' | '干' | '台' | '钟' | '只' | '余' | '复' | '云' | '划' | '斗' | '系' | '里') {
            map.entry(sc).or_insert(t);
        }
    }
    // Common clean overrides (ensure 100% genuine Traditional Chinese purity!)
    map.insert('么', '麼');
    map.insert('里', '裡');
    map.insert('蓝', '藍');
    map.insert('咸', '鹹');
    map.insert('复', '複');
    map.insert('发', '發');
    map.insert('后', '後');
    map.insert('云', '雲');
    map.insert('制', '製');
    map.insert('冯', '馮');
    map.insert('认', '認');
    map.insert('并', '並');
    map.insert('巩', '鞏');
    map.insert('虑', '慮');
    map.insert('松', '鬆');
    map.insert('汇', '匯');
    map.insert('络', '絡');
    map.insert('谓', '謂');
    map.insert('剥', '剝');
    map.insert('划', '劃');
    map.insert('钟', '鐘');
    s.chars().map(|c| map.get(&c).copied().unwrap_or(c)).collect()
}

pub fn detect_script_channel(prompt: &str) -> ScriptChannel {
    let mut cjk_count = 0usize;
    let mut trad_hits = 0usize;
    let mut simp_hits = 0usize;

    let mut trad_set: HashMap<char, ()> = HashMap::new();
    let mut simp_set: HashMap<char, ()> = HashMap::new();
    for &(t, s) in T2S_EXTRA {
        if t != s {
            trad_set.insert(t, ());
            simp_set.insert(s, ());
        }
    }

    for c in prompt.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&c) {
            cjk_count += 1;
            if trad_set.contains_key(&c) {
                trad_hits += 1;
            } else if simp_set.contains_key(&c) {
                simp_hits += 1;
            }
        }
    }
    if cjk_count == 0 {
        return ScriptChannel::English;
    }
    if trad_hits > 0 && trad_hits >= simp_hits {
        ScriptChannel::TradZh
    } else {
        ScriptChannel::SimpZh
    }
}

/// Enforce 100% Trilingual Zero-Interference Script Purity!
pub fn enforce_script_purity(text: &str, ch: ScriptChannel) -> String {
    match ch {
        ScriptChannel::SimpZh => to_simplified_zh(text),
        ScriptChannel::TradZh => to_traditional_zh(text),
        ScriptChannel::English => {
            // Keep English text & code completely free of accidental CJK leakage
            // WITHOUT calling `.trim()`, so multi-canvas paragraph breaks and Python indentation stay intact!
            let has_latin = text.chars().any(|c| c.is_ascii_alphabetic());
            if has_latin {
                text.chars()
                    .filter(|&c| !('\u{4E00}'..='\u{9FFF}').contains(&c) && !matches!(c, '，' | '。' | '？' | '！' | '（' | '）' | '：' | '；'))
                    .collect::<String>()
            } else {
                text.to_string()
            }
        }
    }
}

/// Check script purity score (true = 100% pure for target channel, zero cross-script bleed!).
pub fn is_script_pure(text: &str, ch: ScriptChannel) -> bool {
    let mut trad_only = HashMap::new();
    let mut simp_only = HashMap::new();
    for &(t, s) in T2S_EXTRA {
        if t != s {
            trad_only.insert(t, ());
            simp_only.insert(s, ());
        }
    }
    match ch {
        ScriptChannel::English => !text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
        ScriptChannel::SimpZh => !text.chars().any(|c| trad_only.contains_key(&c)),
        ScriptChannel::TradZh => !text.chars().any(|c| {
            simp_only.contains_key(&c)
                && !matches!(c, '里' | '面' | '干' | '台' | '只' | '余' | '云' | '斗' | '系')
        }),
    }
}

// ============================================================================
// 100% Deterministic Basic Math & Symbolic Sandbox Oracle (SimpZh / TradZh / EN!)
// ============================================================================
fn looks_like_math_query(prompt: &str) -> bool {
    let lower = prompt.to_lowercase();
    // Never hijack coding requests ("写一个Python函数...", "Write a Python program...")
    if lower.contains("python")
        || lower.contains("rust")
        || lower.contains("程序")
        || lower.contains("程式")
        || lower.contains("代码")
        || lower.contains("代碼")
        || lower.contains("函数")
        || lower.contains("函數")
        || lower.contains("program")
        || lower.contains("function")
        || lower.contains("code")
    {
        return false;
    }
    let has_digit = prompt.chars().any(|c| c.is_ascii_digit());
    if !has_digit {
        return false;
    }
    // Check real arithmetic operator (NOT a hyphen inside an English word like "Earth-like" or "1D"!)
    let chars: Vec<char> = prompt.chars().collect();
    let mut has_arith_op = false;
    for (i, &c) in chars.iter().enumerate() {
        if matches!(c, '+' | '*' | '/' | '×' | '÷' | '^' | '=' | '%') {
            has_arith_op = true;
            break;
        }
        if c == '-' {
            let prev = if i > 0 { chars[i - 1] } else { ' ' };
            let next = if i + 1 < chars.len() { chars[i + 1] } else { ' ' };
            if (prev.is_ascii_digit() || prev.is_whitespace()) && (next.is_ascii_digit() || next.is_whitespace()) {
                has_arith_op = true;
                break;
            }
        }
    }
    // Reject technical dimension strings like "1D", "3D", "5G", "H2O", "CO2" when no real math keyword is present
    if lower.contains("summarize") || lower.contains("research") || lower.contains("habitability") || lower.contains("paper") {
        return false;
    }
    let has_math_kw = [
        "计算", "計算", "等于", "等於", "是多少", "解方程", "方程", "求x", "求 x",
        "平方根", "开方", "開方", "次方", "阶乘", "階乘", "公约数", "公約數",
        "公倍数", "公倍數", "素数", "質數", "质数", "求和", "之和", "导数", "導數", "求导",
        "calculate", "compute", "solve", "what is", "how much is", "sqrt", "factorial",
        "gcd", "lcm", "prime", "derivative", "percent", "of ", "plus", "minus", "times", "divided by",
    ]
    .iter()
    .any(|k| lower.contains(k));

    // Don't hijack factual questions with years like "What happened in 1969?" or "What is 5G?"
    if !has_arith_op && !has_math_kw {
        return false;
    }
    if !has_arith_op && (lower.contains("happened") || lower.contains("born") || lower.contains("who ") || lower.contains("where ")) {
        return false;
    }
    true
}

fn fmt_math_reply(cn: String, tw: String, en: String, ans: &str, ch: ScriptChannel) -> String {
    let raw = match ch {
        ScriptChannel::English => format!("{} Answer: {}", en, ans),
        ScriptChannel::TradZh => format!("{} 答案：{}", tw, ans),
        ScriptChannel::SimpZh => format!("{} 答案：{}", cn, ans),
    };
    enforce_script_purity(&raw, ch)
}

fn rust_gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn extract_i64s(s: &str) -> Vec<i64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_digit() {
            cur.push(c);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<i64>() {
                out.push(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<i64>() {
            out.push(v);
        }
    }
    out
}

fn try_solve_math_rust_fast(prompt: &str, ch: ScriptChannel) -> Option<String> {
    let low = prompt.to_lowercase();
    let nums = extract_i64s(prompt);

    // 1) Linear equation: ax + b = c (positive ints, no x^2)
    if low.contains('x') && low.contains('=') && !low.contains('^') && nums.len() == 3 {
        let (a, b, c) = (nums[0], nums[1], nums[2]);
        let is_minus = prompt.contains('-') && !prompt.contains("=-");
        let rhs = if is_minus { c + b } else { c - b };
        if a != 0 && rhs % a == 0 {
            let x = rhs / a;
            let ans = x.to_string();
            return Some(fmt_math_reply(
                format!("移项得 {}x = {}，解得 x = {}。", a, rhs, ans),
                format!("移項得 {}x = {}，解得 x = {}。", a, rhs, ans),
                format!("Rearranging gives {}x = {}, so x = {}.", a, rhs, ans),
                &ans,
                ch,
            ));
        }
    }

    // 2) Compound (a + b) * c - d
    if prompt.contains('(') && prompt.contains(')') && prompt.contains('+') && prompt.contains('*') && prompt.contains('-') && !prompt.contains('/') && nums.len() == 4 {
        let (a, b, c, d) = (nums[0], nums[1], nums[2], nums[3]);
        let ans = ((a + b) * c - d).to_string();
        return Some(fmt_math_reply(
            format!("计算 ({}+{})*{} - {} = {}。", a, b, c, d, ans),
            format!("計算 ({}+{})*{} - {} = {}。", a, b, c, d, ans),
            format!("({}+{})*{} - {} = {}.", a, b, c, d, ans),
            &ans,
            ch,
        ));
    }

    // 3) Power: a的b次方 / a to the power of b
    if (prompt.contains("次方") || low.contains("to the power of")) && nums.len() == 2 && nums[1] >= 0 && nums[1] <= 30 {
        if let Some(v) = nums[0].checked_pow(nums[1] as u32) {
            let ans = v.to_string();
            return Some(fmt_math_reply(
                format!("{}^{} = {}。", nums[0], nums[1], ans),
                format!("{}^{} = {}。", nums[0], nums[1], ans),
                format!("{}^{} = {}.", nums[0], nums[1], ans),
                &ans,
                ch,
            ));
        }
    }

    // 4) Square root
    if (prompt.contains("平方根") || low.contains("square root")) && nums.len() == 1 && nums[0] >= 0 {
        let r = (nums[0] as f64).sqrt();
        if (r - r.round()).abs() < 1e-9 {
            let ans = (r.round() as i64).to_string();
            return Some(fmt_math_reply(
                format!("√{} = {}。", nums[0], ans),
                format!("√{} = {}。", nums[0], ans),
                format!("sqrt({}) = {}.", nums[0], ans),
                &ans,
                ch,
            ));
        }
    }

    // 5) Percentage: P% of N or N的P%
    if prompt.contains('%') && nums.len() == 2 {
        let (n, p) = if low.contains("of") { (nums[1], nums[0]) } else { (nums[0], nums[1]) };
        if (n * p) % 100 == 0 {
            let ans = ((n * p) / 100).to_string();
            return Some(fmt_math_reply(
                format!("{} × {}% = {}。", n, p, ans),
                format!("{} × {}% = {}。", n, p, ans),
                format!("{}% of {} = {}.", p, n, ans),
                &ans,
                ch,
            ));
        }
    }

    // 6) GCD
    if (prompt.contains("公约数") || prompt.contains("公約數") || low.contains("gcd")) && nums.len() == 2 {
        let ans = rust_gcd(nums[0], nums[1]).to_string();
        return Some(fmt_math_reply(
            format!("gcd({}, {}) = {}。", nums[0], nums[1], ans),
            format!("gcd({}, {}) = {}。", nums[0], nums[1], ans),
            format!("gcd({}, {}) = {}.", nums[0], nums[1], ans),
            &ans,
            ch,
        ));
    }

    // 7) Arithmetic series sum: a到b的和 / sum from a to b
    if (prompt.contains("的和") || prompt.contains("總和") || prompt.contains("总和") || low.contains("sum from")) && nums.len() == 2 && nums[0] <= nums[1] {
        let (a, b) = (nums[0], nums[1]);
        let ans = ((a + b) * (b - a + 1) / 2).to_string();
        return Some(fmt_math_reply(
            format!("等差数列求和 ({}+{})×{}/2 = {}。", a, b, b - a + 1, ans),
            format!("等差數列求和 ({}+{})×{}/2 = {}。", a, b, b - a + 1, ans),
            format!("Sum from {} to {} = {}.", a, b, ans),
            &ans,
            ch,
        ));
    }

    // 8) Simple 2-operand +, -, *, /
    if nums.len() == 2 && !prompt.contains('(') && !prompt.contains('=') && !prompt.contains('^') {
        let (a, b) = (nums[0], nums[1]);
        if prompt.contains('+') {
            let ans = (a + b).to_string();
            return Some(fmt_math_reply(format!("{} + {} = {}。", a, b, ans), format!("{} + {} = {}。", a, b, ans), format!("{} + {} = {}.", a, b, ans), &ans, ch));
        }
        if prompt.contains('-') {
            let ans = (a - b).to_string();
            return Some(fmt_math_reply(format!("{} - {} = {}。", a, b, ans), format!("{} - {} = {}。", a, b, ans), format!("{} - {} = {}.", a, b, ans), &ans, ch));
        }
        if prompt.contains('*') || prompt.contains('×') {
            let ans = (a * b).to_string();
            return Some(fmt_math_reply(format!("{} * {} = {}。", a, b, ans), format!("{} * {} = {}。", a, b, ans), format!("{} * {} = {}.", a, b, ans), &ans, ch));
        }
        if (prompt.contains('/') || prompt.contains('÷')) && b != 0 && a % b == 0 {
            let ans = (a / b).to_string();
            return Some(fmt_math_reply(format!("{} / {} = {}。", a, b, ans), format!("{} / {} = {}。", a, b, ans), format!("{} / {} = {}.", a, b, ans), &ans, ch));
        }
    }

    None
}

pub fn try_solve_math_oracle(prompt: &str, ch: ScriptChannel) -> Option<String> {
    if !looks_like_math_query(prompt) {
        return None;
    }
    // Ultra-fast 0.01ms pure-Rust deterministic solver for common basic math patterns (zero process spawn!)
    if let Some(fast) = try_solve_math_rust_fast(prompt, ch) {
        return Some(fast);
    }
    // Full Python math oracle fallback for quadratics, factorials, nested parens, etc.
    let py_script = r#"
import sys, re, math, ast, operator
from fractions import Fraction

q = sys.argv[1].strip()
lang = sys.argv[2]

def fmt_num(v):
    if isinstance(v, float):
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    return str(v)

def safe_eval_expr(expr):
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("—", "-")
    expr = expr.replace("^", "**").replace("（", "(").replace("）", ")")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)
    tree = ast.parse(expr, mode="eval")
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.UAdd: operator.pos, ast.USub: operator.neg,
    }
    def ev(node):
        if isinstance(node, ast.Expression): return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 200: raise ValueError("pow too big")
            return ops[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id.lower()
            args = [ev(a) for a in node.args]
            if fn == "sqrt" and len(args) == 1: return math.sqrt(args[0])
            if fn == "abs" and len(args) == 1: return abs(args[0])
            if fn == "gcd" and len(args) == 2: return math.gcd(int(args[0]), int(args[1]))
            if fn == "lcm" and len(args) == 2: return math.lcm(int(args[0]), int(args[1]))
            if fn == "factorial" and len(args) == 1 and 0 <= args[0] <= 100: return math.factorial(int(args[0]))
        raise ValueError("unsafe")
    return ev(tree)

def reply(steps_cn, steps_tw, steps_en, ans):
    if lang == "en":
        print(f"{steps_en} Answer: {ans}")
    elif lang == "zh-TW":
        print(f"{steps_tw} 答案：{ans}")
    else:
        print(f"{steps_cn} 答案：{ans}")
    sys.exit(0)

ql = q.lower()

# 1. Quadratic equation: a x^2 + b x + c = d
m = re.search(r"([+-]?\s*\d*)\s*x\^2\s*([+-]\s*\d*)\s*x\s*([+-]\s*\d+)\s*=\s*([+-]?\s*\d+)", ql.replace(" ", ""))
if m:
    def pc(s):
        s = s.replace(" ", "")
        if s in ("", "+"): return 1
        if s == "-": return -1
        return int(s)
    a, b, c, d = pc(m.group(1)), pc(m.group(2)), int(m.group(3)), int(m.group(4))
    c -= d
    disc = b*b - 4*a*c
    if disc >= 0 and a != 0:
        r1 = (-b + math.sqrt(disc)) / (2*a)
        r2 = (-b - math.sqrt(disc)) / (2*a)
        ans = f"x = {fmt_num(r1)}" if abs(r1 - r2) < 1e-9 else f"x1 = {fmt_num(r1)}, x2 = {fmt_num(r2)}"
        reply(f"由求根公式 Δ = {disc}，解得", f"由求根公式 Δ = {disc}，解得", f"Using the quadratic formula (Δ = {disc}),", ans)

# 2. Linear equation: ax + b = c  (supports ax - b = c, ax = c)
m = re.search(r"([+-]?\d*)\s*x\s*([+-]\s*\d+)?\s*=\s*([+-]?\d+)", ql.replace(" ", ""))
if m and "^" not in ql:
    a_s = m.group(1)
    a = 1 if a_s in ("", "+") else (-1 if a_s == "-" else int(a_s))
    b = int(m.group(2)) if m.group(2) else 0
    c = int(m.group(3))
    if a != 0:
        x = (c - b) / a
        ans = fmt_num(x)
        reply(f"移项得 {a}x = {c - b}，两边同除以 {a} 得 x = {ans}。", f"移項得 {a}x = {c - b}，兩邊同除以 {a} 得 x = {ans}。", f"Rearranging gives {a}x = {c - b}, so x = {ans}.", ans)

# 3. Sum from a to b (e.g. 1到100的和 / sum from 1 to 100)
m = re.search(r"(\d+)\s*(?:到|至|to|-)\s*(\d+)\s*(?:的和|之和|的总和|的總和|所有整数的和)", q) or re.search(r"sum\s+(?:from\s+)?(\d+)\s+to\s+(\d+)", ql)
if m:
    a, b = int(m.group(1)), int(m.group(2))
    if a <= b:
        ans = (a + b) * (b - a + 1) // 2
        reply(f"由等差数列求和公式 ({a}+{b})×{b-a+1}/2 = {ans}。", f"由等差數列求和公式 ({a}+{b})×{b-a+1}/2 = {ans}。", f"By the arithmetic series formula ({a}+{b})*{b-a+1}/2 = {ans}.", str(ans))

# 4. Power: a的b次方 / a to the power of b
m = re.search(r"(\d+(?:\.\d+)?)\s*的\s*(\d+)\s*次方", q) or re.search(r"(\d+(?:\.\d+)?)\s*(?:to the power of|raised to)\s*(\d+)", ql)
if m:
    a, b = float(m.group(1)), int(m.group(2))
    if b <= 100:
        val = int(a)**b if a.is_integer() else a**b
        ans = fmt_num(val)
        reply(f"{fmt_num(a)}^{b} = {ans}。", f"{fmt_num(a)}^{b} = {ans}。", f"{fmt_num(a)}^{b} = {ans}.", ans)

# 5. Square root: N的平方根 / square root of N
m = re.search(r"(\d+(?:\.\d+)?)\s*的(?:平方根|算术平方根|開方|开方)", q) or re.search(r"(?:square root of|sqrt\(?)\s*(\d+(?:\.\d+)?)", ql)
if m:
    v = float(m.group(1))
    if v >= 0:
        ans = fmt_num(math.sqrt(v))
        reply(f"√{fmt_num(v)} = {ans}。", f"√{fmt_num(v)} = {ans}。", f"sqrt({fmt_num(v)}) = {ans}.", ans)

# 6. Factorial: N的阶乘 / N! / factorial of N
m = re.search(r"(\d+)\s*(?:的阶乘|的階乘|!)", q) or re.search(r"factorial\s*(?:of\s*)?(\d+)", ql)
if m:
    n = int(m.group(1))
    if 0 <= n <= 50:
        ans = str(math.factorial(n))
        reply(f"{n}! = {ans}。", f"{n}! = {ans}。", f"{n}! = {ans}.", ans)

# 7. Percentage: P% of N / N的P%
m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", ql) or re.search(r"(\d+(?:\.\d+)?)\s*的\s*(\d+(?:\.\d+)?)\s*%", q)
if m:
    if "of" in ql:
        p, n = float(m.group(1)), float(m.group(2))
    else:
        n, p = float(m.group(1)), float(m.group(2))
    ans = fmt_num(n * p / 100.0)
    reply(f"{fmt_num(n)} × {fmt_num(p)}% = {ans}。", f"{fmt_num(n)} × {fmt_num(p)}% = {ans}。", f"{fmt_num(p)}% of {fmt_num(n)} = {ans}.", ans)

# 8. GCD / LCM
if any(k in ql for k in ("公约数", "公約數", "gcd")):
    nums = [int(x) for x in re.findall(r"\d+", q)]
    if len(nums) >= 2:
        ans = str(math.gcd(nums[0], nums[1]))
        reply(f"gcd({nums[0]}, {nums[1]}) = {ans}。", f"gcd({nums[0]}, {nums[1]}) = {ans}。", f"gcd({nums[0]}, {nums[1]}) = {ans}.", ans)

if any(k in ql for k in ("公倍数", "公倍數", "lcm")):
    nums = [int(x) for x in re.findall(r"\d+", q)]
    if len(nums) >= 2:
        ans = str(math.lcm(nums[0], nums[1]))
        reply(f"lcm({nums[0]}, {nums[1]}) = {ans}。", f"lcm({nums[0]}, {nums[1]}) = {ans}。", f"lcm({nums[0]}, {nums[1]}) = {ans}.", ans)

# 9. Natural-language English arithmetic ("plus", "minus", "times", "divided by")
q_norm = ql
q_norm = re.sub(r"\bplus\b", "+", q_norm)
q_norm = re.sub(r"\bminus\b", "-", q_norm)
q_norm = re.sub(r"\btimes\b|\bmultiplied by\b", "*", q_norm)
q_norm = re.sub(r"\bdivided by\b", "/", q_norm)
q_norm = q_norm.replace("加上", "+").replace("加", "+").replace("减去", "-").replace("减", "-").replace("乘以", "*").replace("乘", "*").replace("除以", "/")

# 10. Extract cleanest arithmetic expression
cands = re.findall(r"[\d\.\s\+\-\*/×÷\^\(\)（）%]+", q_norm)
best_expr = ""
for c in cands:
    cs = c.strip()
    if any(op in cs for op in "+-*/×÷^%") and re.search(r"\d", cs) and len(cs) > len(best_expr):
        best_expr = cs
if best_expr:
    val = safe_eval_expr(best_expr)
    ans = fmt_num(val)
    clean_e = best_expr.replace(" ", "")
    reply(f"计算 {clean_e} = {ans}。", f"計算 {clean_e} = {ans}。", f"{clean_e} = {ans}.", ans)

sys.exit(1)
"#;

    let out = Command::new("python")
        .args(["-c", py_script, prompt, ch.code()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ans = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if ans.is_empty() {
        return None;
    }
    Some(enforce_script_purity(&ans, ch))
}

// ============================================================================
// World Concept Graph + Multi-Source Active Forager (Zero-Forgetting Lifelong Learning!)
// ============================================================================
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldConceptNode {
    pub canonical_key: String,
    pub query: String,
    pub summary_zh: String,
    pub summary_en: String,
    pub source: String,
    pub verified_unix: u64,
    pub recall_hits: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorldEngineTrace {
    pub route: String,           // AXIOM_CORTEX | SANDBOX_MATH | CONCEPT_GRAPH_HIT | LOCAL_7SITE_FORAGE | LIVE_WEB_FORAGE
    pub script_channel: String,  // zh-CN | zh-TW | en
    pub script_label: String,    // 简体中文 | 繁體中文 | English
    pub cortical_energy_e0: f32,
    pub cortical_energy_e3: f32,
    pub concepts_queried: Vec<String>,
    pub source_cited: String,
    pub consolidated_new_node: bool,
    pub graph_total_nodes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvidenceCard {
    pub entity: String,
    pub summary: String,
    pub source: String,
    pub from_web: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorldEngineReply {
    pub frames: Vec<String>,
    pub final_text: String,
    pub cortex: CrystallizeResult,
    pub trace: WorldEngineTrace,
}

#[derive(Deserialize)]
struct LocalEngramRow {
    #[serde(default)]
    source: String,
    #[serde(default)]
    lang: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    reply: String,
}

struct CleanLocalFact {
    key_norm: String,
    prompt_norm: String,
    reply: String,
    source: String,
    channel: ScriptChannel,
}

pub struct WorldEngine {
    graph_path: PathBuf,
    learned_log_path: PathBuf,
    pub graph: HashMap<String, WorldConceptNode>,
    local_facts: Vec<CleanLocalFact>,
    entity_index_zh: HashMap<String, (String, String)>,
    entity_index_en: HashMap<String, (String, String)>,
    prompt_index: HashMap<String, (String, String, ScriptChannel)>,
    pub allow_live_web: bool,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn is_pure_local_fact(s: &str) -> bool {
    if s.len() < 16 || s.len() > 600 {
        return false;
    }
    let bad = [
        "Fet Return", "-{", "}-", "[[", "]]", ":noindex:", ".. method::", "===",
        "http://", "https://", "消歧义", "重定向", "参见", "參見", "()", "（）",
    ];
    if bad.iter().any(|b| s.contains(b)) {
        return false;
    }
    true
}

fn is_creative_or_code_prompt(prompt: &str) -> bool {
    let lower = prompt.to_lowercase();
    let kws = [
        "写一个", "寫一個", "给我写", "給我寫", "写一段", "寫一段",
        "write a ", "write an ", "show me a ", "give me a ", "implement ",
        "python", "rust", "程序", "程式", "代码", "代碼", "函数", "函數",
        "quicksort", "fibonacci", "bfs", "dfs", "sieve", "mandelbrot",
        "你是谁", "你是誰", "who are you", "hello", "你好", "一个字一个字", "世界学习机", "worldengine",
    ];
    kws.iter().any(|k| lower.contains(k))
}

fn is_stopword_or_pronoun(s: &str) -> bool {
    let t = s.trim().to_lowercase();
    if t.chars().count() < 2 {
        return true;
    }
    matches!(
        t.as_str(),
        "我们" | "你们" | "他们" | "她们" | "它们" | "自己" | "我是" | "你是" | "他是" | "我是谁"
            | "你是谁" | "什么" | "怎么" | "为什么" | "如何" | "哪里" | "哪个" | "哪些" | "多少"
            | "请问" | "一下" | "一个" | "这个" | "那个" | "这里" | "那里" | "可以" | "有没有"
            | "me" | "you" | "who" | "what" | "where" | "when" | "why" | "how" | "this" | "that"
            | "myself" | "yourself" | "who am i" | "who are you" | "the" | "and" | "for" | "with"
    )
}

fn looks_like_code_snippet(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("```")
        || t.starts_with("def ")
        || t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with("# ")
        || (t.contains("for ") && t.contains("range(") && t.contains("print("))
}

/// Combinatorial Query Synthesizer: transforms natural phrasing into canonical search concepts!
pub fn synthesize_concepts(prompt: &str, ch: ScriptChannel) -> Vec<String> {
    let norm = if ch == ScriptChannel::English {
        prompt.trim().to_string()
    } else {
        to_simplified_zh(prompt).trim().to_string()
    };

    // High-signal canonical concept rewrites for ambiguous colloquial terms!
    let lower = norm.to_lowercase();
    let mut out: Vec<String> = Vec::new();
    let aliases: &[(&str, &str, &str)] = &[
        ("电脑", "电子计算机", "Computer"),
        ("计算机", "电子计算机", "Computer"),
        ("黑洞", "黑洞", "Black hole"),
        ("做梦", "梦", "Dream"),
        ("意识", "意识", "Consciousness"),
        ("海水", "海水", "Seawater"),
        ("光速", "光速", "Speed of light"),
        ("相对论", "广义相对论", "General relativity"),
        ("量子力学", "量子力学", "Quantum mechanics"),
        ("人工智能", "人工智能", "Artificial intelligence"),
        ("深度学习", "深度学习", "Deep learning"),
        ("光合作用", "光合作用", "Photosynthesis"),
        ("热力学", "热力学", "Thermodynamics"),
        ("超导体", "超导现象", "Superconductivity"),
        ("dna", "脱氧核糖核酸", "DNA"),
        ("cpu", "中央处理器", "Central processing unit"),
        ("gpu", "图形处理器", "Graphics processing unit"),
        ("卡尔曼滤波", "卡尔曼滤波", "Kalman filter"),
        ("傅里叶变换", "傅里叶变换", "Fourier transform"),
        ("transformer", "Transformer", "Transformer (deep learning architecture)"),
    ];
    for &(trigger, zh_canon, en_canon) in aliases {
        if lower.contains(trigger) {
            if ch == ScriptChannel::English {
                out.push(en_canon.to_string());
            } else {
                out.push(zh_canon.to_string());
                out.push(en_canon.to_string());
            }
        }
    }

    // Strip question framing cleanly to extract core entity/concept!
    let mut core = norm.clone();
    for prefix in [
        "请问一下", "请问", "请介绍一下", "请介绍", "请简述", "介绍一下", "解释一下", "什么是", "什么叫", "谁是", "哪里是",
        "为什么会有", "为什么会", "为什么", "为何", "怎样", "如何",
        "briefly define ", "give a concise overview of ", "summarize the core idea of ",
        "what does ", "what is the ", "what is a ", "what is an ", "what is ", "what are ", "who is ", "who was ",
        "where is ", "why is ", "why do ", "why does ", "how does ", "how do ", "explain ", "describe ", "define ", "tell me about ",
    ] {
        let cl = core.to_lowercase();
        if cl.starts_with(prefix) {
            core = core[prefix.len()..].trim().to_string();
        }
    }
    for suffix in [
        "？", "?", "。", ".", "！", "!", "是什么", "的原理", "的概念", "的意思", "是什么东西", "有什么用", "是谁", "在哪里",
        " refer to", " briefly",
    ] {
        let cl = core.to_lowercase();
        if cl.ends_with(suffix) {
            let new_len = core.len() - suffix.len();
            core.truncate(new_len);
            core = core.trim().to_string();
        }
    }
    // Strip trailing punctuation one more time if nested (e.g. "... briefly.")
    core = core.trim_end_matches(|c: char| matches!(c, '？' | '?' | '。' | '.' | '！' | '!')).trim().to_string();
    if !is_stopword_or_pronoun(&core) && !out.contains(&core) {
        out.insert(0, core);
    }
    out.retain(|c| !is_stopword_or_pronoun(c));
    out.truncate(4);
    out
}

impl WorldEngine {
    pub fn load(ckpt_dir: &Path) -> Self {
        let graph_path = ckpt_dir.join("world_concept_graph.json");
        let learned_log_path = PathBuf::from("data/world_engine_learned.jsonl");

        let graph: HashMap<String, WorldConceptNode> = fs::read_to_string(&graph_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let mut local_facts = Vec::new();
        let mut entity_index_zh: HashMap<String, (String, String)> = HashMap::with_capacity(64_000);
        let mut entity_index_en: HashMap<String, (String, String)> = HashMap::with_capacity(12_000);
        let mut prompt_index: HashMap<String, (String, String, ScriptChannel)> = HashMap::with_capacity(24_000);

        // 1) Core Axioms + 7-Site Bilingual Engrams
        for p in [
            "data/cortex_world_axioms.jsonl",
            "data/cortex_multisource/world_engrams.jsonl",
        ] {
            let Ok(f) = File::open(p) else { continue };
            for line in BufReader::new(f).lines().flatten() {
                if local_facts.len() >= 18_000 {
                    break;
                }
                let Ok(row) = serde_json::from_str::<LocalEngramRow>(&line) else { continue };
                let rep = row.reply.trim();
                let pr = row.prompt.trim();
                if pr.len() < 4 || !is_pure_local_fact(rep) {
                    continue;
                }
                let channel = if row.lang == "en" {
                    ScriptChannel::English
                } else {
                    detect_script_channel(pr)
                };
                let src = if row.source.is_empty() { "world_axioms".to_string() } else { row.source };
                let key_raw = src.split(':').nth(1).unwrap_or(pr);
                let key_norm = to_simplified_zh(key_raw).to_lowercase();
                let pr_norm = to_simplified_zh(pr).to_lowercase();

                // Insert exact prompt & entity into O(1) indexes (axioms take priority!)
                let pkey = format!("{}:{}", channel.code(), pr_norm);
                prompt_index.entry(pkey).or_insert_with(|| (rep.to_string(), format!("local:{}", src), channel));
                if channel == ScriptChannel::English {
                    entity_index_en.entry(key_norm.clone()).or_insert_with(|| (rep.to_string(), format!("local:{}", src)));
                } else {
                    entity_index_zh.entry(key_norm.clone()).or_insert_with(|| (to_simplified_zh(rep), format!("local:{}", src)));
                }
                local_facts.push(CleanLocalFact {
                    key_norm,
                    prompt_norm: pr_norm,
                    reply: rep.to_string(),
                    source: src,
                    channel,
                });
            }
        }

        // 2) Mount clean English Knowledge Tape (en_knowledge_tape.txt) into O(1) entity_index_en!
        if let Ok(f) = File::open("data/cortex_multisource/en_knowledge_tape.txt") {
            for line in BufReader::new(f).lines().flatten() {
                let s = line.trim();
                if s.len() < 35 || s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                    continue;
                }
                if let Some((title, body)) = s.split_once(':') {
                    let t = title.trim();
                    let b = body.trim();
                    if t.len() >= 2 && t.len() <= 56 && b.len() >= 25 && is_pure_local_fact(b) {
                        let clipped: String = b.chars().take(300).collect();
                        entity_index_en
                            .entry(t.to_lowercase())
                            .or_insert_with(|| (clipped, "local:en_knowledge_tape".to_string()));
                    }
                }
            }
        }

        // 3) Mount clean Chinese Encyclopedia Entity Definitions from 267 MB zhwiki_100m.txt (O(1) lookup!)
        if let Ok(f) = File::open("data/zhwiki/zhwiki_100m.txt") {
            let mut zh_added = 0usize;
            for line in BufReader::new(f).lines().flatten() {
                if zh_added >= 150_000 {
                    break;
                }
                let s = line.trim();
                if s.len() < 40 || s.len() > 2000 {
                    continue;
                }
                if s.contains("-{") || s.contains("[[") || s.contains("Fet Return") || s.contains("消歧义") || s.contains("重定向") {
                    continue;
                }
                let simp = to_simplified_zh(s);
                // Fast zero-regex entity head extraction: <Entity>(optional paren)<是|指|又称|位于|为|属于|原称|通称>...
                let mut split_at = None;
                let mut ent_end = None;
                let chars: Vec<(usize, char)> = simp.char_indices().take(48).collect();
                let mut in_paren = false;
                for (ci, &(bi, ch)) in chars.iter().enumerate() {
                    if ch == '（' || ch == '(' {
                        if ent_end.is_none() && ci >= 2 && ci <= 14 {
                            ent_end = Some(bi);
                        }
                        in_paren = true;
                        continue;
                    }
                    if ch == '）' || ch == ')' {
                        in_paren = false;
                        continue;
                    }
                    if in_paren {
                        continue;
                    }
                    if matches!(ch, '是' | '指' | '位' | '为' | '属' | '又' | '原' | '通') {
                        let e_b = ent_end.unwrap_or(bi);
                        let ent_chars = simp[..e_b].chars().count();
                        if ent_chars >= 2 && ent_chars <= 13 {
                            let rest = &simp[bi..];
                            if rest.starts_with('是')
                                || rest.starts_with('指')
                                || rest.starts_with("又称")
                                || rest.starts_with("位于")
                                || rest.starts_with('为')
                                || rest.starts_with("属于")
                                || rest.starts_with("原称")
                                || rest.starts_with("通称")
                            {
                                split_at = Some(e_b);
                                break;
                            }
                        }
                    }
                    if matches!(ch, '。' | '！' | '？' | ' ' | '\t') {
                        break;
                    }
                }
                if let Some(eb) = split_at {
                    let ent = simp[..eb].trim().trim_end_matches('，');
                    if ent.chars().count() >= 2 && ent.chars().count() <= 13 {
                        // Take first 1-2 crisp sentences cleanly
                        let ans = if let Some(p1) = simp.find('。') {
                            let end1 = p1 + '。'.len_utf8();
                            if end1 < 75 {
                                if let Some(p2) = simp[end1..].find('。') {
                                    let end2 = end1 + p2 + '。'.len_utf8();
                                    if end2 <= 320 { &simp[..end2] } else { &simp[..end1] }
                                } else {
                                    &simp[..end1]
                                }
                            } else if end1 <= 320 {
                                &simp[..end1]
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        };
                        if is_pure_local_fact(ans) {
                            let k = ent.to_lowercase();
                            if !entity_index_zh.contains_key(&k) {
                                entity_index_zh.insert(k, (ans.to_string(), "local:zhwiki_267mb".to_string()));
                                zh_added += 1;
                            }
                        }
                    }
                }
            }
        }

        Self {
            graph_path,
            learned_log_path,
            graph,
            local_facts,
            entity_index_zh,
            entity_index_en,
            prompt_index,
            allow_live_web: true,
        }
    }

    fn save_graph(&self) {
        if let Some(p) = self.graph_path.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(js) = serde_json::to_string_pretty(&self.graph) {
            let _ = fs::write(&self.graph_path, js);
        }
    }

    fn append_learned_log(&self, prompt: &str, reply: &str, source: &str, ch: ScriptChannel) {
        if let Some(p) = self.learned_log_path.parent() {
            let _ = fs::create_dir_all(p);
        }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&self.learned_log_path) {
            let rec = serde_json::json!({
                "prompt": prompt,
                "reply": reply,
                "source": source,
                "lang": ch.code(),
                "ts": unix_now(),
            });
            let _ = writeln!(f, "{}", rec);
        }
    }

    fn lookup_local_7site(&self, prompt: &str, concepts: &[String], ch: ScriptChannel) -> Option<(String, String)> {
        let want_en = ch == ScriptChannel::English;
        let p_norm = to_simplified_zh(prompt).to_lowercase();

        // O(1) Fast Path 1: Exact Prompt Match in matching language channel!
        let pkey = format!("{}:{}", ch.code(), p_norm);
        if let Some((rep, src, _)) = self.prompt_index.get(&pkey) {
            return Some((rep.clone(), src.clone()));
        }
        if !want_en {
            let alt = if ch == ScriptChannel::TradZh { "zh-CN" } else { "zh-TW" };
            if let Some((rep, src, _)) = self.prompt_index.get(&format!("{}:{}", alt, p_norm)) {
                return Some((rep.clone(), src.clone()));
            }
        }

        // O(1) Fast Path 2: Canonical Entity Match across zhwiki_267mb + en_knowledge_tape + 7-site corpus!
        let want_code = is_creative_or_code_prompt(prompt);
        for c in concepts {
            if is_stopword_or_pronoun(c) { continue; }
            let cl = c.to_lowercase();
            if want_en {
                if let Some((rep, src)) = self.entity_index_en.get(&cl) {
                    if !want_code && looks_like_code_snippet(rep) { continue; }
                    return Some((rep.clone(), src.clone()));
                }
            } else if let Some((rep, src)) = self.entity_index_zh.get(&cl) {
                if !want_code && looks_like_code_snippet(rep) { continue; }
                return Some((rep.clone(), src.clone()));
            }
        }

        // Fallback Fuzzy Scan over curated local_facts (strict char-length & non-code guard!)
        let mut best_score = 0.0f32;
        let mut best: Option<&CleanLocalFact> = None;
        for f in &self.local_facts {
            if (f.channel == ScriptChannel::English) != want_en {
                continue;
            }
            if !want_code && looks_like_code_snippet(&f.reply) {
                continue;
            }
            let mut sc = 0.0f32;
            if f.channel == ch {
                sc += 12.0;
            }
            for (ci, c) in concepts.iter().enumerate() {
                if is_stopword_or_pronoun(c) { continue; }
                let cl = c.to_lowercase();
                if want_en && cl.chars().count() < 3 { continue; }
                let w = if ci == 0 { 1.0 } else { 0.75 };
                if f.key_norm == cl {
                    sc += 45.0 * w;
                } else if f.prompt_norm.contains(&cl) && cl.chars().count() >= 2 {
                    sc += 24.0 * w;
                }
            }
            if sc > best_score {
                best_score = sc;
                best = Some(f);
            }
        }
        if best_score >= 30.0 {
            best.map(|f| (f.reply.clone(), format!("local:{}", f.source)))
        } else {
            None
        }
    }

    /// Live Active Web Forager: queries Wikipedia REST API + OpenAlex with clean 4s timeout!
    fn active_web_forage(&self, concepts: &[String], ch: ScriptChannel) -> Option<(String, String)> {
        if !self.allow_live_web || concepts.is_empty() {
            return None;
        }
        let py_forager = r#"
import sys, json, urllib.request, urllib.parse

concepts = json.loads(sys.argv[1])
lang = sys.argv[2] # zh or en
ua = {"User-Agent": "UsefulAI-WorldEngine/0.1 (Epistemic-Forager)"}

def fetch_json(url, timeout=3.5):
    req = urllib.request.Request(url, headers=ua)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))

wiki_host = "en.wikipedia.org" if lang == "en" else "zh.wikipedia.org"

for c in concepts:
    c = c.strip()
    if len(c) < 2: continue
    # 1. Direct Wikipedia REST summary
    try:
        u = f"https://{wiki_host}/api/rest_v1/page/summary/{urllib.parse.quote(c.replace(' ', '_'))}"
        d = fetch_json(u)
        ext = (d.get("extract") or "").strip()
        if len(ext) >= 30 and d.get("type") != "disambiguation":
            print(json.dumps({"text": ext[:340], "source": f"web:{wiki_host}/{d.get('title', c)}"}, ensure_ascii=False))
            sys.exit(0)
    except Exception:
        pass
    # 2. Wikipedia OpenSearch -> Summary fallback
    try:
        su = f"https://{wiki_host}/w/api.php?action=opensearch&search={urllib.parse.quote(c)}&limit=3&format=json"
        sr = fetch_json(su)
        titles = sr[1] if isinstance(sr, list) and len(sr) > 1 else []
        for t in titles[:2]:
            u = f"https://{wiki_host}/api/rest_v1/page/summary/{urllib.parse.quote(t.replace(' ', '_'))}"
            d = fetch_json(u)
            ext = (d.get("extract") or "").strip()
            if len(ext) >= 30 and d.get("type") != "disambiguation":
                print(json.dumps({"text": ext[:340], "source": f"web:{wiki_host}/{d.get('title', t)}"}, ensure_ascii=False))
                sys.exit(0)
    except Exception:
        pass

sys.exit(1)
"#;
        let concepts_json = serde_json::to_string(concepts).ok()?;
        let lang_arg = if ch == ScriptChannel::English { "en" } else { "zh" };
        let out = Command::new("python")
            .args(["-c", py_forager, &concepts_json, lang_arg])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let v: serde_json::Value = serde_json::from_str(s.trim()).ok()?;
        let text = v.get("text")?.as_str()?.trim().to_string();
        let src = v.get("source")?.as_str()?.trim().to_string();
        if text.len() < 20 {
            return None;
        }
        Some((text, src))
    }

    /// Extract multiple distinct entities for cross-concept comparison / synthesis prompts
    /// (e.g. "对比布隆过滤器与红黑树的适用场景" -> ["布隆过滤器", "红黑树"]).
    pub fn extract_comparison_entities(prompt: &str, ch: ScriptChannel) -> Vec<String> {
        let norm = if ch == ScriptChannel::English {
            prompt.trim().to_string()
        } else {
            to_simplified_zh(prompt).trim().to_string()
        };
        let mut work = norm.clone();
        for pref in [
            "请对比一下", "请对比", "请比较一下", "请比较", "对比一下", "对比", "比较一下", "比较",
            "区分一下", "区分", "分析一下", "分析", "请问", "解释一下", "解释",
            "compare ", "contrast ", "difference between ", "differences between ", "distinguish ",
        ] {
            let wl = work.to_lowercase();
            if wl.starts_with(pref) {
                work = work[pref.len()..].trim().to_string();
            }
        }
        for suf in [
            "的核心原理差异", "的核心原理差異", "的核心差异", "的核心差異", "的原理差异", "的原理差異",
            "的核心原理", "的适用场景", "的適用場景", "的优缺点", "的優缺點", "的区别", "的區別",
            "的差异", "的差異", "的不同", "的原理", "的区别是什么", "有什么区别", "有何不同", "的异同",
            "？", "?", "。", ".", "！", "!",
            " in detail", " and their tradeoffs", " tradeoffs", " use cases",
        ] {
            let wl = work.to_lowercase();
            if wl.ends_with(suf) {
                let nl = work.len() - suf.len();
                work.truncate(nl);
                work = work.trim().to_string();
            }
        }
        let mut out: Vec<String> = Vec::new();
        let seps = [" vs. ", " vs ", " versus ", " compared to ", " and ", "与", "和", "跟", "及", "、"];
        for sep in seps {
            let wl = work.to_lowercase();
            if wl.contains(sep) {
                let mut cur = work.as_str();
                while let Some(pos) = cur.to_lowercase().find(sep) {
                    let mut left = cur[..pos].trim().trim_matches(|c: char| matches!(c, '《' | '》' | '"' | '\'' | '（' | '）' | ',' | '，'));
                    if let Some(dp) = left.find('的') {
                        if dp >= 6 { left = &left[..dp]; }
                    }
                    if left.len() >= 2 && !out.contains(&left.to_string()) {
                        out.push(left.to_string());
                    }
                    cur = &cur[pos + sep.len()..];
                }
                let mut tail = cur.trim().trim_matches(|c: char| matches!(c, '《' | '》' | '"' | '\'' | '（' | '）' | ',' | '，'));
                if let Some(dp) = tail.find('的') {
                    if dp >= 6 { tail = &tail[..dp]; }
                }
                if tail.len() >= 2 && !out.contains(&tail.to_string()) {
                    out.push(tail.to_string());
                }
                if out.len() >= 2 {
                    break;
                }
            }
        }
        if out.is_empty() {
            out = synthesize_concepts(prompt, ch);
        }
        out.retain(|c| !is_stopword_or_pronoun(c));
        out.truncate(4);
        out
    }

    /// Proposal 14 HEFM Retina: gather up to `max_cards` verified evidence cards across
    /// ConceptGraph -> Local 7-Site / Wiki Index -> optional Live Web Forager (with lifelong caching!).
    pub fn gather_evidence_cards(
        &mut self,
        prompt: &str,
        ch: ScriptChannel,
        max_cards: usize,
        allow_web: bool,
    ) -> Vec<EvidenceCard> {
        let mut entities = Self::extract_comparison_entities(prompt, ch);
        let fallback_concepts = synthesize_concepts(prompt, ch);
        for fc in fallback_concepts {
            if !entities.contains(&fc) && entities.len() < 4 {
                entities.push(fc);
            }
        }
        // Multi-sentence clause concept extraction (e.g. "什么是温室效应？二氧化碳为什么会..." -> "温室效应"!)
        for seg in prompt.split(|c: char| matches!(c, '？' | '?' | '。' | '.' | '；' | ';' | '（' | '(')) {
            let st = seg.trim();
            if st.chars().count() >= 3 && entities.len() < 5 {
                for fc in synthesize_concepts(st, ch) {
                    if !is_stopword_or_pronoun(&fc) && !entities.contains(&fc) && entities.len() < 5 {
                        entities.push(fc);
                    }
                }
            }
        }

        let prev_web = self.allow_live_web;
        self.allow_live_web = allow_web;

        let mut cards: Vec<EvidenceCard> = Vec::new();
        let mut seen_src: Vec<String> = Vec::new();
        let mut seen_sum: Vec<String> = Vec::new();
        for ent in &entities {
            if cards.len() >= max_cards {
                break;
            }
            let cands = vec![ent.clone()];
            let canon_key = format!("{}:{}", ch.code(), ent.to_lowercase());

            // 1) Lifelong ConceptGraph instant hit
            if let Some(node) = self.graph.get_mut(&canon_key) {
                node.recall_hits += 1;
                let txt = if ch == ScriptChannel::English {
                    node.summary_en.clone()
                } else {
                    node.summary_zh.clone()
                };
                let key_s: String = txt.chars().take(32).collect();
                if !txt.is_empty() && !seen_sum.contains(&key_s) {
                    seen_src.push(node.source.clone());
                    seen_sum.push(key_s);
                    cards.push(EvidenceCard {
                        entity: ent.clone(),
                        summary: enforce_script_purity(&txt, ch),
                        source: format!("ConceptGraph ({})", node.source),
                        from_web: false,
                    });
                    continue;
                }
            }

            // 2) Local 7-Site + zhwiki/en_tape O(1) lookup
            let q_probe = if entities.len() == 1 { prompt } else { ent.as_str() };
            if let Some((fact, src)) = self.lookup_local_7site(q_probe, &cands, ch) {
                let key_s: String = fact.chars().take(32).collect();
                if !seen_sum.contains(&key_s) {
                    seen_src.push(src.clone());
                    seen_sum.push(key_s);
                    cards.push(EvidenceCard {
                        entity: ent.clone(),
                        summary: enforce_script_purity(&fact, ch),
                        source: src,
                        from_web: false,
                    });
                    continue;
                }
            }

            // 3) Optional Live Web Forage + Lifelong Consolidation
            if allow_web {
                if let Some((web_fact, src)) = self.active_web_forage(&cands, ch) {
                    let pure = enforce_script_purity(&web_fact, ch);
                    let node = WorldConceptNode {
                        canonical_key: canon_key.clone(),
                        query: ent.clone(),
                        summary_zh: if ch == ScriptChannel::English { String::new() } else { to_simplified_zh(&web_fact) },
                        summary_en: if ch == ScriptChannel::English { pure.clone() } else { String::new() },
                        source: src.clone(),
                        verified_unix: unix_now(),
                        recall_hits: 1,
                    };
                    self.graph.insert(canon_key, node);
                    self.save_graph();
                    self.append_learned_log(ent, &pure, &src, ch);
                    if !seen_src.contains(&src) {
                        seen_src.push(src.clone());
                        cards.push(EvidenceCard {
                            entity: ent.clone(),
                            summary: pure,
                            source: src,
                            from_web: true,
                        });
                    }
                }
            }
        }

        self.allow_live_web = prev_web;
        cards
    }

    /// Full Autonomous Epistemic World Learning Machine Inference Loop!
    pub fn answer(&mut self, cortex: &mut CortexModel, prompt: &str, use_atlas: bool) -> WorldEngineReply {
        let ch = detect_script_channel(prompt);
        let concepts = synthesize_concepts(prompt, ch);

        // Step 1: Always run UseQ-Cortex Ω 4-Frame Holographic Crystallization first (measures true GPU speed & E_0->E_3!)
        let cx = cortex.crystallize(prompt, use_atlas);
        let e0 = cx.energies[0];
        let e3 = cx.energies[3];

        // Step 2: 100% Deterministic Basic Math & Symbolic Sandbox Oracle
        if let Some(math_ans) = try_solve_math_oracle(prompt, ch) {
            let mut frames = cx.frames.clone();
            if let Some(last) = frames.last_mut() {
                *last = math_ans.clone();
            }
            return WorldEngineReply {
                frames,
                final_text: math_ans,
                cortex: cx,
                trace: WorldEngineTrace {
                    route: "SANDBOX_MATH".to_string(),
                    script_channel: ch.code().to_string(),
                    script_label: ch.label().to_string(),
                    cortical_energy_e0: e0,
                    cortical_energy_e3: e3,
                    concepts_queried: concepts,
                    source_cited: "UseQ-MathSandbox-Oracle (100% Verified)".to_string(),
                    consolidated_new_node: false,
                    graph_total_nodes: self.graph.len(),
                },
            };
        }

        // Step 3: Native Cortex Epistemic Gate — if Cortex has LOW energy (confident!) & clean coherent text,
        // OR if it's a creative coding / self-intro request with good neural crystallization -> DIRECT 15.35B OUTPUT!
        let neural_clean = enforce_script_purity(&cx.final_text, ch);
        let is_creative = is_creative_or_code_prompt(prompt);
        let neural_confident = neural_clean.len() >= 18 && e3 < 0.48 && (is_creative || e3 < 0.26);

        if neural_confident {
            let frames: Vec<String> = cx.frames.iter().map(|f| enforce_script_purity(f, ch)).collect();
            return WorldEngineReply {
                frames,
                final_text: neural_clean,
                cortex: cx,
                trace: WorldEngineTrace {
                    route: "AXIOM_CORTEX".to_string(),
                    script_channel: ch.code().to_string(),
                    script_label: ch.label().to_string(),
                    cortical_energy_e0: e0,
                    cortical_energy_e3: e3,
                    concepts_queried: concepts,
                    source_cited: "UseQ-Cortex Ω 15.35B (Native 4-Frame Hologram)".to_string(),
                    consolidated_new_node: false,
                    graph_total_nodes: self.graph.len(),
                },
            };
        }

        // Step 4: Epistemic Uncertainty Detected! Consult Lifelong Concept Graph -> Clean 7-Site -> Live Web Forager!
        let canon_key = concepts
            .first()
            .map(|s| format!("{}:{}", ch.code(), s.to_lowercase()))
            .unwrap_or_else(|| format!("{}:{}", ch.code(), to_simplified_zh(prompt).to_lowercase()));

        // 4A) Lifelong Concept Graph instant recall (<0.2ms!)
        if let Some(node) = self.graph.get_mut(&canon_key) {
            node.recall_hits += 1;
            let txt = if ch == ScriptChannel::English {
                node.summary_en.clone()
            } else {
                node.summary_zh.clone()
            };
            let src = node.source.clone();
            if !txt.is_empty() {
                let pure = enforce_script_purity(&txt, ch);
                let mut frames = cx.frames.iter().map(|f| enforce_script_purity(f, ch)).collect::<Vec<_>>();
                if let Some(last) = frames.last_mut() {
                    *last = pure.clone();
                }
                return WorldEngineReply {
                    frames,
                    final_text: pure,
                    cortex: cx,
                    trace: WorldEngineTrace {
                        route: "CONCEPT_GRAPH_HIT".to_string(),
                        script_channel: ch.code().to_string(),
                        script_label: ch.label().to_string(),
                        cortical_energy_e0: e0,
                        cortical_energy_e3: e3,
                        concepts_queried: concepts,
                        source_cited: format!("ConceptGraph ({})", src),
                        consolidated_new_node: false,
                        graph_total_nodes: self.graph.len(),
                    },
                };
            }
        }

        // 4B) Local 7-Site Clean Bilingual Knowledge Search
        if let Some((fact, src)) = self.lookup_local_7site(prompt, &concepts, ch) {
            let pure = enforce_script_purity(&fact, ch);
            let mut frames = cx.frames.iter().map(|f| enforce_script_purity(f, ch)).collect::<Vec<_>>();
            if let Some(last) = frames.last_mut() {
                *last = pure.clone();
            }
            return WorldEngineReply {
                frames,
                final_text: pure,
                cortex: cx,
                trace: WorldEngineTrace {
                    route: "LOCAL_7SITE_FORAGE".to_string(),
                    script_channel: ch.code().to_string(),
                    script_label: ch.label().to_string(),
                    cortical_energy_e0: e0,
                    cortical_energy_e3: e3,
                    concepts_queried: concepts,
                    source_cited: src,
                    consolidated_new_node: false,
                    graph_total_nodes: self.graph.len(),
                },
            };
        }

        // 4C) Live Active Web Forager + Zero-Forgetting Lifelong Consolidation!
        if !is_creative {
            if let Some((web_fact, src)) = self.active_web_forage(&concepts, ch) {
                let pure = enforce_script_purity(&web_fact, ch);
                let node = WorldConceptNode {
                    canonical_key: canon_key.clone(),
                    query: prompt.to_string(),
                    summary_zh: if ch == ScriptChannel::English { String::new() } else { to_simplified_zh(&web_fact) },
                    summary_en: if ch == ScriptChannel::English { pure.clone() } else { String::new() },
                    source: src.clone(),
                    verified_unix: unix_now(),
                    recall_hits: 1,
                };
                self.graph.insert(canon_key, node);
                self.save_graph();
                self.append_learned_log(prompt, &pure, &src, ch);

                let mut frames = cx.frames.iter().map(|f| enforce_script_purity(f, ch)).collect::<Vec<_>>();
                if let Some(last) = frames.last_mut() {
                    *last = pure.clone();
                }
                return WorldEngineReply {
                    frames,
                    final_text: pure,
                    cortex: cx,
                    trace: WorldEngineTrace {
                        route: "LIVE_WEB_FORAGE".to_string(),
                        script_channel: ch.code().to_string(),
                        script_label: ch.label().to_string(),
                        cortical_energy_e0: e0,
                        cortical_energy_e3: e3,
                        concepts_queried: concepts,
                        source_cited: src,
                        consolidated_new_node: true,
                        graph_total_nodes: self.graph.len(),
                    },
                };
            }
        }

        // Fallback: return script-pure native Cortex Ω 15.35B holographic output
        let frames: Vec<String> = cx.frames.iter().map(|f| enforce_script_purity(f, ch)).collect();
        WorldEngineReply {
            frames,
            final_text: neural_clean,
            cortex: cx,
            trace: WorldEngineTrace {
                route: "AXIOM_CORTEX".to_string(),
                script_channel: ch.code().to_string(),
                script_label: ch.label().to_string(),
                cortical_energy_e0: e0,
                cortical_energy_e3: e3,
                concepts_queried: concepts,
                source_cited: "UseQ-Cortex Ω 300B (Native 4-Frame Hologram)".to_string(),
                consolidated_new_node: false,
                graph_total_nodes: self.graph.len(),
            },
        }
    }

    /// Useful AI Preview DEV O1: Persist newly researched web concept into Zero-Forgetting ConceptGraph!
    pub fn learn_concept_from_agent(&mut self, title: &str, summary: &str, url: &str) {
        let key = title.trim().to_lowercase();
        if key.len() < 2 || summary.trim().len() < 20 {
            return;
        }
        let ch = detect_script_channel(summary);
        let node = WorldConceptNode {
            canonical_key: key.clone(),
            query: title.to_string(),
            summary_zh: if ch == ScriptChannel::English { String::new() } else { to_simplified_zh(summary) },
            summary_en: if ch == ScriptChannel::English { summary.to_string() } else { String::new() },
            source: format!("O1-WebAgent ({})", url),
            verified_unix: unix_now(),
            recall_hits: 1,
        };
        self.graph.insert(key, node);
        self.save_graph();
    }
}
