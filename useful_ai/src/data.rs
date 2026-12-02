pub const BOS: usize = 0;
pub const EOS: usize = 1;

pub struct Vocab {
    chars: Vec<char>,
    index: std::collections::HashMap<char, usize>,
}

impl Vocab {
    pub fn new() -> Self {
        let chars: Vec<char> = vec![
            '你', '好', '，', '我', '是', '再', '见', '不', '客', '气', '早', '上', '您', '嗨',
            '谁', '谢', 'U', 's', 'e', 'f', 'u', 'l', 'A', 'I',
        ];
        let mut index = std::collections::HashMap::new();
        for (i, &c) in chars.iter().enumerate() {
            index.insert(c, i + 2);
        }
        Self { chars, index }
    }

    pub fn len(&self) -> usize {
        self.chars.len() + 2
    }

    pub fn id(&self, c: char) -> usize {
        *self
            .index
            .get(&c)
            .unwrap_or_else(|| panic!("character {c:?} not in vocab"))
    }

    pub fn ch(&self, id: usize) -> Option<char> {
        if id >= 2 {
            self.chars.get(id - 2).copied()
        } else {
            None
        }
    }
}

pub struct Sample {
    pub input: Vec<usize>,
    pub output: Vec<usize>,
}

pub fn dataset(vocab: &Vocab) -> Vec<Sample> {
    let pairs = [
        ("你好", "你好，我是UsefulAI"),
        ("您好", "你好，我是UsefulAI"),
        ("嗨", "你好，我是UsefulAI"),
        ("早上好", "你好，我是UsefulAI"),
        ("你是谁", "我是UsefulAI"),
        ("再见", "再见，我是UsefulAI"),
        ("谢谢", "不客气，我是UsefulAI"),
    ];

    pairs
        .iter()
        .map(|(x, y)| Sample {
            input: x.chars().map(|c| vocab.id(c)).collect(),
            output: y
                .chars()
                .map(|c| vocab.id(c))
                .chain(std::iter::once(EOS))
                .collect(),
        })
        .collect()
}
