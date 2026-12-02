use std::collections::{BinaryHeap, HashMap};
use std::io::{self, Read, Write};
use std::path::Path;

pub const DOC_TOKEN: u16 = 256;
const FIRST_MERGE_ID: u16 = 257;

#[derive(Clone)]
pub struct BpeTokenizer {
    pub vocab_size: usize,
    pub merges: Vec<(u16, u16)>,
    pub merge_map: HashMap<u32, u16>,
    pub token_bytes: Vec<Vec<u8>>,
    /// v7: DeepSeek-V3 / Llama-3 style single-digit isolation (0..9 never merged during encode!)
    pub single_digit_mode: bool,
}

#[inline]
fn pack_pair(a: u16, b: u16) -> u32 {
    ((a as u32) << 16) | (b as u32)
}

#[inline]
fn unpack_pair(p: u32) -> (u16, u16) {
    ((p >> 16) as u16, (p & 0xFFFF) as u16)
}

#[inline]
fn is_split_char(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | ' '
            | '\t'
            | '，'
            | '。'
            | '、'
            | '；'
            | '：'
            | '！'
            | '？'
            | '（'
            | '）'
            | '《'
            | '》'
            | '「'
            | '」'
            | '『'
            | '』'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '—'
            | '…'
            | '·'
            | ','
            | '.'
            | ';'
            | ':'
            | '!'
            | '?'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '"'
            | '\''
            | '/'
            | '-'
    )
}

/// Fast pre-tokenizer that breaks on punctuation/whitespace and bounds long CJK runs
/// so BPE merges stay clean, fast, and cache-friendly while preserving exact bytes.
/// When `split_digits` is true (v7), every ASCII digit '0'..'9' and math operator is
/// emitted as an isolated single-character token (100% compatible with existing vocab!).
fn pretokenize_mode<'a>(text: &'a str, out: &mut Vec<&'a str>, split_digits: bool) {
    out.clear();
    let mut start = 0usize;
    let mut run_chars = 0usize;
    for (idx, ch) in text.char_indices() {
        let len = ch.len_utf8();
        let is_digit_or_op = split_digits
            && (ch.is_ascii_digit()
                || matches!(ch, '+' | '-' | '*' | '×' | '÷' | '=' | '<' | '>'));
        if is_split_char(ch) || is_digit_or_op {
            if idx > start {
                out.push(&text[start..idx]);
            }
            out.push(&text[idx..idx + len]);
            start = idx + len;
            run_chars = 0;
        } else {
            run_chars += 1;
            if run_chars >= 24 {
                out.push(&text[start..idx + len]);
                start = idx + len;
                run_chars = 0;
            }
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
}

fn pretokenize<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    pretokenize_mode(text, out, false);
}

impl BpeTokenizer {
    pub fn from_merges(merges: Vec<(u16, u16)>) -> Self {
        let vocab_size = FIRST_MERGE_ID as usize + merges.len();
        let mut merge_map = HashMap::with_capacity(merges.len() * 2);
        let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        for b in 0..=255u8 {
            token_bytes.push(vec![b]);
        }
        token_bytes.push(b"\n\n".to_vec()); // 256 = DOC_TOKEN
        for (i, &(a, b)) in merges.iter().enumerate() {
            let id = FIRST_MERGE_ID + i as u16;
            merge_map.insert(pack_pair(a, b), id);
            let mut bytes = Vec::with_capacity(
                token_bytes[a as usize].len() + token_bytes[b as usize].len(),
            );
            bytes.extend_from_slice(&token_bytes[a as usize]);
            bytes.extend_from_slice(&token_bytes[b as usize]);
            token_bytes.push(bytes);
        }
        Self {
            vocab_size,
            merges,
            merge_map,
            token_bytes,
            single_digit_mode: false,
        }
    }

    /// Enable v7 Single-Digit Tokenization (0..9 never merged; 100% checkpoint-compatible!)
    pub fn enable_single_digit_mode(&mut self) {
        self.single_digit_mode = true;
    }

    /// Return a [vocab_size] byte mask where 1 marks any merged BPE token (id >= 257)
    /// containing an ASCII digit '0'..'9', so GPU sampling strictly emits single digits!
    pub fn merged_digit_ban_mask(&self) -> Vec<u8> {
        let mut mask = vec![0u8; self.vocab_size];
        for id in (FIRST_MERGE_ID as usize)..self.vocab_size {
            if self.token_bytes[id].iter().any(|&b| b.is_ascii_digit()) {
                mask[id] = 1;
            }
        }
        mask
    }

    pub fn train(text: &str, target_vocab: usize, max_train_bytes: usize) -> Self {
        assert!(
            target_vocab >= FIRST_MERGE_ID as usize && target_vocab <= 65535,
            "vocab must be in 257..=65535"
        );
        // Truncate cleanly at UTF-8 char boundary
        let slice = if max_train_bytes > 0 && text.len() > max_train_bytes {
            let mut end = max_train_bytes;
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            &text[..end]
        } else {
            text
        };

        let mut seg_freq: HashMap<&str, u32> = HashMap::with_capacity(262_144);
        let mut pieces = Vec::new();
        for article in slice.split("\n\n") {
            pretokenize(article, &mut pieces);
            for &p in &pieces {
                if p.len() >= 2 {
                    *seg_freq.entry(p).or_insert(0) += 1;
                }
            }
        }

        let mut segs: Vec<(Vec<u16>, i64)> = seg_freq
            .into_iter()
            .map(|(s, c)| (s.as_bytes().iter().map(|&b| b as u16).collect(), c as i64))
            .collect();

        let mut pair_counts: HashMap<u32, i64> = HashMap::with_capacity(131_072);
        let mut pair_locs: HashMap<u32, Vec<u32>> = HashMap::with_capacity(131_072);

        for (sid, (toks, freq)) in segs.iter().enumerate() {
            let sid32 = sid as u32;
            for w in toks.windows(2) {
                let p = pack_pair(w[0], w[1]);
                *pair_counts.entry(p).or_insert(0) += *freq;
                let locs = pair_locs.entry(p).or_default();
                if locs.last().copied() != Some(sid32) {
                    locs.push(sid32);
                }
            }
        }

        let mut heap: BinaryHeap<(i64, u32)> = BinaryHeap::with_capacity(pair_counts.len());
        for (&p, &c) in &pair_counts {
            if c >= 2 {
                heap.push((c, p));
            }
        }

        let num_merges = target_vocab - FIRST_MERGE_ID as usize;
        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(num_merges);
        let mut new_toks: Vec<u16> = Vec::with_capacity(128);
        let mut touched_pairs: Vec<u32> = Vec::with_capacity(64);

        while merges.len() < num_merges {
            let best_pair = loop {
                match heap.pop() {
                    None => break None,
                    Some((cnt, p)) => {
                        let cur = pair_counts.get(&p).copied().unwrap_or(0);
                        if cur == cnt && cur >= 2 {
                            break Some(p);
                        }
                    }
                }
            };
            let Some(pair) = best_pair else {
                break;
            };
            let (a, b) = unpack_pair(pair);
            let new_id = FIRST_MERGE_ID + merges.len() as u16;
            merges.push((a, b));
            pair_counts.insert(pair, 0);

            let Some(locs) = pair_locs.remove(&pair) else {
                continue;
            };

            touched_pairs.clear();
            for sid32 in locs {
                let sid = sid32 as usize;
                let (ref mut toks, freq) = segs[sid];
                if toks.len() < 2 {
                    continue;
                }
                // Quick check if pair still exists
                let mut found = false;
                for i in 0..toks.len() - 1 {
                    if toks[i] == a && toks[i + 1] == b {
                        found = true;
                        break;
                    }
                }
                if !found {
                    continue;
                }

                // Subtract all old pairs in this segment
                for w in toks.windows(2) {
                    let op = pack_pair(w[0], w[1]);
                    if let Some(v) = pair_counts.get_mut(&op) {
                        *v -= freq;
                    }
                }

                // Replace (a, b) -> new_id greedily left-to-right
                new_toks.clear();
                let mut i = 0usize;
                while i < toks.len() {
                    if i + 1 < toks.len() && toks[i] == a && toks[i + 1] == b {
                        new_toks.push(new_id);
                        i += 2;
                    } else {
                        new_toks.push(toks[i]);
                        i += 1;
                    }
                }
                std::mem::swap(toks, &mut new_toks);

                // Add all new pairs in this segment
                for w in toks.windows(2) {
                    let np = pack_pair(w[0], w[1]);
                    let entry = pair_counts.entry(np).or_insert(0);
                    *entry += freq;
                    let pl = pair_locs.entry(np).or_default();
                    if pl.last().copied() != Some(sid32) {
                        pl.push(sid32);
                    }
                    touched_pairs.push(np);
                }
            }

            // Push updated pair counts to lazy heap
            touched_pairs.sort_unstable();
            touched_pairs.dedup();
            for &np in &touched_pairs {
                if let Some(&c) = pair_counts.get(&np) {
                    if c >= 2 {
                        heap.push((c, np));
                    }
                }
            }
        }

        Self::from_merges(merges)
    }

    pub fn encode_segment(&self, seg: &str, out: &mut Vec<u16>) {
        let bytes = seg.as_bytes();
        if bytes.len() <= 1 {
            if let Some(&b) = bytes.first() {
                out.push(b as u16);
            }
            return;
        }
        let mut toks: Vec<u16> = bytes.iter().map(|&b| b as u16).collect();
        loop {
            if toks.len() < 2 {
                break;
            }
            let mut best_rank = u16::MAX;
            let mut best_pair = 0u32;
            for w in toks.windows(2) {
                let p = pack_pair(w[0], w[1]);
                if let Some(&id) = self.merge_map.get(&p) {
                    if id < best_rank {
                        best_rank = id;
                        best_pair = p;
                    }
                }
            }
            if best_rank == u16::MAX {
                break;
            }
            let (a, b) = unpack_pair(best_pair);
            let mut write = 0usize;
            let mut i = 0usize;
            while i < toks.len() {
                if i + 1 < toks.len() && toks[i] == a && toks[i + 1] == b {
                    toks[write] = best_rank;
                    write += 1;
                    i += 2;
                } else {
                    toks[write] = toks[i];
                    write += 1;
                    i += 1;
                }
            }
            toks.truncate(write);
        }
        out.extend_from_slice(&toks);
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        let mut pieces = Vec::new();
        let mut cache: HashMap<&str, Vec<u16>> = HashMap::new();
        let mut tmp = Vec::new();
        let mut first = true;
        for article in text.split("\n\n") {
            if !first {
                out.push(DOC_TOKEN);
            }
            first = false;
            pretokenize_mode(article, &mut pieces, self.single_digit_mode);
            for &p in &pieces {
                if let Some(cached) = cache.get(p) {
                    out.extend_from_slice(cached);
                } else {
                    tmp.clear();
                    self.encode_segment(p, &mut tmp);
                    out.extend_from_slice(&tmp);
                    if cache.len() < 65_536 {
                        cache.insert(p, tmp.clone());
                    }
                }
            }
        }
        out
    }

    /// Parallel multi-threaded encoding across all CPU cores!
    pub fn encode_parallel(&self, text: &str) -> Vec<u16> {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        if text.len() < 256_000 || n_threads <= 1 {
            return self.encode(text);
        }
        // Split text on "\n\n" boundaries into ~n_threads chunks
        let target_chunk = text.len() / n_threads;
        let mut slices: Vec<&str> = Vec::with_capacity(n_threads);
        let mut start = 0usize;
        for t in 1..n_threads {
            let want = t * target_chunk;
            if want <= start || want >= text.len() {
                continue;
            }
            let mut pos = want;
            while pos < text.len() && !text.is_char_boundary(pos) {
                pos += 1;
            }
            if let Some(rel) = text[pos..].find("\n\n") {
                let split = pos + rel;
                slices.push(&text[start..split]);
                start = split + 2;
            }
        }
        if start < text.len() {
            slices.push(&text[start..]);
        }

        let results: Vec<Vec<u16>> = std::thread::scope(|s| {
            let handles: Vec<_> = slices
                .into_iter()
                .map(|sl| s.spawn(move || self.encode(sl)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total_len: usize = results.iter().map(|v| v.len() + 1).sum();
        let mut out = Vec::with_capacity(total_len);
        for (i, part) in results.into_iter().enumerate() {
            if i > 0 {
                out.push(DOC_TOKEN);
            }
            out.extend_from_slice(&part);
        }
        out
    }

    pub fn decode(&self, ids: &[u16]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if let Some(b) = self.token_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn token_byte_len(&self, id: u16) -> usize {
        self.token_bytes.get(id as usize).map(|b| b.len()).unwrap_or(1)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"UBPE")?;
        f.write_all(&(self.merges.len() as u32).to_le_bytes())?;
        for &(a, b) in &self.merges {
            f.write_all(&a.to_le_bytes())?;
            f.write_all(&b.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() < 8 || &bytes[..4] != b"UBPE" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad UBPE magic"));
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        if bytes.len() < 8 + n * 4 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated UBPE"));
        }
        let mut merges = Vec::with_capacity(n);
        let mut pos = 8;
        for _ in 0..n {
            let a = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            let b = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            pos += 4;
            merges.push((a, b));
        }
        Ok(Self::from_merges(merges))
    }
}

pub struct BinaryCorpus {
    pub tokenizer: BpeTokenizer,
    pub tokens: Vec<u16>,
    pub raw_utf8_bytes: u64,
}

impl BinaryCorpus {
    /// Loads cached BPE tokenizer + u16 token stream if present, otherwise trains & caches them.
    pub fn load_or_build(
        text_path: &str,
        vocab_size: usize,
        cache_dir: &str,
        train_bytes: usize,
    ) -> io::Result<Self> {
        std::fs::create_dir_all(cache_dir)?;
        let tok_path = Path::new(cache_dir).join(format!("bpe_{}.bin", vocab_size));
        let bin_path = Path::new(cache_dir).join(format!("tokens_{}.u16", vocab_size));

        if tok_path.exists() && bin_path.exists() {
            let tokenizer = BpeTokenizer::load(&tok_path)?;
            let raw = std::fs::read(&bin_path)?;
            if raw.len() >= 16 && &raw[..4] == b"UTOK" {
                let raw_utf8_bytes = u64::from_le_bytes(raw[4..12].try_into().unwrap());
                let count = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
                if raw.len() >= 16 + count * 2 {
                    let mut tokens = Vec::with_capacity(count);
                    let mut p = 16;
                    for _ in 0..count {
                        tokens.push(u16::from_le_bytes([raw[p], raw[p + 1]]));
                        p += 2;
                    }
                    return Ok(Self {
                        tokenizer,
                        tokens,
                        raw_utf8_bytes,
                    });
                }
            }
        }

        let raw_text = std::fs::read_to_string(text_path)?;
        let raw_utf8_bytes = raw_text.len() as u64;
        let tokenizer = if tok_path.exists() {
            BpeTokenizer::load(&tok_path)?
        } else {
            let t = BpeTokenizer::train(&raw_text, vocab_size, train_bytes);
            t.save(&tok_path)?;
            t
        };

        let tokens = tokenizer.encode_parallel(&raw_text);
        let mut f = std::fs::File::create(&bin_path)?;
        f.write_all(b"UTOK")?;
        f.write_all(&raw_utf8_bytes.to_le_bytes())?;
        f.write_all(&(tokens.len() as u32).to_le_bytes())?;
        let mut buf = Vec::with_capacity(tokens.len() * 2);
        for &id in &tokens {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        f.write_all(&buf)?;

        Ok(Self {
            tokenizer,
            tokens,
            raw_utf8_bytes,
        })
    }
}
