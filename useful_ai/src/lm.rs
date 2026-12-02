use std::collections::HashMap;
use std::io::{self, Write};

use crate::model::{add_outer, matvec, matvec_t, softmax, Param, Rng};

pub struct Corpus {
    pub tokens: Vec<u32>,
    pub chars: Vec<char>,
    pub index: HashMap<char, u32>,
    pub unk_rate: f32,
}

impl Corpus {
    pub fn load(path: &str, max_chars: usize, vocab_size: usize) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let text: String = if max_chars > 0 {
            raw.chars().take(max_chars).collect()
        } else {
            raw
        };

        let mut counts: HashMap<char, usize> = HashMap::new();
        for ch in text.chars() {
            *counts.entry(ch).or_insert(0) += 1;
        }
        let mut freq: Vec<(char, usize)> = counts.into_iter().collect();
        freq.sort_by(|a, b| b.1.cmp(&a.1));

        let take = vocab_size.saturating_sub(2);
        let chars: Vec<char> = freq.iter().take(take).map(|&(c, _)| c).collect();
        let mut index = HashMap::new();
        for (i, &c) in chars.iter().enumerate() {
            index.insert(c, (i + 2) as u32);
        }

        let mut tokens = Vec::with_capacity(text.len());
        let mut unknown = 0usize;
        let mut total = 0usize;
        for article in text.split("\n\n") {
            for ch in article.chars() {
                total += 1;
                match index.get(&ch) {
                    Some(&id) => tokens.push(id),
                    None => {
                        unknown += 1;
                        tokens.push(0);
                    }
                }
            }
            tokens.push(1);
        }

        let unk_rate = if total > 0 {
            unknown as f32 / total as f32
        } else {
            0.0
        };

        Ok(Self {
            tokens,
            chars,
            index,
            unk_rate,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.chars.len() + 2
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .map(|c| self.index.get(&c).copied().unwrap_or(0) as usize)
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| {
                if id == 0 {
                    '□'
                } else if id == 1 {
                    '\n'
                } else {
                    *self.chars.get(id - 2).unwrap_or(&'□')
                }
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
pub struct LmConfig {
    pub vocab: usize,
    pub emb: usize,
    pub hidden: usize,
    pub tape_slots: usize,
    pub tape_dim: usize,
}

pub struct LmModel {
    pub cfg: LmConfig,
    pub emb: Param,
    pub wx: Param,
    pub wh: Param,
    pub wr: Param,
    pub bh: Param,
    pub wv: Param,
    pub wg: Param,
    pub wy: Param,
    pub by: Param,
    pub m0: Param,
}

pub struct LmCache {
    pub input: Vec<usize>,
    pub target: Vec<usize>,
    pub x: Vec<Vec<f32>>,
    pub h_prev: Vec<Vec<f32>>,
    pub h: Vec<Vec<f32>>,
    pub r: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub g: Vec<f32>,
    pub probs: Vec<Vec<f32>>,
    pub slots: Vec<usize>,
    pub loss: f32,
}

impl LmModel {
    pub fn new(cfg: LmConfig, rng: &mut Rng) -> Self {
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        let n = cfg.tape_slots;
        let m = cfg.tape_dim;
        Self {
            emb: Param::glorot(v, d, rng),
            wx: Param::glorot(h, d, rng),
            wh: Param::glorot(h, h, rng),
            wr: Param::glorot(h, m, rng),
            bh: Param::zeros(h),
            wv: Param::glorot(m, h, rng),
            wg: Param::zeros(h),
            wy: Param::glorot(v, h + m, rng),
            by: Param::zeros(v),
            m0: Param::zeros(n * m),
            cfg,
        }
    }

    fn each_param_mut(&mut self) -> [&mut Param; 10] {
        [
            &mut self.emb,
            &mut self.wx,
            &mut self.wh,
            &mut self.wr,
            &mut self.bh,
            &mut self.wv,
            &mut self.wg,
            &mut self.wy,
            &mut self.by,
            &mut self.m0,
        ]
    }

    pub fn from_parts(
        cfg: LmConfig,
        emb: Vec<f32>,
        wx: Vec<f32>,
        wh: Vec<f32>,
        wr: Vec<f32>,
        bh: Vec<f32>,
        wv: Vec<f32>,
        wg: Vec<f32>,
        wy: Vec<f32>,
        by: Vec<f32>,
        m0: Vec<f32>,
    ) -> Self {
        Self {
            cfg,
            emb: Param::from_data(emb),
            wx: Param::from_data(wx),
            wh: Param::from_data(wh),
            wr: Param::from_data(wr),
            bh: Param::from_data(bh),
            wv: Param::from_data(wv),
            wg: Param::from_data(wg),
            wy: Param::from_data(wy),
            by: Param::from_data(by),
            m0: Param::from_data(m0),
        }
    }

    pub fn param_count(&self) -> usize {
        let mut n = 0;
        for p in [
            &self.emb,
            &self.wx,
            &self.wh,
            &self.wr,
            &self.bh,
            &self.wv,
            &self.wg,
            &self.wy,
            &self.by,
            &self.m0,
        ] {
            n += p.data.len();
        }
        n
    }

    pub fn num_param_tensors(&self) -> usize {
        10
    }

    pub fn param(&self, idx: usize) -> &Param {
        match idx {
            0 => &self.emb,
            1 => &self.wx,
            2 => &self.wh,
            3 => &self.wr,
            4 => &self.bh,
            5 => &self.wv,
            6 => &self.wg,
            7 => &self.wy,
            8 => &self.by,
            9 => &self.m0,
            _ => panic!("bad param index"),
        }
    }

    pub fn param_mut(&mut self, idx: usize) -> &mut Param {
        match idx {
            0 => &mut self.emb,
            1 => &mut self.wx,
            2 => &mut self.wh,
            3 => &mut self.wr,
            4 => &mut self.bh,
            5 => &mut self.wv,
            6 => &mut self.wg,
            7 => &mut self.wy,
            8 => &mut self.by,
            9 => &mut self.m0,
            _ => panic!("bad param index"),
        }
    }

    pub(crate) fn zero_grads(&mut self) {
        for p in self.each_param_mut() {
            p.zero_grad();
        }
    }

    pub(crate) fn scale_grads(&mut self, scale: f32) {
        for p in self.each_param_mut() {
            for g in p.grad.iter_mut() {
                *g *= scale;
            }
        }
    }

    pub(crate) fn clip_grads(&mut self, max_norm: f32) {
        let mut norm_sq = 0.0f32;
        for p in self.each_param_mut() {
            for &g in &p.grad {
                norm_sq += g * g;
            }
        }
        let norm = norm_sq.sqrt();
        if norm > max_norm {
            let scale = max_norm / (norm + 1e-6);
            self.scale_grads(scale);
        }
    }

    pub(crate) fn adam_step(&mut self, lr: f32, t: u32) {
        for p in self.each_param_mut() {
            p.step(lr, t, 0.9, 0.999, 1e-8);
        }
    }

    pub fn forward(&self, input: &[usize], target: &[usize]) -> LmCache {
        let d = self.cfg.emb;
        let hdim = self.cfg.hidden;
        let n = self.cfg.tape_slots;
        let mdim = self.cfg.tape_dim;
        let v = self.cfg.vocab;

        let mut tape = self.m0.data.clone();
        let mut hprev = vec![0.0; hdim];

        let mut x_s = Vec::new();
        let mut hp_s = Vec::new();
        let mut h_s = Vec::new();
        let mut r_s = Vec::new();
        let mut v_s = Vec::new();
        let mut g_s = Vec::new();
        let mut probs_s = Vec::new();
        let mut slots = Vec::new();
        let mut loss = 0.0;

        for t in 0..input.len() {
            let slot = t % n;
            slots.push(slot);

            let mut x = vec![0.0; d];
            let base = input[t] * d;
            for j in 0..d {
                x[j] = self.emb.data[base + j];
            }

            let mut r = vec![0.0; mdim];
            let slot_base = slot * mdim;
            for j in 0..mdim {
                r[j] = tape[slot_base + j];
            }

            let wx = matvec(&self.wx.data, hdim, d, &x);
            let wh = matvec(&self.wh.data, hdim, hdim, &hprev);
            let wr = matvec(&self.wr.data, hdim, mdim, &r);
            let mut a = vec![0.0; hdim];
            for i in 0..hdim {
                a[i] = wx[i] + wh[i] + wr[i] + self.bh.data[i];
            }

            let mut hh = vec![0.0; hdim];
            for i in 0..hdim {
                hh[i] = a[i].tanh();
            }

            let vv = matvec(&self.wv.data, mdim, hdim, &hh);
            let mut gate = 0.0;
            for i in 0..hdim {
                gate += self.wg.data[i] * hh[i];
            }
            let g = 1.0 / (1.0 + (-gate).exp());

            for j in 0..mdim {
                let old = tape[slot_base + j];
                tape[slot_base + j] = (1.0 - g) * old + g * vv[j];
            }

            let mut z = vec![0.0; hdim + mdim];
            z[..hdim].copy_from_slice(&hh);
            z[hdim..].copy_from_slice(&r);

            let mut logits = matvec(&self.wy.data, v, hdim + mdim, &z);
            for i in 0..v {
                logits[i] += self.by.data[i];
            }
            let p = softmax(&logits);
            loss += -p[target[t]].max(1e-12).ln();

            x_s.push(x);
            hp_s.push(hprev.clone());
            h_s.push(hh.clone());
            r_s.push(r);
            v_s.push(vv);
            g_s.push(g);
            probs_s.push(p);

            hprev = hh;
        }

        LmCache {
            input: input.to_vec(),
            target: target.to_vec(),
            x: x_s,
            h_prev: hp_s,
            h: h_s,
            r: r_s,
            v: v_s,
            g: g_s,
            probs: probs_s,
            slots,
            loss,
        }
    }

    pub fn backward(&mut self, cache: &LmCache) {
        let d = self.cfg.emb;
        let hdim = self.cfg.hidden;
        let n = self.cfg.tape_slots;
        let mdim = self.cfg.tape_dim;
        let v = self.cfg.vocab;
        let t_len = cache.probs.len();

        let mut dh_next = vec![0.0; hdim];
        let mut dm_after = vec![0.0; n * mdim];

        for t in (0..t_len).rev() {
            let slot = cache.slots[t];
            let slot_base = slot * mdim;

            let mut dlogits = cache.probs[t].clone();
            dlogits[cache.target[t]] -= 1.0;

            let mut z = vec![0.0; hdim + mdim];
            z[..hdim].copy_from_slice(&cache.h[t]);
            z[hdim..].copy_from_slice(&cache.r[t]);

            add_outer(&mut self.wy.grad, v, hdim + mdim, &dlogits, &z);
            for i in 0..v {
                self.by.grad[i] += dlogits[i];
            }

            let dz = matvec_t(&self.wy.data, v, hdim + mdim, &dlogits);
            let mut dh = vec![0.0; hdim];
            for i in 0..hdim {
                dh[i] = dz[i] + dh_next[i];
            }
            let mut dr = vec![0.0; mdim];
            for j in 0..mdim {
                dr[j] = dz[hdim + j];
            }

            let mut dm_before = dm_after.clone();
            let mut dg_raw = 0.0;
            for j in 0..mdim {
                let dm = dm_after[slot_base + j];
                dg_raw += dm * (cache.v[t][j] - cache.r[t][j]);
                dm_before[slot_base + j] = dm * (1.0 - cache.g[t]);
            }

            let mut dv = vec![0.0; mdim];
            for j in 0..mdim {
                dv[j] = dm_after[slot_base + j] * cache.g[t];
            }
            add_outer(&mut self.wv.grad, mdim, hdim, &dv, &cache.h[t]);
            let wv_t = matvec_t(&self.wv.data, mdim, hdim, &dv);
            for i in 0..hdim {
                dh[i] += wv_t[i];
            }

            let dg = dg_raw * cache.g[t] * (1.0 - cache.g[t]);
            for i in 0..hdim {
                self.wg.grad[i] += dg * cache.h[t][i];
                dh[i] += dg * self.wg.data[i];
            }

            let mut da = vec![0.0; hdim];
            for i in 0..hdim {
                da[i] = dh[i] * (1.0 - cache.h[t][i] * cache.h[t][i]);
            }

            add_outer(&mut self.wx.grad, hdim, d, &da, &cache.x[t]);
            add_outer(&mut self.wh.grad, hdim, hdim, &da, &cache.h_prev[t]);
            add_outer(&mut self.wr.grad, hdim, mdim, &da, &cache.r[t]);
            for i in 0..hdim {
                self.bh.grad[i] += da[i];
            }

            let dx = matvec_t(&self.wx.data, hdim, d, &da);
            let base = cache.input[t] * d;
            for j in 0..d {
                self.emb.grad[base + j] += dx[j];
            }

            let wr_t = matvec_t(&self.wr.data, hdim, mdim, &da);
            for j in 0..mdim {
                dr[j] += wr_t[j];
            }
            for j in 0..mdim {
                dm_before[slot_base + j] += dr[j];
            }

            let wh_t = matvec_t(&self.wh.data, hdim, hdim, &da);
            dh_next = wh_t;
            dm_after = dm_before;
        }

        for i in 0..(n * mdim) {
            self.m0.grad[i] += dm_after[i];
        }
    }

    pub fn train_step(
        &mut self,
        batch: &[(Vec<usize>, Vec<usize>)],
        lr: f32,
        step: u32,
    ) -> f32 {
        self.zero_grads();
        let mut total_loss = 0.0;
        let mut total_tokens = 0usize;
        for (input, target) in batch {
            let cache = self.forward(input, target);
            total_loss += cache.loss;
            total_tokens += input.len();
            self.backward(&cache);
        }
        let n = batch.len() as f32;
        self.scale_grads(1.0 / n);
        self.clip_grads(5.0);
        self.adam_step(lr, step);
        total_loss / total_tokens as f32
    }

    pub fn eval_loss(&self, tokens: &[u32], seq: usize, chunks: usize) -> f32 {
        if tokens.len() <= seq + 1 {
            return f32::NAN;
        }
        let max_start = tokens.len() - seq - 1;
        let mut total = 0.0;
        let mut count = 0usize;
        for i in 0..chunks {
            let start = (i * seq * 7) % max_start;
            let input: Vec<usize> = tokens[start..start + seq]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let target: Vec<usize> = tokens[start + 1..start + seq + 1]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let cache = self.forward(&input, &target);
            total += cache.loss;
            count += seq;
        }
        total / count as f32
    }

    fn step(
        &self,
        id: usize,
        h: &mut [f32],
        tape: &mut [f32],
        head: &mut usize,
    ) -> Vec<f32> {
        let d = self.cfg.emb;
        let hdim = self.cfg.hidden;
        let mdim = self.cfg.tape_dim;
        let v = self.cfg.vocab;
        let slot = *head % self.cfg.tape_slots;
        *head += 1;
        let slot_base = slot * mdim;

        let mut x = vec![0.0; d];
        let base = id * d;
        for j in 0..d {
            x[j] = self.emb.data[base + j];
        }

        let mut r = vec![0.0; mdim];
        for j in 0..mdim {
            r[j] = tape[slot_base + j];
        }

        let wx = matvec(&self.wx.data, hdim, d, &x);
        let wh = matvec(&self.wh.data, hdim, hdim, h);
        let wr = matvec(&self.wr.data, hdim, mdim, &r);
        let mut a = vec![0.0; hdim];
        for i in 0..hdim {
            a[i] = wx[i] + wh[i] + wr[i] + self.bh.data[i];
        }
        for i in 0..hdim {
            h[i] = a[i].tanh();
        }

        let vv = matvec(&self.wv.data, mdim, hdim, h);
        let mut gate = 0.0;
        for i in 0..hdim {
            gate += self.wg.data[i] * h[i];
        }
        let g = 1.0 / (1.0 + (-gate).exp());
        for j in 0..mdim {
            let old = tape[slot_base + j];
            tape[slot_base + j] = (1.0 - g) * old + g * vv[j];
        }

        let mut z = vec![0.0; hdim + mdim];
        z[..hdim].copy_from_slice(h);
        z[hdim..].copy_from_slice(&r);
        let mut logits = matvec(&self.wy.data, v, hdim + mdim, &z);
        for i in 0..v {
            logits[i] += self.by.data[i];
        }
        logits
    }

    pub fn sample(
        &self,
        prompt: &[usize],
        max_len: usize,
        temperature: f32,
        rng: &mut Rng,
    ) -> Vec<usize> {
        let hdim = self.cfg.hidden;
        let mut h = vec![0.0; hdim];
        let mut tape = self.m0.data.clone();
        let mut head = 0usize;
        let mut logits = Vec::new();
        for &id in prompt {
            logits = self.step(id, &mut h, &mut tape, &mut head);
        }
        if logits.is_empty() {
            logits = self.step(0, &mut h, &mut tape, &mut head);
        }

        let mut out = Vec::new();
        for _ in 0..max_len {
            let id = sample_id(&logits, temperature, rng);
            out.push(id);
            logits = self.step(id, &mut h, &mut tape, &mut head);
        }
        out
    }

    pub fn save(&self, path: &str, corpus: &Corpus) -> io::Result<()> {
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"UALM")?;
        f.write_all(&(self.cfg.vocab as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.emb as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.hidden as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.tape_slots as u32).to_le_bytes())?;
        f.write_all(&(self.cfg.tape_dim as u32).to_le_bytes())?;
        for p in [
            &self.emb,
            &self.wx,
            &self.wh,
            &self.wr,
            &self.bh,
            &self.wv,
            &self.wg,
            &self.wy,
            &self.by,
            &self.m0,
        ] {
            for &x in &p.data {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.write_all(&(corpus.chars.len() as u32).to_le_bytes())?;
        for &c in &corpus.chars {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            f.write_all(&(s.len() as u8).to_le_bytes())?;
            f.write_all(s.as_bytes())?;
        }
        Ok(())
    }

    pub fn load(path: &str) -> io::Result<(Self, Corpus)> {
        let bytes = std::fs::read(path)?;
        let mut pos = 0usize;
        if bytes.len() < 4 || &bytes[..4] != b"UALM" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
        }
        pos += 4;
        let v = read_u32(&bytes, &mut pos)? as usize;
        let d = read_u32(&bytes, &mut pos)? as usize;
        let h = read_u32(&bytes, &mut pos)? as usize;
        let n = read_u32(&bytes, &mut pos)? as usize;
        let m = read_u32(&bytes, &mut pos)? as usize;

        let emb = Param::from_data(read_f32s(&bytes, &mut pos, v * d)?);
        let wx = Param::from_data(read_f32s(&bytes, &mut pos, h * d)?);
        let wh = Param::from_data(read_f32s(&bytes, &mut pos, h * h)?);
        let wr = Param::from_data(read_f32s(&bytes, &mut pos, h * m)?);
        let bh = Param::from_data(read_f32s(&bytes, &mut pos, h)?);
        let wv = Param::from_data(read_f32s(&bytes, &mut pos, m * h)?);
        let wg = Param::from_data(read_f32s(&bytes, &mut pos, h)?);
        let wy = Param::from_data(read_f32s(&bytes, &mut pos, v * (h + m))?);
        let by = Param::from_data(read_f32s(&bytes, &mut pos, v)?);
        let m0 = Param::from_data(read_f32s(&bytes, &mut pos, n * m)?);

        let vocab_n = read_u32(&bytes, &mut pos)? as usize;
        let mut chars = Vec::with_capacity(vocab_n);
        for _ in 0..vocab_n {
            if pos >= bytes.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad vocab"));
            }
            let len = bytes[pos] as usize;
            pos += 1;
            if pos + len > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad vocab"));
            }
            let s = std::str::from_utf8(&bytes[pos..pos + len])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad utf8"))?;
            pos += len;
            chars.push(s.chars().next().unwrap());
        }
        let mut index = HashMap::new();
        for (i, &c) in chars.iter().enumerate() {
            index.insert(c, (i + 2) as u32);
        }

        let cfg = LmConfig {
            vocab: v,
            emb: d,
            hidden: h,
            tape_slots: n,
            tape_dim: m,
        };
        let model = Self {
            cfg,
            emb,
            wx,
            wh,
            wr,
            bh,
            wv,
            wg,
            wy,
            by,
            m0,
        };
        let corpus = Corpus {
            tokens: Vec::new(),
            chars,
            index,
            unk_rate: 0.0,
        };
        Ok((model, corpus))
    }
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
    }
    let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_f32s(bytes: &[u8], pos: &mut usize, n: usize) -> io::Result<Vec<f32>> {
    if *pos + n * 4 > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(f32::from_le_bytes(
            bytes[*pos..*pos + 4].try_into().unwrap(),
        ));
        *pos += 4;
    }
    Ok(out)
}

fn sample_id(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &z) in logits.iter().enumerate() {
            if z > best_v {
                best_v = z;
                best = i;
            }
        }
        return best;
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits
        .iter()
        .map(|&z| ((z - max) / temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

pub fn sample_batch(
    tokens: &[u32],
    batch: usize,
    seq: usize,
    rng: &mut Rng,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    assert!(tokens.len() > seq + 1, "corpus too small");
    let max_start = tokens.len() - seq - 1;
    let mut out = Vec::with_capacity(batch);
    for _ in 0..batch {
        let start = (rng.next_u64() as usize) % max_start;
        let input: Vec<usize> = tokens[start..start + seq]
            .iter()
            .map(|&x| x as usize)
            .collect();
        let target: Vec<usize> = tokens[start + 1..start + seq + 1]
            .iter()
            .map(|&x| x as usize)
            .collect();
        out.push((input, target));
    }
    out
}

pub fn grad_check(cfg: LmConfig, input: &[usize], target: &[usize], eps: f32) -> f32 {
    let mut rng = Rng::new(7);
    let mut model = LmModel::new(cfg, &mut rng);
    model.zero_grads();
    let cache = model.forward(input, target);
    model.backward(&cache);

    let mut max_rel = 0.0f32;
    let mut worst = (0.0f32, 0usize, 0usize, 0.0f32, 0.0f32);
    for pi in 0..model.num_param_tensors() {
        let n = model.param(pi).data.len();
        for k in 0..n {
            let analytic = model.param(pi).grad[k];
            let orig = model.param(pi).data[k];
            {
                let p = model.param_mut(pi);
                p.data[k] = orig + eps;
            }
            let lp = model.forward(input, target).loss;
            {
                let p = model.param_mut(pi);
                p.data[k] = orig - eps;
            }
            let lm = model.forward(input, target).loss;
            {
                let p = model.param_mut(pi);
                p.data[k] = orig;
            }
            let numeric = (lp - lm) / (2.0 * eps);
            let denom = analytic.abs().max(numeric.abs()).max(1e-5);
            let rel = (analytic - numeric).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
                worst = (rel, pi, k, analytic, numeric);
            }
        }
    }
    println!(
        "worst: tensor {} index {} analytic {:.6e} numeric {:.6e} rel {:.3e}",
        worst.1, worst.2, worst.3, worst.4, worst.0
    );
    max_rel
}
