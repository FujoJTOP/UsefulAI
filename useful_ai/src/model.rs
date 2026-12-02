use crate::data::{Sample, BOS, EOS};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

pub struct Param {
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Param {
    pub(crate) fn zeros(n: usize) -> Self {
        Self {
            data: vec![0.0; n],
            grad: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    pub(crate) fn from_data(data: Vec<f32>) -> Self {
        let n = data.len();
        Self {
            data,
            grad: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    pub(crate) fn glorot(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Self {
        let limit = (6.0 / (out_dim + in_dim) as f32).sqrt();
        let mut p = Self::zeros(out_dim * in_dim);
        for x in p.data.iter_mut() {
            *x = rng.uniform(-limit, limit);
        }
        p
    }

    pub(crate) fn zero_grad(&mut self) {
        for g in self.grad.iter_mut() {
            *g = 0.0;
        }
    }

    pub(crate) fn step(&mut self, lr: f32, t: u32, beta1: f32, beta2: f32, eps: f32) {
        let b1t = 1.0 - beta1.powi(t as i32);
        let b2t = 1.0 - beta2.powi(t as i32);
        for i in 0..self.data.len() {
            let g = self.grad[i];
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let mhat = self.m[i] / b1t;
            let vhat = self.v[i] / b2t;
            self.data[i] -= lr * mhat / (vhat.sqrt() + eps);
        }
    }
}

pub(crate) fn matvec(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0; out_dim];
    for i in 0..out_dim {
        let row = &w[i * in_dim..(i + 1) * in_dim];
        let mut s = 0.0;
        for j in 0..in_dim {
            s += row[j] * x[j];
        }
        y[i] = s;
    }
    y
}

pub(crate) fn matvec_t(w: &[f32], out_dim: usize, in_dim: usize, y: &[f32]) -> Vec<f32> {
    let mut x = vec![0.0; in_dim];
    for i in 0..out_dim {
        let yi = y[i];
        if yi != 0.0 {
            let row = &w[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                x[j] += row[j] * yi;
            }
        }
    }
    x
}

pub(crate) fn add_outer(grad: &mut [f32], out_dim: usize, in_dim: usize, a: &[f32], b: &[f32]) {
    for i in 0..out_dim {
        let ai = a[i];
        if ai != 0.0 {
            let row = &mut grad[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                row[j] += ai * b[j];
            }
        }
    }
}

pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&z| (z - max).exp()).collect();
    let sum: f32 = p.iter().sum();
    for x in p.iter_mut() {
        *x /= sum;
    }
    p
}

pub struct Config {
    pub vocab: usize,
    pub emb: usize,
    pub hidden: usize,
}

pub struct Cache {
    pub input_ids: Vec<usize>,
    pub output_ids: Vec<usize>,
    pub prev_ids: Vec<usize>,
    pub c: Vec<f32>,
    pub s: Vec<Vec<f32>>,
    pub x: Vec<Vec<f32>>,
    pub probs: Vec<Vec<f32>>,
    pub loss: f32,
}

pub struct Model {
    pub cfg: Config,
    pub emb: Param,
    pub w_c: Param,
    pub b_c: Param,
    pub w_x: Param,
    pub w_h: Param,
    pub b_h: Param,
    pub w_y: Param,
    pub b_y: Param,
}

impl Model {
    pub fn new(cfg: Config, rng: &mut Rng) -> Self {
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        Self {
            emb: Param::glorot(v, d, rng),
            w_c: Param::glorot(h, d, rng),
            b_c: Param::zeros(h),
            w_x: Param::glorot(h, d, rng),
            w_h: Param::glorot(h, h, rng),
            b_h: Param::zeros(h),
            w_y: Param::glorot(v, h, rng),
            b_y: Param::zeros(v),
            cfg,
        }
    }

    fn each_param_mut(&mut self) -> [&mut Param; 8] {
        [
            &mut self.emb,
            &mut self.w_c,
            &mut self.b_c,
            &mut self.w_x,
            &mut self.w_h,
            &mut self.b_h,
            &mut self.w_y,
            &mut self.b_y,
        ]
    }

    pub fn param_count(&self) -> usize {
        self.emb.data.len()
            + self.w_c.data.len()
            + self.b_c.data.len()
            + self.w_x.data.len()
            + self.w_h.data.len()
            + self.b_h.data.len()
            + self.w_y.data.len()
            + self.b_y.data.len()
    }

    fn zero_grads(&mut self) {
        for p in self.each_param_mut() {
            p.zero_grad();
        }
    }

    fn scale_grads(&mut self, scale: f32) {
        for p in self.each_param_mut() {
            for g in p.grad.iter_mut() {
                *g *= scale;
            }
        }
    }

    fn clip_grads(&mut self, max_norm: f32) {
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

    fn adam_step(&mut self, lr: f32, t: u32) {
        for p in self.each_param_mut() {
            p.step(lr, t, 0.9, 0.999, 1e-8);
        }
    }

    fn encode_context(&self, input: &[usize]) -> Vec<f32> {
        let d = self.cfg.emb;
        let mut c = vec![0.0; d];
        for &id in input {
            let base = id * d;
            for j in 0..d {
                c[j] += self.emb.data[base + j];
            }
        }
        let inv = 1.0 / input.len() as f32;
        for j in 0..d {
            c[j] *= inv;
        }
        c
    }

    fn initial_state(&self, c: &[f32]) -> Vec<f32> {
        let h = self.cfg.hidden;
        let d = self.cfg.emb;
        let wc = matvec(&self.w_c.data, h, d, c);
        let mut s = vec![0.0; h];
        for i in 0..h {
            s[i] = (wc[i] + self.b_c.data[i]).tanh();
        }
        s
    }

    pub fn forward(&self, input: &[usize], output: &[usize]) -> Cache {
        let d = self.cfg.emb;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab;
        let c = self.encode_context(input);
        let s0 = self.initial_state(&c);

        let mut s_states = vec![s0.clone()];
        let mut x_states = Vec::new();
        let mut prev_ids = Vec::new();
        let mut probs = Vec::new();
        let mut loss = 0.0;
        let mut s_cur = s0;

        for t in 0..output.len() {
            let prev = if t == 0 { BOS } else { output[t - 1] };
            prev_ids.push(prev);
            let mut x = vec![0.0; d];
            let base = prev * d;
            for j in 0..d {
                x[j] = self.emb.data[base + j];
            }
            x_states.push(x.clone());

            let wx = matvec(&self.w_x.data, h, d, &x);
            let wh = matvec(&self.w_h.data, h, h, &s_cur);
            let wc = matvec(&self.w_c.data, h, d, &c);
            let mut a = vec![0.0; h];
            for i in 0..h {
                a[i] = wx[i] + wh[i] + wc[i] + self.b_h.data[i];
            }
            let mut s_next = vec![0.0; h];
            for i in 0..h {
                s_next[i] = a[i].tanh();
            }

            let mut logits = matvec(&self.w_y.data, v, h, &s_next);
            for i in 0..v {
                logits[i] += self.b_y.data[i];
            }
            let p = softmax(&logits);
            loss += -p[output[t]].max(1e-12).ln();
            probs.push(p);
            s_states.push(s_next.clone());
            s_cur = s_next;
        }

        Cache {
            input_ids: input.to_vec(),
            output_ids: output.to_vec(),
            prev_ids,
            c,
            s: s_states,
            x: x_states,
            probs,
            loss,
        }
    }

    pub fn backward(&mut self, cache: &Cache) {
        let d = self.cfg.emb;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab;
        let t_len = cache.probs.len();
        let mut d_c = vec![0.0; d];
        let mut d_a_next = vec![0.0; h];

        for t in (0..t_len).rev() {
            let mut d_logits = cache.probs[t].clone();
            d_logits[cache.output_ids[t]] -= 1.0;

            add_outer(&mut self.w_y.grad, v, h, &d_logits, &cache.s[t + 1]);
            for i in 0..v {
                self.b_y.grad[i] += d_logits[i];
            }

            let mut ds = matvec_t(&self.w_y.data, v, h, &d_logits);
            let wh_t = matvec_t(&self.w_h.data, h, h, &d_a_next);
            for i in 0..h {
                ds[i] += wh_t[i];
            }

            let mut da = vec![0.0; h];
            for i in 0..h {
                let s = cache.s[t + 1][i];
                da[i] = ds[i] * (1.0 - s * s);
            }

            add_outer(&mut self.w_x.grad, h, d, &da, &cache.x[t]);
            add_outer(&mut self.w_h.grad, h, h, &da, &cache.s[t]);
            add_outer(&mut self.w_c.grad, h, d, &da, &cache.c);
            for i in 0..h {
                self.b_h.grad[i] += da[i];
            }

            let d_x = matvec_t(&self.w_x.data, h, d, &da);
            let prev = cache.prev_ids[t];
            for j in 0..d {
                self.emb.grad[prev * d + j] += d_x[j];
            }

            let dc = matvec_t(&self.w_c.data, h, d, &da);
            for j in 0..d {
                d_c[j] += dc[j];
            }

            d_a_next = da;
        }

        // s0 = tanh(w_c * c + b_c)
        let ds0 = matvec_t(&self.w_h.data, h, h, &d_a_next);
        let mut da_init = vec![0.0; h];
        for i in 0..h {
            let s = cache.s[0][i];
            da_init[i] = ds0[i] * (1.0 - s * s);
        }
        add_outer(&mut self.w_c.grad, h, d, &da_init, &cache.c);
        for i in 0..h {
            self.b_c.grad[i] += da_init[i];
        }
        let dc_init = matvec_t(&self.w_c.data, h, d, &da_init);
        for j in 0..d {
            d_c[j] += dc_init[j];
        }

        let inv = 1.0 / cache.input_ids.len() as f32;
        for &id in &cache.input_ids {
            let base = id * d;
            for j in 0..d {
                self.emb.grad[base + j] += d_c[j] * inv;
            }
        }
    }

    pub fn train(&mut self, data: &[Sample], steps: usize, lr: f32) {
        for step in 1..=steps {
            self.zero_grads();
            let mut total = 0.0;
            for sample in data {
                let cache = self.forward(&sample.input, &sample.output);
                total += cache.loss;
                self.backward(&cache);
            }
            let n = data.len() as f32;
            self.scale_grads(1.0 / n);
            self.clip_grads(5.0);
            self.adam_step(lr, step as u32);
            if step == 1 || step % 250 == 0 {
                println!("step {:5}  loss {:.6}", step, total / n);
            }
        }
    }

    pub fn generate(&self, input: &[usize], max_len: usize) -> (Vec<usize>, Vec<f32>) {
        let d = self.cfg.emb;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab;
        let c = self.encode_context(input);
        let mut s = self.initial_state(&c);
        let mut prev = BOS;
        let mut out = Vec::new();
        let mut conf = Vec::new();

        for _ in 0..max_len {
            let mut x = vec![0.0; d];
            let base = prev * d;
            for j in 0..d {
                x[j] = self.emb.data[base + j];
            }

            let wx = matvec(&self.w_x.data, h, d, &x);
            let wh = matvec(&self.w_h.data, h, h, &s);
            let wc = matvec(&self.w_c.data, h, d, &c);
            let mut a = vec![0.0; h];
            for i in 0..h {
                a[i] = wx[i] + wh[i] + wc[i] + self.b_h.data[i];
            }
            let mut s_next = vec![0.0; h];
            for i in 0..h {
                s_next[i] = a[i].tanh();
            }

            let mut logits = matvec(&self.w_y.data, v, h, &s_next);
            for i in 0..v {
                logits[i] += self.b_y.data[i];
            }
            let p = softmax(&logits);

            let mut best = 0;
            let mut best_p = -1.0;
            for (i, &pi) in p.iter().enumerate() {
                if pi > best_p {
                    best_p = pi;
                    best = i;
                }
            }

            if best == EOS || best == BOS {
                break;
            }
            out.push(best);
            conf.push(best_p);
            prev = best;
            s = s_next;
        }

        (out, conf)
    }
}
