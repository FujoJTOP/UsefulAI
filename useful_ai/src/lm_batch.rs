use crate::lm::LmModel;
use crate::model::Rng;

pub struct BatchCache {
    pub b: usize,
    pub t: usize,
    pub input: Vec<u32>,
    pub target: Vec<u32>,
    pub x: Vec<f32>,
    pub h: Vec<f32>,
    pub r: Vec<f32>,
    pub v: Vec<f32>,
    pub g: Vec<f32>,
    pub probs: Vec<f32>,
    pub loss: f32,
}

fn gemm_nt(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            1,
            k as isize,
            1.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

pub fn forward_batch(
    model: &LmModel,
    input: &[u32],
    target: &[u32],
    b: usize,
    t: usize,
) -> BatchCache {
    let d = model.cfg.emb;
    let hdim = model.cfg.hidden;
    let mdim = model.cfg.tape_dim;
    let n = model.cfg.tape_slots;
    let v = model.cfg.vocab;

    let mut tape = vec![0.0f32; b * n * mdim];
    for bi in 0..b {
        tape[bi * n * mdim..(bi + 1) * n * mdim].copy_from_slice(&model.m0.data);
    }

    let mut h_cur = vec![0.0f32; b * hdim];
    let mut x_all = vec![0.0f32; t * b * d];
    let mut h_all = vec![0.0f32; t * b * hdim];
    let mut r_all = vec![0.0f32; t * b * mdim];
    let mut v_all = vec![0.0f32; t * b * mdim];
    let mut g_all = vec![0.0f32; t * b];
    let mut probs_all = vec![0.0f32; t * b * v];
    let mut loss = 0.0f32;

    let mut a = vec![0.0f32; b * hdim];
    let mut z = vec![0.0f32; b * (hdim + mdim)];
    let mut logits = vec![0.0f32; b * v];
    let mut vv = vec![0.0f32; b * mdim];

    for step in 0..t {
        let slot = step % n;
        let xb = step * b * d;
        for bi in 0..b {
            let id = input[step * b + bi] as usize;
            let src = id * d;
            let dst = xb + bi * d;
            x_all[dst..dst + d].copy_from_slice(&model.emb.data[src..src + d]);
        }

        let rb = step * b * mdim;
        for bi in 0..b {
            let src = bi * n * mdim + slot * mdim;
            let dst = rb + bi * mdim;
            r_all[dst..dst + mdim].copy_from_slice(&tape[src..src + mdim]);
        }

        a.fill(0.0);
        gemm_nt(b, d, hdim, &x_all[xb..xb + b * d], &model.wx.data, &mut a);
        gemm_nt(b, hdim, hdim, &h_cur, &model.wh.data, &mut a);
        gemm_nt(
            b,
            mdim,
            hdim,
            &r_all[rb..rb + b * mdim],
            &model.wr.data,
            &mut a,
        );
        for bi in 0..b {
            for i in 0..hdim {
                a[bi * hdim + i] += model.bh.data[i];
            }
        }

        let hb = step * b * hdim;
        for i in 0..b * hdim {
            let hv = a[i].tanh();
            h_all[hb + i] = hv;
            h_cur[i] = hv;
        }

        vv.fill(0.0);
        gemm_nt(b, hdim, mdim, &h_cur, &model.wv.data, &mut vv);

        for bi in 0..b {
            let mut dot = 0.0f32;
            for i in 0..hdim {
                dot += h_cur[bi * hdim + i] * model.wg.data[i];
            }
            g_all[step * b + bi] = 1.0 / (1.0 + (-dot).exp());
        }

        for bi in 0..b {
            let g = g_all[step * b + bi];
            let base = bi * n * mdim + slot * mdim;
            for j in 0..mdim {
                let old = tape[base + j];
                tape[base + j] = (1.0 - g) * old + g * vv[bi * mdim + j];
            }
        }

        let vb = step * b * mdim;
        v_all[vb..vb + b * mdim].copy_from_slice(&vv);

        for bi in 0..b {
            let zd = bi * (hdim + mdim);
            let hs = bi * hdim;
            z[zd..zd + hdim].copy_from_slice(&h_cur[hs..hs + hdim]);
            let rs = rb + bi * mdim;
            z[zd + hdim..zd + hdim + mdim].copy_from_slice(&r_all[rs..rs + mdim]);
        }

        logits.fill(0.0);
        gemm_nt(b, hdim + mdim, v, &z, &model.wy.data, &mut logits);
        for bi in 0..b {
            for j in 0..v {
                logits[bi * v + j] += model.by.data[j];
            }
        }

        for bi in 0..b {
            let base = bi * v;
            let mut max = f32::NEG_INFINITY;
            for j in 0..v {
                if logits[base + j] > max {
                    max = logits[base + j];
                }
            }
            let mut sum = 0.0f32;
            for j in 0..v {
                let e = (logits[base + j] - max).exp();
                probs_all[step * b * v + base + j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..v {
                probs_all[step * b * v + base + j] *= inv;
            }
            let tgt = target[step * b + bi] as usize;
            loss += -probs_all[step * b * v + base + tgt].max(1e-12).ln();
        }
    }

    BatchCache {
        b,
        t,
        input: input.to_vec(),
        target: target.to_vec(),
        x: x_all,
        h: h_all,
        r: r_all,
        v: v_all,
        g: g_all,
        probs: probs_all,
        loss,
    }
}

pub fn backward_batch(model: &mut LmModel, cache: &BatchCache) {
    let b = cache.b;
    let t = cache.t;
    let d = model.cfg.emb;
    let hdim = model.cfg.hidden;
    let mdim = model.cfg.tape_dim;
    let n = model.cfg.tape_slots;
    let v = model.cfg.vocab;

    let mut dh_next = vec![0.0f32; b * hdim];
    let mut dm_after = vec![0.0f32; b * n * mdim];
    let mut dm_before = vec![0.0f32; b * n * mdim];
    let mut dlogits = vec![0.0f32; b * v];
    let mut dz = vec![0.0f32; b * (hdim + mdim)];
    let mut dh = vec![0.0f32; b * hdim];
    let mut dr = vec![0.0f32; b * mdim];
    let mut dg_raw = vec![0.0f32; b];
    let mut dv = vec![0.0f32; b * mdim];
    let mut da = vec![0.0f32; b * hdim];
    let mut dxx = vec![0.0f32; b * d];
    let mut dr_extra = vec![0.0f32; b * mdim];
    let zero_h = vec![0.0f32; b * hdim];
    let mut z = vec![0.0f32; b * (hdim + mdim)];

    for step in (0..t).rev() {
        let slot = step % n;

        for bi in 0..b {
            let base = step * b * v + bi * v;
            let tgt = cache.target[step * b + bi] as usize;
            for j in 0..v {
                dlogits[bi * v + j] = cache.probs[base + j];
            }
            dlogits[bi * v + tgt] -= 1.0;
            for j in 0..v {
                model.by.grad[j] += dlogits[bi * v + j];
            }
        }

        for bi in 0..b {
            let zd = bi * (hdim + mdim);
            let hs = step * b * hdim + bi * hdim;
            z[zd..zd + hdim].copy_from_slice(&cache.h[hs..hs + hdim]);
            let rs = step * b * mdim + bi * mdim;
            z[zd + hdim..zd + hdim + mdim].copy_from_slice(&cache.r[rs..rs + mdim]);
        }

        unsafe {
            matrixmultiply::sgemm(
                v,
                b,
                hdim + mdim,
                1.0,
                dlogits.as_ptr(),
                1,
                v as isize,
                z.as_ptr(),
                (hdim + mdim) as isize,
                1,
                1.0,
                model.wy.grad.as_mut_ptr(),
                (hdim + mdim) as isize,
                1,
            );
        }

        unsafe {
            matrixmultiply::sgemm(
                b,
                v,
                hdim + mdim,
                1.0,
                dlogits.as_ptr(),
                v as isize,
                1,
                model.wy.data.as_ptr(),
                (hdim + mdim) as isize,
                1,
                0.0,
                dz.as_mut_ptr(),
                (hdim + mdim) as isize,
                1,
            );
        }

        for bi in 0..b {
            let zd = bi * (hdim + mdim);
            for i in 0..hdim {
                dh[bi * hdim + i] = dz[zd + i] + dh_next[bi * hdim + i];
            }
            for j in 0..mdim {
                dr[bi * mdim + j] = dz[zd + hdim + j];
            }
        }

        dm_before.copy_from_slice(&dm_after);
        dg_raw.fill(0.0);
        for bi in 0..b {
            let g = cache.g[step * b + bi];
            let tb = bi * n * mdim + slot * mdim;
            let rb = step * b * mdim + bi * mdim;
            for j in 0..mdim {
                let dm = dm_after[tb + j];
                dg_raw[bi] += dm * (cache.v[rb + j] - cache.r[rb + j]);
                dm_before[tb + j] = dm * (1.0 - g);
                dv[bi * mdim + j] = dm * g;
            }
        }

        unsafe {
            matrixmultiply::sgemm(
                mdim,
                b,
                hdim,
                1.0,
                dv.as_ptr(),
                1,
                mdim as isize,
                cache.h[step * b * hdim..].as_ptr(),
                hdim as isize,
                1,
                1.0,
                model.wv.grad.as_mut_ptr(),
                hdim as isize,
                1,
            );
        }

        unsafe {
            matrixmultiply::sgemm(
                b,
                mdim,
                hdim,
                1.0,
                dv.as_ptr(),
                mdim as isize,
                1,
                model.wv.data.as_ptr(),
                hdim as isize,
                1,
                1.0,
                dh.as_mut_ptr(),
                hdim as isize,
                1,
            );
        }

        for bi in 0..b {
            let g = cache.g[step * b + bi];
            let dg = dg_raw[bi] * g * (1.0 - g);
            for i in 0..hdim {
                let hv = cache.h[step * b * hdim + bi * hdim + i];
                model.wg.grad[i] += dg * hv;
                dh[bi * hdim + i] += dg * model.wg.data[i];
            }
        }

        for bi in 0..b {
            for i in 0..hdim {
                let hv = cache.h[step * b * hdim + bi * hdim + i];
                da[bi * hdim + i] = dh[bi * hdim + i] * (1.0 - hv * hv);
            }
        }

        unsafe {
            matrixmultiply::sgemm(
                hdim,
                b,
                d,
                1.0,
                da.as_ptr(),
                1,
                hdim as isize,
                cache.x[step * b * d..].as_ptr(),
                d as isize,
                1,
                1.0,
                model.wx.grad.as_mut_ptr(),
                d as isize,
                1,
            );
        }

        let hprev: &[f32] = if step == 0 {
            &zero_h
        } else {
            &cache.h[(step - 1) * b * hdim..]
        };
        unsafe {
            matrixmultiply::sgemm(
                hdim,
                b,
                hdim,
                1.0,
                da.as_ptr(),
                1,
                hdim as isize,
                hprev.as_ptr(),
                hdim as isize,
                1,
                1.0,
                model.wh.grad.as_mut_ptr(),
                hdim as isize,
                1,
            );
        }

        unsafe {
            matrixmultiply::sgemm(
                hdim,
                b,
                mdim,
                1.0,
                da.as_ptr(),
                1,
                hdim as isize,
                cache.r[step * b * mdim..].as_ptr(),
                mdim as isize,
                1,
                1.0,
                model.wr.grad.as_mut_ptr(),
                mdim as isize,
                1,
            );
        }

        for bi in 0..b {
            for i in 0..hdim {
                model.bh.grad[i] += da[bi * hdim + i];
            }
        }

        unsafe {
            matrixmultiply::sgemm(
                b,
                hdim,
                d,
                1.0,
                da.as_ptr(),
                hdim as isize,
                1,
                model.wx.data.as_ptr(),
                d as isize,
                1,
                0.0,
                dxx.as_mut_ptr(),
                d as isize,
                1,
            );
        }

        for bi in 0..b {
            let id = cache.input[step * b + bi] as usize;
            for j in 0..d {
                model.emb.grad[id * d + j] += dxx[bi * d + j];
            }
        }

        unsafe {
            matrixmultiply::sgemm(
                b,
                hdim,
                mdim,
                1.0,
                da.as_ptr(),
                hdim as isize,
                1,
                model.wr.data.as_ptr(),
                mdim as isize,
                1,
                0.0,
                dr_extra.as_mut_ptr(),
                mdim as isize,
                1,
            );
        }
        for bi in 0..b {
            for j in 0..mdim {
                dr[bi * mdim + j] += dr_extra[bi * mdim + j];
            }
        }

        unsafe {
            matrixmultiply::sgemm(
                b,
                hdim,
                hdim,
                1.0,
                da.as_ptr(),
                hdim as isize,
                1,
                model.wh.data.as_ptr(),
                hdim as isize,
                1,
                0.0,
                dh_next.as_mut_ptr(),
                hdim as isize,
                1,
            );
        }

        for bi in 0..b {
            let tb = bi * n * mdim + slot * mdim;
            for j in 0..mdim {
                dm_before[tb + j] += dr[bi * mdim + j];
            }
        }

        std::mem::swap(&mut dm_after, &mut dm_before);
    }

    for bi in 0..b {
        let base = bi * n * mdim;
        for k in 0..n * mdim {
            model.m0.grad[k] += dm_after[base + k];
        }
    }
}

pub fn train_step_batch(
    model: &mut LmModel,
    input: &[u32],
    target: &[u32],
    b: usize,
    t: usize,
    lr: f32,
    step: u32,
) -> f32 {
    model.zero_grads();
    let cache = forward_batch(model, input, target, b, t);
    backward_batch(model, &cache);
    model.scale_grads(1.0 / b as f32);
    model.clip_grads(5.0);
    model.adam_step(lr, step);
    cache.loss / (b * t) as f32
}

pub fn sample_batch_tokens(
    tokens: &[u32],
    b: usize,
    t: usize,
    rng: &mut Rng,
) -> (Vec<u32>, Vec<u32>) {
    assert!(tokens.len() > t + 1, "corpus too small");
    let max_start = tokens.len() - t - 1;
    let mut input = vec![0u32; b * t];
    let mut target = vec![0u32; b * t];
    for bi in 0..b {
        let start = (rng.next_u64() as usize) % max_start;
        for ti in 0..t {
            input[ti * b + bi] = tokens[start + ti];
            target[ti * b + bi] = tokens[start + ti + 1];
        }
    }
    (input, target)
}

pub fn eval_batch(
    model: &LmModel,
    tokens: &[u32],
    b: usize,
    t: usize,
    batches: usize,
    rng: &mut Rng,
) -> f32 {
    let mut total = 0.0f32;
    for _ in 0..batches {
        let (input, target) = sample_batch_tokens(tokens, b, t, rng);
        let cache = forward_batch(model, &input, &target, b, t);
        total += cache.loss;
    }
    total / (batches * b * t) as f32
}

pub fn batch_check(model: &mut LmModel, input_seq: &[usize], target_seq: &[usize]) -> (f32, f32) {
    let t = input_seq.len();
    let input: Vec<u32> = input_seq.iter().map(|&x| x as u32).collect();
    let target: Vec<u32> = target_seq.iter().map(|&x| x as u32).collect();

    model.zero_grads();
    let c1 = model.forward(input_seq, target_seq);
    let loss1 = c1.loss;
    model.backward(&c1);
    let mut grads = Vec::new();
    for pi in 0..model.num_param_tensors() {
        grads.push(model.param(pi).grad.clone());
    }

    model.zero_grads();
    let c2 = forward_batch(model, &input, &target, 1, t);
    let loss2 = c2.loss;
    backward_batch(model, &c2);

    let mut max_diff = 0.0f32;
    for pi in 0..model.num_param_tensors() {
        for (a, b) in grads[pi].iter().zip(model.param(pi).grad.iter()) {
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }

    ((loss1 - loss2).abs(), max_diff)
}
