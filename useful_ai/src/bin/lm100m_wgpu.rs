use std::time::Instant;

use serde::{Deserialize, Serialize};

use burn::module::{Module, Param, ParamGroup};
use burn::optim::{AdamConfig, AdjustLrFn, GradientsParams, MuonConfig};
use burn::prelude::*;
use burn::tensor::{activation, DeviceKind, Distribution, TensorData};

use useful_ai::lm::{Corpus, LmConfig};
use useful_ai::model::Rng;
use useful_ai::useq::{
    decode_candidates, evaluate, DecodeParams, Edit, NgramVerifier, UseQ, UseQSnapshot,
};

#[derive(Module, Debug)]
struct GruLayer {
    wx: Param<Tensor<2>>,
    wh: Param<Tensor<2>>,
    b: Param<Tensor<1>>,
}

impl GruLayer {
    fn new(d_in: usize, hidden: usize, device: &Device) -> Self {
        let mat = |out: usize, inp: usize, limit: f32| -> Param<Tensor<2>> {
            Param::from_tensor(
                Tensor::<2>::random([out, inp], Distribution::Default, device)
                    .mul_scalar(limit),
            )
        };
        Self {
            wx: mat(3 * hidden, d_in, (6.0 / (3 * hidden + d_in) as f32).sqrt()),
            wh: mat(3 * hidden, hidden, (6.0 / (6 * hidden) as f32).sqrt()),
            b: Param::from_tensor(Tensor::<1>::zeros([3 * hidden], device)),
        }
    }

    fn forward(&self, x: Tensor<2>, h: Tensor<2>, b_size: usize, hdim: usize) -> Tensor<2> {
        let device = x.device();
        let gx = x.matmul(self.wx.val().transpose());
        let gh = h.clone().matmul(self.wh.val().transpose());
        let bias: Tensor<2> = self
            .b
            .val()
            .reshape([1, 3 * hdim])
            .expand([b_size, 3 * hdim]);
        let gx = gx + bias;

        let gx_z = gx.clone().narrow(1, 0, hdim);
        let gx_r = gx.clone().narrow(1, hdim, hdim);
        let gx_n = gx.clone().narrow(1, 2 * hdim, hdim);
        let gh_z = gh.clone().narrow(1, 0, hdim);
        let gh_r = gh.clone().narrow(1, hdim, hdim);
        let gh_n = gh.clone().narrow(1, 2 * hdim, hdim);

        let z = activation::sigmoid(gx_z + gh_z);
        let r = activation::sigmoid(gx_r + gh_r);
        let n = (gx_n + r * gh_n).tanh();
        let ones: Tensor<2> = Tensor::<2>::ones([b_size, hdim], &device);
        (ones - z.clone()) * n + z * h
    }
}

#[derive(Module, Debug)]
struct Useful100M {
    emb: Param<Tensor<2>>,
    l1: GruLayer,
    l2: Option<GruLayer>,
    l3: Option<GruLayer>,
    wr: Param<Tensor<2>>,
    wv: Param<Tensor<2>>,
    wg: Param<Tensor<1>>,
    m0: Param<Tensor<2>>,
    wy: Param<Tensor<2>>,
    by: Param<Tensor<1>>,
}

impl Useful100M {
    fn new(cfg: &LmConfig, layers: usize, device: &Device) -> Self {
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        let n = cfg.tape_slots;
        let m = cfg.tape_dim;

        let mat = |out: usize, inp: usize, limit: f32| -> Param<Tensor<2>> {
            Param::from_tensor(
                Tensor::<2>::random([out, inp], Distribution::Default, device)
                    .mul_scalar(limit),
            )
        };
        let bias = |len: usize| -> Param<Tensor<1>> {
            Param::from_tensor(Tensor::<1>::zeros([len], device))
        };

        Self {
            emb: mat(v, d, 0.05),
            l1: GruLayer::new(d, h, device),
            l2: (layers >= 2).then(|| GruLayer::new(h, h, device)),
            l3: (layers >= 3).then(|| GruLayer::new(h, h, device)),
            wr: mat(d, m, (6.0 / (d + m) as f32).sqrt()),
            wv: mat(m, h, (6.0 / (m + h) as f32).sqrt()),
            wg: bias(h),
            m0: Param::from_tensor(Tensor::<2>::zeros([n, m], device)),
            wy: mat(v, h, (6.0 / (v + h) as f32).sqrt()),
            by: bias(v),
        }
    }

    fn forward(
        &self,
        input: Tensor<2, Int>,
        target: Tensor<2, Int>,
        masks: &Tensor<3>,
        cfg: &LmConfig,
    ) -> Tensor<1> {
        let [b, t] = input.dims();
        let v = cfg.vocab;
        let d = cfg.emb;
        let hdim = cfg.hidden;
        let n = cfg.tape_slots;
        let mdim = cfg.tape_dim;
        let device = input.device();

        let ids: Tensor<1, Int> = input.clone().reshape([b * t]);
        let x_all: Tensor<3> = self.emb.val().select(0, ids).reshape([b, t, d]);

        let mut h1: Tensor<2> = Tensor::<2>::zeros([b, hdim], &device);
        let mut h2: Tensor<2> = Tensor::<2>::zeros([b, hdim], &device);
        let mut h3: Tensor<2> = Tensor::<2>::zeros([b, hdim], &device);
        let tape0: Tensor<3> = self.m0.val().unsqueeze_dim::<3>(0);
        let mut tape: Tensor<3> = tape0.expand([b, n, mdim]);

        let wg: Tensor<2> = self.wg.val().reshape([1, hdim]).expand([b, hdim]);
        let by: Tensor<2> = self.by.val().reshape([1, v]).expand([b, v]);
        let mut total: Tensor<1> = Tensor::<1>::zeros([1], &device);

        for step in 0..t {
            let slot = step % n;
            let x_t: Tensor<2> = x_all
                .clone()
                .narrow(1, step, 1)
                .squeeze_dim::<2>(1);
            let r_tape: Tensor<2> = tape
                .clone()
                .narrow(1, slot, 1)
                .squeeze_dim::<2>(1);
            let x_in: Tensor<2> = x_t + r_tape.matmul(self.wr.val().transpose());

            h1 = self.l1.forward(x_in, h1, b, hdim);
            let h2_new = if let Some(l2) = &self.l2 {
                l2.forward(h1.clone(), h2.clone(), b, hdim)
            } else {
                h1.clone()
            };
            let h3_new = if let Some(l3) = &self.l3 {
                l3.forward(h2_new.clone(), h3.clone(), b, hdim)
            } else {
                h2_new.clone()
            };
            h2 = h2_new;
            h3 = h3_new;

            let vv: Tensor<2> = h3.clone().matmul(self.wv.val().transpose());
            let gate: Tensor<2> = activation::sigmoid((h3.clone() * wg.clone()).sum_dim(1));
            let g: Tensor<3> = gate.unsqueeze_dim::<3>(1);
            let mask: Tensor<3> = masks.clone().narrow(0, slot, 1);
            let keep: Tensor<3> = mask.expand([b, n, 1]) * g.expand([b, n, 1]);
            let inv: Tensor<3> = Tensor::<3>::ones([b, n, 1], &device) - keep.clone();
            let v3: Tensor<3> = vv.clone().unsqueeze_dim::<3>(1);
            tape = tape * inv.expand([b, n, mdim])
                + keep.expand([b, n, mdim]) * v3.expand([b, n, mdim]);

            let logits: Tensor<2> = h3.clone().matmul(self.wy.val().transpose()) + by.clone();
            let logp: Tensor<2> = activation::log_softmax(logits, 1);
            let tgt: Tensor<2, Int> = target.clone().narrow(1, step, 1);
            let picked: Tensor<2> = logp.gather(1, tgt);
            total = total - picked.mean();
        }

        total.sum()
    }

    fn step_logits(
        &self,
        token: i64,
        h1: &mut Tensor<2>,
        h2: &mut Tensor<2>,
        h3: &mut Tensor<2>,
        tape: &mut Tensor<3>,
        slot: usize,
        masks: &Tensor<3>,
        cfg: &LmConfig,
    ) -> Tensor<2> {
        let v = cfg.vocab;
        let d = cfg.emb;
        let hdim = cfg.hidden;
        let n = cfg.tape_slots;
        let mdim = cfg.tape_dim;
        let device = self.emb.val().device();

        let input = Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), &device);
        let ids: Tensor<1, Int> = input.reshape([1]);
        let x = self.emb.val().select(0, ids);
        let r_tape = tape.clone().narrow(1, slot, 1).squeeze_dim::<2>(1);
        let x_in = x + r_tape.matmul(self.wr.val().transpose());

        let h1_new = self.l1.forward(x_in, h1.clone(), 1, hdim);
        let h2_new = if let Some(l2) = &self.l2 {
            l2.forward(h1_new.clone(), h2.clone(), 1, hdim)
        } else {
            h1_new.clone()
        };
        let h3_new = if let Some(l3) = &self.l3 {
            l3.forward(h2_new.clone(), h3.clone(), 1, hdim)
        } else {
            h2_new.clone()
        };

        let wg: Tensor<2> = self.wg.val().reshape([1, hdim]);
        let gate: Tensor<2> = activation::sigmoid((h3_new.clone() * wg).sum_dim(1));
        let g: Tensor<3> = gate.unsqueeze_dim::<3>(1);
        let mask: Tensor<3> = masks.clone().narrow(0, slot, 1);
        let keep: Tensor<3> = mask.expand([1, n, 1]) * g.expand([1, n, 1]);
        let inv: Tensor<3> = Tensor::<3>::ones([1, n, 1], &device) - keep.clone();
        let vv: Tensor<2> = h3_new.clone().matmul(self.wv.val().transpose());
        let v3: Tensor<3> = vv.unsqueeze_dim::<3>(1);
        let new_tape = tape.clone() * inv.expand([1, n, mdim])
            + keep.expand([1, n, mdim]) * v3.expand([1, n, mdim]);

        let by: Tensor<2> = self.by.val().reshape([1, v]);
        let logits = h3_new.clone().matmul(self.wy.val().transpose()) + by;

        *h1 = h1_new;
        *h2 = h2_new;
        *h3 = h3_new;
        *tape = new_tape;
        logits
    }

    fn sample(
        &self,
        prompt: &[i64],
        max_len: usize,
        params: &useful_ai::useq::DecodeParams,
        masks: &Tensor<3>,
        cfg: &LmConfig,
        rng: &mut Rng,
    ) -> Vec<i64> {
        let hdim = cfg.hidden;
        let n = cfg.tape_slots;
        let mdim = cfg.tape_dim;
        let v = cfg.vocab;
        let device = self.emb.val().device();

        let mut h1: Tensor<2> = Tensor::<2>::zeros([1, hdim], &device);
        let mut h2: Tensor<2> = Tensor::<2>::zeros([1, hdim], &device);
        let mut h3: Tensor<2> = Tensor::<2>::zeros([1, hdim], &device);
        let mut tape: Tensor<3> = self.m0.val().unsqueeze_dim::<3>(0).expand([1, n, mdim]);
        let mut slot = 0usize;
        let mut logits: Tensor<2> = Tensor::<2>::zeros([1, v], &device);

        for &t in prompt {
            logits = self.step_logits(t, &mut h1, &mut h2, &mut h3, &mut tape, slot, masks, cfg);
            slot = (slot + 1) % n;
        }

        let mut out = Vec::new();
        let mut recent: Vec<i64> = Vec::new();
        for _ in 0..max_len {
            let id = sample_logits(&logits, params, &recent, rng);
            out.push(id);
            recent.push(id);
            if recent.len() > 16 {
                recent.remove(0);
            }
            logits = self.step_logits(id, &mut h1, &mut h2, &mut h3, &mut tape, slot, masks, cfg);
            slot = (slot + 1) % n;
        }
        out
    }

    fn param_count(cfg: &LmConfig, layers: usize) -> usize {
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        let n = cfg.tape_slots;
        let m = cfg.tape_dim;
        let mut total = v * d
            + (3 * h * d + 3 * h * h + 3 * h)
            + d * m
            + m * h
            + h
            + n * m
            + v * h
            + v;
        if layers >= 2 {
            total += 3 * h * h + 3 * h * h + 3 * h;
        }
        if layers >= 3 {
            total += 3 * h * h + 3 * h * h + 3 * h;
        }
        total
    }
}

fn arg(args: &[String], name: &str, default: &str) -> String {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return args[i + 1].clone();
        }
        i += 1;
    }
    default.to_string()
}

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    arg(args, name, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn arg_f32(args: &[String], name: &str, default: f32) -> f32 {
    arg(args, name, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn sample_batch(tokens: &[u32], b: usize, t: usize, rng: &mut Rng) -> (Vec<i64>, Vec<i64>) {
    assert!(tokens.len() > t + 1, "corpus too small");
    let max_start = tokens.len() - t - 1;
    let mut input = vec![0i64; b * t];
    let mut target = vec![0i64; b * t];
    for bi in 0..b {
        let start = (rng.next_u64() as usize) % max_start;
        for ti in 0..t {
            input[bi * t + ti] = tokens[start + ti] as i64;
            target[bi * t + ti] = tokens[start + ti + 1] as i64;
        }
    }
    (input, target)
}

fn sample_logits(
    logits: &Tensor<2>,
    params: &useful_ai::useq::DecodeParams,
    recent: &[i64],
    rng: &mut Rng,
) -> i64 {
    let mut v: Vec<f32> = logits.to_data().try_to_vec::<f32>().expect("logits");
    if params.suppress_unk && v.len() > 1 {
        v[0] = f32::NEG_INFINITY;
    }
    for &t in recent {
        let i = t as usize;
        if i < v.len() {
            let penalty = params.repeat_penalty.max(1e-3);
            if v[i] > 0.0 {
                v[i] /= penalty;
            } else {
                v[i] *= penalty;
            }
        }
    }
    let temp = params.temperature.max(1e-3);
    for x in v.iter_mut() {
        *x /= temp;
    }
    let k = params.top_k.clamp(1, v.len());
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| {
        v[b].partial_cmp(&v[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in &order[k..] {
        v[i] = f32::NEG_INFINITY;
    }
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = v.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    let mut r = rng.next_f32() * sum;
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i as i64;
        }
    }
    (probs.len() - 1) as i64
}

#[derive(Serialize, Deserialize)]
struct UseQState {
    cycle: u32,
    best_params: DecodeParams,
    best_score: f32,
    snapshot: UseQSnapshot,
}

fn save_useq_state(
    path: &str,
    cycle: u32,
    best_params: &DecodeParams,
    best_score: f32,
    uq: &UseQ,
) -> std::io::Result<()> {
    let state = UseQState {
        cycle,
        best_params: best_params.clone(),
        best_score,
        snapshot: uq.snapshot(),
    };
    let json = serde_json::to_string_pretty(&state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(path, json)
}

fn avg_verifier(
    verifier: &NgramVerifier,
    prompt: &[i64],
    samples: &[(Vec<i64>, String)],
) -> f32 {
    let mut total = 0.0f32;
    for (ids, _) in samples {
        let toks: Vec<u32> = prompt.iter().chain(ids.iter()).map(|&x| x as u32).collect();
        total += verifier.score(&toks);
    }
    total / samples.len().max(1) as f32
}

fn make_optimizer(opt: &str) -> burn::optim::ModuleOptimizer {
    let mut optimizer = AdamConfig::new().init();
    if opt == "muon" {
        let group = ParamGroup::from_paths(vec!["l1.wx", "l1.wh"]);
        let muon = MuonConfig::new()
            .with_adjust_lr_fn(AdjustLrFn::MatchRmsAdamW)
            .build();
        optimizer = optimizer.with_group(group, muon, None);
    }
    optimizer
}

fn train_one(
    model: Useful100M,
    optimizer: &mut burn::optim::ModuleOptimizer,
    input: Tensor<2, Int>,
    target: Tensor<2, Int>,
    masks: &Tensor<3>,
    cfg: &LmConfig,
    lr: f64,
) -> (Useful100M, f32) {
    let loss = model.forward(input, target, masks, cfg);
    let loss_val = loss.clone().into_scalar::<f32>();
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let model = optimizer.step(lr, model, grads);
    (model, loss_val)
}

fn gen_samples(
    model: &Useful100M,
    corpus: &Corpus,
    prompt: &[i64],
    n: usize,
    len: usize,
    params: &DecodeParams,
    masks: &Tensor<3>,
    cfg: &LmConfig,
    rng: &mut Rng,
) -> Vec<(Vec<i64>, String)> {
    (0..n)
        .map(|_| {
            let ids = model.sample(prompt, len, params, masks, cfg, rng);
            let text = corpus.decode(&ids.iter().map(|&x| x as usize).collect::<Vec<_>>());
            (ids, text)
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = arg(&args, "--text", "data/zhwiki/zhwiki_100m.txt");
    let max_chars = arg_usize(&args, "--max-chars", 100_000_000);
    let vocab_size = arg_usize(&args, "--vocab", 8000);
    let emb = arg_usize(&args, "--emb", 256);
    let hidden = arg_usize(&args, "--hidden", 2304);
    let layers = arg_usize(&args, "--layers", 3);
    let tape_slots = arg_usize(&args, "--tape-slots", 64);
    let tape_dim = arg_usize(&args, "--tape-dim", 128);
    let batch = arg_usize(&args, "--batch", 64);
    let seq = arg_usize(&args, "--seq", 48);
    let steps = arg_usize(&args, "--steps", 100_000);
    let seconds = arg_f32(&args, "--seconds", 0.0);
    let lr = arg_f32(&args, "--lr", 0.001);
    let save = arg(&args, "--save", "checkpoints/lm100m.burn");
    let save_every = arg_usize(&args, "--save-every", 0);
    let resume = args.iter().any(|a| a == "--resume");
    let opt = arg(&args, "--optimizer", "adam");
    let useq = args.iter().any(|a| a == "--useq");
    let useq_seconds = arg_f32(&args, "--useq-seconds", 300.0);
    let useq_cycles = arg_usize(&args, "--useq-cycles", 0);
    let warmup_steps = arg_usize(&args, "--warmup-steps", 600);
    let useq_samples = arg_usize(&args, "--useq-samples", 2);
    let useq_len = arg_usize(&args, "--useq-len", 16);
    let self_train_every = arg_usize(&args, "--self-train-every", 3);
    let self_train_steps = arg_usize(&args, "--self-train-steps", 10);
    let useq_model = arg(&args, "--useq-model", "checkpoints/useq_current.burn");
    let useq_state = arg(&args, "--useq-state", "checkpoints/useq_state.json");
    let useq_resume = args.iter().any(|a| a == "--useq-resume");
    let self_train_lr_mult = arg_f32(&args, "--self-train-lr-mult", 0.1);
    let self_train_threshold = arg_f32(&args, "--self-train-threshold", -6.5);
    let replay_max = arg_usize(&args, "--replay-max", 64);
    let val_every = arg_usize(&args, "--val-every", 500);
    let lr_warmup = arg_usize(&args, "--lr-warmup", 200);
    let lr_final = arg_f32(&args, "--lr-final", 0.0001);
    let sample_every = arg_usize(&args, "--sample-every", 0);

    let t0 = Instant::now();
    let corpus = Corpus::load(&text, max_chars, vocab_size).expect("load corpus");
    println!(
        "corpus: {} tokens, vocab {}, unk {:.2}%, load {:.2?}",
        corpus.tokens.len(),
        corpus.vocab_size(),
        corpus.unk_rate * 100.0,
        t0.elapsed()
    );
    let split = corpus.tokens.len() * 98 / 100;
    let train = &corpus.tokens[..split];
    let val = &corpus.tokens[split..];

    let cfg = LmConfig {
        vocab: corpus.vocab_size(),
        emb,
        hidden,
        tape_slots,
        tape_dim,
    };
    let device = Device::wgpu(DeviceKind::DiscreteGpu(0))
        .autodiff()
        .gradient_checkpointing();
    println!("device: {:?}", device);
    let mut model = if resume && std::path::Path::new(&save).exists() {
        println!("resuming from checkpoint: {}", save);
        Useful100M::new(&cfg, layers, &device).load_file(&save)
    } else {
        Useful100M::new(&cfg, layers, &device)
    };
    println!(
        "useful-100m: params {}, hidden {}, layers {}, tape {}x{}, batch {}, seq {}",
        Useful100M::param_count(&cfg, layers),
        hidden,
        layers,
        tape_slots,
        tape_dim,
        batch,
        seq
    );

    let masks: Tensor<3> =
        Tensor::<2>::eye(tape_slots, &device).reshape([tape_slots, tape_slots, 1]);
    let mut optimizer = make_optimizer(&opt);
    println!("optimizer: {}", opt);

    let mut rng = Rng::new(0xC0FF_EE05);

    if useq {
        std::fs::create_dir_all("checkpoints").ok();
        let mut uq = UseQ::new();
        let mut best_params = DecodeParams::default();
        let mut best_score = -100.0f32;
        let mut cycle = 0usize;
        let mut replay: Vec<Vec<i64>> = Vec::new();

        if useq_resume
            && std::path::Path::new(&useq_model).exists()
            && std::path::Path::new(&useq_state).exists()
        {
            println!("useq resume: {}", useq_state);
            model = Useful100M::new(&cfg, layers, &device).load_file(&useq_model);
            let state: UseQState = serde_json::from_str(
                &std::fs::read_to_string(&useq_state).expect("read useq state"),
            )
            .expect("parse useq state");
            uq = UseQ::from_snapshot(state.snapshot);
            best_params = state.best_params;
            best_score = state.best_score;
            cycle = state.cycle as usize;
            println!("resumed at cycle {}, best score {:.3}", cycle, best_score);
        } else {
            let warm_start = Instant::now();
            println!("useq warmup: {} steps", warmup_steps);
            for step in 1..=warmup_steps {
                let (inp, tgt) = sample_batch(train, batch, seq, &mut rng);
                let input =
                    Tensor::<2, Int>::from_data(TensorData::new(inp, [batch, seq]), &device);
                let target =
                    Tensor::<2, Int>::from_data(TensorData::new(tgt, [batch, seq]), &device);
                let (m, loss) =
                    train_one(model, &mut optimizer, input, target, &masks, &cfg, lr as f64);
                model = m;
                if step == 1 || step % 50 == 0 {
                    println!(
                        "warmup step {:5}  loss {:.4}  {:.1}s",
                        step,
                        loss,
                        warm_start.elapsed().as_secs_f32()
                    );
                }
            }
            model.clone().save_file(&useq_model).expect("useq model save");
            save_useq_state(&useq_state, 0, &best_params, best_score, &uq)
                .expect("useq state save");
            println!("saved useq model: {}", useq_model);
        }

        let prompt: Vec<i64> = corpus.encode("中国").iter().map(|&x| x as i64).collect();
        let verifier = NgramVerifier::train(&corpus.tokens, 4, 2_000_000);
        let vb = batch.min(16).max(1);
        let (vin, vtgt) = sample_batch(val, vb, seq, &mut rng);
        let val_input = Tensor::<2, Int>::from_data(TensorData::new(vin, [vb, seq]), &device);
        let val_target = Tensor::<2, Int>::from_data(TensorData::new(vtgt, [vb, seq]), &device);

        // Sampling through the autodiff model builds a graph per token and grows the WGPU
        // pool until it hangs near the 11GB cap. Inference uses a no-grad snapshot instead.
        let mut infer_model = model.valid();
        let infer_device = infer_model.emb.val().device();
        let infer_masks: Tensor<3> =
            Tensor::<2>::eye(tape_slots, &infer_device).reshape([tape_slots, tape_slots, 1]);
        let val_input_i = val_input.clone().to_device(&infer_device);
        let val_target_i = val_target.clone().to_device(&infer_device);

        let candidates = decode_candidates();
        let useq_start = Instant::now();
        let cycle_limit = if useq_cycles > 0 {
            cycle + useq_cycles
        } else {
            usize::MAX
        };

        while useq_start.elapsed().as_secs_f32() < useq_seconds && cycle < cycle_limit {
            cycle += 1;
            let base = gen_samples(
                &infer_model, &corpus, &prompt, useq_samples, useq_len, &best_params,
                &infer_masks, &cfg, &mut rng,
            );
            let base_texts: Vec<String> = base.iter().map(|(_, t)| t.clone()).collect();
            let base_q = evaluate(&base_texts);
            let base_v = avg_verifier(&verifier, &prompt, &base);

            let edit = uq.propose(&candidates);
            if let Edit::Decode(p) = &edit {
                let trial = gen_samples(
                    &infer_model, &corpus, &prompt, useq_samples, useq_len, p, &infer_masks,
                    &cfg, &mut rng,
                );
                let texts: Vec<String> = trial.iter().map(|(_, t)| t.clone()).collect();
                let q = evaluate(&texts);
                let trial_v = avg_verifier(&verifier, &prompt, &trial);
                uq.record(edit.clone(), trial_v, q.clone());
                if trial_v > base_v {
                    best_params = p.clone();
                }
                println!(
                    "cycle {:3} verifier {:.3} (base {:.3}) valid {:.3} rep {:.3} | t={:.1} k={} rp={:.2}",
                    cycle,
                    trial_v,
                    base_v,
                    q.valid_ratio,
                    q.repeat_rate,
                    p.temperature,
                    p.top_k,
                    p.repeat_penalty
                );
                best_score = uq.best_score().unwrap_or(best_score).max(best_score);
                save_useq_state(&useq_state, cycle as u32, &best_params, best_score, &uq).ok();
            }

            if self_train_every > 0 && cycle % self_train_every == 0 {
                let samples = gen_samples(
                    &infer_model, &corpus, &prompt, useq_samples.max(2), useq_len, &best_params,
                    &infer_masks, &cfg, &mut rng,
                );
                let sample_v = avg_verifier(&verifier, &prompt, &samples);
                if sample_v < self_train_threshold {
                    println!(
                        "self-train skipped: verifier {:.3} < threshold {:.3}",
                        sample_v, self_train_threshold
                    );
                } else {
                    let mut scored: Vec<(f32, Vec<i64>)> = samples
                        .iter()
                        .map(|(ids, _)| {
                            let toks: Vec<u32> =
                                prompt.iter().chain(ids.iter()).map(|&x| x as u32).collect();
                            (verifier.score(&toks), ids.clone())
                        })
                        .collect();
                    scored.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let keep = (scored.len().max(2) / 2).max(1);
                    scored.truncate(keep);

                    let t = seq;
                    let mut pairs: Vec<(Vec<i64>, Vec<i64>)> = Vec::new();
                    for (_, ids) in &scored {
                        let tokens: Vec<i64> = prompt.iter().chain(ids.iter()).cloned().collect();
                        if tokens.len() > t {
                            for start in (0..tokens.len() - t).step_by(t) {
                                pairs.push((
                                    tokens[start..start + t].to_vec(),
                                    tokens[start + 1..start + t + 1].to_vec(),
                                ));
                            }
                        }
                    }
                    for ids in &replay {
                        let tokens: Vec<i64> = prompt.iter().chain(ids.iter()).cloned().collect();
                        if tokens.len() > t {
                            for start in (0..tokens.len() - t).step_by(t) {
                                pairs.push((
                                    tokens[start..start + t].to_vec(),
                                    tokens[start + 1..start + t + 1].to_vec(),
                                ));
                            }
                        }
                    }

                    if !pairs.is_empty() {
                        std::fs::create_dir_all("checkpoints").ok();
                        let ckpt = "checkpoints/useq_trial.burn";
                        model.clone().save_file(ckpt).expect("useq trial save");
                        let before = infer_model
                            .forward(val_input_i.clone(), val_target_i.clone(), &infer_masks, &cfg)
                            .into_scalar::<f32>();

                        let bt = batch.max(1);
                        let half = (bt / 2).max(1);
                        for _ in 0..self_train_steps {
                            let (rin, rtgt) = sample_batch(train, half, t, &mut rng);
                            let mut inp = Vec::with_capacity(bt * t);
                            let mut tgt = Vec::with_capacity(bt * t);
                            inp.extend_from_slice(&rin);
                            tgt.extend_from_slice(&rtgt);
                            for _ in 0..(bt - half) {
                                let idx = (rng.next_u64() as usize) % pairs.len();
                                inp.extend_from_slice(&pairs[idx].0);
                                tgt.extend_from_slice(&pairs[idx].1);
                            }
                            let input = Tensor::<2, Int>::from_data(
                                TensorData::new(inp, [bt, t]),
                                &device,
                            );
                            let target = Tensor::<2, Int>::from_data(
                                TensorData::new(tgt, [bt, t]),
                                &device,
                            );
                            let (m, _) = train_one(
                                model,
                                &mut optimizer,
                                input,
                                target,
                                &masks,
                                &cfg,
                                lr as f64 * self_train_lr_mult as f64,
                            );
                            model = m;
                        }

                        let after = model
                            .forward(val_input.clone(), val_target.clone(), &masks, &cfg)
                            .into_scalar::<f32>();
                        if after < before {
                            println!("self-train accepted: val {:.4} -> {:.4}", before, after);
                            model.clone().save_file(&useq_model).expect("useq model save");
                            infer_model = model.valid();
                            for (_, ids) in &scored {
                                replay.push(ids.clone());
                            }
                            while replay.len() > replay_max {
                                replay.remove(0);
                            }
                            save_useq_state(
                                &useq_state,
                                cycle as u32,
                                &best_params,
                                best_score,
                                &uq,
                            )
                            .ok();
                        } else {
                            model = Useful100M::new(&cfg, layers, &device).load_file(ckpt);
                            optimizer = make_optimizer(&opt);
                            println!("self-train rejected: val {:.4} -> {:.4}", before, after);
                        }
                    }
                }
            }
        }

        let final_samples =
            gen_samples(&infer_model, &corpus, &prompt, 4, 64, &best_params, &infer_masks, &cfg, &mut rng);
        for (_, sample) in final_samples {
            println!("--- useq sample ---\n{}", sample);
        }
        let final_best = uq.best_score().unwrap_or(best_score).max(best_score);
        println!(
            "useq done: {:.1}s, cycles {}, best score {:.3}, replay {}",
            useq_start.elapsed().as_secs_f32(),
            cycle,
            final_best,
            replay.len()
        );
        save_useq_state(&useq_state, cycle as u32, &best_params, final_best, &uq).ok();
        return;
    }
    let start = Instant::now();
    let mut seen = 0usize;

    let vb = batch.min(16).max(1);
    let (vin, vtgt) = sample_batch(val, vb, seq, &mut rng);
    let val_input = Tensor::<2, Int>::from_data(TensorData::new(vin, [vb, seq]), &device);
    let val_target = Tensor::<2, Int>::from_data(TensorData::new(vtgt, [vb, seq]), &device);
    let prompt: Vec<i64> = corpus.encode("中国").iter().map(|&x| x as i64).collect();
    let sample_params = DecodeParams::default();

    for step in 1..=steps {
        let lr_t = if step <= lr_warmup {
            lr as f64 * (step as f64 / lr_warmup.max(1) as f64)
        } else {
            let denom = steps.saturating_sub(lr_warmup).max(1) as f64;
            let p = ((step - lr_warmup) as f64 / denom).min(1.0);
            lr_final as f64
                + 0.5
                    * (lr as f64 - lr_final as f64)
                    * (1.0 + (std::f64::consts::PI * p).cos())
        };

        let (inp, tgt) = sample_batch(train, batch, seq, &mut rng);
        let input = Tensor::<2, Int>::from_data(TensorData::new(inp, [batch, seq]), &device);
        let target = Tensor::<2, Int>::from_data(TensorData::new(tgt, [batch, seq]), &device);
        let (m, loss_val) = train_one(model, &mut optimizer, input, target, &masks, &cfg, lr_t);
        model = m;
        seen += batch * seq;

        if step == 1 || step % 10 == 0 {
            let elapsed = start.elapsed().as_secs_f32();
            println!(
                "step {:6}  loss {:.4}  lr {:.5}  {:.1}s  {:.0} tok/s",
                step,
                loss_val,
                lr_t,
                elapsed,
                seen as f32 / elapsed.max(1e-6)
            );
        }

        if val_every > 0 && step % val_every == 0 {
            let vloss = model
                .forward(val_input.clone(), val_target.clone(), &masks, &cfg)
                .into_scalar::<f32>();
            println!("val step {:6}  loss {:.4}", step, vloss);
        }

        if sample_every > 0 && step % sample_every == 0 {
            let ids = model.sample(&prompt, 64, &sample_params, &masks, &cfg, &mut rng);
            let text = corpus.decode(&ids.iter().map(|&x| x as usize).collect::<Vec<_>>());
            println!("sample step {:6}:\n{}", step, text);
        }

        if save_every > 0 && step % save_every == 0 {
            let tmp = format!("{}.tmp", save);
            model.clone().save_file(&tmp).expect("checkpoint save");
            let _ = std::fs::remove_file(&save);
            std::fs::rename(&tmp, &save).expect("checkpoint rename");
            println!("saved checkpoint: {}", save);
        }

        if seconds > 0.0 && start.elapsed().as_secs_f32() >= seconds {
            break;
        }
    }

    let elapsed = start.elapsed().as_secs_f32();
    println!(
        "\ntraining done: {:.2}s, {} tokens, {:.0} tokens/s",
        elapsed,
        seen,
        seen as f32 / elapsed.max(1e-6)
    );
    let tmp = format!("{}.tmp", save);
    model.clone().save_file(&tmp).expect("final save");
    let _ = std::fs::remove_file(&save);
    std::fs::rename(&tmp, &save).expect("final rename");
    println!("saved final: {}", save);
}
