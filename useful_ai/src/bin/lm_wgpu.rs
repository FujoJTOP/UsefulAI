use std::time::Instant;

use burn::module::{Module, Param};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{activation, DeviceKind, Distribution, TensorData};

use useful_ai::lm::{Corpus, LmConfig, LmModel};
use useful_ai::model::Rng;

#[derive(Module, Debug)]
struct UsefulModel {
    emb: Param<Tensor<2>>,
    wx: Param<Tensor<2>>,
    wh: Param<Tensor<2>>,
    wr: Param<Tensor<2>>,
    bh: Param<Tensor<1>>,
    wv: Param<Tensor<2>>,
    wg: Param<Tensor<1>>,
    wy: Param<Tensor<2>>,
    by: Param<Tensor<1>>,
    m0: Param<Tensor<2>>,
}

impl UsefulModel {
    fn new(cfg: &LmConfig, device: &Device) -> Self {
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
            wx: mat(h, d, (6.0 / (h + d) as f32).sqrt()),
            wh: mat(h, h, (6.0 / (h + h) as f32).sqrt()),
            wr: mat(h, m, (6.0 / (h + m) as f32).sqrt()),
            bh: bias(h),
            wv: mat(m, h, (6.0 / (m + h) as f32).sqrt()),
            wg: bias(h),
            wy: mat(v, h + m, (6.0 / (v + h + m) as f32).sqrt()),
            by: bias(v),
            m0: Param::from_tensor(Tensor::<2>::zeros([n, m], device)),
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

        let mut hstate: Tensor<2> = Tensor::<2>::zeros([b, hdim], &device);
        let tape0: Tensor<3> = self.m0.val().unsqueeze_dim::<3>(0);
        let mut tape: Tensor<3> = tape0.expand([b, n, mdim]);

        let bh: Tensor<2> = self.bh.val().reshape([1, hdim]).expand([b, hdim]);
        let wg: Tensor<2> = self.wg.val().reshape([1, hdim]).expand([b, hdim]);
        let by: Tensor<2> = self.by.val().reshape([1, v]).expand([b, v]);

        let mut total: Tensor<1> = Tensor::<1>::zeros([1], &device);

        for step in 0..t {
            let slot = step % n;
            let x_t: Tensor<2> = x_all
                .clone()
                .narrow(1, step, 1)
                .squeeze_dim::<2>(1);
            let r: Tensor<2> = tape
                .clone()
                .narrow(1, slot, 1)
                .squeeze_dim::<2>(1);

            let a: Tensor<2> = x_t.matmul(self.wx.val().transpose())
                + hstate.matmul(self.wh.val().transpose())
                + r.clone().matmul(self.wr.val().transpose())
                + bh.clone();
            let hnew: Tensor<2> = a.tanh();
            let vv: Tensor<2> = hnew.clone().matmul(self.wv.val().transpose());

            let gate: Tensor<2> = activation::sigmoid((hnew.clone() * wg.clone()).sum_dim(1));
            let g: Tensor<3> = gate.unsqueeze_dim::<3>(1);
            let mask: Tensor<3> = masks.clone().narrow(0, slot, 1);
            let keep: Tensor<3> = mask.expand([b, n, 1]) * g.expand([b, n, 1]);
            let inv: Tensor<3> = Tensor::<3>::ones([b, n, 1], &device) - keep.clone();
            let v3: Tensor<3> = vv.clone().unsqueeze_dim::<3>(1);
            tape = tape * inv.expand([b, n, mdim])
                + keep.expand([b, n, mdim]) * v3.expand([b, n, mdim]);

            let z: Tensor<2> = Tensor::<2>::cat(vec![hnew.clone(), r.clone()], 1);
            let logits: Tensor<2> = z.matmul(self.wy.val().transpose()) + by.clone();
            let logp: Tensor<2> = activation::log_softmax(logits, 1);
            let tgt: Tensor<2, Int> = target.clone().narrow(1, step, 1);
            let picked: Tensor<2> = logp.gather(1, tgt);
            total = total - picked.mean();

            hstate = hnew;
        }

        total.sum()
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

fn param2(p: &Param<Tensor<2>>) -> Vec<f32> {
    p.val().to_data().try_to_vec::<f32>().expect("param2")
}

fn param1(p: &Param<Tensor<1>>) -> Vec<f32> {
    p.val().to_data().try_to_vec::<f32>().expect("param1")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = arg(&args, "--text", "data/zhwiki/zhwiki.txt");
    let max_chars = arg_usize(&args, "--max-chars", 10_000_000);
    let vocab_size = arg_usize(&args, "--vocab", 1200);
    let emb = arg_usize(&args, "--emb", 48);
    let hidden = arg_usize(&args, "--hidden", 468);
    let tape_slots = arg_usize(&args, "--tape-slots", 32);
    let tape_dim = arg_usize(&args, "--tape-dim", 64);
    let batch = arg_usize(&args, "--batch", 64);
    let seq = arg_usize(&args, "--seq", 48);
    let steps = arg_usize(&args, "--steps", 100_000);
    let seconds = arg_f32(&args, "--seconds", 60.0);
    let lr = arg_f32(&args, "--lr", 0.002);
    let save = arg(&args, "--save", "checkpoints/lm_1m_wgpu.bin");
    let prompt = arg(&args, "--prompt", "中国");
    let sample_len = arg_usize(&args, "--sample-len", 160);
    let temperature = arg_f32(&args, "--temperature", 0.8);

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
    let _val = &corpus.tokens[split..];

    let cfg = LmConfig {
        vocab: corpus.vocab_size(),
        emb,
        hidden,
        tape_slots,
        tape_dim,
    };
    let device = Device::wgpu(DeviceKind::DiscreteGpu(0)).autodiff();
    println!("device: {:?}", device);
    let model = UsefulModel::new(&cfg, &device);
    println!(
        "useful-wgpu: params ~{}, hidden {}, tape {}x{}, batch {}, seq {}",
        cfg.vocab * cfg.emb
            + cfg.hidden * cfg.emb
            + cfg.hidden * cfg.hidden
            + cfg.hidden * cfg.tape_dim
            + cfg.hidden
            + cfg.tape_dim * cfg.hidden
            + cfg.hidden
            + cfg.vocab * (cfg.hidden + cfg.tape_dim)
            + cfg.vocab
            + cfg.tape_slots * cfg.tape_dim,
        hidden,
        tape_slots,
        tape_dim,
        batch,
        seq
    );

    let masks: Tensor<3> =
        Tensor::<2>::eye(tape_slots, &device).reshape([tape_slots, tape_slots, 1]);
    let mut optimizer = AdamConfig::new().init();

    let mut rng = Rng::new(0xC0FF_EE04);
    let start = Instant::now();
    let mut seen = 0usize;
    let mut model = model;

    for step in 1..=steps {
        let (inp, tgt) = sample_batch(train, batch, seq, &mut rng);
        let input = Tensor::<2, Int>::from_data(TensorData::new(inp, [batch, seq]), &device);
        let target = Tensor::<2, Int>::from_data(TensorData::new(tgt, [batch, seq]), &device);

        let loss = model.forward(input, target, &masks, &cfg);
        let loss_val = loss.clone().into_scalar::<f32>();
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(lr as f64, model, grads);
        seen += batch * seq;

        if step == 1 || step % 10 == 0 {
            let elapsed = start.elapsed().as_secs_f32();
            println!(
                "step {:6}  loss {:.4}  {:.1}s  {:.0} tok/s",
                step,
                loss_val,
                elapsed,
                seen as f32 / elapsed.max(1e-6)
            );
        }

        if seconds > 0.0 && start.elapsed().as_secs_f32() >= seconds {
            break;
        }
    }

    let elapsed = start.elapsed().as_secs_f32();
    println!(
        "\ntraining done: {:.2}s, {} tokens, {:.0} tokens/s, within_60s={}",
        elapsed,
        seen,
        seen as f32 / elapsed.max(1e-6),
        elapsed <= 60.0
    );

    let cpu = LmModel::from_parts(
        cfg,
        param2(&model.emb),
        param2(&model.wx),
        param2(&model.wh),
        param2(&model.wr),
        param1(&model.bh),
        param2(&model.wv),
        param1(&model.wg),
        param2(&model.wy),
        param1(&model.by),
        param2(&model.m0),
    );
    std::fs::create_dir_all("checkpoints").ok();
    cpu.save(&save, &corpus).expect("save");
    println!("saved checkpoint: {}", save);

    let ids = corpus.encode(&prompt);
    for temp in [temperature, (temperature + 0.2).min(1.2)] {
        let out = cpu.sample(&ids, sample_len, temp, &mut rng);
        let text = corpus.decode(&out);
        println!(
            "\n--- prompt: {}  temperature: {:.1} ---\n{}",
            prompt, temp, text
        );
    }
}
