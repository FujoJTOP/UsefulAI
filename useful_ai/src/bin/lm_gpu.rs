use std::time::Instant;

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::optim::{AdamW, Optimizer, ParamsAdamW};

use useful_ai::lm::{Corpus, LmConfig, LmModel};
use useful_ai::model::Rng;

struct GpuModel {
    cfg: LmConfig,
    emb: Var,
    wx: Var,
    wh: Var,
    wr: Var,
    bh: Var,
    wv: Var,
    wg: Var,
    wy: Var,
    by: Var,
    m0: Var,
}

impl GpuModel {
    fn new(cfg: LmConfig, dev: &Device) -> candle_core::Result<Self> {
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        let n = cfg.tape_slots;
        let m = cfg.tape_dim;
        Ok(Self {
            cfg,
            emb: Var::from_tensor(&Tensor::randn(0f64, 0.05, (v, d), dev)?)?,
            wx: Var::from_tensor(&Tensor::randn(0f64, (3.0 / d as f64).sqrt(), (h, d), dev)?)?,
            wh: Var::from_tensor(&Tensor::randn(0f64, (3.0 / h as f64).sqrt(), (h, h), dev)?)?,
            wr: Var::from_tensor(&Tensor::randn(0f64, (3.0 / m as f64).sqrt(), (h, m), dev)?)?,
            bh: Var::from_tensor(&Tensor::zeros((h,), DType::F32, dev)?)?,
            wv: Var::from_tensor(&Tensor::randn(0f64, (3.0 / h as f64).sqrt(), (m, h), dev)?)?,
            wg: Var::from_tensor(&Tensor::zeros((h,), DType::F32, dev)?)?,
            wy: Var::from_tensor(&Tensor::randn(
                0f64,
                (3.0 / (h + m) as f64).sqrt(),
                (v, h + m),
                dev,
            )?)?,
            by: Var::from_tensor(&Tensor::zeros((v,), DType::F32, dev)?)?,
            m0: Var::from_tensor(&Tensor::zeros((n, m), DType::F32, dev)?)?,
        })
    }

    fn from_cpu(cpu: &LmModel, dev: &Device) -> candle_core::Result<Self> {
        let cfg = cpu.cfg;
        let v = cfg.vocab;
        let d = cfg.emb;
        let h = cfg.hidden;
        let n = cfg.tape_slots;
        let m = cfg.tape_dim;
        let mat = |data: &Vec<f32>, shape: (usize, usize)| -> candle_core::Result<Var> {
            Ok(Var::from_tensor(&Tensor::from_vec(data.clone(), shape, dev)?)?)
        };
        Ok(Self {
            cfg,
            emb: mat(&cpu.emb.data, (v, d))?,
            wx: mat(&cpu.wx.data, (h, d))?,
            wh: mat(&cpu.wh.data, (h, h))?,
            wr: mat(&cpu.wr.data, (h, m))?,
            bh: Var::from_tensor(&Tensor::from_vec(cpu.bh.data.clone(), (h,), dev)?)?,
            wv: mat(&cpu.wv.data, (m, h))?,
            wg: Var::from_tensor(&Tensor::from_vec(cpu.wg.data.clone(), (h,), dev)?)?,
            wy: mat(&cpu.wy.data, (v, h + m))?,
            by: Var::from_tensor(&Tensor::from_vec(cpu.by.data.clone(), (v,), dev)?)?,
            m0: mat(&cpu.m0.data, (n, m))?,
        })
    }

    fn vars(&self) -> Vec<Var> {
        vec![
            self.emb.clone(),
            self.wx.clone(),
            self.wh.clone(),
            self.wr.clone(),
            self.bh.clone(),
            self.wv.clone(),
            self.wg.clone(),
            self.wy.clone(),
            self.by.clone(),
            self.m0.clone(),
        ]
    }

    fn weights_cpu(&self) -> candle_core::Result<Vec<Vec<f32>>> {
        let cpu = Device::Cpu;
        let mut out = Vec::new();
        for var in [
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
            out.push(
                var.as_tensor()
                    .to_device(&cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
        }
        Ok(out)
    }

    fn to_cpu_lm(&self) -> candle_core::Result<LmModel> {
        let w = self.weights_cpu()?;
        Ok(LmModel::from_parts(
            self.cfg,
            w[0].clone(),
            w[1].clone(),
            w[2].clone(),
            w[3].clone(),
            w[4].clone(),
            w[5].clone(),
            w[6].clone(),
            w[7].clone(),
            w[8].clone(),
            w[9].clone(),
        ))
    }

    fn forward(&self, input: &Tensor, target: &Tensor, masks: &Tensor) -> candle_core::Result<Tensor> {
        let shape = input.dims();
        let b = shape[0];
        let t = shape[1];
        let v = self.cfg.vocab;
        let d = self.cfg.emb;
        let hdim = self.cfg.hidden;
        let n = self.cfg.tape_slots;
        let mdim = self.cfg.tape_dim;
        let dev = input.device();

        let ids = input.flatten_all()?;
        let x_all = self
            .emb
            .as_tensor()
            .index_select(0, &ids)?
            .reshape((b, t, d))?;
        let mut hstate = Tensor::zeros((b, hdim), DType::F32, dev)?;
        let mut tape = self
            .m0
            .as_tensor()
            .unsqueeze(0)?
            .broadcast_as((b, n, mdim))?;
        let mut loss = Tensor::new(0f32, dev)?;

        for step in 0..t {
            let slot = step % n;
            let x_t = x_all.narrow(1, step, 1)?.squeeze(1)?;
            let r = tape.narrow(1, slot, 1)?.squeeze(1)?;

            let a = x_t
                .matmul(&self.wx.as_tensor().t()?)?
                .add(&hstate.matmul(&self.wh.as_tensor().t()?)?)?
                .add(&r.matmul(&self.wr.as_tensor().t()?)?)?
                .broadcast_add(self.bh.as_tensor())?;
            let hnew = a.tanh()?;
            let vv = hnew.matmul(&self.wv.as_tensor().t()?)?;

            let gate = hnew
                .broadcast_mul(self.wg.as_tensor())?
                .sum_keepdim(1)?
                .squeeze(1)?
                .sigmoid()?;
            let g3 = gate.unsqueeze(1)?.unsqueeze(2)?;
            let mask = masks.narrow(0, slot, 1)?;
            let keep = mask.broadcast_mul(&g3)?;
            let inv = keep.affine(-1.0, 1.0)?;
            let v3 = vv.unsqueeze(1)?;
            let add = keep.broadcast_mul(&v3)?;
            tape = tape.broadcast_mul(&inv)?.add(&add)?;

            let z = Tensor::cat(&[&hnew, &r], 1)?;
            let logits = z
                .matmul(&self.wy.as_tensor().t()?)?
                .broadcast_add(self.by.as_tensor())?;
            let tgt = target.narrow(1, step, 1)?.squeeze(1)?;
            let l = candle_nn::loss::cross_entropy(&logits, &tgt)?;
            loss = loss.add(&l)?;
            hstate = hnew;
        }

        loss.affine(1.0 / t as f64, 0.0)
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

fn sample_batch(tokens: &[u32], b: usize, t: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    assert!(tokens.len() > t + 1, "corpus too small");
    let max_start = tokens.len() - t - 1;
    let mut input = vec![0u32; b * t];
    let mut target = vec![0u32; b * t];
    for bi in 0..b {
        let start = (rng.next_u64() as usize) % max_start;
        for ti in 0..t {
            input[bi * t + ti] = tokens[start + ti];
            target[bi * t + ti] = tokens[start + ti + 1];
        }
    }
    (input, target)
}

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dev = Device::cuda_if_available(0)?;
    println!("device: {:?}, cuda: {}", dev, dev.is_cuda());

    if args.iter().any(|a| a == "--gpucheck") {
        let cfg = LmConfig {
            vocab: 16,
            emb: 8,
            hidden: 16,
            tape_slots: 4,
            tape_dim: 8,
        };
        let mut rng = Rng::new(5);
        let cpu = LmModel::new(cfg, &mut rng);
        let gpu = GpuModel::from_cpu(&cpu, &dev)?;
        let b = 3;
        let t = 6;
        let tokens: Vec<u32> = (0..200).map(|i| (i % 16) as u32).collect();
        let (inp, tgt) = sample_batch(&tokens, b, t, &mut rng);
        let input_t = Tensor::from_vec(inp.clone(), (b, t), &dev)?;
        let target_t = Tensor::from_vec(tgt.clone(), (b, t), &dev)?;
        let masks = Tensor::eye(cfg.tape_slots, DType::F32, &dev)?
            .reshape((cfg.tape_slots, cfg.tape_slots, 1))?;
        let gpu_loss = gpu.forward(&input_t, &target_t, &masks)?.to_scalar::<f32>()?;
        let mut cpu_sum = 0.0f32;
        for bi in 0..b {
            let inp_b: Vec<usize> = inp[bi * t..(bi + 1) * t]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let tgt_b: Vec<usize> = tgt[bi * t..(bi + 1) * t]
                .iter()
                .map(|&x| x as usize)
                .collect();
            cpu_sum += cpu.forward(&inp_b, &tgt_b).loss;
        }
        let cpu_loss = cpu_sum / (b * t) as f32;
        println!(
            "gpu loss {:.6}  cpu loss {:.6}  diff {:.3e}",
            gpu_loss,
            cpu_loss,
            (gpu_loss - cpu_loss).abs()
        );
        return Ok(());
    }

    let text = arg(&args, "--text", "data/zhwiki/zhwiki.txt");
    let max_chars = arg_usize(&args, "--max-chars", 10_000_000);
    let vocab_size = arg_usize(&args, "--vocab", 1200);
    let emb = arg_usize(&args, "--emb", 48);
    let hidden = arg_usize(&args, "--hidden", 468);
    let tape_slots = arg_usize(&args, "--tape-slots", 32);
    let tape_dim = arg_usize(&args, "--tape-dim", 64);
    let batch = arg_usize(&args, "--batch", 128);
    let seq = arg_usize(&args, "--seq", 48);
    let steps = arg_usize(&args, "--steps", 100_000);
    let seconds = arg_f32(&args, "--seconds", 60.0);
    let lr = arg_f32(&args, "--lr", 0.002);
    let save = arg(&args, "--save", "checkpoints/lm_1m_gpu.bin");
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
    let val = &corpus.tokens[split..];

    let cfg = LmConfig {
        vocab: corpus.vocab_size(),
        emb,
        hidden,
        tape_slots,
        tape_dim,
    };
    let model = GpuModel::new(cfg, &dev)?;
    println!(
        "Useful-1M gpu: params ~{}, hidden {}, tape {}x{}, batch {}, seq {}",
        corpus.vocab_size() * emb
            + hidden * emb
            + hidden * hidden
            + hidden * tape_dim
            + hidden
            + tape_dim * hidden
            + hidden
            + corpus.vocab_size() * (hidden + tape_dim)
            + corpus.vocab_size()
            + tape_slots * tape_dim,
        hidden,
        tape_slots,
        tape_dim,
        batch,
        seq
    );

    let masks = Tensor::eye(tape_slots, DType::F32, &dev)?
        .reshape((tape_slots, tape_slots, 1))?;
    let mut opt = AdamW::new(
        model.vars(),
        ParamsAdamW {
            lr: lr as f64,
            ..Default::default()
        },
    )?;

    let mut rng = Rng::new(0xC0FF_EE03);
    let start = Instant::now();
    let mut seen = 0usize;
    for step in 1..=steps {
        let (inp, tgt) = sample_batch(train, batch, seq, &mut rng);
        let input_t = Tensor::from_vec(inp, (batch, seq), &dev)?;
        let target_t = Tensor::from_vec(tgt, (batch, seq), &dev)?;
        let loss = model.forward(&input_t, &target_t, &masks)?;
        opt.backward_step(&loss)?;
        seen += batch * seq;

        if step == 1 || step % 25 == 0 {
            let val_loss = if val.len() > seq + 1 {
                let (vi, vt) = sample_batch(val, 8, seq, &mut rng);
                let vi = Tensor::from_vec(vi, (8, seq), &dev)?;
                let vt = Tensor::from_vec(vt, (8, seq), &dev)?;
                model.forward(&vi, &vt, &masks)?.to_scalar::<f32>()?
            } else {
                f32::NAN
            };
            let elapsed = start.elapsed().as_secs_f32();
            println!(
                "step {:6}  loss {:.4}  val {:.4}  {:.1}s  {:.0} tok/s",
                step,
                loss.to_scalar::<f32>()?,
                val_loss,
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

    let cpu_model = model.to_cpu_lm()?;
    std::fs::create_dir_all("checkpoints").ok();
    cpu_model.save(&save, &corpus).expect("save");
    println!("saved checkpoint: {}", save);

    let ids = corpus.encode(&prompt);
    for temp in [temperature, (temperature + 0.2).min(1.2)] {
        let out = cpu_model.sample(&ids, sample_len, temp, &mut rng);
        let text = corpus.decode(&out);
        println!(
            "\n--- prompt: {}  temperature: {:.1} ---\n{}",
            prompt, temp, text
        );
    }

    Ok(())
}
