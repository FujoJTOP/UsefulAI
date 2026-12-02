use std::time::Instant;

use useful_ai::lm::{grad_check, sample_batch, Corpus, LmConfig, LmModel};
use useful_ai::model::Rng;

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

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--gradcheck") {
        let cfg = LmConfig {
            vocab: 7,
            emb: 3,
            hidden: 4,
            tape_slots: 3,
            tape_dim: 2,
        };
        let input = vec![1, 2, 3, 4];
        let target = vec![2, 3, 4, 5];
        let eps = arg_f32(&args, "--eps", 1e-2);
        let err = grad_check(cfg, &input, &target, eps);
        println!("gradcheck max relative error: {:.3e} (eps {:.0e})", err, eps);
        return;
    }

    let text = arg(&args, "--text", "data/zhwiki/zhwiki.txt");
    let max_chars = arg_usize(&args, "--max-chars", 10_000_000);
    let vocab_size = arg_usize(&args, "--vocab", 1200);
    let emb = arg_usize(&args, "--emb", 48);
    let hidden = arg_usize(&args, "--hidden", 468);
    let tape_slots = arg_usize(&args, "--tape-slots", 32);
    let tape_dim = arg_usize(&args, "--tape-dim", 64);
    let steps = arg_usize(&args, "--steps", 2000);
    let batch = arg_usize(&args, "--batch", 8);
    let seq = arg_usize(&args, "--seq", 48);
    let lr = arg_f32(&args, "--lr", 0.002);
    let save = arg(&args, "--save", "checkpoints/lm_1m.bin");
    let prompt = arg(&args, "--prompt", "中国");
    let sample_len = arg_usize(&args, "--sample-len", 200);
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
    println!("train tokens {}, val tokens {}", train.len(), val.len());

    let cfg = LmConfig {
        vocab: corpus.vocab_size(),
        emb,
        hidden,
        tape_slots,
        tape_dim,
    };
    let mut rng = Rng::new(0xC0FF_EE01);
    let mut model = LmModel::new(cfg, &mut rng);
    println!(
        "Useful-1M: parameters {}, hidden {}, tape {}x{}",
        model.param_count(),
        hidden,
        tape_slots,
        tape_dim
    );
    println!("controller + external ring tape; attention = none, kv_cache = none\n");

    let start = Instant::now();
    for step in 1..=steps {
        let batch_data = sample_batch(train, batch, seq, &mut rng);
        let loss = model.train_step(&batch_data, lr, step as u32);
        if step == 1 || step % 100 == 0 {
            let val_loss = model.eval_loss(val, seq, 20);
            println!(
                "step {:6}  train {:.4}  val {:.4}  elapsed {:.1?}",
                step,
                loss,
                val_loss,
                start.elapsed()
            );
        }
    }
    println!("training done in {:.2?}", start.elapsed());

    std::fs::create_dir_all("checkpoints").ok();
    model.save(&save, &corpus).expect("save");
    println!("saved checkpoint: {}", save);

    let ids = corpus.encode(&prompt);
    for temp in [temperature, (temperature + 0.2).min(1.2)] {
        let out = model.sample(&ids, sample_len, temp, &mut rng);
        let text = corpus.decode(&out);
        println!(
            "\n--- prompt: {}  temperature: {:.1} ---\n{}",
            prompt, temp, text
        );
    }
}
