use std::time::Instant;

use useful_ai::lm::{Corpus, LmConfig, LmModel};
use useful_ai::lm_batch::{
    batch_check, eval_batch, sample_batch_tokens, train_step_batch,
};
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

    if args.iter().any(|a| a == "--batchcheck") {
        let cfg = LmConfig {
            vocab: 7,
            emb: 3,
            hidden: 4,
            tape_slots: 3,
            tape_dim: 2,
        };
        let mut rng = Rng::new(99);
        let mut model = LmModel::new(cfg, &mut rng);
        let input = vec![1, 2, 3, 4];
        let target = vec![2, 3, 4, 5];
        let (loss_diff, grad_diff) = batch_check(&mut model, &input, &target);
        println!("batchcheck loss diff {:.3e}  grad max diff {:.3e}", loss_diff, grad_diff);
        return;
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
    let save = arg(&args, "--save", "checkpoints/lm_1m_fast.bin");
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
    let mut rng = Rng::new(0xC0FF_EE02);
    let mut model = LmModel::new(cfg, &mut rng);
    println!(
        "Useful-1M fast: parameters {}, hidden {}, tape {}x{}, batch {}, seq {}",
        model.param_count(),
        hidden,
        tape_slots,
        tape_dim,
        batch,
        seq
    );
    println!("controller + external ring tape; batched GEMM; attention = none, kv_cache = none\n");

    let start = Instant::now();
    let mut seen = 0usize;
    let mut stopped_by_time = false;
    for step in 1..=steps {
        let (input, target) = sample_batch_tokens(train, batch, seq, &mut rng);
        let loss = train_step_batch(&mut model, &input, &target, batch, seq, lr, step as u32);
        seen += batch * seq;

        if step == 1 || step % 25 == 0 {
            let val_loss = if val.len() > seq + 1 {
                eval_batch(&model, val, 8, seq, 2, &mut rng)
            } else {
                f32::NAN
            };
            let elapsed = start.elapsed().as_secs_f32();
            println!(
                "step {:6}  loss {:.4}  val {:.4}  {:.1}s  {:.0} tok/s",
                step,
                loss,
                val_loss,
                elapsed,
                seen as f32 / elapsed.max(1e-6)
            );
        }

        if seconds > 0.0 && start.elapsed().as_secs_f32() >= seconds {
            stopped_by_time = true;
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
    if !stopped_by_time && seconds > 0.0 && elapsed < seconds {
        println!("(all requested steps finished before the time budget)");
    }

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
