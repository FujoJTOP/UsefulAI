use useful_ai::data::Vocab;
use useful_ai::model::{Config, Model, Rng};
use std::time::Instant;

fn decode(vocab: &Vocab, ids: &[usize]) -> String {
    ids.iter().filter_map(|&id| vocab.ch(id)).collect()
}

fn main() {
    let vocab = Vocab::new();
    let samples = data::dataset(&vocab);
    let cfg = Config {
        vocab: vocab.len(),
        emb: 24,
        hidden: 96,
    };
    let mut rng = Rng::new(0xC0FFEE);
    let mut model = Model::new(cfg, &mut rng);

    println!("Useful AI v0 — non-transformer recurrent controller");
    println!(
        "vocab = {}, parameters = {}",
        vocab.len(),
        model.param_count()
    );
    println!("attention = none, kv_cache = none, tape = none (finite-state v0)\n");

    let input: Vec<usize> = "你好".chars().map(|c| vocab.id(c)).collect();
    let (pre_out, _) = model.generate(&input, 30);
    let pre_text = decode(&vocab, &pre_out);
    println!(
        "untrained output: {}   (match: {})\n",
        pre_text,
        pre_text == "你好，我是UsefulAI"
    );

    let start = Instant::now();
    model.train(&samples, 4000, 0.01);
    println!("training time: {:.2?}\n", start.elapsed());

    let mut all_ok = true;
    for s in &samples {
        let (out, conf) = model.generate(&s.input, 30);
        let text = decode(&vocab, &out);
        let target = decode(&vocab, &s.output[..s.output.len() - 1]);
        let input_text = decode(&vocab, &s.input);
        let min_p = conf.iter().cloned().fold(1.0f32, f32::min);
        let ok = text == target;
        all_ok &= ok;
        println!(
            "{} -> {}   [{}]  min_p={:.3}",
            input_text,
            text,
            if ok { "OK" } else { "MISS" },
            min_p
        );
    }

    let (out, conf) = model.generate(&input, 30);
    let text = decode(&vocab, &out);
    let target = "你好，我是UsefulAI";

    println!("\n=== FIRST TEST ===");
    println!("input        : 你好");
    println!("target       : {}", target);
    println!("neural output: {}", text);
    println!("exact match  : {}", text == target);
    println!(
        "confidence   : {:?}",
        conf.iter()
            .map(|p| (p * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    println!("all pairs    : {}", all_ok);
}
