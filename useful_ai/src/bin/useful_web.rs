use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use useful_ai::agi_plan::{
    reason_and_answer_with_history, AgiStreamEvent, AGI_MAX_ANSWER_CHARS, AGI_MAX_THINK_BYTES,
};
use useful_ai::bpe::{BinaryCorpus, BpeTokenizer, DOC_TOKEN};
use useful_ai::cortex_omega::CortexModel;
use useful_ai::model::Rng;
use useful_ai::sandbox::audit_cot_steps;
use useful_ai::useful2::{build_pointer_sym_mask, Useful2Model};
use useful_ai::world_engine::WorldEngine;
use useful_ai::world_tape::{format_world_tape_prompt, WorldTape};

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

fn query_nvidia_smi_gb() -> (f64, f64) {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok();
    if let Some(o) = out {
        if let Some(line) = String::from_utf8_lossy(&o.stdout).lines().next() {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() == 2 {
                let used: f64 = parts[0].parse().unwrap_or(1100.0) / 1024.0;
                let tot: f64 = parts[1].parse().unwrap_or(12288.0) / 1024.0;
                return (used, tot);
            }
        }
    }
    (1.10, 12.0)
}

enum ActiveBackend {
    Cortex(CortexModel),
    Legacy(Useful2Model),
}

struct ServerEngine {
    backend: Option<ActiveBackend>,
    model_file: String,
    ckpt_dir: PathBuf,
    tok_std: BpeTokenizer,
    tok_digit: BpeTokenizer,
    digit_ban_mask: Vec<u8>,
    ptr_sym_mask: Vec<u8>,
    single_digit_active: bool,
    wlt_active: bool,
    ptr_active: bool,
    world_tape: WorldTape,
    world_engine: WorldEngine,
    web_html_path: PathBuf,
    req_counter: u64,
}

#[derive(Deserialize, Clone)]
struct HistoryTurn {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatReq {
    message: String,
    #[serde(default = "default_mode")]
    mode: String,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_max_toks")]
    max_tokens: usize,
    #[serde(default)]
    history: Vec<HistoryTurn>,
}

fn default_mode() -> String {
    "cortex".to_string()
}

fn default_max_toks() -> usize {
    180
}

#[derive(Deserialize)]
struct SwitchModelReq {
    file: String,
}

#[derive(Serialize)]
struct CkptEntry {
    file: String,
    size_mb: f64,
    n_banks: i32,
    dim: i32,
    layers: i32,
    is_cortex: bool,
    is_v7_digit: bool,
    has_wlt: bool,
    active: bool,
}

#[derive(Serialize)]
struct MctsBranchView {
    id: usize,
    temp: f32,
    answer: String,
    steps_ok: usize,
    steps_bad: usize,
    preview: String,
}

fn is_math_or_code_prompt(msg: &str) -> bool {
    let has_digit = msg.chars().any(|c| c.is_ascii_digit());
    let has_op = msg.contains('+')
        || msg.contains('-')
        || msg.contains('×')
        || msg.contains('*')
        || msg.contains('÷')
        || msg.contains('=')
        || msg.contains("mod");
    let kw_hit = [
        "计算", "解一元", "解方程", "方程", "求 x", "求x", "导数", "f'(",
        "最大公约数", "余数", "数列", "下一项", "斐波那契", "命题", "真值",
        "执行代码", "for i", "相向而行", "几小时后", "等于多少", "是多少",
    ]
    .iter()
    .any(|k| msg.contains(k));
    kw_hit || (has_digit && has_op)
}

fn extract_final_answer(txt: &str) -> Option<String> {
    let head = txt.split("问题：").next().unwrap_or(txt);
    for marker in ["答案：", "答案:"] {
        if let Some(pos) = head.find(marker) {
            let after = head[pos + marker.len()..].trim();
            let ans: String = after
                .chars()
                .take_while(|&c| {
                    c == '-' || c == '.' || c.is_ascii_digit() || c == '真' || c == '假' || c == '/'
                })
                .collect();
            if !ans.is_empty() {
                return Some(ans);
            }
        }
    }
    None
}

fn maybe_fetch_github_zero_disk(msg: &str) -> Option<(String, String)> {
    let url = msg
        .split_whitespace()
        .find(|w| w.starts_with("https://github.com/") || w.starts_with("https://raw.githubusercontent.com/"))
        .map(|w| w.trim_end_matches(|c: char| matches!(c, '。' | '，' | ',' | '.' | ')' | '）' | '"' | '\'')))?;
    let raw_url = if url.contains("github.com/") && url.contains("/blob/") {
        url.replace("https://github.com/", "https://raw.githubusercontent.com/")
            .replace("/blob/", "/")
    } else if url.starts_with("https://raw.githubusercontent.com/") {
        url.to_string()
    } else {
        return None;
    };
    let py_code = "import sys,urllib.request;req=urllib.request.Request(sys.argv[1],headers={'User-Agent':'UsefulAI-LiveReader/1.0'});print(urllib.request.urlopen(req,timeout=5).read().decode('utf-8','ignore')[:1200])";
    let out = Command::new("python").args(["-c", py_code, &raw_url]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let snippet = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if snippet.is_empty() {
        return None;
    }
    Some((raw_url, snippet))
}

fn clean_response_tail(raw: &str, is_reason: bool) -> String {
    let mut s = raw.to_string();
    for stop in ["\n用户：", "用户：", "\n问题：", "问题：", "\n\n\n"] {
        if let Some(p) = s.find(stop) {
            s.truncate(p);
        }
    }
    if !is_reason {
        if let Some(p) = s.find("\n\n") {
            s.truncate(p);
        }
    }
    s.trim().to_string()
}

fn list_checkpoints(ckpt_dir: &Path, active_file: &str) -> Vec<CkptEntry> {
    let mut entries = Vec::new();
    let Ok(rd) = std::fs::read_dir(ckpt_dir) else {
        return entries;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        let Some(fname) = p.file_name().and_then(|n| n.to_str()) else { continue };
        if fname.starts_with("tmp_") {
            continue;
        }
        if ext == "cxbf" {
            let Ok(cfg) = CortexModel::peek_spine_header(&p) else { continue };
            let mut sz = ent.metadata().map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
            let atlas_p = p.with_extension("atlas_i4");
            if let Ok(am) = std::fs::metadata(&atlas_p) {
                sz += am.len() as f64 / (1024.0 * 1024.0);
            }
            entries.push(CkptEntry {
                file: fname.to_string(),
                size_mb: (sz * 10.0).round() / 10.0,
                n_banks: cfg.n_cols,
                dim: 1024,
                layers: cfg.layers,
                is_cortex: true,
                is_v7_digit: false,
                has_wlt: false,
                active: fname == active_file,
            });
        } else if ext == "u2bf" {
            let Ok(cfg) = Useful2Model::peek_bf16_header(&p) else { continue };
            let mut sz = ent.metadata().map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
            let slab_p = p.with_extension("banks_i8");
            if let Ok(sm) = std::fs::metadata(&slab_p) {
                sz += sm.len() as f64 / (1024.0 * 1024.0);
            }
            let has_wlt = p.with_extension("wlt").exists();
            entries.push(CkptEntry {
                file: fname.to_string(),
                size_mb: (sz * 10.0).round() / 10.0,
                n_banks: cfg.n_banks,
                dim: cfg.dim,
                layers: cfg.layers,
                is_cortex: false,
                is_v7_digit: fname.contains("v7"),
                has_wlt,
                active: fname == active_file,
            });
        }
    }

    let rank = |c: &CkptEntry| -> i32 {
        let name = c.file.as_str();
        if c.is_cortex && name.contains("useful_o1_300b") {
            0
        } else if c.is_cortex && name.contains("useful_o1") {
            1
        } else if c.is_cortex && name.contains("usefulagi") {
            2
        } else if c.is_cortex && name.contains("v11") {
            3
        } else if c.is_cortex && name.contains("preview_010") {
            4
        } else if c.is_cortex {
            5
        } else if name.contains("useful3_5b_kolmogorov") || name.contains("kolmogorov") {
            6
        } else if name.contains("useful3_5b") || name.contains("5b") {
            7
        } else if name.contains("500m_autoalgo_mega") {
            8
        } else if name.contains("500m_code_p07") {
            9
        } else {
            10
        }
    };
    entries.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.file.cmp(&b.file)));
    entries
}

fn load_latest_brain_artifacts(ckpt_dir: &Path) -> serde_json::Value {
    let read_opt_json = |fname: &str| -> serde_json::Value {
        std::fs::read_to_string(ckpt_dir.join(fname))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .unwrap_or(serde_json::Value::Null)
    };

    let preview_010 = std::fs::read_to_string(ckpt_dir.join("usefulagi_benchmark.json"))
        .or_else(|_| std::fs::read_to_string(ckpt_dir.join("preview_010_benchmark.json")))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("math_results");
                obj.remove("world_results");
                obj.remove("native_probes");
            }
            v
        })
        .unwrap_or(serde_json::Value::Null);

    let super_corpus = std::fs::read_to_string("data/usefulagi_super_corpus_manifest.json")
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .unwrap_or(serde_json::Value::Null);

    let agi_eval = std::fs::read_to_string(ckpt_dir.join("usefulagi_eval_report.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("cases");
            }
            v
        })
        .unwrap_or(serde_json::Value::Null);

    let mut epistemic_nodes = 0usize;
    let mut epistemic_illusions = 0u64;
    let mut epistemic_horizons = 0u64;
    let mut epistemic_source = String::new();
    for name in ["epistemic_map_v7.json", "epistemic_map_v65_r2.json", "epistemic_map_v65.json"] {
        let p = ckpt_dir.join(name);
        if let Ok(txt) = std::fs::read_to_string(&p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                epistemic_nodes = v.get("nodes").and_then(|n| n.as_object()).map(|m| m.len()).unwrap_or(0);
                epistemic_illusions = v.get("total_illusions_exposed").and_then(|x| x.as_u64()).unwrap_or(0);
                epistemic_horizons = v.get("total_horizons_discovered").and_then(|x| x.as_u64()).unwrap_or(0);
                epistemic_source = name.to_string();
                break;
            }
        }
    }

    let mut macros_preview: Vec<serde_json::Value> = Vec::new();
    let mut macros_total = 0usize;
    let mut macro_reuses = 0u64;
    let mut skill_source = String::new();
    for name in ["skill_library_v7.json", "skill_library_v65_r2.json", "skill_library_v65.json"] {
        let p = ckpt_dir.join(name);
        if let Ok(txt) = std::fs::read_to_string(&p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(arr) = v.get("macros").and_then(|m| m.as_array()) {
                    macros_total = arr.len();
                    for m in arr.iter().take(6) {
                        macros_preview.push(serde_json::json!({
                            "id": m.get("id").and_then(|x| x.as_str()).unwrap_or(""),
                            "domain": m.get("domain").and_then(|x| x.as_str()).unwrap_or(""),
                            "uses": m.get("verified_uses").and_then(|x| x.as_u64()).unwrap_or(0),
                            "summary": m.get("rule_summary").and_then(|x| x.as_str()).unwrap_or(""),
                        }));
                    }
                }
                macro_reuses = v.get("total_macro_reuses").and_then(|x| x.as_u64()).unwrap_or(0);
                skill_source = name.to_string();
                break;
            }
        }
    }

    let grand_500_summary = std::fs::read_to_string(ckpt_dir.join("grand_500_report.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("sample_results");
            }
            v
        })
        .unwrap_or(serde_json::Value::Null);

    let exorsi = read_opt_json("exorsi_report.json");
    let quiz_1000 = std::fs::read_to_string(ckpt_dir.join("quiz_1000_report.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("sample_passed");
                obj.remove("sample_failed");
            }
            v
        })
        .unwrap_or(serde_json::Value::Null);

    let iq_bench = std::fs::read_to_string(ckpt_dir.join("usefulagi_iq_report.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("items");
            }
            v
        })
        .unwrap_or(serde_json::Value::Null);

    let aa_bench = read_opt_json("usefulagi_aa_report.json");
    let o1_metalab = read_opt_json("useful_o1_metalab_report.json");

    serde_json::json!({
        "preview_010": preview_010,
        "super_corpus": super_corpus,
        "agi_eval": agi_eval,
        "iq_bench": iq_bench,
        "aa_bench": aa_bench,
        "o1_metalab": o1_metalab,
        "exorsi": exorsi,
        "quiz_1000": quiz_1000,
        "epistemic": {
            "source": epistemic_source,
            "nodes": epistemic_nodes,
            "illusions_exposed": epistemic_illusions,
            "horizons_discovered": epistemic_horizons,
        },
        "skills": {
            "source": skill_source,
            "total_macros": macros_total,
            "total_reuses": macro_reuses,
            "top_macros": macros_preview,
        },
        "v41_scoreboard": read_opt_json("v41_scoreboard.json"),
        "meta_policy": read_opt_json("meta_policy.json"),
        "swarm": read_opt_json("swarm_report.json"),
        "dgm_sandbox": read_opt_json("dgm_sandbox_report.json"),
        "autoalgo_mega": read_opt_json("autoalgo_mega_report.json"),
        "kolmogorov_train": read_opt_json("kolmogorov_train_report.json"),
        "kolmogorov_recurse_100": read_opt_json("kolmogorov_recurse_100_report.json"),
        "grand_500": grand_500_summary
    })
}

fn load_backend_for_serving(target: &Path) -> std::io::Result<ActiveBackend> {
    let ext = target.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext == "cxbf" {
        let cfg = CortexModel::peek_spine_header(target)?;
        let mut model = CortexModel::new(cfg, 0xC077_E420);
        model.load_spine(target)?;
        let atlas_p = target.with_extension("atlas_i4");
        if atlas_p.exists() {
            model.bind_atlas(&atlas_p, false)?;
        }
        Ok(ActiveBackend::Cortex(model))
    } else {
        let mut cfg = Useful2Model::peek_bf16_header(target)?;
        cfg.batch = 1;
        cfg.seq = 64;
        let slab_path = target.with_extension("banks_i8");
        if slab_path.exists() {
            cfg.checkpoint_activations = 5;
            let mut model = Useful2Model::new(cfg, 0xBEEF_CAFE);
            model.bind_bank_slab(&slab_path, false, 0)?;
            model.load_bf16(target)?;
            Ok(ActiveBackend::Legacy(model))
        } else {
            cfg.checkpoint_activations = 2;
            let mut model = Useful2Model::new(cfg, 0xBEEF_CAFE);
            model.load_bf16(target)?;
            Ok(ActiveBackend::Legacy(model))
        }
    }
}

fn build_status_json(eng: &ServerEngine) -> serde_json::Value {
    let ckpts = list_checkpoints(&eng.ckpt_dir, &eng.model_file);
    let artifacts = load_latest_brain_artifacts(&eng.ckpt_dir);

    match eng.backend.as_ref() {
        Some(ActiveBackend::Cortex(cx)) => {
            let mem = cx.mem_info();
            let engine_alloc = mem.engine_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let atlas_disk_gb = mem.atlas_disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let active_in_m = ((mem.active_in_params as f64 / 1e6) * 10.0).round() / 10.0;
            let active_out_m = ((mem.active_out_params as f64 / 1e6) * 10.0).round() / 10.0;
            let io_ratio = if mem.active_in_params > 0 {
                ((mem.active_out_params as f64 / mem.active_in_params as f64) * 100.0).round() / 100.0
            } else {
                2.0
            };
            let (vram_used, vram_total) = query_nvidia_smi_gb();
            let total_b = mem.total_params as f64 / 1e9;
            let arch_str = format!(
                "Useful AI Preview DEV O1 — {:.2}B UseQ-Cortex Ω v6 HTBA (2:4 Asymmetric {:.1}x Out/In | V3 FEP-Tree CoT | Anti-Garble Immune | PC & Web Agent)",
                total_b, io_ratio
            );
            serde_json::json!({
                "ok": true,
                "is_cortex": true,
                "is_o1": true,
                "architecture": arch_str,
                "model_file": eng.model_file,
                "total_params_m": ((mem.total_params as f64 / 1e6) * 100.0).round() / 100.0,
                "total_params_b": (total_b * 100.0).round() / 100.0,
                "active_params_m": ((mem.active_params as f64 / 1e6) * 100.0).round() / 100.0,
                "active_in_params_m": active_in_m,
                "active_out_params_m": active_out_m,
                "asymmetric_io_ratio": io_ratio,
                "atlas_disk_gb": (atlas_disk_gb * 100.0).round() / 100.0,
                "layers": cx.cfg.layers,
                "dim": 1024,
                "n_banks": cx.cfg.n_cols,
                "single_digit_active": false,
                "wlt_active": false,
                "ptr_active": false,
                "world_graph_nodes": eng.world_engine.graph.len(),
                "world_tape_wiki": eng.world_tape.total_indexed_wiki,
                "world_tape_code": eng.world_tape.total_indexed_code,
                "vram_used_gb": (vram_used * 100.0).round() / 100.0,
                "vram_engine_gb": (engine_alloc * 100.0).round() / 100.0,
                "vram_total_gb": (vram_total * 100.0).round() / 100.0,
                "checkpoints": ckpts,
                "brain": artifacts
            })
        }
        Some(ActiveBackend::Legacy(m)) => {
            let mem = m.mem_info();
            let vram_used = (mem.vram_total_bytes.saturating_sub(mem.vram_free_bytes)) as f64
                / (1024.0 * 1024.0 * 1024.0);
            let vram_total = mem.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let engine_alloc = mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let arch_str = format!(
                "Useful-3.0 Legacy ({:.2}B Zero-Transformer Delta-Tape + WLT K=5)",
                mem.param_count as f64 / 1e9
            );
            serde_json::json!({
                "ok": true,
                "is_cortex": false,
                "architecture": arch_str,
                "model_file": eng.model_file,
                "total_params_m": ((mem.param_count as f64 / 1e6) * 100.0).round() / 100.0,
                "active_params_m": ((mem.active_param_count as f64 / 1e6) * 100.0).round() / 100.0,
                "layers": m.cfg.layers,
                "dim": m.cfg.dim,
                "n_banks": m.cfg.n_banks,
                "single_digit_active": eng.single_digit_active,
                "wlt_active": eng.wlt_active,
                "ptr_active": eng.ptr_active,
                "world_graph_nodes": eng.world_engine.graph.len(),
                "world_tape_wiki": eng.world_tape.total_indexed_wiki,
                "world_tape_code": eng.world_tape.total_indexed_code,
                "vram_used_gb": (vram_used * 100.0).round() / 100.0,
                "vram_engine_gb": (engine_alloc * 100.0).round() / 100.0,
                "vram_total_gb": (vram_total * 100.0).round() / 100.0,
                "checkpoints": ckpts,
                "brain": artifacts
            })
        }
        None => serde_json::json!({"ok": false, "error": "no backend loaded"}),
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    while header_end.is_none() {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 { return None; }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 2 * 1024 * 1024 { return None; }
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = Some(pos + 4);
        }
    }
    let h_end = header_end?;
    let header_str = String::from_utf8_lossy(&buf[..h_end]);
    let mut lines = header_str.lines();
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let raw_path = parts.next()?.to_string();
    let path = raw_path.split('?').next().unwrap_or(&raw_path).to_string();

    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = buf[h_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 { break; }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Some((method, path, body))
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        status, content_type, body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn send_sse_event(stream: &mut TcpStream, payload: &serde_json::Value) -> bool {
    let msg = format!("data: {}\n\n", payload);
    stream.write_all(msg.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn handle_client(mut stream: TcpStream, state: Arc<Mutex<ServerEngine>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let Some((method, path, body)) = read_http_request(&mut stream) else { return };

    if method == "OPTIONS" {
        send_http(&mut stream, "204 No Content", "text/plain", b"");
        return;
    }

    if method == "GET" && (path == "/" || path == "/index.html") {
        let html = {
            let eng = state.lock().unwrap();
            std::fs::read_to_string(&eng.web_html_path)
                .unwrap_or_else(|_| include_str!("../../web/index.html").to_string())
        };
        send_http(&mut stream, "200 OK", "text/html; charset=utf-8", html.as_bytes());
        return;
    }

    if method == "GET" && path == "/api/status" {
        let js = {
            let eng = state.lock().unwrap();
            build_status_json(&eng)
        };
        let bytes = serde_json::to_vec(&js).unwrap_or_default();
        send_http(&mut stream, "200 OK", "application/json; charset=utf-8", &bytes);
        return;
    }

    if method == "GET" && path == "/api/quiz/random" {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(20261202);
        let mut resp = serde_json::json!({"ok": false, "error": "quiz bank not found"});
        if let Ok(raw) = std::fs::read_to_string("data/knowledge_quiz_20000.jsonl") {
            let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
            if !lines.is_empty() {
                let pick = (seed as usize) % lines.len();
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(lines[pick]) {
                    resp = serde_json::json!({"ok": true, "bank_total": lines.len(), "item": v});
                }
            }
        }
        let bytes = serde_json::to_vec(&resp).unwrap_or_default();
        send_http(&mut stream, "200 OK", "application/json; charset=utf-8", &bytes);
        return;
    }

    if method == "POST" && path == "/api/model" {
        let Ok(req) = serde_json::from_slice::<SwitchModelReq>(&body) else {
            send_http(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"invalid json"}"#);
            return;
        };
        if req.file.contains("..")
            || req.file.contains('/')
            || req.file.contains('\\')
            || !(req.file.ends_with(".cxbf") || req.file.ends_with(".u2bf"))
        {
            send_http(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"invalid checkpoint name"}"#);
            return;
        }
        let resp = {
            let mut eng = state.lock().unwrap();
            // Drop old backend FIRST so GPU VRAM stays strictly ~1.1 GB during hot-switch!
            eng.backend = None;
            let target = eng.ckpt_dir.join(&req.file);
            match load_backend_for_serving(&target) {
                Ok(mut new_be) => {
                    let mut use_digit = false;
                    let mut wlt_ok = false;
                    let mut ptr_ok = false;
                    if let ActiveBackend::Legacy(ref mut new_model) = new_be {
                        use_digit = req.file.contains("v7");
                        if use_digit {
                            new_model.set_token_ban_mask(Some(&eng.digit_ban_mask));
                        } else {
                            new_model.set_token_ban_mask(None);
                        }
                        let wlt_path = target.with_extension("wlt");
                        wlt_ok = wlt_path.exists() && new_model.load_wlt_bf16(&wlt_path).is_ok();
                        let ptr_path = target.with_extension("ptr");
                        if ptr_path.exists() {
                            new_model.ptr_init(0x505452);
                            if new_model.load_ptr_f32(&ptr_path).is_ok() {
                                new_model.ptr_set_sym_mask(&eng.ptr_sym_mask);
                                new_model.ptr_set_strength(2.0);
                                ptr_ok = true;
                            }
                        }
                    }
                    eng.backend = Some(new_be);
                    eng.model_file = req.file.clone();
                    eng.single_digit_active = use_digit;
                    eng.wlt_active = wlt_ok;
                    eng.ptr_active = ptr_ok;
                    println!("[useful_web] Hot-switched checkpoint -> {}", req.file);
                    build_status_json(&eng)
                }
                Err(e) => serde_json::json!({"ok": false, "error": format!("load failed: {}", e)}),
            }
        };
        let bytes = serde_json::to_vec(&resp).unwrap_or_default();
        send_http(&mut stream, "200 OK", "application/json; charset=utf-8", &bytes);
        return;
    }

    if method == "POST" && path == "/api/chat/stream" {
        let Ok(req) = serde_json::from_slice::<ChatReq>(&body) else {
            send_http(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"invalid json"}"#);
            return;
        };
        let user_msg = req.message.trim().to_string();
        if user_msg.is_empty() {
            send_http(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"empty message"}"#);
            return;
        }

        let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
        if stream.write_all(sse_hdr.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        let mut eng = state.lock().unwrap();
        eng.req_counter += 1;
        let now_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xCAFE)
            ^ eng.req_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        // =====================================================================
        // PRIMARY ENGINE: UsefulAGI Plan (P14+P15) — UseQ-Cortex Ω v4!
        // Holographic Brain-CoT (<=100KB) + Multi-Canvas Relay (<=200K chars)
        // + HEFM Evidence Injection + CCOA + LPES Sandbox Self-Repair!
        // =====================================================================
        if matches!(eng.backend, Some(ActiveBackend::Cortex(_))) {
            let model_name = eng.model_file.clone();
            let _ = send_sse_event(
                &mut stream,
                &serde_json::json!({
                    "type": "meta",
                    "mode": "cortex",
                    "is_cortex": true,
                    "is_agi_plan": true,
                    "model": model_name,
                    "history_turns": req.history.len(),
                    "think_ceiling_bytes": AGI_MAX_THINK_BYTES,
                    "answer_ceiling_chars": AGI_MAX_ANSWER_CHARS,
                }),
            );

            let history_ctx = req
                .history
                .iter()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .map(|t| format!("{}: {}", t.role, t.content))
                .collect::<Vec<_>>()
                .join("\n");

            let Some(ActiveBackend::Cortex(mut cx_model)) = eng.backend.take() else { return };
            let reply = reason_and_answer_with_history(
                &mut cx_model,
                &mut eng.world_engine,
                &user_msg,
                &history_ctx,
                true,
                |ev| match ev {
                    AgiStreamEvent::HefmEvidence(he) => {
                        let _ = send_sse_event(
                            &mut stream,
                            &serde_json::json!({
                                "type": "hefm_evidence",
                                "entity": he.entity,
                                "source": he.source,
                                "absorb_ms": he.absorb_ms,
                                "preview": he.preview,
                                "from_web": he.from_web,
                            }),
                        );
                    }
                    AgiStreamEvent::ThinkCanvas(tr) => {
                        let _ = send_sse_event(
                            &mut stream,
                            &serde_json::json!({
                                "type": "think_canvas",
                                "phase": tr.phase,
                                "canvas_idx": tr.canvas_idx,
                                "op_name": tr.op_name,
                                "text": tr.text,
                                "ttc_ms": tr.ttc_ms,
                                "eq_tok_per_sec": tr.eq_tok_per_sec,
                                "energy_e0": tr.energy_e0,
                                "energy_e3": tr.energy_e3,
                                "want_continue": tr.want_continue,
                                "stop_reason": tr.stop_reason,
                            }),
                        );
                    }
                    AgiStreamEvent::LpesStatus(lp) => {
                        let _ = send_sse_event(
                            &mut stream,
                            &serde_json::json!({
                                "type": "lpes_verify",
                                "ran": lp.ran,
                                "language": lp.language,
                                "passed": lp.passed,
                                "repaired": lp.repaired,
                                "stdout_preview": lp.stdout_preview,
                                "error_preview": lp.error_preview,
                            }),
                        );
                    }
                    AgiStreamEvent::AgentTool(at) => {
                        let _ = send_sse_event(
                            &mut stream,
                            &serde_json::json!({
                                "type": "agent_tool",
                                "tool": at.tool,
                                "args": at.args,
                                "status": at.status,
                                "elapsed_ms": at.elapsed_ms,
                                "summary": at.summary,
                                "preview": at.preview,
                            }),
                        );
                    }
                    AgiStreamEvent::AnswerCanvas(tr) => {
                        let _ = send_sse_event(
                            &mut stream,
                            &serde_json::json!({
                                "type": "answer_canvas",
                                "canvas_idx": tr.canvas_idx,
                                "op_name": tr.op_name,
                                "text": tr.text,
                                "ttc_ms": tr.ttc_ms,
                                "kb_per_sec": tr.kb_per_sec,
                                "eq_tok_per_sec": tr.eq_tok_per_sec,
                                "energy_e0": tr.energy_e0,
                                "energy_e3": tr.energy_e3,
                                "want_continue": tr.want_continue,
                                "stop_reason": tr.stop_reason,
                            }),
                        );
                    }
                },
            );
            eng.backend = Some(ActiveBackend::Cortex(cx_model));

            let _ = send_sse_event(
                &mut stream,
                &serde_json::json!({
                    "type": "world_engine",
                    "route": reply.route,
                    "script_channel": reply.script_channel,
                    "script_label": reply.script_label,
                    "primary_op_name": reply.primary_op_name,
                    "complexity_tier": reply.complexity_tier,
                    "cortical_energy_e0": reply.cortical_energy_e0,
                    "cortical_energy_e3": reply.cortical_energy_e3,
                    "hefm_cards": reply.hefm_cards,
                    "hefm_total_ms": reply.hefm_total_ms,
                    "lpes": reply.lpes,
                    "source_cited": reply.source_cited,
                    "consolidated_new_node": reply.hefm_cards.iter().any(|c| c.from_web) || reply.agent_tools.iter().any(|t| t.tool.starts_with("web_") && t.status == "ok"),
                    "graph_total_nodes": reply.graph_total_nodes,
                    "thought_nodes": reply.thought_nodes,
                    "agent_tools": reply.agent_tools,
                    "garble_intercepted": reply.garble_intercepted,
                    "asymmetric_io_ratio": reply.asymmetric_io_ratio,
                }),
            );

            // Final authoritative full text sync (ensures repaired LPES code / script-pure text matches 100%)
            let _ = send_sse_event(
                &mut stream,
                &serde_json::json!({
                    "type": "cortex_frame",
                    "frame": 4,
                    "total_frames": 4,
                    "text": reply.final_text,
                    "think_text": reply.think_text,
                    "energy": (reply.cortical_energy_e3 * 100.0).round() / 100.0,
                }),
            );

            let _ = send_sse_event(
                &mut stream,
                &serde_json::json!({
                    "type": "done",
                    "is_cortex": true,
                    "is_agi_plan": true,
                    "ttc_ms": reply.avg_canvas_ttc_ms,
                    "total_gpu_ttc_ms": reply.total_gpu_ttc_ms,
                    "output_bytes": reply.final_text.len(),
                    "answer_chars": reply.answer_chars,
                    "answer_ceiling_chars": reply.answer_ceiling_chars,
                    "answer_canvases": reply.answer_canvases,
                    "think_bytes": reply.think_bytes,
                    "think_ceiling_bytes": reply.think_ceiling_bytes,
                    "think_canvases": reply.think_canvases,
                    "hefm_total_ms": reply.hefm_total_ms,
                    "primary_op_name": reply.primary_op_name,
                    "kb_per_sec": reply.avg_kb_per_sec,
                    "h_bits_per_sec": reply.avg_h_bits_per_sec,
                    "eq_tok_per_sec": reply.avg_eq_tok_per_sec,
                    "energies": [reply.cortical_energy_e0, reply.cortical_energy_e0, reply.cortical_energy_e3, reply.cortical_energy_e3],
                }),
            );
            return;
        }

        // =====================================================================
        // LEGACY BACKEND (.u2bf Useful-3.0 5.33B / 506M) — Kept 100% compatible!
        // =====================================================================
        let effective_mode = if req.mode == "auto" || req.mode == "cortex" {
            if eng.wlt_active { "wlt" } else if is_math_or_code_prompt(&user_msg) { "reason" } else { "qa" }
        } else if req.mode == "wlt" && !eng.wlt_active {
            "qa"
        } else {
            req.mode.as_str()
        };
        let is_reason_like = matches!(effective_mode, "reason" | "ponder" | "mcts");

        let prompt_str = if is_reason_like {
            if user_msg.starts_with("问题：") {
                if user_msg.contains("推理：") { user_msg.clone() } else { format!("{}\n推理：", user_msg) }
            } else {
                format!("问题：{}\n推理：", user_msg)
            }
        } else {
            let mut ctx = String::new();
            let start = req.history.len().saturating_sub(6);
            for turn in &req.history[start..] {
                let c = turn.content.trim();
                if c.is_empty() { continue; }
                if turn.role == "user" {
                    ctx.push_str("用户："); ctx.push_str(c); ctx.push('\n');
                } else if turn.role == "assistant" {
                    ctx.push_str("助手："); ctx.push_str(c); ctx.push('\n');
                }
            }
            if let Some((ref raw_u, ref code_snip)) = maybe_fetch_github_zero_disk(&user_msg) {
                ctx.push_str(&format!(
                    "用户：已免下载通过 GitHub 直读代码（{}）：\n```\n{}\n```\n请结合以上代码回答：{}\n助手：",
                    raw_u, code_snip, user_msg
                ));
            } else if !is_math_or_code_prompt(&user_msg) && !user_msg.contains("程序") && !user_msg.contains("代码") && user_msg.chars().count() >= 5 {
                if let Some(ev) = eng.world_tape.query_encyclopedia(&user_msg, 145) {
                    ctx.push_str(&format_world_tape_prompt(&user_msg, &ev));
                } else {
                    ctx.push_str("用户："); ctx.push_str(&user_msg); ctx.push_str("\n助手：");
                }
            } else {
                ctx.push_str("用户："); ctx.push_str(&user_msg); ctx.push_str("\n助手：");
            }
            ctx
        };

        let use_digit = eng.single_digit_active;
        let tok_clone = if use_digit { eng.tok_digit.clone() } else { eng.tok_std.clone() };
        let mut prompt_ids = tok_clone.encode(&prompt_str);
        if prompt_ids.len() > 440 {
            prompt_ids = tok_clone.encode(&format!("用户：{}\n助手：", user_msg));
        }
        let max_toks = req.max_tokens.clamp(24, 220);
        let temp = req.temperature.clamp(0.0, 1.2);
        let ban_opt: Option<Vec<u8>> = if use_digit && is_reason_like { Some(eng.digit_ban_mask.clone()) } else { None };
        let model_file_c = eng.model_file.clone();
        let wlt_active = eng.wlt_active;

        let _ = send_sse_event(
            &mut stream,
            &serde_json::json!({
                "type": "meta",
                "mode": effective_mode,
                "is_cortex": false,
                "model": model_file_c,
                "single_digit": use_digit,
                "wlt_active": wlt_active,
                "prompt_tokens": prompt_ids.len(),
                "history_turns": req.history.len(),
            }),
        );

        let Some(ActiveBackend::Legacy(ref mut model)) = eng.backend else { return };
        let t0 = Instant::now();

        if effective_mode == "mcts" {
            model.set_token_ban_mask(ban_opt.as_deref());
            let temps = [0.0f32, 0.18, 0.30, 0.42, 0.55, 0.68, 0.80, 0.92];
            let branches = model.generate_branch_mcts(&prompt_ids, 8, 2, max_toks.min(116), &temps, 16, 1.08, now_seed);
            let elapsed = t0.elapsed().as_secs_f64();
            let mut vote_counts: HashMap<String, usize> = HashMap::new();
            let mut branch_views: Vec<MctsBranchView> = Vec::with_capacity(8);
            let mut branch_texts: Vec<String> = Vec::with_capacity(8);
            let mut branch_scores: Vec<f32> = Vec::with_capacity(8);
            for (bi, bids) in branches.iter().enumerate() {
                let clean = clean_response_tail(&tok_clone.decode(bids), true);
                let ans = extract_final_answer(&clean).unwrap_or_default();
                let (ok_s, bad_s) = audit_cot_steps(&clean);
                if !ans.is_empty() { *vote_counts.entry(ans.clone()).or_insert(0) += 1; }
                branch_views.push(MctsBranchView {
                    id: bi + 1, temp: temps[bi],
                    answer: if ans.is_empty() { "—".into() } else { ans },
                    steps_ok: ok_s, steps_bad: bad_s,
                    preview: clean.chars().take(72).collect(),
                });
                branch_texts.push(clean);
            }
            for bi in 0..8 {
                let ans = &branch_views[bi].answer;
                let votes = if ans != "—" { vote_counts.get(ans).copied().unwrap_or(0) } else { 0 };
                let step_bonus = (branch_views[bi].steps_ok as f32) * 0.45 - (branch_views[bi].steps_bad as f32) * 1.10;
                branch_scores.push(votes as f32 * 2.0 + step_bonus + if bi == 0 { 0.15 } else { 0.0 });
            }
            let best_idx = (0..8).max_by(|&a, &b| branch_scores[a].partial_cmp(&branch_scores[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
            let best_ans = &branch_views[best_idx].answer;
            let best_votes = if best_ans != "—" { vote_counts.get(best_ans).copied().unwrap_or(1) } else { 0 };
            let total_toks: usize = branches.iter().map(|b| b.len()).sum();
            let _ = send_sse_event(&mut stream, &serde_json::json!({
                "type": "mcts", "winner_branch": best_idx + 1, "consensus_votes": best_votes,
                "consensus_answer": best_ans, "branches": branch_views,
            }));
            let _ = send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": branch_texts[best_idx]}));
            let _ = send_sse_event(&mut stream, &serde_json::json!({
                "type": "done", "tokens": total_toks,
                "elapsed_ms": (elapsed * 1000.0).round() as u64,
                "tok_per_sec": ((total_toks as f64 / elapsed.max(1e-4)) * 10.0).round() / 10.0,
            }));
        } else if effective_mode == "wlt" {
            let mut gen_ids: Vec<u16> = Vec::with_capacity(max_toks);
            let mut emitted_bytes = 0usize;
            let (_, bursts) = model.generate_wavefront_stream(
                &prompt_ids, max_toks, temp, 16, 1.12, Some(DOC_TOKEN), ban_opt.as_deref(), now_seed,
                |burst_slice| {
                    gen_ids.extend_from_slice(burst_slice);
                    let decoded = tok_clone.decode(&gen_ids);
                    if decoded.ends_with('\u{FFFD}') { return true; }
                    for stop in ["\n用户：", "用户：", "\n问题：", "问题：", "\n\n\n"] {
                        if let Some(pos) = decoded.find(stop) {
                            if pos > emitted_bytes {
                                let _ = send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": &decoded[emitted_bytes..pos]}));
                                emitted_bytes = pos;
                            }
                            return false;
                        }
                    }
                    let safe_end = if decoded.len() > 9 {
                        let mut cut = decoded.len() - 9;
                        while cut > emitted_bytes && !decoded.is_char_boundary(cut) { cut -= 1; }
                        cut
                    } else { emitted_bytes };
                    if safe_end > emitted_bytes {
                        let piece = &decoded[emitted_bytes..safe_end];
                        emitted_bytes = safe_end;
                        if !send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": piece})) { return false; }
                    }
                    true
                },
            );
            let final_dec = clean_response_tail(&tok_clone.decode(&gen_ids), false);
            if final_dec.len() > emitted_bytes && final_dec.is_char_boundary(emitted_bytes) {
                let tail = &final_dec[emitted_bytes..];
                if !tail.is_empty() { let _ = send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": tail})); }
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let avg_b = if bursts > 0 { ((gen_ids.len() as f64 / bursts as f64) * 100.0).round() / 100.0 } else { 1.0 };
            let _ = send_sse_event(&mut stream, &serde_json::json!({
                "type": "done", "tokens": gen_ids.len(), "elapsed_ms": (elapsed * 1000.0).round() as u64,
                "tok_per_sec": ((gen_ids.len() as f64 / elapsed.max(1e-4)) * 10.0).round() / 10.0,
                "wlt": {"bursts": bursts, "avg_burst": avg_b},
            }));
        } else {
            let mut rng = Rng::new(now_seed);
            let mut gen_ids: Vec<u16> = Vec::with_capacity(max_toks);
            let mut emitted_bytes = 0usize;
            model.generate_stream(&prompt_ids, max_toks, temp, 16, 1.12, ban_opt.as_deref(), &mut rng, |tok_id| {
                if tok_id == DOC_TOKEN { return false; }
                gen_ids.push(tok_id);
                let decoded = tok_clone.decode(&gen_ids);
                if decoded.ends_with('\u{FFFD}') { return true; }
                for stop in ["\n用户：", "用户：", "\n问题：", "问题：", "\n\n\n"] {
                    if let Some(pos) = decoded.find(stop) {
                        if pos > emitted_bytes {
                            let _ = send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": &decoded[emitted_bytes..pos]}));
                        }
                        return false;
                    }
                }
                let safe_end = if decoded.len() > 9 {
                    let mut cut = decoded.len() - 9;
                    while cut > emitted_bytes && !decoded.is_char_boundary(cut) { cut -= 1; }
                    cut
                } else { emitted_bytes };
                if safe_end > emitted_bytes {
                    let piece = &decoded[emitted_bytes..safe_end];
                    emitted_bytes = safe_end;
                    if !send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": piece})) { return false; }
                }
                true
            });
            let final_dec = clean_response_tail(&tok_clone.decode(&gen_ids), is_reason_like);
            if final_dec.len() > emitted_bytes && final_dec.is_char_boundary(emitted_bytes) {
                let tail = &final_dec[emitted_bytes..];
                if !tail.is_empty() { let _ = send_sse_event(&mut stream, &serde_json::json!({"type": "token", "text": tail})); }
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let _ = send_sse_event(&mut stream, &serde_json::json!({
                "type": "done", "tokens": gen_ids.len(), "elapsed_ms": (elapsed * 1000.0).round() as u64,
                "tok_per_sec": ((gen_ids.len() as f64 / elapsed.max(1e-4)) * 10.0).round() / 10.0,
            }));
        }
        return;
    }

    send_http(&mut stream, "404 Not Found", "text/plain", b"Not Found");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let port = arg(&args, "--port", "8080");
    let text_path = arg(&args, "--text", "data/zhwiki/zhwiki_100m.txt");
    let cache_dir = arg(&args, "--cache-dir", "data/zhwiki/bpe_cache");
    let ckpt_dir = PathBuf::from(arg(&args, "--ckpt-dir", "checkpoints"));
    let web_html_path = PathBuf::from(arg(&args, "--web", "useful_ai/web/index.html"));
    let requested_model = arg(&args, "--model", "");

    println!("=========================================================================");
    println!("  UsefulAI 0.1.0 Preview Studio — UseQ-Cortex Ω v2 + UseQ-WorldEngine");
    println!("=========================================================================");

    let bpe_direct = PathBuf::from(&cache_dir).join("bpe_16384.bin");
    let tok_std = if bpe_direct.exists() {
        BpeTokenizer::load(&bpe_direct).expect("load BPE tokenizer")
    } else {
        BinaryCorpus::load_or_build(&text_path, 16384, &cache_dir, 8_000_000)
            .expect("load BPE tokenizer")
            .tokenizer
    };
    let mut tok_digit = tok_std.clone();
    tok_digit.enable_single_digit_mode();
    let digit_ban_mask = tok_digit.merged_digit_ban_mask();
    let ptr_sym_mask = build_pointer_sym_mask(&tok_std);
    let world_tape = WorldTape::build(
        Path::new("data/zhwiki/zhwiki_100m.txt"),
        Path::new("data/useq_omega/web_knowledge.txt"),
        Path::new("data/github_top160/code_corpus.jsonl"),
    );
    let world_engine = WorldEngine::load(&ckpt_dir);

    let ckpts = list_checkpoints(&ckpt_dir, "");
    let chosen_file = if !requested_model.is_empty() && ckpt_dir.join(&requested_model).exists() {
        requested_model
    } else if let Some(first) = ckpts.first() {
        first.file.clone()
    } else {
        panic!("No .cxbf or .u2bf checkpoints found in {:?}", ckpt_dir);
    };

    let ckpt_path = ckpt_dir.join(&chosen_file);
    let mut backend = load_backend_for_serving(&ckpt_path).expect("load checkpoint for serving");
    let mut single_digit_active = false;
    let mut wlt_active = false;
    let mut ptr_active = false;

    if let ActiveBackend::Legacy(ref mut model) = backend {
        single_digit_active = chosen_file.contains("v7");
        if single_digit_active {
            model.set_token_ban_mask(Some(&digit_ban_mask));
        }
        let wlt_path = ckpt_path.with_extension("wlt");
        wlt_active = wlt_path.exists() && model.load_wlt_bf16(&wlt_path).is_ok();
        let ptr_path = ckpt_path.with_extension("ptr");
        if ptr_path.exists() {
            model.ptr_init(0x505452);
            if model.load_ptr_f32(&ptr_path).is_ok() {
                model.ptr_set_sym_mask(&ptr_sym_mask);
                model.ptr_set_strength(2.0);
                ptr_active = true;
            }
        }
    }

    match &backend {
        ActiveBackend::Cortex(cx) => {
            let mem = cx.mem_info();
            println!(
                "Loaded {} [UseQ-Cortex Ω v3 V1.1] | {:.2}B total ({:.1}M active) | L={} E={} | Engine VRAM={:.2} GB | WorldGraph={} nodes",
                chosen_file,
                mem.total_params as f64 / 1e9,
                mem.active_params as f64 / 1e6,
                cx.cfg.layers,
                cx.cfg.n_cols,
                mem.engine_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                world_engine.graph.len()
            );
        }
        ActiveBackend::Legacy(m) => {
            let mem = m.mem_info();
            println!(
                "Loaded {} [Legacy] | {:.2}M total | Engine VRAM={:.2} GB",
                chosen_file,
                mem.param_count as f64 / 1e6,
                mem.engine_alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
    }

    let engine = Arc::new(Mutex::new(ServerEngine {
        backend: Some(backend),
        model_file: chosen_file,
        ckpt_dir,
        tok_std,
        tok_digit,
        digit_ban_mask,
        ptr_sym_mask,
        single_digit_active,
        wlt_active,
        ptr_active,
        world_tape,
        world_engine,
        web_html_path,
        req_counter: 0,
    }));

    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).expect("bind HTTP port");
    println!("UsefulAI V1.1 Studio LIVE -> http://{}/", addr);

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&engine);
        std::thread::spawn(move || handle_client(stream, st));
    }
}
