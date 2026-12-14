//! Qwen4-HyperStream — Pure-Rust Local 3-Tier Heterogeneous Parallel Loader & Agent Server.
//!
//! Combines:
//! - Zero-copy `memmap2` 33-shard Safetensors engine for official `Qwen/Qwen4-35B-A3B` (BF16 105.85 GiB)
//!   and `Qwen/Qwen4-35B-A3B-FP8` (FP8 56.05 GiB) with 20.48B N-gram PLE/Engram NVMe lookup
//! - H2Q-MicroStream Three-Tier MoE Dispatcher (Tier 0 RTX 4070 Ti SUPER VRAM Hot Pool ||
//!   Tier 1 DDR5-5600 RAM AVX2/FMA 24-thread Rayon Pool || Tier 2 PCIe 4.0 NVMe Zero-Copy mmap)
//! - DAS-AGI / HyperSSM SU(2) Quaternion Eviction Memory + H2Q In-Place TTT Fast-Weight Adapter
//! - Dual-Backend local GGUF compatibility (run immediately on existing local Qwen/DeepSeek GGUFs)
//! - OpenAI-Compatible `/v1/chat/completions` (streaming SSE + native Tool Calling), `/v1/models`,
//!   `/v1/telemetry`, `/v1/ttt/*`, and Embedded Local Control UI

mod config;
mod fp8;
mod gguf_compat;
mod online_ttt;
mod ple_engram;
mod quat_memory;
mod qwen4_model;
mod safetensors_mmap;
mod tier_store;
mod tool_parser;

use anyhow::{bail, Context, Result};
use axum::extract::State;
use axum::http::Method;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use candle_core::Device;
use chrono::Utc;
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use tower_http::cors::CorsLayer;

use crate::config::{Qwen4RootConfig, Qwen4TextConfig};
use crate::gguf_compat::GgufCompatModel;
use crate::qwen4_model::{Qwen4HyperStreamModel, RuntimeLimits};
use crate::tier_store::DispatchMode;
use crate::tool_parser::{
    format_qwen4_native, format_qwen_chatml, parse_assistant_output, ChatMessage, ToolDefinition,
};

const UI_HTML: &str = include_str!("ui.html");

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliDispatchMode {
    Hybrid,
    GpuPrefer,
    CpuOffload,
}

impl From<CliDispatchMode> for DispatchMode {
    fn from(m: CliDispatchMode) -> Self {
        match m {
            CliDispatchMode::Hybrid => DispatchMode::HybridParallel,
            CliDispatchMode::GpuPrefer => DispatchMode::GpuPrefer,
            CliDispatchMode::CpuOffload => DispatchMode::CpuOffloadOnly,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "qwen4-hyperstream",
    about = "Pure-Rust Local 3-Tier Parallel Loader & OpenAI Tool-Calling Server for Qwen4-35B-A3B"
)]
struct Cli {
    /// Directory containing Hugging Face Qwen4-35B-A3B (BF16 or FP8) config.json + *.safetensors
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Fallback / compat local GGUF checkpoint (e.g. Qwen2.5-Coder-7B Q4_K_M) for immediate testing
    #[arg(long)]
    gguf: Option<PathBuf>,

    /// Path to Hugging Face tokenizer.json (defaults to <model-dir>/tokenizer.json or auto-detected)
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Bind address for OpenAI-compatible HTTP/SSE server + Web UI
    #[arg(long, default_value = "127.0.0.1:8789")]
    bind: String,

    /// Force CPU execution instead of CUDA GPU
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Tier 0 GPU VRAM budget reserved for hot MoE experts (MiB; ~7200 MiB safe default for 16GB RTX 4070 Ti SUPER)
    #[arg(long, default_value_t = 7200)]
    vram_expert_mb: u64,

    /// Explicit Tier 1 heap RAM cache for warm MoE experts (MiB; 0 = zero-copy OS mmap page cache, avoids double buffering!)
    #[arg(long, default_value_t = 0)]
    ram_expert_mb: u64,

    /// Default Qwen4 reasoning effort ("off", "low", "high", "xhigh")
    #[arg(long, default_value = "off")]
    reasoning_effort: String,

    /// MoE expert execution dispatch strategy
    #[arg(long, value_enum, default_value_t = CliDispatchMode::Hybrid)]
    dispatch: CliDispatchMode,

    /// Preload Tier 1 RAM expert pool in parallel at startup (eliminates first-token cold I/O)
    #[arg(long, default_value_t = false)]
    preload_ram: bool,

    /// Number of Rayon CPU worker threads for parallel cold MoE + DeltaNet execution (0 = all logical cores)
    #[arg(long, default_value_t = 0)]
    cpu_threads: usize,

    /// Rank of live In-Place TTT fast-weight adapter
    #[arg(long, default_value_t = 32)]
    ttt_rank: usize,

    /// Enable native 1,565-tensor `Qwen4-35B-A3B` `MTP` lossless speculative self-drafting
    #[arg(long, default_value_t = false)]
    enable_mtp: bool,

    /// Cumulative MoE router probability mass cutoff in (0.0, 1.0] (1.0 = exact Top-8; e.g. 0.90 prunes tiny cold tail stragglers)
    #[arg(long, default_value_t = 1.0)]
    router_mass_cutoff: f32,

    /// Path to 156Q Quantum Coalition Tier-0 VRAM pre-warming JSON profile (`qwen4_quantum_coalition_vram_profile.json`)
    #[arg(long)]
    quantum_coalition_profile: Option<PathBuf>,

    /// Path to 156Q `Quantum-TTT v2.0` Rank-64 Information-Density Adapter JSON (`qwen4_quantum_ttt_v2_adapter.json`)
    #[arg(long)]
    quantum_adapter: Option<PathBuf>,

    /// Optional comma-separated prompt token IDs for `--benchmark-steps` (defaults to 1..=8)
    #[arg(long)]
    benchmark_prompt_tokens: Option<String>,

    /// Use deterministic greedy (`temperature = 0.0`) decoding during `--benchmark-steps`
    #[arg(long, default_value_t = false)]
    benchmark_greedy: bool,

    /// Inspect exact 3-tier memory & bandwidth budget for Qwen4-35B-A3B (or a given --model-dir) and exit
    #[arg(long, default_value_t = false)]
    inspect_budget: bool,

    /// Run exact numerical parity forward pass on comma-separated token IDs and write JSON output, then exit
    #[arg(long)]
    parity_tokens: Option<String>,

    /// Output JSON path for --parity-tokens
    #[arg(long)]
    parity_out: Option<PathBuf>,

    /// Run N autoregressive decode steps to benchmark 3-tier parallel throughput & VRAM hit-rate, then exit
    #[arg(long)]
    benchmark_steps: Option<usize>,
}

enum EngineBackend {
    Qwen4(Qwen4HyperStreamModel),
    Gguf(GgufCompatModel),
}

impl EngineBackend {
    fn model_name(&self) -> &str {
        match self {
            Self::Qwen4(m) => &m.model_name,
            Self::Gguf(m) => &m.model_name,
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Qwen4(m) => m.reset_kv_and_state(),
            Self::Gguf(m) => m.reset_kv_and_state(),
        }
    }

    fn limits_mut(&mut self) -> &mut RuntimeLimits {
        match self {
            Self::Qwen4(m) => &mut m.limits,
            Self::Gguf(m) => &mut m.limits,
        }
    }

    fn forward_tokens(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        match self {
            Self::Qwen4(m) => m.forward_tokens(ids),
            Self::Gguf(m) => m.forward_tokens(ids),
        }
    }

    fn step_decode_auto(&mut self, committed_tok: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        match self {
            Self::Qwen4(m) => m.step_decode_auto(committed_tok),
            Self::Gguf(m) => {
                let (_, l) = m.forward_tokens(&[committed_tok])?;
                Ok((Vec::new(), l))
            }
        }
    }

    fn load_quantum_adapter_file(&mut self, path: &std::path::Path) -> Result<usize> {
        let loaded = crate::online_ttt::FastWeightAdapter::load_from_json_file(path)?;
        let active = loaded.active_vocab_count();
        match self {
            Self::Qwen4(m) => m.fast_adapter = loaded,
            Self::Gguf(m) => m.fast_adapter = loaded,
        }
        Ok(active)
    }

    fn sample_next_token(&self, logits: &[f32]) -> u32 {
        match self {
            Self::Qwen4(m) => m.sample_next_token(logits),
            Self::Gguf(m) => m.sample_next_token(logits),
        }
    }

    fn is_eos(&self, tok: u32) -> bool {
        match self {
            Self::Qwen4(m) => m.cfg.eos_token_id.contains(tok) || tok == 248044 || tok == 248046,
            Self::Gguf(_) => tok == 151645 || tok == 151643,
        }
    }

    fn rewrite_ttt(
        &mut self,
        samples: &[(Vec<f32>, Vec<f32>, u32)],
        lr: f32,
        steps: usize,
    ) -> crate::online_ttt::RewriteStats {
        match self {
            Self::Qwen4(m) => m.fast_adapter.rewrite_step(samples, lr, steps),
            Self::Gguf(m) => m.fast_adapter.rewrite_step(samples, lr, steps),
        }
    }

    fn snapshot_ttt(&mut self, note: String) -> String {
        match self {
            Self::Qwen4(m) => m.fast_adapter.snapshot(note),
            Self::Gguf(m) => m.fast_adapter.snapshot(note),
        }
    }

    fn rollback_ttt(&mut self, id: &str) -> bool {
        match self {
            Self::Qwen4(m) => m.fast_adapter.rollback(id),
            Self::Gguf(m) => m.fast_adapter.rollback(id),
        }
    }

    fn telemetry(&self, device_label: &str) -> Value {
        let mut v = match self {
            Self::Qwen4(m) => m.telemetry_json(),
            Self::Gguf(m) => m.telemetry_json(),
        };
        if let Some(obj) = v.as_object_mut() {
            obj.insert("device".into(), json!(device_label));
            obj.insert("cpu_rayon_threads".into(), json!(rayon::current_num_threads()));
        }
        v
    }
}

struct SharedState {
    engine: Mutex<EngineBackend>,
    tokenizer: Option<Tokenizer>,
    device_label: String,
    is_qwen4: bool,
    default_reasoning_effort: String,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    keep_session: Option<bool>,
}

#[derive(Deserialize)]
struct TttRewriteRequest {
    prompt: String,
    target_text: String,
    #[serde(default = "default_ttt_lr")]
    lr: f32,
    #[serde(default = "default_ttt_steps")]
    steps: usize,
}

#[derive(Deserialize)]
struct SnapshotReq {
    #[serde(default)]
    note: String,
}

#[derive(Deserialize)]
struct RollbackReq {
    id: String,
}

#[derive(Deserialize)]
struct LoadQuantumAdapterReq {
    path: String,
}

#[derive(Deserialize)]
struct QuantumCoalitionProfileJson {
    layer_experts: Vec<Vec<usize>>,
    #[serde(default)]
    mtp_prewarm_experts: Vec<usize>,
}

#[derive(Serialize)]
struct ParityDump {
    model_name: String,
    is_fp8: bool,
    device: String,
    input_ids: Vec<u32>,
    last_hidden: Vec<f32>,
    logits: Vec<f32>,
    argmax_token: u32,
    top5: Vec<(u32, f32)>,
    telemetry: Value,
}

fn default_ttt_lr() -> f32 {
    0.25
}
fn default_ttt_steps() -> usize {
    20
}

fn select_device(force_cpu: bool) -> (Device, String) {
    if !force_cpu {
        #[cfg(feature = "cuda")]
        {
            if let Ok(dev) = Device::new_cuda(0) {
                return (dev, "CUDA:0 (RTX 4070 Ti SUPER sm_89)".to_string());
            }
        }
    }
    (Device::Cpu, "CPU (AVX2/FMA + Rayon)".to_string())
}

fn auto_detect_tokenizer(cli: &Cli) -> Option<PathBuf> {
    if let Some(p) = &cli.tokenizer {
        if p.exists() {
            return Some(p.clone());
        }
    }
    if let Some(dir) = &cli.model_dir {
        for sub in ["tokenizer.json", "tokenizer-compat/tokenizer.json"] {
            let cand = dir.join(sub);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    let fallbacks = [
        r"d:\manhua\models\Qwen4-35B-A3B-FP8\tokenizer-compat\tokenizer.json",
        r"d:\manhua\models\Qwen4-35B-A3B\tokenizer-compat\tokenizer.json",
        r"d:\manhua\models\sages\coder_tokenizer.json",
        r"d:\manhua\models\sages\reasoner_tokenizer.json",
    ];
    for f in fallbacks {
        let pb = PathBuf::from(f);
        if pb.exists() {
            return Some(pb);
        }
    }
    None
}

fn print_budget_report(model_dir: Option<&PathBuf>) -> Result<()> {
    let (cfg, label) = if let Some(dir) = model_dir {
        let rc = Qwen4RootConfig::from_file(&dir.join("config.json"))?;
        (rc.text(), dir.display().to_string())
    } else {
        (
            Qwen4TextConfig::qwen4_35b_a3b_default(),
            "Qwen/Qwen4-35B-A3B (Official Spec)".to_string(),
        )
    };
    let bf16 = cfg.estimate_memory_budget(false);
    let fp8 = cfg.estimate_memory_budget(true);
    let gib = |b: u64| (b as f64) / (1024.0 * 1024.0 * 1024.0);
    let report = json!({
        "model": label,
        "layers": cfg.num_hidden_layers,
        "experts_per_layer": cfg.num_experts,
        "active_experts_per_tok": cfg.num_experts_per_tok,
        "hc_streams": cfg.hc_count,
        "ple_layer_ids": cfg.ple_layer_ids,
        "official_bf16_gib": {
            "tier0_hot_core_vram": gib(bf16.hot_core_bytes),
            "tier1_embed_tokens_ram": gib(bf16.embed_tokens_bytes),
            "routed_experts_total": gib(bf16.experts_bytes),
            "tier2_ple_engram_nvme_mmap": gib(bf16.engram_bytes),
            "deltanet_fixed_state_mib": (bf16.deltanet_state_bytes as f64) / (1024.0 * 1024.0),
            "qsa_kv_kib_per_token": (bf16.kv_bytes_per_token as f64) / 1024.0,
        },
        "official_fp8_gib": {
            "tier0_hot_core_vram_bf16": gib(fp8.hot_core_bytes),
            "tier1_embed_tokens_ram_bf16": gib(fp8.embed_tokens_bytes),
            "routed_experts_fp8_total": gib(fp8.experts_bytes),
            "tier2_ple_engram_fp8_nvme_mmap": gib(fp8.engram_bytes),
            "core_plus_all_experts_gib": gib(fp8.hot_core_bytes + fp8.embed_tokens_bytes + fp8.experts_bytes),
            "fits_in_16gb_vram_plus_32gb_ram_zero_disk_expert_io": (fp8.hot_core_bytes + fp8.embed_tokens_bytes + fp8.experts_bytes) < (38 * 1024 * 1024 * 1024u64),
        },
        "cpu_rayon_threads": rayon::current_num_threads(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

async fn ui_handler() -> Html<&'static str> {
    Html(UI_HTML)
}

async fn health_handler(State(st): State<Arc<SharedState>>) -> Json<Value> {
    let eng = st.engine.lock().await;
    Json(json!({
        "status": "ok",
        "model": eng.model_name(),
        "device": st.device_label,
        "timestamp": Utc::now().to_rfc3339(),
    }))
}

async fn telemetry_handler(State(st): State<Arc<SharedState>>) -> Json<Value> {
    let eng = st.engine.lock().await;
    Json(eng.telemetry(&st.device_label))
}

async fn models_handler(State(st): State<Arc<SharedState>>) -> Json<Value> {
    let eng = st.engine.lock().await;
    let id = eng.model_name().to_string();
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": id,
                "object": "model",
                "created": Utc::now().timestamp(),
                "owned_by": "qwen4-hyperstream-local"
            },
            {
                "id": "qwen4-hyperstream",
                "object": "model",
                "created": Utc::now().timestamp(),
                "owned_by": "qwen4-hyperstream-local"
            }
        ]
    }))
}

async fn reset_handler(State(st): State<Arc<SharedState>>) -> Json<Value> {
    let mut eng = st.engine.lock().await;
    eng.reset();
    Json(json!({ "ok": true, "message": "KV cache, DeltaNet state, PLE ring, and SU(2) quaternion memory reset." }))
}

async fn ttt_rewrite_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<TttRewriteRequest>,
) -> Json<Value> {
    let Some(tok) = &st.tokenizer else {
        return Json(json!({ "error": "tokenizer not loaded" }));
    };
    let Ok(p_enc) = tok.encode(req.prompt.as_str(), true) else {
        return Json(json!({ "error": "failed tokenizing prompt" }));
    };
    let Ok(t_enc) = tok.encode(req.target_text.as_str(), false) else {
        return Json(json!({ "error": "failed tokenizing target_text" }));
    };
    let p_ids = p_enc.get_ids();
    let t_ids = t_enc.get_ids();
    if p_ids.is_empty() || t_ids.is_empty() {
        return Json(json!({ "error": "empty prompt or target_text" }));
    }

    let t0 = Instant::now();
    let mut eng = st.engine.lock().await;
    eng.reset();
    let mut samples = Vec::new();
    let mut cur_ids = p_ids.to_vec();
    for &tgt in t_ids {
        match eng.forward_tokens(&cur_ids) {
            Ok((h, logits)) => {
                samples.push((h, logits, tgt));
                cur_ids = vec![tgt];
            }
            Err(e) => return Json(json!({ "error": format!("forward failed: {}", e) })),
        }
    }
    let stats = eng.rewrite_ttt(&samples, req.lr, req.steps);
    eng.reset();
    Json(json!({
        "ok": true,
        "duration_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "tokens_taught": t_ids.len(),
        "stats": stats,
    }))
}

async fn ttt_snapshot_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<SnapshotReq>,
) -> Json<Value> {
    let mut eng = st.engine.lock().await;
    let id = eng.snapshot_ttt(req.note);
    Json(json!({ "ok": true, "snapshot_id": id }))
}

async fn ttt_rollback_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<RollbackReq>,
) -> Json<Value> {
    let mut eng = st.engine.lock().await;
    let ok = eng.rollback_ttt(&req.id);
    Json(json!({ "ok": ok, "snapshot_id": req.id }))
}

async fn ttt_load_quantum_adapter_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<LoadQuantumAdapterReq>,
) -> Json<Value> {
    let mut eng = st.engine.lock().await;
    match eng.load_quantum_adapter_file(std::path::Path::new(&req.path)) {
        Ok(active) => Json(json!({ "ok": true, "active_vocab_entries": active, "path": req.path })),
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn chat_completions_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> impl IntoResponse {
    let Some(tok) = &st.tokenizer else {
        return Json(json!({ "error": "tokenizer.json not loaded; start server with --tokenizer" }))
            .into_response();
    };
    let effort = req
        .reasoning_effort
        .as_deref()
        .unwrap_or(&st.default_reasoning_effort);
    let prompt_str = if st.is_qwen4 {
        format_qwen4_native(&req.messages, req.tools.as_deref(), effort)
    } else {
        format_qwen_chatml(&req.messages, req.tools.as_deref())
    };
    let Ok(encoding) = tok.encode(prompt_str.as_str(), true) else {
        return Json(json!({ "error": "tokenization failed" })).into_response();
    };
    let prompt_ids = encoding.get_ids().to_vec();
    if prompt_ids.is_empty() {
        return Json(json!({ "error": "empty prompt" })).into_response();
    }

    let max_new = req.max_tokens.unwrap_or(512).min(16384);
    let temp = req.temperature.unwrap_or(0.35);
    let top_p = req.top_p.unwrap_or(0.9);
    let stream_mode = req.stream.unwrap_or(false);
    let stop_seqs = req.stop.unwrap_or_default();
    let req_model = req.model.unwrap_or_else(|| "qwen4-hyperstream".to_string());
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let keep_session = req.keep_session.unwrap_or(false);

    if stream_mode {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let st_clone = st.clone();
        let tok_clone = tok.clone();
        let is_qwen4 = st.is_qwen4;
        tokio::task::spawn_blocking(move || {
            let mut eng = st_clone.engine.blocking_lock();
            if !keep_session {
                eng.reset();
            }
            eng.limits_mut().temperature = temp;
            eng.limits_mut().top_p = top_p;

            let created = Utc::now().timestamp();
            let id = format!("chatcmpl-q4-{}", created);

            let mut cur_logits = match eng.forward_tokens(&prompt_ids) {
                Ok((_, l)) => l,
                Err(e) => {
                    let _ = tx.send(Ok(Event::default().data(json!({"error": e.to_string()}).to_string())));
                    return;
                }
            };
            let mut gen_ids: Vec<u32> = Vec::new();
            let mut prev_text = String::new();
            let mut emitted_len: usize = 0;
            let mut in_tool_call = false;

            while gen_ids.len() < max_new {
                let next_tok = eng.sample_next_token(&cur_logits);
                if eng.is_eos(next_tok) {
                    break;
                }
                gen_ids.push(next_tok);
                let (bonus_toks, next_logits) = match eng.step_decode_auto(next_tok) {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                for b_tok in bonus_toks {
                    if gen_ids.len() >= max_new || eng.is_eos(b_tok) {
                        break;
                    }
                    gen_ids.push(b_tok);
                }
                cur_logits = next_logits;

                let full_text = tok_clone.decode(&gen_ids, !is_qwen4).unwrap_or_default();
                let clean_full = full_text
                    .replace("<|im_end|>", "")
                    .replace("<|endoftext|>", "");
                if has_tools && clean_full.contains("<tool_call>") {
                    in_tool_call = true;
                }
                let safe_end = clean_full.trim_end_matches('\u{FFFD}').len();
                let delta = if !in_tool_call
                    && safe_end > emitted_len
                    && clean_full.is_char_boundary(emitted_len)
                {
                    let slice = clean_full[emitted_len..safe_end].to_string();
                    emitted_len = safe_end;
                    slice
                } else {
                    String::new()
                };
                prev_text = clean_full;

                if !delta.is_empty() {
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": delta },
                            "finish_reason": null
                        }]
                    });
                    if tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                        break;
                    }
                }
                if has_tools && prev_text.contains("</tool_call>") {
                    break;
                }
                if stop_seqs.iter().any(|s| !s.is_empty() && prev_text.ends_with(s)) {
                    break;
                }
            }
            let parsed = parse_assistant_output(&prev_text, has_tools);
            let finish_reason = if !parsed.tool_calls.is_empty() {
                let tc_deltas: Vec<Value> = parsed
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        json!({
                            "index": idx,
                            "id": tc.id,
                            "type": tc.kind,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        })
                    })
                    .collect();
                let tc_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "delta": { "tool_calls": tc_deltas },
                        "finish_reason": null
                    }]
                });
                let _ = tx.send(Ok(Event::default().data(tc_chunk.to_string())));
                "tool_calls"
            } else {
                "stop"
            };
            let done_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req_model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
            });
            let _ = tx.send(Ok(Event::default().data(done_chunk.to_string())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
        });
        let stream = UnboundedReceiverStream::new(rx).map(|item| item);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming OpenAI Chat Completion (supports full native `tool_calls`!)
    let t0 = Instant::now();
    let mut eng = st.engine.lock().await;
    if !keep_session {
        eng.reset();
    }
    eng.limits_mut().temperature = temp;
    eng.limits_mut().top_p = top_p;

    let mut cur_logits = match eng.forward_tokens(&prompt_ids) {
        Ok((_, l)) => l,
        Err(e) => return Json(json!({ "error": format!("prefill error: {}", e) })).into_response(),
    };
    let mut gen_ids: Vec<u32> = Vec::new();
    let mut gen_text = String::new();

    while gen_ids.len() < max_new {
        let next_tok = eng.sample_next_token(&cur_logits);
        if eng.is_eos(next_tok) {
            break;
        }
        gen_ids.push(next_tok);
        gen_text = tok.decode(&gen_ids, !st.is_qwen4).unwrap_or_default();
        if gen_text.contains("<|im_end|>") {
            gen_text = gen_text.replace("<|im_end|>", "");
            break;
        }
        if has_tools && gen_text.contains("</tool_call>") {
            break;
        }
        if stop_seqs.iter().any(|s| !s.is_empty() && gen_text.contains(s)) {
            for s in &stop_seqs {
                if !s.is_empty() {
                    if let Some(pos) = gen_text.find(s) {
                        gen_text.truncate(pos);
                    }
                }
            }
            break;
        }
        match eng.step_decode_auto(next_tok) {
            Ok((bonus_toks, l)) => {
                for b_tok in bonus_toks {
                    if gen_ids.len() >= max_new || eng.is_eos(b_tok) {
                        break;
                    }
                    gen_ids.push(b_tok);
                }
                gen_text = tok.decode(&gen_ids, !st.is_qwen4).unwrap_or_default();
                if gen_text.contains("<|im_end|>") {
                    gen_text = gen_text.replace("<|im_end|>", "");
                    break;
                }
                cur_logits = l;
            }
            Err(e) => {
                return Json(json!({ "error": format!("decode error: {}", e) })).into_response();
            }
        }
    }

    let parsed = parse_assistant_output(&gen_text, has_tools);
    let finish_reason = if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else {
        "stop"
    };
    let mut msg = json!({
        "role": "assistant",
        "content": if parsed.visible_content.is_empty() && !parsed.tool_calls.is_empty() {
            Value::Null
        } else {
            json!(parsed.visible_content)
        },
    });
    if let Some(rc) = parsed.reasoning_content {
        msg.as_object_mut()
            .unwrap()
            .insert("reasoning_content".into(), json!(rc));
    }
    if !parsed.tool_calls.is_empty() {
        msg.as_object_mut()
            .unwrap()
            .insert("tool_calls".into(), json!(parsed.tool_calls));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Json(json!({
        "id": format!("chatcmpl-q4-{}", Utc::now().timestamp_millis()),
        "object": "chat.completion",
        "created": Utc::now().timestamp(),
        "model": req_model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": gen_ids.len(),
            "total_tokens": prompt_ids.len() + gen_ids.len(),
            "elapsed_ms": elapsed_ms,
            "decode_tok_s": if elapsed_ms > 0.0 { (gen_ids.len() as f64) * 1000.0 / elapsed_ms } else { 0.0 }
        }
    }))
    .into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.cpu_threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cli.cpu_threads)
            .build_global();
    }

    if cli.inspect_budget {
        return print_budget_report(cli.model_dir.as_ref());
    }

    let (device, device_label) = select_device(cli.cpu);
    println!(
        "[qwen4-hyperstream] Device={} | Rayon CPU threads={}",
        device_label,
        rayon::current_num_threads()
    );

    let mut engine = if let Some(model_dir) = &cli.model_dir {
        let m = Qwen4HyperStreamModel::load(
            model_dir,
            device,
            cli.vram_expert_mb,
            cli.ram_expert_mb,
            cli.dispatch.into(),
            cli.preload_ram,
            cli.ttt_rank,
        )?;
        EngineBackend::Qwen4(m)
    } else if let Some(gguf_path) = &cli.gguf {
        let m = GgufCompatModel::load(gguf_path, device, cli.ttt_rank)?;
        EngineBackend::Gguf(m)
    } else {
        // Auto-detect local Qwen4 model dir or fallback local GGUF
        let qwen4_cands = [
            r"d:\manhua\models\Qwen4-35B-A3B-FP8",
            r"d:\manhua\models\Qwen4-35B-A3B",
        ];
        let mut found_dir: Option<PathBuf> = None;
        for c in qwen4_cands {
            let pb = PathBuf::from(c);
            if pb.join("config.json").exists() {
                found_dir = Some(pb);
                break;
            }
        }
        if let Some(dir) = found_dir {
            let m = Qwen4HyperStreamModel::load(
                &dir,
                device,
                cli.vram_expert_mb,
                cli.ram_expert_mb,
                cli.dispatch.into(),
                cli.preload_ram,
                cli.ttt_rank,
            )?;
            EngineBackend::Qwen4(m)
        } else {
            let gguf_default = PathBuf::from(r"d:\manhua\models\sages\qwen2.5-coder-7b-instruct-q4_k_m.gguf");
            if gguf_default.exists() {
                println!(
                    "[qwen4-hyperstream] No local Qwen4 Safetensors dir found yet; mounting local GGUF compat '{}' (use --model-dir once Qwen4 weights are downloaded).",
                    gguf_default.display()
                );
                let m = GgufCompatModel::load(&gguf_default, device, cli.ttt_rank)?;
                EngineBackend::Gguf(m)
            } else {
                bail!("Please provide --model-dir <Qwen4 safetensors dir> or --gguf <path.gguf> (or run --inspect-budget)");
            }
        }
    };

    // Configure Quantum Coalition Tier-0 VRAM Pre-Warming, Quantum-TTT v2.0 Adapter, Router Mass Cutoff & MTP Speculative!
    engine.limits_mut().enable_mtp_speculative = cli.enable_mtp;
    engine.limits_mut().router_mass_cutoff = cli.router_mass_cutoff.clamp(0.2, 1.0);

    if let Some(prof_path) = &cli.quantum_coalition_profile {
        if let EngineBackend::Qwen4(m) = &engine {
            let t_pw = Instant::now();
            let raw = fs::read_to_string(prof_path)
                .with_context(|| format!("failed reading quantum coalition profile '{}'", prof_path.display()))?;
            let prof: QuantumCoalitionProfileJson = serde_json::from_str(&raw)?;
            let warmed = m
                .expert_store
                .prewarm_quantum_coalition(&prof.layer_experts, &prof.mtp_prewarm_experts)?;
            println!(
                "[qwen4-hyperstream] Pre-warmed {} Quantum Coalition experts into Tier-0 GPU VRAM in {:.2}s",
                warmed,
                t_pw.elapsed().as_secs_f64()
            );
        }
    }

    if let Some(ad_path) = &cli.quantum_adapter {
        let active = engine.load_quantum_adapter_file(ad_path)?;
        println!(
            "[qwen4-hyperstream] Loaded Quantum-TTT v2.0 Information-Density Adapter '{}' ({} active vocab entries)",
            ad_path.display(),
            active
        );
    }

    // Mode 1: Exact Numerical Parity Verification dump
    if let Some(toks_str) = &cli.parity_tokens {
        let ids: Vec<u32> = toks_str
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("invalid --parity-tokens list")?;
        engine.reset();
        let (last_h, logits) = engine.forward_tokens(&ids)?;
        let mut ranked: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let argmax = ranked.first().map(|&(i, _)| i).unwrap_or(0);
        let top5 = ranked.into_iter().take(5).collect();
        let is_fp8 = matches!(&engine, EngineBackend::Qwen4(m) if m.is_fp8);
        let dump = ParityDump {
            model_name: engine.model_name().to_string(),
            is_fp8,
            device: device_label.clone(),
            input_ids: ids,
            last_hidden: last_h,
            logits,
            argmax_token: argmax,
            top5,
            telemetry: engine.telemetry(&device_label),
        };
        let serialized = serde_json::to_string_pretty(&dump)?;
        if let Some(out_path) = &cli.parity_out {
            fs::write(out_path, &serialized)?;
            println!("[parity] Wrote parity dump to {}", out_path.display());
        } else {
            println!("{}", serialized);
        }
        return Ok(());
    }

    // Mode 2: 3-Tier Parallel Stress Benchmark
    if let Some(steps) = cli.benchmark_steps {
        engine.reset();
        if cli.benchmark_greedy {
            engine.limits_mut().temperature = 0.0;
            engine.limits_mut().top_p = 1.0;
        }
        let prompt: Vec<u32> = if let Some(pt_str) = &cli.benchmark_prompt_tokens {
            pt_str
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("invalid --benchmark-prompt-tokens")?
        } else {
            vec![1u32, 2, 3, 4, 5, 6, 7, 8]
        };
        let t_prefill = Instant::now();
        let (_, mut logits) = engine.forward_tokens(&prompt)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut generated = Vec::with_capacity(steps + 2);
        let mut model_passes = 0usize;
        while generated.len() < steps {
            let tok = engine.sample_next_token(&logits);
            generated.push(tok);
            if generated.len() >= steps {
                break;
            }
            let (bonus, next_l) = engine.step_decode_auto(tok)?;
            model_passes += 1;
            for b in bonus {
                if generated.len() < steps {
                    generated.push(b);
                }
            }
            logits = next_l;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let actual_gen = generated.len();
        let report = json!({
            "prefill_tokens": prompt.len(),
            "prefill_ms": prefill_ms,
            "decode_steps": actual_gen,
            "model_forward_passes": model_passes,
            "decode_ms": decode_ms,
            "decode_tok_s": (actual_gen as f64) * 1000.0 / decode_ms.max(1e-6),
            "generated_ids": generated,
            "telemetry": engine.telemetry(&device_label),
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    // Mode 3: Live OpenAI Tool-Calling HTTP/SSE Server + Web UI
    let is_qwen4 = matches!(&engine, EngineBackend::Qwen4(_));
    let tokenizer = auto_detect_tokenizer(&cli).and_then(|p| {
        println!("[qwen4-hyperstream] Loaded tokenizer '{}'", p.display());
        Tokenizer::from_file(&p).ok()
    });
    let state = Arc::new(SharedState {
        engine: Mutex::new(engine),
        tokenizer,
        device_label,
        is_qwen4,
        default_reasoning_effort: cli.reasoning_effort.clone(),
    });

    let app = Router::new()
        .route("/", get(ui_handler))
        .route("/health", get(health_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/reset", post(reset_handler))
        .route("/v1/ttt/rewrite", post(ttt_rewrite_handler))
        .route("/v1/ttt/snapshot", post(ttt_snapshot_handler))
        .route("/v1/ttt/rollback", post(ttt_rollback_handler))
        .route("/v1/ttt/load_quantum_adapter", post(ttt_load_quantum_adapter_handler))
        .layer(
            CorsLayer::new()
                .allow_origin(tower_http::cors::Any)
                .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
                .allow_headers(tower_http::cors::Any),
        )
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cli.bind)
        .await
        .with_context(|| format!("failed binding {}", cli.bind))?;
    println!(
        "[qwen4-hyperstream] Listening on http://{} (OpenAI API + Tool Calling + Live UI)",
        cli.bind
    );
    axum::serve(listener, app).await?;
    Ok(())
}
