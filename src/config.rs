//! Official Hugging Face `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` config parser.
//!
//! Matches `src/transformers/models/qwen4_moe/configuration_qwen4_moe.py` and the live
//! `config.json` published on Hugging Face.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            mrope_interleaved: true,
            mrope_section: default_mrope_section(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default)]
    pub quant_method: String,
    #[serde(default)]
    pub weight_per_tensor: bool,
    #[serde(default)]
    pub act_per_tensor: bool,
    #[serde(default)]
    pub activation_scheme: String,
    #[serde(default = "default_fp8_block")]
    pub weight_block_size: [usize; 2],
    #[serde(default)]
    pub modules_to_not_convert: Vec<String>,
    #[serde(default)]
    pub modules_to_convert: Vec<String>,
}

impl QuantizationConfig {
    pub fn is_fp8_block(&self) -> bool {
        self.quant_method.eq_ignore_ascii_case("fp8")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen4TextConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_num_attn_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,

    // Hybrid layer schedule: 30x linear_attention + 10x full_attention (or indexed_attention)
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,

    // Hyper-Connections (4-stream gated residual)
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,

    // Gated DeltaNet linear attention
    #[serde(default = "default_linear_conv")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_k_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_v_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,

    // QSA Sparse Indexer
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,

    // Sparse MoE
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_shared_inter")]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // Per-Layer N-gram Embeddings (PLE / Engram)
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_ngram_div")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,

    // Special tokens
    #[serde(default = "default_eos")]
    pub eos_token_id: EosTokenId,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn primary(&self) -> u32 {
        match self {
            EosTokenId::Single(v) => *v,
            EosTokenId::Multiple(vs) => vs.first().copied().unwrap_or(248044),
        }
    }

    pub fn contains(&self, tok: u32) -> bool {
        match self {
            EosTokenId::Single(v) => *v == tok,
            EosTokenId::Multiple(vs) => vs.contains(&tok),
        }
    }
}

impl Default for EosTokenId {
    fn default() -> Self {
        EosTokenId::Single(248044)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen4RootConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub text_config: Option<Qwen4TextConfig>,
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
    // Fallback if config.json is a flat text-only config
    #[serde(flatten)]
    pub flat_text: Option<Qwen4TextConfig>,
}

impl Qwen4RootConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed reading Qwen4 config at {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed parsing JSON config at {}", path.display()))?;
        Ok(cfg)
    }

    pub fn text(&self) -> Qwen4TextConfig {
        let mut t = self
            .text_config
            .clone()
            .or_else(|| self.flat_text.clone())
            .unwrap_or_else(Qwen4TextConfig::qwen4_35b_a3b_default);
        if t.layer_types.is_empty() {
            t.layer_types = (0..t.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % t.full_attention_interval.max(1) == 0 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect();
        }
        t
    }

    pub fn is_fp8(&self) -> bool {
        self.quantization_config
            .as_ref()
            .map(|q| q.is_fp8_block())
            .unwrap_or(false)
    }
}

impl Qwen4TextConfig {
    pub fn qwen4_35b_a3b_default() -> Self {
        let layer_types = (0..40)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention".to_string()
                } else {
                    "linear_attention".to_string()
                }
            })
            .collect();
        Self {
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248320,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            attention_bias: false,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 1_048_576,
            partial_rotary_factor: 0.25,
            rope_parameters: RopeParameters::default(),
            full_attention_interval: 4,
            layer_types,
            hc_count: 4,
            hc_lowrank: 256,
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            output_gate_type: "sigmoid".into(),
            hidden_act: "silu".into(),
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            norm_topk_prob: true,
            ple_layer_ids: vec![2],
            ple_embed_dim: Some(2048),
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            make_ngram_vocab_size_divisible_by: 512,
            split_ngram_parts: 128,
            seed: 1234,
            eos_token_id: EosTokenId::Single(248044),
            tie_word_embeddings: false,
        }
    }

    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|s| s == "linear_attention")
            .unwrap_or((layer_idx + 1) % self.full_attention_interval.max(1) != 0)
    }

    pub fn ple_embed_dim_resolved(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        ((self.head_dim as f64) * factor).round() as usize
    }

    pub fn ple_index_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let one_based = layer_idx + 1;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// Estimate exact static byte footprints for Tier 0 (VRAM), Tier 1 (RAM), and Tier 2 (NVMe).
    pub fn estimate_memory_budget(&self, is_fp8: bool) -> MemoryBudgetEstimate {
        let h = self.hidden_size as u64;
        let n_layers = self.num_hidden_layers as u64;
        let n_linear = (0..self.num_hidden_layers)
            .filter(|&i| self.is_linear_layer(i))
            .count() as u64;
        let n_full = n_layers - n_linear;

        // Dense hot core (always BF16 = 2 bytes/param in both official BF16 and official FP8)
        let hc_params = (2 * n_layers + 1)
            * ((self.hc_count as u64 * h * self.hc_lowrank as u64) * 2
                + self.hc_count as u64 * h * self.hc_count as u64
                + self.hc_count as u64 * h);
        let k_dim = (self.linear_num_key_heads * self.linear_key_head_dim) as u64;
        let v_dim = (self.linear_num_value_heads * self.linear_value_head_dim) as u64;
        let linear_params = n_linear
            * (h * (2 * k_dim + v_dim)
                + h * v_dim
                + v_dim * h
                + 2 * h * self.linear_num_value_heads as u64
                + (2 * k_dim + v_dim) * self.linear_conv_kernel_dim as u64);
        let q_dim = (self.num_attention_heads * self.head_dim) as u64;
        let kv_dim = (self.num_key_value_heads * self.head_dim) as u64;
        let idx_dim = ((self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim) as u64;
        let full_params = n_full * (h * (2 * q_dim + 2 * kv_dim + idx_dim) + q_dim * h);
        let shared_router_params = n_layers
            * (3 * h * self.shared_expert_intermediate_size as u64
                + h * self.num_experts as u64
                + h);
        let lm_head_params = (self.vocab_size as u64) * h;
        let ple_proj_params = (self.ple_layer_ids.len() as u64)
            * (self.ple_embed_dim_resolved() as u64 * (self.hc_count as u64 + 1) * h);

        let hot_core_bytes = (hc_params
            + linear_params
            + full_params
            + shared_router_params
            + lm_head_params
            + ple_proj_params)
            * 2;
        let embed_tokens_bytes = (self.vocab_size as u64) * h * 2;

        let expert_params = n_layers
            * (self.num_experts as u64)
            * 3
            * h
            * (self.moe_intermediate_size as u64);
        let experts_bytes = if is_fp8 {
            expert_params + (expert_params / (128 * 128)) * 4
        } else {
            expert_params * 2
        };

        let ngram_heads = ((self.ngram_size.saturating_sub(1)) * self.heads_per_ngram) as u64;
        let head_dim_ngram = if ngram_heads > 0 {
            (self.ple_embed_dim_resolved() as u64) / ngram_heads
        } else {
            0
        };
        let engram_params =
            (self.ple_layer_ids.len() as u64) * ngram_heads * (self.ngram_vocab_size_base as u64) * head_dim_ngram;
        let engram_bytes = if is_fp8 { engram_params } else { engram_params * 2 };

        let deltanet_state_bytes =
            n_linear * (self.linear_num_value_heads as u64) * (self.linear_key_head_dim as u64) * (self.linear_value_head_dim as u64) * 4;
        let kv_bytes_per_token = n_full * 2 * kv_dim * 2;

        MemoryBudgetEstimate {
            hot_core_bytes,
            embed_tokens_bytes,
            experts_bytes,
            engram_bytes,
            deltanet_state_bytes,
            kv_bytes_per_token,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryBudgetEstimate {
    pub hot_core_bytes: u64,
    pub embed_tokens_bytes: u64,
    pub experts_bytes: u64,
    pub engram_bytes: u64,
    pub deltanet_state_bytes: u64,
    pub kv_bytes_per_token: u64,
}

fn default_true() -> bool { true }
fn default_rope_type() -> String { "default".into() }
fn default_rope_theta() -> f64 { 10_000_000.0 }
fn default_partial_rotary() -> f64 { 0.25 }
fn default_mrope_section() -> Vec<usize> { vec![11, 11, 10] }
fn default_fp8_block() -> [usize; 2] { [128, 128] }
fn default_hidden_size() -> usize { 2048 }
fn default_num_layers() -> usize { 40 }
fn default_vocab_size() -> usize { 248320 }
fn default_num_attn_heads() -> usize { 16 }
fn default_num_kv_heads() -> usize { 2 }
fn default_head_dim() -> usize { 256 }
fn default_rms_eps() -> f64 { 1e-6 }
fn default_max_pos() -> usize { 1_048_576 }
fn default_full_attn_interval() -> usize { 4 }
fn default_hc_count() -> usize { 4 }
fn default_hc_lowrank() -> usize { 256 }
fn default_linear_conv() -> usize { 4 }
fn default_linear_k_heads() -> usize { 16 }
fn default_linear_v_heads() -> usize { 32 }
fn default_linear_head_dim() -> usize { 128 }
fn default_output_gate() -> String { "sigmoid".into() }
fn default_hidden_act() -> String { "silu".into() }
fn default_indexer_n_heads() -> usize { 4 }
fn default_indexer_kv_heads() -> usize { 1 }
fn default_indexer_head_dim() -> usize { 128 }
fn default_indexer_budget() -> usize { 2048 }
fn default_indexer_compress_ratio() -> usize { 4 }
fn default_num_experts() -> usize { 256 }
fn default_num_experts_per_tok() -> usize { 8 }
fn default_moe_inter() -> usize { 512 }
fn default_shared_inter() -> usize { 512 }
fn default_ple_conv() -> usize { 4 }
fn default_ngram_size() -> usize { 3 }
fn default_heads_per_ngram() -> usize { 8 }
fn default_ngram_vocab_base() -> usize { 10_000_000 }
fn default_ngram_div() -> usize { 512 }
fn default_split_ngram_parts() -> usize { 128 }
fn default_seed() -> u64 { 1234 }
fn default_eos() -> EosTokenId { EosTokenId::Single(248044) }
