//! Local Quantized GGUF Dual-Backend (adapted from `DAS-AGI/rust_live_llm/src/qwen_dynamic.rs`).
//!
//! Enables immediate live local inference & full Agent tool-calling verification on the user's
//! already-downloaded local GGUF checkpoints (`Qwen2.5-Coder-7B-Instruct` / `DeepSeek-R1-Qwen-7B`)
//! on RTX 4070 Ti SUPER CUDA while sharing the exact same `QuaternionEvictionMemory`,
//! `FastWeightAdapter` (In-Place TTT), and OpenAI Tool-Calling Server as the full `Qwen4-35B-A3B`
//! tiered engine!

use anyhow::{bail, Context, Result};
use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module};
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use crate::online_ttt::FastWeightAdapter;
use crate::qwen4_model::{sample_top_p, RuntimeLimits};
use crate::quat_memory::QuaternionEvictionMemory;

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?;
        normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .to_dtype(dtype)
    }
}

struct QLinear {
    inner: QMatMul,
    bias: Option<Tensor>,
}

impl QLinear {
    fn from_qtensor(q: QTensor, bias: Option<Tensor>) -> candle_core::Result<Self> {
        Ok(Self {
            inner: QMatMul::from_qtensor(q)?,
            bias,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.inner.forward(x)?;
        if let Some(b) = &self.bias {
            y.broadcast_add(b)
        } else {
            Ok(y)
        }
    }
}

struct GgufLayer {
    attn_norm: RmsNorm,
    wq: QLinear,
    wk: QLinear,
    wv: QLinear,
    wo: QLinear,
    ffn_norm: RmsNorm,
    w_gate: QLinear,
    w_up: QLinear,
    w_down: QLinear,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl GgufLayer {
    fn clear_cache(&mut self) {
        self.kv_cache = None;
    }

    fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let (_b, _h, t, d) = x.dims4()?;
        let half = d / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let cos = cos.narrow(0, 0, t)?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = sin.narrow(0, 0, t)?.unsqueeze(0)?.unsqueeze(0)?;
        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&r1, &r2], 3)
    }

    fn repeat_kv(x: &Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
        if n_rep == 1 {
            return Ok(x.clone());
        }
        let (b, n_kv, t, d) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, n_kv, n_rep, t, d))?
            .reshape((b, n_kv * n_rep, t, d))
    }

    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        sink: usize,
        window: usize,
    ) -> candle_core::Result<(Tensor, usize)> {
        let (b, t, c) = x.dims3()?;
        let h = self.attn_norm.forward(x)?;

        let q = self
            .wq
            .forward(&h)?
            .reshape((b, t, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .wk
            .forward(&h)?
            .reshape((b, t, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .wv
            .forward(&h)?
            .reshape((b, t, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = Self::apply_rope(&q, cos, sin)?;
        let k = Self::apply_rope(&k, cos, sin)?;

        let (k, v) = match self.kv_cache.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        let len = k.dim(2)?;
        let cap = sink + window;
        let (k_act, v_act, evicted) = if len > cap {
            let ev = len - cap;
            let ks = k.narrow(2, 0, sink)?;
            let vs = v.narrow(2, 0, sink)?;
            let kw = k.narrow(2, len - window, window)?;
            let vw = v.narrow(2, len - window, window)?;
            (Tensor::cat(&[&ks, &kw], 2)?, Tensor::cat(&[&vs, &vw], 2)?, ev)
        } else {
            (k, v, 0)
        };
        self.kv_cache = Some((k_act, v_act));
        let (k_ref, v_ref) = self.kv_cache.as_ref().unwrap();

        let n_rep = self.n_head / self.n_kv_head;
        let k_rep = Self::repeat_kv(k_ref, n_rep)?;
        let v_rep = Self::repeat_kv(v_ref, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k_rep.transpose(2, 3)?)? * scale)?;
        if let Some(m) = mask {
            att = att.broadcast_add(m)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&att)?;
        let out = probs
            .matmul(&v_rep)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, c))?;
        let x = (x + self.wo.forward(&out)?)?;

        let h2 = self.ffn_norm.forward(&x)?;
        let gate = candle_nn::ops::silu(&self.w_gate.forward(&h2)?)?;
        let up = self.w_up.forward(&h2)?;
        let x = (x + self.w_down.forward(&(gate * up)?)?)?;
        Ok((x, evicted))
    }
}

pub struct GgufCompatModel {
    pub model_name: String,
    pub device: Device,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    tok_emb: Embedding,
    layers: Vec<GgufLayer>,
    norm: RmsNorm,
    lm_head: QLinear,
    cos_cache: Tensor,
    sin_cache: Tensor,
    max_rope_len: usize,
    pub logical_pos: usize,
    pub total_evicted_tokens: u64,
    pub quat_mem: QuaternionEvictionMemory,
    pub fast_adapter: FastWeightAdapter,
    pub limits: RuntimeLimits,
    eviction_hidden_ring: Vec<Vec<f32>>,
    pub total_tokens_generated: u64,
    pub total_decode_ms: f64,
}

impl GgufCompatModel {
    pub fn load(gguf_path: &Path, device: Device, ttt_rank: usize) -> Result<Self> {
        let t0 = Instant::now();
        let mut file = File::open(gguf_path)
            .with_context(|| format!("failed opening GGUF at {}", gguf_path.display()))?;
        let content = gguf_file::Content::read(&mut file)?;
        let md = &content.metadata;

        let arch = md
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.as_str())
            .unwrap_or("qwen2");
        let get_usize = |key: &str, def: usize| -> usize {
            md.get(&format!("{}.{}", arch, key))
                .and_then(|v| v.to_u32().ok().map(|x| x as usize).or_else(|| v.to_u64().ok().map(|x| x as usize)))
                .unwrap_or(def)
        };
        let get_f64 = |key: &str, def: f64| -> f64 {
            md.get(&format!("{}.{}", arch, key))
                .and_then(|v| v.to_f32().ok().map(|x| x as f64).or_else(|| v.to_f64().ok()))
                .unwrap_or(def)
        };

        let hidden_dim = get_usize("embedding_length", 3584);
        let num_layers = get_usize("block_count", 28);
        let n_head = get_usize("attention.head_count", 28);
        let n_kv_head = get_usize("attention.head_count_kv", 4);
        let head_dim = hidden_dim / n_head;
        let eps = get_f64("attention.layer_norm_rms_epsilon", 1e-6);
        let rope_theta = get_f64("rope.freq_base", 1_000_000.0);

        let tok_w = content
            .tensor(&mut file, "token_embd.weight", &device)?
            .dequantize(&device)?;
        let vocab_size = tok_w.dim(0)?;
        let tok_emb = Embedding::new(tok_w, hidden_dim);

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("blk.{}", l);
            let load_bias = |name: &str, f: &mut File| -> Option<Tensor> {
                content
                    .tensor(f, name, &device)
                    .ok()
                    .and_then(|q| q.dequantize(&device).ok())
            };
            let attn_norm = RmsNorm {
                weight: content
                    .tensor(&mut file, &format!("{}.attn_norm.weight", p), &device)?
                    .dequantize(&device)?,
                eps,
            };
            let wq = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.attn_q.weight", p), &device)?,
                load_bias(&format!("{}.attn_q.bias", p), &mut file),
            )?;
            let wk = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.attn_k.weight", p), &device)?,
                load_bias(&format!("{}.attn_k.bias", p), &mut file),
            )?;
            let wv = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.attn_v.weight", p), &device)?,
                load_bias(&format!("{}.attn_v.bias", p), &mut file),
            )?;
            let wo = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.attn_output.weight", p), &device)?,
                None,
            )?;
            let ffn_norm = RmsNorm {
                weight: content
                    .tensor(&mut file, &format!("{}.ffn_norm.weight", p), &device)?
                    .dequantize(&device)?,
                eps,
            };
            let w_gate = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.ffn_gate.weight", p), &device)?,
                None,
            )?;
            let w_up = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.ffn_up.weight", p), &device)?,
                None,
            )?;
            let w_down = QLinear::from_qtensor(
                content.tensor(&mut file, &format!("{}.ffn_down.weight", p), &device)?,
                None,
            )?;
            layers.push(GgufLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
                n_head,
                n_kv_head,
                head_dim,
                kv_cache: None,
            });
        }

        let norm = RmsNorm {
            weight: content
                .tensor(&mut file, "output_norm.weight", &device)?
                .dequantize(&device)?,
            eps,
        };
        let lm_head_q = match content.tensor(&mut file, "output.weight", &device) {
            Ok(q) => q,
            Err(_) => content.tensor(&mut file, "token_embd.weight", &device)?,
        };
        let lm_head = QLinear::from_qtensor(lm_head_q, None)?;

        let max_rope_len = 32768usize;
        let (cos_cache, sin_cache) = build_rope_tables(max_rope_len, head_dim, rope_theta, &device)?;

        let model_name = gguf_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "local-gguf".into());
        println!(
            "[qwen4-hyperstream] Loaded GGUF compat '{}' ({}L, H={}, V={}) in {:.2}s",
            model_name,
            num_layers,
            hidden_dim,
            vocab_size,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            model_name,
            device,
            quat_mem: QuaternionEvictionMemory::new(32, hidden_dim),
            fast_adapter: FastWeightAdapter::new(hidden_dim, ttt_rank),
            hidden_dim,
            vocab_size,
            num_layers,
            head_dim,
            rope_theta,
            tok_emb,
            layers,
            norm,
            lm_head,
            cos_cache,
            sin_cache,
            max_rope_len,
            logical_pos: 0,
            total_evicted_tokens: 0,
            limits: RuntimeLimits {
                kv_window_tokens: 4096,
                ..RuntimeLimits::default()
            },
            eviction_hidden_ring: Vec::new(),
            total_tokens_generated: 0,
            total_decode_ms: 0.0,
        })
    }

    pub fn reset_kv_and_state(&mut self) {
        for l in &mut self.layers {
            l.clear_cache();
        }
        self.logical_pos = 0;
        self.total_evicted_tokens = 0;
        self.eviction_hidden_ring.clear();
        self.quat_mem.reset();
    }

    pub fn forward_tokens(&mut self, input_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let t0 = Instant::now();
        let seq_len = input_ids.len();
        if self.logical_pos + seq_len >= self.max_rope_len {
            let new_max = (self.logical_pos + seq_len + 8192).max(self.max_rope_len * 2);
            let (c, s) = build_rope_tables(new_max, self.head_dim, self.rope_theta, &self.device)?;
            self.cos_cache = c;
            self.sin_cache = s;
            self.max_rope_len = new_max;
        }
        let ids_t = Tensor::from_slice(input_ids, (1, seq_len), &self.device)?;
        let mut x = self.tok_emb.forward(&ids_t)?;
        let cos = self.cos_cache.narrow(0, self.logical_pos, seq_len)?;
        let sin = self.sin_cache.narrow(0, self.logical_pos, seq_len)?;

        let mask = if seq_len > 1 {
            let prev = self
                .layers
                .first()
                .and_then(|l| l.kv_cache.as_ref().map(|(k, _)| k.dim(2).unwrap_or(0)))
                .unwrap_or(0);
            let tot = (prev + seq_len).min(self.limits.kv_sink_tokens + self.limits.kv_window_tokens);
            let mut md = vec![0.0f32; seq_len * tot];
            for i in 0..seq_len {
                let allowed = (tot - seq_len) + i;
                for j in (allowed + 1)..tot {
                    md[i * tot + j] = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_vec(md, (1, 1, seq_len, tot), &self.device)?)
        } else {
            None
        };

        let mut max_ev = 0usize;
        let sink = self.limits.kv_sink_tokens;
        let win = self.limits.kv_window_tokens;
        for l in &mut self.layers {
            let (nx, ev) = l.forward(&x, &cos, &sin, mask.as_ref(), sink, win)?;
            x = nx;
            if ev > max_ev {
                max_ev = ev;
            }
        }
        let x_norm = self.norm.forward(&x)?;
        self.logical_pos += seq_len;

        let all_h = x_norm.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let h = self.hidden_dim;
        for t in 0..seq_len {
            self.eviction_hidden_ring
                .push(all_h[t * h..(t + 1) * h].to_vec());
        }
        if max_ev > 0 {
            self.total_evicted_tokens += max_ev as u64;
            let cap = sink + win;
            while self.eviction_hidden_ring.len() > cap && self.eviction_hidden_ring.len() > sink {
                let ev_vec = self.eviction_hidden_ring.remove(sink);
                if self.limits.enable_quat_memory {
                    self.quat_mem.absorb_evicted(&ev_vec);
                }
            }
        }

        let mut last_h = all_h[(seq_len - 1) * h..seq_len * h].to_vec();
        if self.limits.enable_quat_memory && self.quat_mem.evicted_tokens_absorbed > 0 {
            let qd = self.quat_mem.readout_delta();
            for j in 0..h {
                last_h[j] += qd[j];
            }
        }

        let last_t = x_norm.i((0, seq_len - 1, ..))?.unsqueeze(0)?;
        let mut logits = self
            .lm_head
            .forward(&last_t)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if self.limits.enable_ttt_adapter && !self.fast_adapter.is_empty() {
            self.fast_adapter.apply_to_logits(&last_h, &mut logits);
        }

        if seq_len == 1 {
            self.total_tokens_generated += 1;
            self.total_decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((last_h, logits))
    }

    pub fn sample_next_token(&self, logits: &[f32]) -> u32 {
        sample_top_p(logits, self.limits.temperature, self.limits.top_p)
    }

    pub fn telemetry_json(&self) -> serde_json::Value {
        let avg_tok_s = if self.total_decode_ms > 0.0 {
            (self.total_tokens_generated as f64) * 1000.0 / self.total_decode_ms
        } else {
            0.0
        };
        serde_json::json!({
            "backend": "gguf_compat_cuda",
            "model_name": self.model_name,
            "num_layers": self.num_layers,
            "hidden_dim": self.hidden_dim,
            "vocab_size": self.vocab_size,
            "logical_pos": self.logical_pos,
            "total_evicted_tokens": self.total_evicted_tokens,
            "total_tokens_generated": self.total_tokens_generated,
            "avg_decode_tok_s": avg_tok_s,
            "quat_memory": self.quat_mem.status_summary(),
            "ttt_adapter": {
                "revision": self.fast_adapter.revision,
                "rank": self.fast_adapter.rank,
                "active_vocab_entries": self.fast_adapter.active_vocab_count(),
                "snapshots": self.fast_adapter.snapshots.len(),
            }
        })
    }
}

fn build_rope_tables(
    max_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / (head_dim as f64))) as f32)
        .collect();
    let mut cos_v = Vec::with_capacity(max_len * half);
    let mut sin_v = Vec::with_capacity(max_len * half);
    for pos in 0..max_len {
        let p = pos as f32;
        for &f in &inv_freq {
            cos_v.push((p * f).cos());
            sin_v.push((p * f).sin());
        }
    }
    Ok((
        Tensor::from_vec(cos_v, (max_len, half), device)?,
        Tensor::from_vec(sin_v, (max_len, half), device)?,
    ))
}

#[allow(dead_code)]
fn _check_bail() -> Result<()> {
    if false {
        bail!("unreachable");
    }
    Ok(())
}
