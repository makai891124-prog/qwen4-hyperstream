//! Pure-Rust Full-Spec `Qwen4-35B-A3B` Heterogeneous Parallel Inference Engine.
//!
//! Faithfully implements every architectural block of `Qwen/Qwen4-35B-A3B` & `Qwen4-35B-A3B-FP8`:
//! - 4-stream Hyper-Connections (`Qwen4MoeTextGatedResidual`, `hc_count=4`)
//! - 30× Gated DeltaNet linear attention layers (causal depthwise conv1d + L2-normalized F32 recurrence + gated RMSNorm)
//! - 10× Qwen Sparse Attention (QSA) layers (GQA 16:2 + Sigmoid output gate + Partial mRoPE + Sparse Block Indexer)
//! - 40× Sparse MoE layers (256 routed experts Top-8 + gated shared expert) backed by `TieredExpertStore`
//!   executing Tier-0 VRAM hot experts concurrently with Tier-1 DDR5 & Tier-2 NVMe CPU AVX2/Rayon cold experts!
//! - Zero-VRAM NVMe-mapped 20.48B Per-Layer N-gram Embeddings (`PleLayer`)
//! - Fused `DAS-AGI` / `HyperSSM` SU(2) Quaternion Eviction Memory + `H2Q-MicroStream` In-Place TTT Fast-Weight Adapter

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::config::{Qwen4RootConfig, Qwen4TextConfig};
use crate::decode::{pair_fits, Step};
use crate::online_ttt::FastWeightAdapter;
use crate::ple_engram::{grouped_rms_norm_1plus, PleCheckpoint, PleLayer};
use crate::quat_memory::QuaternionEvictionMemory;
use crate::safetensors_mmap::SafetensorsMmapStore;
use crate::tier_store::{DispatchMode, TierTelemetry, TieredExpertStore};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuntimeLimits {
    /// Maximum active QSA KV cache window per full-attention layer (tokens).
    /// When exceeded, StreamingLLM Sinks + SU(2) Quaternion Eviction Memory absorb evicted tokens!
    pub kv_sink_tokens: usize,
    pub kv_window_tokens: usize,
    pub enable_quat_memory: bool,
    pub enable_ttt_adapter: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
    /// Cumulative router probability mass cutoff in `(0.0, 1.0]` (`1.0` = exact Top-8; `< 1.0` prunes tiny tail stragglers).
    pub router_mass_cutoff: f32,
    /// Enable native 1,565-tensor `Qwen4-35B-A3B` `MTP` speculative self-drafting (experimental).
    pub enable_mtp_speculative: bool,
    #[serde(default)]
    pub experimental_greedy_mtp: bool,
}

const GREEDY_TEMPERATURE: f32 = 1e-4;

impl RuntimeLimits {
    pub fn paired_mtp_allowed(&self) -> bool {
        self.enable_mtp_speculative
            && (self.temperature > GREEDY_TEMPERATURE || self.experimental_greedy_mtp)
    }
}

impl Default for RuntimeLimits {
    fn default() -> Self {
        Self {
            kv_sink_tokens: 4,
            kv_window_tokens: 32768,
            enable_quat_memory: true,
            enable_ttt_adapter: true,
            temperature: 0.6,
            top_p: 0.9,
            max_new_tokens: 2048,
            router_mass_cutoff: 1.0,
            enable_mtp_speculative: false,
            experimental_greedy_mtp: false,
        }
    }
}

/// `Qwen4MoeTextGatedResidual` (4-stream Hyper-Connections).
struct GatedResidual {
    hc_count: usize,
    hidden_size: usize,
    eps: f64,
    hc_norm: Tensor,               // [hc_count * hidden_size], F32 (1 + w)
    input_mix_weight_down: Tensor, // [hc_lowrank, hc_count * hidden_size]
    input_mix_weight_up: Tensor,   // [hc_count * hidden_size, hc_lowrank]
    block_inject_weight: Option<Tensor>, // [hc_count, hc_count * hidden_size]
}

impl GatedResidual {
    fn load(
        store: &SafetensorsMmapStore,
        suffix_prefix: &str,
        hc_count: usize,
        hidden_size: usize,
        eps: f64,
        use_combine: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let norm_k = store
            .resolve_key(&format!("{}.hc_norm.weight", suffix_prefix))
            .with_context(|| format!("missing {}.hc_norm.weight", suffix_prefix))?;
        let down_k = store
            .resolve_key(&format!("{}.input_mix_weight_down.weight", suffix_prefix))
            .with_context(|| format!("missing {}.input_mix_weight_down.weight", suffix_prefix))?;
        let up_k = store
            .resolve_key(&format!("{}.input_mix_weight_up.weight", suffix_prefix))
            .with_context(|| format!("missing {}.input_mix_weight_up.weight", suffix_prefix))?;
        let inject = if use_combine {
            let inj_k = store
                .resolve_key(&format!("{}.block_inject_weight.weight", suffix_prefix))
                .with_context(|| format!("missing {}.block_inject_weight.weight", suffix_prefix))?;
            Some(store.load_tensor(&inj_k, device, dtype)?)
        } else {
            None
        };
        Ok(Self {
            hc_count,
            hidden_size,
            eps,
            hc_norm: store.load_tensor(&norm_k, device, DType::F32)?,
            input_mix_weight_down: store.load_tensor(&down_k, device, dtype)?,
            input_mix_weight_up: store.load_tensor(&up_k, device, dtype)?,
            block_inject_weight: inject,
        })
    }

    /// Returns `(mixed_input [1, T, H], optional injection_weights [1, T, hc_count])`.
    fn forward(&self, hyper_input: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (_b, seq_len, hc_h) = hyper_input.dims3()?;
        let dtype = hyper_input.dtype();
        let normed =
            grouped_rms_norm_1plus(hyper_input, &self.hc_norm, self.hc_count, self.hidden_size, self.eps)?;
        let normed_2d = normed.reshape((seq_len, hc_h))?;

        let inv_hc = 1.0 / (self.hc_count as f64);
        let down = normed_2d
            .matmul(&self.input_mix_weight_down.t()?)?
            .affine(inv_hc, 0.0)?;
        let down = candle_nn::ops::silu(&down)?;
        let mix_w = candle_nn::ops::sigmoid(&down.matmul(&self.input_mix_weight_up.t()?)?)?
            .reshape((1, seq_len, self.hc_count, self.hidden_size))?;

        let normed_4d = normed.reshape((1, seq_len, self.hc_count, self.hidden_size))?;
        let mixed = (mix_w.to_dtype(DType::F32)? * normed_4d.to_dtype(DType::F32)?)?
            .mean(2)?
            .to_dtype(dtype)?;

        let inject = if let Some(w_inj) = &self.block_inject_weight {
            let inj = normed_2d.matmul(&w_inj.t()?)?.affine(inv_hc, 0.0)?;
            let sig = candle_nn::ops::sigmoid(&inj)?;
            Some(sig.affine(2.0, 0.0)?.reshape((1, seq_len, self.hc_count))?)
        } else {
            None
        };
        Ok((mixed, inject))
    }

    fn combine(&self, hyper_input: &Tensor, block_out: &Tensor, inject_w: &Tensor) -> Result<Tensor> {
        let (_b, seq_len, _h) = block_out.dims3()?;
        let inj = block_out
            .unsqueeze(2)?
            .broadcast_mul(&inject_w.unsqueeze(3)?)?
            .reshape((1, seq_len, self.hc_count * self.hidden_size))?;
        Ok((hyper_input + inj)?)
    }
}

/// `Qwen4MoeTextGatedDeltaNet` (linear attention layer, 30 of 40 layers).
struct GatedDeltaNetLayer {
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_kernel: usize,
    eps: f64,
    output_gate_sigmoid: bool,

    /// Fused `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]` (`[conv_dim + value_dim + 2*num_v_heads, hidden]`):
    /// Eliminates `30 * 3 = 90` CUDA kernel launches & `90` synchronous PCIe DMA round-trips per token!
    in_proj_fused: Tensor,
    out_proj: Tensor,    // [hidden, value_dim]
    conv1d_w: Vec<f32>,  // [conv_dim, conv_kernel]
    dt_bias: Vec<f32>,   // [num_v_heads]
    a_exp: Vec<f32>,     // exp(A_log) [num_v_heads]
    norm_w: Vec<f32>,    // [head_v_dim] (NOTE: RMSNormGated multiplies by `weight`, NOT `1+weight`!)

    // Fixed-size recurrent states (only 2.0 MiB per layer, independent of sequence length!)
    conv_state: Vec<f32>,      // [(conv_kernel - 1) * conv_dim]
    recurrent_state: Vec<f32>, // [num_v_heads * head_k_dim * head_v_dim] in F32
    saved_conv_t0: Vec<f32>,
    saved_recurrent_t0: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn deltanet_decay_update_avx2(
    s_mat: &mut [f32],
    k_buf: &[f32],
    q_buf: &[f32],
    v_raw: &[f32],
    kv_mem: &mut [f32],
    delta: &mut [f32],
    y_t: &mut [f32],
    dk: usize,
    dv: usize,
    decay: f32,
    beta: f32,
) {
    use std::arch::x86_64::*;
    kv_mem.fill(0.0);
    let dec_v = _mm256_set1_ps(decay);
    let sp = s_mat.as_mut_ptr();
    let kvp = kv_mem.as_mut_ptr();

    for i in 0..dk {
        let ki_v = _mm256_set1_ps(*k_buf.get_unchecked(i));
        let row_p = sp.add(i * dv);
        let mut j = 0usize;
        while j + 16 <= dv {
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(row_p.add(j)), dec_v);
            let s1 = _mm256_mul_ps(_mm256_loadu_ps(row_p.add(j + 8)), dec_v);
            _mm256_storeu_ps(row_p.add(j), s0);
            _mm256_storeu_ps(row_p.add(j + 8), s1);
            let kv0 = _mm256_fmadd_ps(s0, ki_v, _mm256_loadu_ps(kvp.add(j)));
            let kv1 = _mm256_fmadd_ps(s1, ki_v, _mm256_loadu_ps(kvp.add(j + 8)));
            _mm256_storeu_ps(kvp.add(j), kv0);
            _mm256_storeu_ps(kvp.add(j + 8), kv1);
            j += 16;
        }
        while j < dv {
            let sv = *row_p.add(j) * decay;
            *row_p.add(j) = sv;
            *kvp.add(j) += sv * *k_buf.get_unchecked(i);
            j += 1;
        }
    }

    for j in 0..dv {
        *delta.get_unchecked_mut(j) = (*v_raw.get_unchecked(j) - *kv_mem.get_unchecked(j)) * beta;
    }

    let dp = delta.as_ptr();
    let yp = y_t.as_mut_ptr();
    for i in 0..dk {
        let ki_v = _mm256_set1_ps(*k_buf.get_unchecked(i));
        let qi_v = _mm256_set1_ps(*q_buf.get_unchecked(i));
        let row_p = sp.add(i * dv);
        let mut j = 0usize;
        while j + 16 <= dv {
            let d0 = _mm256_loadu_ps(dp.add(j));
            let d1 = _mm256_loadu_ps(dp.add(j + 8));
            let s0 = _mm256_fmadd_ps(ki_v, d0, _mm256_loadu_ps(row_p.add(j)));
            let s1 = _mm256_fmadd_ps(ki_v, d1, _mm256_loadu_ps(row_p.add(j + 8)));
            _mm256_storeu_ps(row_p.add(j), s0);
            _mm256_storeu_ps(row_p.add(j + 8), s1);
            let y0 = _mm256_fmadd_ps(s0, qi_v, _mm256_loadu_ps(yp.add(j)));
            let y1 = _mm256_fmadd_ps(s1, qi_v, _mm256_loadu_ps(yp.add(j + 8)));
            _mm256_storeu_ps(yp.add(j), y0);
            _mm256_storeu_ps(yp.add(j + 8), y1);
            j += 16;
        }
        while j < dv {
            let sv = *row_p.add(j) + *k_buf.get_unchecked(i) * *dp.add(j);
            *row_p.add(j) = sv;
            *yp.add(j) += sv * *q_buf.get_unchecked(i);
            j += 1;
        }
    }
}

impl GatedDeltaNetLayer {
    fn load(
        cfg: &Qwen4TextConfig,
        layer_idx: usize,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let p = format!("layers.{}.linear_attn", layer_idx);
        let load_t = |name: &str, dt: DType| -> Result<Tensor> {
            let k = store
                .resolve_key(&format!("{}.{}", p, name))
                .with_context(|| format!("missing {}.{}", p, name))?;
            store.load_tensor(&k, device, dt)
        };
        let load_v = |name: &str| -> Result<Vec<f32>> {
            let k = store
                .resolve_key(&format!("{}.{}", p, name))
                .with_context(|| format!("missing {}.{}", p, name))?;
            store.load_vec_f32(&k)
        };

        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let conv_kernel = cfg.linear_conv_kernel_dim;
        let a_log = load_v("A_log")?;
        let a_exp: Vec<f32> = a_log.into_iter().map(|v| v.exp()).collect();

        let w_qkv = load_t("in_proj_qkv.weight", dtype)?;
        let w_z = load_t("in_proj_z.weight", dtype)?;
        let w_b = load_t("in_proj_b.weight", dtype)?;
        let w_a = load_t("in_proj_a.weight", dtype)?;
        let in_proj_fused = Tensor::cat(&[&w_qkv, &w_z, &w_b, &w_a], 0)?;

        let conv_sz = (conv_kernel.saturating_sub(1)) * conv_dim;
        let rec_sz = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;

        Ok(Self {
            num_k_heads: cfg.linear_num_key_heads,
            num_v_heads: cfg.linear_num_value_heads,
            head_k_dim: cfg.linear_key_head_dim,
            head_v_dim: cfg.linear_value_head_dim,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel,
            eps: cfg.rms_norm_eps,
            output_gate_sigmoid: cfg.output_gate_type.eq_ignore_ascii_case("sigmoid"),
            in_proj_fused,
            out_proj: load_t("out_proj.weight", dtype)?,
            conv1d_w: load_v("conv1d.weight")?,
            dt_bias: load_v("dt_bias")?,
            a_exp,
            norm_w: load_v("norm.weight")?,
            conv_state: vec![0.0f32; conv_sz],
            recurrent_state: vec![0.0f32; rec_sz],
            saved_conv_t0: vec![0.0f32; conv_sz],
            saved_recurrent_t0: vec![0.0f32; rec_sz],
        })
    }

    fn reset_cache(&mut self) {
        self.conv_state.fill(0.0);
        self.recurrent_state.fill(0.0);
    }

    fn rollback_to_t0(&mut self) {
        self.conv_state.copy_from_slice(&self.saved_conv_t0);
        self.recurrent_state.copy_from_slice(&self.saved_recurrent_t0);
    }

    fn forward(&mut self, x: &Tensor, save_t0: bool) -> Result<Tensor> {
        let (_b, seq_len, hidden) = x.dims3()?;
        let device = x.device().clone();
        let dtype = x.dtype();
        let x2 = x.reshape((seq_len, hidden))?;

        let cd = self.conv_dim;
        let vd = self.value_dim;
        let nv = self.num_v_heads;
        let fused_stride = cd + vd + 2 * nv;

        // ONE single cuBLAS GEMM + ONE single PCIe transfer instead of 4!
        let fused_vec = x2
            .matmul(&self.in_proj_fused.t()?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        // 1. Causal depthwise conv1d + SiLU across `conv_dim` channels
        let k = self.conv_kernel;
        let state_len = k.saturating_sub(1);
        let mut conv_out = vec![0.0f32; seq_len * cd];
        for t in 0..seq_len {
            let dst = &mut conv_out[t * cd..(t + 1) * cd];
            for c in 0..cd {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let back = k - 1 - ki;
                    let val = if t >= back {
                        fused_vec[(t - back) * fused_stride + c]
                    } else {
                        let need = back - t;
                        if need <= state_len {
                            self.conv_state[(state_len - need) * cd + c]
                        } else {
                            0.0
                        }
                    };
                    acc += val * self.conv1d_w[c * k + ki];
                }
                dst[c] = acc / (1.0 + (-acc).exp()); // SiLU
            }
        }
        // Save t=0 conv_state before advancing to t=1 when running speculative 2-token verify!
        if save_t0 && seq_len == 2 && state_len > 0 {
            let keep = state_len - 1;
            if keep > 0 {
                self.saved_conv_t0[0..keep * cd].copy_from_slice(&self.conv_state[cd..state_len * cd]);
            }
            self.saved_conv_t0[keep * cd..state_len * cd].copy_from_slice(&fused_vec[0..cd]);
        }
        // Update rolling conv_state
        if state_len > 0 {
            if seq_len >= state_len {
                for r in 0..state_len {
                    let src_t = seq_len - state_len + r;
                    self.conv_state[r * cd..(r + 1) * cd]
                        .copy_from_slice(&fused_vec[src_t * fused_stride..src_t * fused_stride + cd]);
                }
            } else {
                let keep = state_len - seq_len;
                self.conv_state.copy_within(seq_len * cd..state_len * cd, 0);
                for r in 0..seq_len {
                    self.conv_state[(keep + r) * cd..(keep + r + 1) * cd]
                        .copy_from_slice(&fused_vec[r * fused_stride..r * fused_stride + cd]);
                }
            }
        }

        // 2. Exact Gated Delta Rule in F32, parallelized across all `num_v_heads` (32 heads) via Rayon + AVX2/FMA!
        let nk = self.num_k_heads;
        let dk = self.head_k_dim;
        let dv = self.head_v_dim;
        let v_per_k = nv / nk;
        let q_scale = 1.0f32 / (dk as f32).sqrt();
        let eps_f32 = self.eps as f32;
        let out_sig = self.output_gate_sigmoid;
        let state_stride = dk * dv;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut core_out = vec![0.0f32; seq_len * self.value_dim];
        let head_results: Vec<Vec<f32>> = self
            .recurrent_state
            .par_chunks_mut(state_stride)
            .zip(self.saved_recurrent_t0.par_chunks_mut(state_stride))
            .enumerate()
            .map(|(vh, (s_mat, s_save_t0))| {
                let kh = vh / v_per_k;
                let a_e = self.a_exp[vh];
                let dt_b = self.dt_bias[vh];
                let mut h_out = vec![0.0f32; seq_len * dv];

                let mut q_buf = vec![0.0f32; dk];
                let mut k_buf = vec![0.0f32; dk];
                let mut kv_mem = vec![0.0f32; dv];
                let mut delta = vec![0.0f32; dv];

                for t in 0..seq_len {
                    let t_fbase = t * fused_stride;
                    let frame = &conv_out[t * cd..(t + 1) * cd];
                    let q_raw = &frame[kh * dk..(kh + 1) * dk];
                    let k_raw = &frame[self.key_dim + kh * dk..self.key_dim + (kh + 1) * dk];
                    let v_raw = &frame[2 * self.key_dim + vh * dv..2 * self.key_dim + (vh + 1) * dv];

                    let q_inv = 1.0f32
                        / (q_raw.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let k_inv = 1.0f32
                        / (k_raw.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                    for i in 0..dk {
                        q_buf[i] = q_raw[i] * q_inv * q_scale;
                        k_buf[i] = k_raw[i] * k_inv;
                    }

                    let b_val = fused_vec[t_fbase + cd + vd + vh];
                    let beta = 1.0f32 / (1.0 + (-b_val).exp());
                    let sp_in = fused_vec[t_fbase + cd + vd + nv + vh] + dt_b;
                    let softplus = if sp_in > 20.0 {
                        sp_in
                    } else {
                        (1.0 + sp_in.exp()).ln()
                    };
                    let decay = (-a_e * softplus).exp();

                    let y_t = &mut h_out[t * dv..(t + 1) * dv];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            deltanet_decay_update_avx2(
                                s_mat, &k_buf, &q_buf, v_raw, &mut kv_mem, &mut delta, y_t, dk, dv,
                                decay, beta,
                            );
                        }
                    } else {
                        kv_mem.fill(0.0);
                        for i in 0..dk {
                            let ki = k_buf[i];
                            let row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = row[j] * decay;
                                row[j] = sv;
                                kv_mem[j] += sv * ki;
                            }
                        }
                        for j in 0..dv {
                            delta[j] = (v_raw[j] - kv_mem[j]) * beta;
                        }
                        for i in 0..dk {
                            let ki = k_buf[i];
                            let qi = q_buf[i];
                            let row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = row[j] + ki * delta[j];
                                row[j] = sv;
                                y_t[j] += sv * qi;
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = use_avx2;
                        kv_mem.fill(0.0);
                        for i in 0..dk {
                            let ki = k_buf[i];
                            let row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = row[j] * decay;
                                row[j] = sv;
                                kv_mem[j] += sv * ki;
                            }
                        }
                        for j in 0..dv {
                            delta[j] = (v_raw[j] - kv_mem[j]) * beta;
                        }
                        for i in 0..dk {
                            let ki = k_buf[i];
                            let qi = q_buf[i];
                            let row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = row[j] + ki * delta[j];
                                row[j] = sv;
                                y_t[j] += sv * qi;
                            }
                        }
                    }

                    if save_t0 && seq_len == 2 && t == 0 {
                        s_save_t0.copy_from_slice(s_mat);
                    }

                    let ms = y_t.iter().map(|&v| v * v).sum::<f32>() / (dv as f32);
                    let inv_rms = 1.0f32 / (ms + eps_f32).sqrt();
                    let z_t = &fused_vec[t_fbase + cd + vh * dv..t_fbase + cd + (vh + 1) * dv];
                    for j in 0..dv {
                        let g_act = if out_sig {
                            1.0f32 / (1.0 + (-z_t[j]).exp())
                        } else {
                            z_t[j] / (1.0 + (-z_t[j]).exp())
                        };
                        y_t[j] = y_t[j] * inv_rms * self.norm_w[j] * g_act;
                    }
                }
                h_out
            })
            .collect();

        for (vh, h_out) in head_results.into_iter().enumerate() {
            for t in 0..seq_len {
                let dst = &mut core_out[t * self.value_dim + vh * dv..t * self.value_dim + (vh + 1) * dv];
                dst.copy_from_slice(&h_out[t * dv..(t + 1) * dv]);
            }
        }

        let core_t = Tensor::from_vec(core_out, (seq_len, self.value_dim), &device)?.to_dtype(dtype)?;
        let out = core_t
            .matmul(&self.out_proj.t()?)?
            .reshape((1, seq_len, hidden))?;
        Ok(out)
    }
}

/// `Qwen4MoeTextAttention` with QSA Sparse Block Indexer, Sigmoid output gate, partial RoPE,
/// and StreamingLLM + SU(2) Quaternion Eviction Memory boundary guard.
struct QsaFullAttentionLayer {
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rotary_dim: usize,
    eps: f64,

    // QSA Sparse Indexer config & weights
    idx_n_heads: usize,
    idx_head_dim: usize,
    idx_budget: usize,
    idx_compress_ratio: usize,
    index_qk_proj: Tensor, // [(idx_n_heads + 1) * idx_head_dim, hidden]
    idx_q_norm: Tensor,    // [idx_head_dim], F32 (1 + w)
    idx_k_norm: Tensor,    // [idx_head_dim], F32 (1 + w)

    // Standard Qwen4 gated QSA weights
    q_proj: Tensor, // [n_head * head_dim * 2, hidden]
    k_proj: Tensor, // [n_kv_head * head_dim, hidden]
    v_proj: Tensor, // [n_kv_head * head_dim, hidden]
    o_proj: Tensor, // [hidden, n_head * head_dim]
    q_norm: Tensor, // [head_dim], F32 (1 + w)
    k_norm: Tensor, // [head_dim], F32 (1 + w)

    // KV Cache: `[1, n_kv_head, kv_len, head_dim]`
    kv_cache: Option<(Tensor, Tensor)>,
    // QSA compressed block keys cache (CPU F32 for ultra-fast block scoring): `[num_blocks, idx_head_dim]`
    compressed_k_blocks: Vec<f32>,
    tail_keys: Vec<Vec<f32>>, // up to `idx_compress_ratio - 1` unfinished keys
    tail_cos: Vec<Vec<f32>>,
    tail_sin: Vec<Vec<f32>>,
    total_seen_tokens: usize,
    saved_t0: Option<QsaT0Checkpoint>,
}

#[derive(Clone, Debug)]
struct QsaT0Checkpoint {
    kv_len_t0: usize,
    compressed_k_len_t0: usize,
    tail_keys_t0: Vec<Vec<f32>>,
    tail_cos_t0: Vec<Vec<f32>>,
    tail_sin_t0: Vec<Vec<f32>>,
    total_seen_t0: usize,
}

impl QsaFullAttentionLayer {
    fn load(
        cfg: &Qwen4TextConfig,
        layer_idx: usize,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::load_with_prefix(cfg, &format!("layers.{}.self_attn", layer_idx), store, device, dtype)
    }

    fn load_with_prefix(
        cfg: &Qwen4TextConfig,
        p: &str,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let load_t = |name: &str, dt: DType| -> Result<Tensor> {
            let k = store
                .resolve_key(&format!("{}.{}", p, name))
                .with_context(|| format!("missing {}.{}", p, name))?;
            store.load_tensor(&k, device, dt)
        };
        Ok(Self {
            n_head: cfg.num_attention_heads,
            n_kv_head: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim(),
            eps: cfg.rms_norm_eps,
            idx_n_heads: cfg.indexer_n_heads,
            idx_head_dim: cfg.indexer_head_dim,
            idx_budget: cfg.indexer_budget,
            idx_compress_ratio: cfg.indexer_compress_ratio,
            index_qk_proj: load_t("indexer.index_qk_proj.weight", dtype)?,
            idx_q_norm: load_t("indexer.q_layernorm.weight", DType::F32)?,
            idx_k_norm: load_t("indexer.k_layernorm.weight", DType::F32)?,
            q_proj: load_t("q_proj.weight", dtype)?,
            k_proj: load_t("k_proj.weight", dtype)?,
            v_proj: load_t("v_proj.weight", dtype)?,
            o_proj: load_t("o_proj.weight", dtype)?,
            q_norm: load_t("q_norm.weight", DType::F32)?,
            k_norm: load_t("k_norm.weight", DType::F32)?,
            kv_cache: None,
            compressed_k_blocks: Vec::new(),
            tail_keys: Vec::new(),
            tail_cos: Vec::new(),
            tail_sin: Vec::new(),
            total_seen_tokens: 0,
            saved_t0: None,
        })
    }

    fn reset_cache(&mut self) {
        self.kv_cache = None;
        self.compressed_k_blocks.clear();
        self.tail_keys.clear();
        self.tail_cos.clear();
        self.tail_sin.clear();
        self.total_seen_tokens = 0;
        self.saved_t0 = None;
    }

    fn rollback_to_t0(&mut self) -> Result<()> {
        let ck = self.saved_t0.take().context("missing QSA pair checkpoint")?;
        let (k, v) = self.kv_cache.take().context("missing QSA pair cache")?;
        anyhow::ensure!(
            k.dim(2)? == ck.kv_len_t0 + 1 && v.dim(2)? == ck.kv_len_t0 + 1,
            "inconsistent QSA pair suffix"
        );
        self.kv_cache = Some((
            k.narrow(2, 0, ck.kv_len_t0)?,
            v.narrow(2, 0, ck.kv_len_t0)?,
        ));
        self.compressed_k_blocks.truncate(ck.compressed_k_len_t0);
        self.tail_keys = ck.tail_keys_t0;
        self.tail_cos = ck.tail_cos_t0;
        self.tail_sin = ck.tail_sin_t0;
        self.total_seen_tokens = ck.total_seen_t0;
        Ok(())
    }

    fn kv_len(&self) -> usize {
        self.kv_cache
            .as_ref()
            .map(|(k, _)| k.dim(2).unwrap_or(0))
            .unwrap_or(0)
    }

    /// Enforce StreamingLLM Sinks + Sliding Window when KV cache exceeds configured VRAM cap.
    fn enforce_kv_window(&mut self, sink: usize, window: usize) -> Result<usize> {
        let cap = sink + window;
        let Some((k, v)) = self.kv_cache.take() else {
            return Ok(0);
        };
        let len = k.dim(2)?;
        if len <= cap {
            self.kv_cache = Some((k, v));
            return Ok(0);
        }
        let evicted = len - cap;
        let k_sink = k.narrow(2, 0, sink)?;
        let v_sink = v.narrow(2, 0, sink)?;
        let k_win = k.narrow(2, len - window, window)?;
        let v_win = v.narrow(2, len - window, window)?;
        self.kv_cache = Some((Tensor::cat(&[&k_sink, &k_win], 2)?, Tensor::cat(&[&v_sink, &v_win], 2)?));
        Ok(evicted)
    }

    /// Run QSA Sparse Indexer to compute per-query selected KV token indices when `kv_len > idx_budget`.
    fn run_indexer_select(
        &mut self,
        x2: &Tensor,      // [seq_len, hidden]
        cos_f32: &[f32],  // [seq_len * rotary_dim]
        sin_f32: &[f32],  // [seq_len * rotary_dim]
        past_len: usize,
        seq_len: usize,
        save_t0: bool,
        kv_len_after_t0: usize,
    ) -> Result<Vec<Vec<usize>>> {
        let qk = x2.matmul(&self.index_qk_proj.t()?)?; // [seq_len, (idx_n_heads+1)*idx_head_dim]
        let q_len = self.idx_n_heads * self.idx_head_dim;
        let q_raw = qk
            .narrow(1, 0, q_len)?
            .reshape((seq_len, self.idx_n_heads, self.idx_head_dim))?;
        let k_raw = qk
            .narrow(1, q_len, self.idx_head_dim)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        // q_layernorm (1+w) + partial RoPE
        let q_normed = grouped_rms_norm_1plus(&q_raw, &self.idx_q_norm, 1, self.idx_head_dim, self.eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut q_rot = q_normed;
        for t in 0..seq_len {
            let c_t = &cos_f32[t * self.rotary_dim..(t + 1) * self.rotary_dim];
            let s_t = &sin_f32[t * self.rotary_dim..(t + 1) * self.rotary_dim];
            for h in 0..self.idx_n_heads {
                let off = (t * self.idx_n_heads + h) * self.idx_head_dim;
                apply_partial_rope_inplace(&mut q_rot[off..off + self.idx_head_dim], c_t, s_t);
            }
        }

        // Accumulate keys into compression groups of size `idx_compress_ratio`
        let gsz = self.idx_compress_ratio;
        let k_norm_w = self.idx_k_norm.to_vec1::<f32>()?;
        let d = self.idx_head_dim;
        let eps_f32 = self.eps as f32;

        for t in 0..seq_len {
            self.tail_keys.push(k_raw[t * d..(t + 1) * d].to_vec());
            self.tail_cos
                .push(cos_f32[t * self.rotary_dim..(t + 1) * self.rotary_dim].to_vec());
            self.tail_sin
                .push(sin_f32[t * self.rotary_dim..(t + 1) * self.rotary_dim].to_vec());
            if self.tail_keys.len() == gsz {
                let mut mean_k = vec![0.0f32; d];
                for tk in &self.tail_keys {
                    for j in 0..d {
                        mean_k[j] += tk[j];
                    }
                }
                let inv_g = 1.0f32 / (gsz as f32);
                for v in &mut mean_k {
                    *v *= inv_g;
                }
                // k_layernorm (1 + w)
                let ms = mean_k.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
                let inv_rms = 1.0f32 / (ms + eps_f32).sqrt();
                for j in 0..d {
                    mean_k[j] = mean_k[j] * inv_rms * (1.0 + k_norm_w[j]);
                }
                // Group-start RoPE
                apply_partial_rope_inplace(&mut mean_k, &self.tail_cos[0], &self.tail_sin[0]);
                self.compressed_k_blocks.extend_from_slice(&mean_k);
                self.tail_keys.clear();
                self.tail_cos.clear();
                self.tail_sin.clear();
            }
            if save_t0 && seq_len == 2 && t == 0 {
                self.saved_t0 = Some(QsaT0Checkpoint {
                    kv_len_t0: kv_len_after_t0,
                    compressed_k_len_t0: self.compressed_k_blocks.len(),
                    tail_keys_t0: self.tail_keys.clone(),
                    tail_cos_t0: self.tail_cos.clone(),
                    tail_sin_t0: self.tail_sin.clone(),
                    total_seen_t0: past_len + 1,
                });
            }
        }

        let num_total_blocks = self.compressed_k_blocks.len() / d;
        let group_budget = self.idx_budget / gsz;
        let scale = 1.0f32 / (d as f32).sqrt();

        let mut selected_per_q = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let q_count = past_len + t + 1;
            let complete_groups = (q_count / gsz).min(num_total_blocks);
            let mut chosen: Vec<usize> = Vec::new();

            if complete_groups <= group_budget {
                for g in 0..complete_groups {
                    for off in 0..gsz {
                        chosen.push(g * gsz + off);
                    }
                }
            } else {
                // Score all complete causal blocks: sum_h relu(q_h · k_g) / sqrt(d)
                let mut scores: Vec<(usize, f32)> = (0..complete_groups)
                    .map(|g| {
                        let kb = &self.compressed_k_blocks[g * d..(g + 1) * d];
                        let mut sum_h = 0.0f32;
                        for h in 0..self.idx_n_heads {
                            let qh = &q_rot[(t * self.idx_n_heads + h) * d
                                ..(t * self.idx_n_heads + h + 1) * d];
                            let mut dot = 0.0f32;
                            for j in 0..d {
                                dot += qh[j] * kb[j];
                            }
                            if dot > 0.0 {
                                sum_h += dot;
                            }
                        }
                        (g, sum_h * scale)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                scores.truncate(group_budget);
                scores.sort_by_key(|&(g, _)| g);
                for (g, _) in scores {
                    for off in 0..gsz {
                        chosen.push(g * gsz + off);
                    }
                }
            }

            // Include unfinished causal tail outside budget (`include_tail=True`)
            let tail_start = complete_groups * gsz;
            for pos in tail_start..q_count {
                chosen.push(pos);
            }
            selected_per_q.push(chosen);
        }

        Ok(selected_per_q)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor, // [seq_len, rotary_dim] on device
        sin: &Tensor, // [seq_len, rotary_dim] on device
        cos_f32: &[f32],
        sin_f32: &[f32],
        sink: usize,
        window: usize,
        save_t0: bool,
    ) -> Result<(Tensor, usize)> {
        let (_b, seq_len, hidden) = x.dims3()?;
        let dtype = x.dtype();
        let device = x.device().clone();
        let x2 = x.reshape((seq_len, hidden))?;

        // q_proj outputs [Q, gate] interleaved per head: [1, T, n_head, head_dim * 2]
        let qg = x2
            .matmul(&self.q_proj.t()?)?
            .reshape((1, seq_len, self.n_head, self.head_dim * 2))?;
        let q_raw = qg.narrow(3, 0, self.head_dim)?.contiguous()?;
        let gate = qg
            .narrow(3, self.head_dim, self.head_dim)?
            .contiguous()?
            .reshape((1, seq_len, self.n_head * self.head_dim))?;

        let k_raw = x2
            .matmul(&self.k_proj.t()?)?
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?;
        let v = x2
            .matmul(&self.v_proj.t()?)?
            .reshape((1, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // QK RMSNorm (1 + w)
        let q = grouped_rms_norm_1plus(&q_raw, &self.q_norm, 1, self.head_dim, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = grouped_rms_norm_1plus(&k_raw, &self.k_norm, 1, self.head_dim, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;

        // Partial RoPE on first `rotary_dim` dimensions
        let q = apply_partial_rope_tensor(&q, cos, sin, self.rotary_dim)?;
        let k = apply_partial_rope_tensor(&k, cos, sin, self.rotary_dim)?;

        let past_len = self.kv_len();
        let (k_all, v_all) = match self.kv_cache.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        self.kv_cache = Some((k_all, v_all));
        let evicted = self.enforce_kv_window(sink, window)?;
        let kv_len = self.kv_len();
        let kv_len_after_t0 = kv_len.saturating_sub(seq_len.saturating_sub(1));

        // Always update QSA indexer state (and use sparse mask whenever kv_len exceeds budget!)
        let selected_indices = self.run_indexer_select(
            &x2,
            cos_f32,
            sin_f32,
            self.total_seen_tokens,
            seq_len,
            save_t0,
            kv_len_after_t0,
        )?;
        self.total_seen_tokens += seq_len;

        let (k_act, v_act) = self.kv_cache.as_ref().unwrap();

        // Repeat KV for GQA (16 / 2 = 8)
        let n_rep = self.n_head / self.n_kv_head;
        let k_rep = repeat_kv(k_act, n_rep)?;
        let v_rep = repeat_kv(v_act, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q
            .to_dtype(DType::F32)?
            .matmul(&k_rep.to_dtype(DType::F32)?.transpose(2, 3)?)?
            * scale)?;

        // Build causal + QSA sparse mask when seq_len > 1 or sparse budget active
        let need_mask = seq_len > 1 || kv_len > self.idx_budget;
        if need_mask {
            let mut mask_data = vec![f32::NEG_INFINITY; seq_len * kv_len];
            for t in 0..seq_len {
                if evicted == 0 && kv_len > self.idx_budget {
                    for &pos in &selected_indices[t] {
                        if pos < kv_len {
                            mask_data[t * kv_len + pos] = 0.0;
                        }
                    }
                } else {
                    let max_k = (past_len.saturating_sub(evicted) + t + 1).min(kv_len);
                    for j in 0..max_k {
                        mask_data[t * kv_len + j] = 0.0;
                    }
                }
            }
            let mask_t = Tensor::from_vec(mask_data, (1, 1, seq_len, kv_len), &device)?;
            att = att.broadcast_add(&mask_t)?;
        }

        let probs = candle_nn::ops::softmax_last_dim(&att)?;
        let attn_out = probs
            .matmul(&v_rep.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, seq_len, self.n_head * self.head_dim))?;

        // Output Sigmoid gate -> o_proj
        let gated = (attn_out * candle_nn::ops::sigmoid(&gate)?)?;
        let out = gated
            .reshape((seq_len, self.n_head * self.head_dim))?
            .matmul(&self.o_proj.t()?)?
            .reshape((1, seq_len, hidden))?;

        Ok((out, evicted))
    }
}

enum AttnBlock {
    Linear(GatedDeltaNetLayer),
    FullQsa(QsaFullAttentionLayer),
}

struct SharedExpertMlp {
    inter: usize,
    /// Fused `[gate_proj; up_proj]` (`[2 * inter, hidden]`): saves `40` CUDA kernel launches per token!
    gate_up_proj: Tensor,
    down_proj: Tensor,          // [hidden, inter]
    shared_expert_gate: Tensor, // [1, hidden]
}

impl SharedExpertMlp {
    fn load(
        layer_idx: usize,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::load_with_prefix(&format!("layers.{}.mlp", layer_idx), store, device, dtype)
    }

    fn load_with_prefix(
        p: &str,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let load_t = |name: &str| -> Result<Tensor> {
            let k = store
                .resolve_key(&format!("{}.{}", p, name))
                .with_context(|| format!("missing {}.{}", p, name))?;
            store.load_tensor(&k, device, dtype)
        };
        let gate_proj = load_t("shared_expert.gate_proj.weight")?;
        let up_proj = load_t("shared_expert.up_proj.weight")?;
        let inter = gate_proj.dim(0)?;
        let gate_up_proj = Tensor::cat(&[&gate_proj, &up_proj], 0)?;
        Ok(Self {
            inter,
            gate_up_proj,
            down_proj: load_t("shared_expert.down_proj.weight")?,
            shared_expert_gate: load_t("shared_expert_gate.weight")?,
        })
    }

    fn forward(&self, x2: &Tensor) -> Result<Tensor> {
        let gu = x2.matmul(&self.gate_up_proj.t()?)?;
        let g = candle_nn::ops::silu(&gu.narrow(1, 0, self.inter)?)?;
        let u = gu.narrow(1, self.inter, self.inter)?;
        let out = (g * u)?.matmul(&self.down_proj.t()?)?;
        let sg = candle_nn::ops::sigmoid(&x2.matmul(&self.shared_expert_gate.t()?)?)?;
        Ok(out.broadcast_mul(&sg)?)
    }
}

/// Official `Qwen4-35B-A3B` 1,565-Tensor `MTP` (`Multi-Token Prediction`) Experimental Self-Drafting Head.
/// Implements exact 4-stream per-channel fusion (`Formula A`):
///   `mtp_in_s = RMSNorm_{1+}(hyper_s) @ fc_hidden^T + RMSNorm_{1+}(embed(tok_{t+1})) @ fc_embedding^T`
pub struct MtpSpeculativeHead {
    eps: f64,
    pre_fc_norm_embedding: Tensor, // [hidden] F32
    pre_fc_norm_hidden: Tensor,    // [4 * hidden] F32
    fc_embedding: Tensor,          // [hidden, hidden]
    fc_hidden: Tensor,             // [hidden, hidden]
    attn_hc: GatedResidual,
    attn: QsaFullAttentionLayer,
    mlp_hc: GatedResidual,
    router_w: Tensor,              // [num_experts, hidden]
    shared_expert: SharedExpertMlp,
    hc_mixer: GatedResidual,
    mtp_expert_layer_idx: usize,
    mtp_pos: usize,
}

impl MtpSpeculativeHead {
    fn try_load(
        cfg: &Qwen4TextConfig,
        store: &SafetensorsMmapStore,
        device: &Device,
        dtype: DType,
    ) -> Result<Option<Self>> {
        if !store.contains("mtp.fc_hidden.weight") || !store.contains("mtp.fc_embedding.weight") {
            return Ok(None);
        }
        let load_raw = |k: &str, dt: DType| -> Result<Tensor> {
            let rk = store.resolve_key(k).with_context(|| format!("missing {}", k))?;
            store.load_tensor(&rk, device, dt)
        };
        let head = Self {
            eps: cfg.rms_norm_eps,
            pre_fc_norm_embedding: load_raw("mtp.pre_fc_norm_embedding.weight", DType::F32)?,
            pre_fc_norm_hidden: load_raw("mtp.pre_fc_norm_hidden.weight", DType::F32)?,
            fc_embedding: load_raw("mtp.fc_embedding.weight", dtype)?,
            fc_hidden: load_raw("mtp.fc_hidden.weight", dtype)?,
            attn_hc: GatedResidual::load(
                store,
                "mtp.layers.0.attn_hyper_connection",
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
                device,
                dtype,
            )?,
            attn: QsaFullAttentionLayer::load_with_prefix(
                cfg,
                "mtp.layers.0.self_attn",
                store,
                device,
                dtype,
            )?,
            mlp_hc: GatedResidual::load(
                store,
                "mtp.layers.0.mlp_hyper_connection",
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
                device,
                dtype,
            )?,
            router_w: load_raw("mtp.layers.0.mlp.gate.weight", dtype)?,
            shared_expert: SharedExpertMlp::load_with_prefix(
                "mtp.layers.0.mlp",
                store,
                device,
                dtype,
            )?,
            hc_mixer: GatedResidual::load(
                store,
                "mtp.hyper_connection_mixer",
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                false,
                device,
                dtype,
            )?,
            mtp_expert_layer_idx: cfg.num_hidden_layers,
            mtp_pos: 0,
        };
        Ok(Some(head))
    }

    fn reset_cache(&mut self) {
        self.attn.reset_cache();
        self.mtp_pos = 0;
    }
}

#[inline]
fn route_experts_with_mass_cutoff(
    probs_t: &[f32],
    top_k: usize,
    norm_topk: bool,
    mass_cutoff: f32,
) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = probs_t.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(top_k);
    if norm_topk {
        let sum: f32 = pairs.iter().map(|&(_, w)| w).sum::<f32>().max(1e-12);
        for (_, w) in &mut pairs {
            *w /= sum;
        }
    }
    if mass_cutoff < 0.9999 && pairs.len() > 2 {
        let mut cum = 0.0f32;
        let mut keep_n = pairs.len();
        for (idx, &(_, w)) in pairs.iter().enumerate() {
            cum += w;
            if idx + 1 >= 2 && cum >= mass_cutoff {
                keep_n = idx + 1;
                break;
            }
        }
        if keep_n < pairs.len() {
            pairs.truncate(keep_n);
            if norm_topk {
                let rsum: f32 = pairs.iter().map(|&(_, w)| w).sum::<f32>().max(1e-12);
                for (_, w) in &mut pairs {
                    *w /= rsum;
                }
            }
        }
    }
    pairs
}

struct Qwen4DecoderLayer {
    layer_idx: usize,
    ple: Option<PleLayer>,
    attn_hc: GatedResidual,
    attn: AttnBlock,
    mlp_hc: GatedResidual,
    router_w: Tensor, // [num_experts, hidden]
    shared_expert: SharedExpertMlp,
}

/// Complete Pure-Rust `Qwen4-35B-A3B` Engine with Three-Tier Heterogeneous Parallel Execution,
/// SU(2) Quaternion Eviction Memory, and In-Place TTT Live Fast-Weight Adaptation.
pub struct Qwen4HyperStreamModel {
    pub model_name: String,
    pub cfg: Qwen4TextConfig,
    pub is_fp8: bool,
    pub device: Device,
    pub compute_dtype: DType,
    pub store: Arc<SafetensorsMmapStore>,
    pub embed_key: String,
    pub expert_store: Arc<TieredExpertStore>,
    layers: Vec<Qwen4DecoderLayer>,
    hc_mixer: GatedResidual,
    lm_head: Tensor, // [vocab_size, hidden_size] on Tier 0 GPU
    inv_freq: Vec<f32>,
    pub mtp_head: Option<MtpSpeculativeHead>,
    last_pre_mixer_hyper: Option<Tensor>, // [1, 1, 8192]
    pending_mtp_catchup: Option<(Tensor, u32)>,
    saved_ple_t0: Vec<(usize, PleCheckpoint)>,

    pub logical_pos: usize,
    pub total_evicted_tokens: u64,
    pub quat_mem: QuaternionEvictionMemory,
    pub fast_adapter: FastWeightAdapter,
    pub limits: RuntimeLimits,
    eviction_hidden_ring: Vec<Vec<f32>>,
    pub total_tokens_generated: u64,
    pub total_decode_ms: f64,
    pub mtp_drafted_steps: u64,
    pub mtp_accepted_tokens: u64,
}

impl Qwen4HyperStreamModel {
    pub fn load(
        model_dir: &Path,
        device: Device,
        vram_expert_mb: u64,
        ram_expert_mb: u64,
        dispatch_mode: DispatchMode,
        preload_ram: bool,
        ttt_rank: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let root_cfg = Qwen4RootConfig::from_file(&model_dir.join("config.json"))?;
        let cfg = root_cfg.text();
        let is_fp8 = root_cfg.is_fp8();
        let fp8_block = root_cfg
            .quantization_config
            .as_ref()
            .map(|q| q.weight_block_size)
            .unwrap_or([128, 128]);

        // Use BF16 on CUDA sm_89 for native Tensor Cores, F32 on CPU for maximum precision
        let compute_dtype = match &device {
            Device::Cuda(_) => DType::BF16,
            _ => DType::F32,
        };

        let store = Arc::new(SafetensorsMmapStore::open(model_dir)?);
        let embed_key = store
            .resolve_key("embed_tokens.weight")
            .context("missing embed_tokens.weight")?;

        // Build Three-Tier MoE Expert Store (Tier 0 VRAM + Tier 1 DDR5 RAM + Tier 2 NVMe mmap)
        let expert_store = Arc::new(TieredExpertStore::open(
            &cfg,
            fp8_block,
            store.clone(),
            device.clone(),
            compute_dtype,
            vram_expert_mb,
            ram_expert_mb,
            dispatch_mode,
            preload_ram,
        )?);

        // Load Hot Core layers directly onto Tier 0 (only ~4.3 GiB BF16 for full 40L Qwen4-35B-A3B!)
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let ple = if let Some(ple_idx) = cfg.ple_index_for_layer(l) {
                Some(PleLayer::load(
                    &cfg,
                    l,
                    ple_idx,
                    store.clone(),
                    &device,
                    compute_dtype,
                )?)
            } else {
                None
            };

            let attn_hc = GatedResidual::load(
                &store,
                &format!("layers.{}.attn_hyper_connection", l),
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
                &device,
                compute_dtype,
            )?;

            let attn = if cfg.is_linear_layer(l) {
                AttnBlock::Linear(GatedDeltaNetLayer::load(
                    &cfg,
                    l,
                    &store,
                    &device,
                    compute_dtype,
                )?)
            } else {
                AttnBlock::FullQsa(QsaFullAttentionLayer::load(
                    &cfg,
                    l,
                    &store,
                    &device,
                    compute_dtype,
                )?)
            };

            let mlp_hc = GatedResidual::load(
                &store,
                &format!("layers.{}.mlp_hyper_connection", l),
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
                &device,
                compute_dtype,
            )?;

            let router_k = store
                .resolve_key(&format!("layers.{}.mlp.gate.weight", l))
                .with_context(|| format!("missing layers.{}.mlp.gate.weight", l))?;
            let router_w = store.load_tensor(&router_k, &device, compute_dtype)?;
            let shared_expert = SharedExpertMlp::load(l, &store, &device, compute_dtype)?;

            layers.push(Qwen4DecoderLayer {
                layer_idx: l,
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_w,
                shared_expert,
            });
        }

        let hc_mixer = GatedResidual::load(
            &store,
            "hyper_connection_mixer",
            cfg.hc_count,
            cfg.hidden_size,
            cfg.rms_norm_eps,
            false,
            &device,
            compute_dtype,
        )?;

        let lm_head_key = if store.contains("lm_head.weight") {
            "lm_head.weight".to_string()
        } else if cfg.tie_word_embeddings {
            embed_key.clone()
        } else {
            store
                .resolve_key("lm_head.weight")
                .context("missing lm_head.weight")?
        };
        let lm_head = store.load_tensor(&lm_head_key, &device, compute_dtype)?;

        // Precompute RoPE inverse frequencies
        let rdim = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let inv_freq: Vec<f32> = (0..rdim / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / (rdim as f64))) as f32)
            .collect();

        let mtp_head = MtpSpeculativeHead::try_load(&cfg, &store, &device, compute_dtype)?;

        let model_name = model_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Qwen4-35B-A3B".to_string());

        println!(
            "[qwen4-hyperstream] Mounted '{}' ({} shards, {:.2} GiB mmap, fp8={}, {}L, {} experts, mtp={}) in {:.2}s",
            model_name,
            store.shard_paths.len(),
            (store.total_mapped_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            is_fp8,
            cfg.num_hidden_layers,
            cfg.num_experts,
            mtp_head.is_some(),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            model_name,
            quat_mem: QuaternionEvictionMemory::new(32, cfg.hidden_size),
            fast_adapter: FastWeightAdapter::new(cfg.hidden_size, ttt_rank),
            cfg,
            is_fp8,
            device,
            compute_dtype,
            store,
            embed_key,
            expert_store,
            layers,
            hc_mixer,
            lm_head,
            inv_freq,
            mtp_head,
            last_pre_mixer_hyper: None,
            pending_mtp_catchup: None,
            saved_ple_t0: Vec::new(),
            logical_pos: 0,
            total_evicted_tokens: 0,
            limits: RuntimeLimits::default(),
            eviction_hidden_ring: Vec::new(),
            total_tokens_generated: 0,
            total_decode_ms: 0.0,
            mtp_drafted_steps: 0,
            mtp_accepted_tokens: 0,
        })
    }

    pub fn reset_kv_and_state(&mut self) {
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                ple.reset_cache();
            }
            match &mut layer.attn {
                AttnBlock::Linear(lin) => lin.reset_cache(),
                AttnBlock::FullQsa(qsa) => qsa.reset_cache(),
            }
        }
        if let Some(mtp) = &mut self.mtp_head {
            mtp.reset_cache();
        }
        self.last_pre_mixer_hyper = None;
        self.pending_mtp_catchup = None;
        self.saved_ple_t0.clear();
        self.logical_pos = 0;
        self.total_evicted_tokens = 0;
        self.eviction_hidden_ring.clear();
        self.quat_mem.reset();
    }

    fn compute_rope_cos_sin(&self, start_pos: usize, seq_len: usize) -> Result<(Tensor, Tensor, Vec<f32>, Vec<f32>)> {
        let half = self.inv_freq.len();
        let rdim = half * 2;
        let mut cos_v = vec![0.0f32; seq_len * rdim];
        let mut sin_v = vec![0.0f32; seq_len * rdim];
        for t in 0..seq_len {
            let pos = (start_pos + t) as f32;
            let base = t * rdim;
            for i in 0..half {
                let ang = pos * self.inv_freq[i];
                let c = ang.cos();
                let s = ang.sin();
                cos_v[base + i] = c;
                cos_v[base + half + i] = c;
                sin_v[base + i] = s;
                sin_v[base + half + i] = s;
            }
        }
        let cos_t = Tensor::from_slice(&cos_v, (seq_len, rdim), &self.device)?.to_dtype(self.compute_dtype)?;
        let sin_t = Tensor::from_slice(&sin_v, (seq_len, rdim), &self.device)?.to_dtype(self.compute_dtype)?;
        Ok((cos_t, sin_t, cos_v, sin_v))
    }

    /// Forward pass returning `(last_hidden_f32 [H], final_logits_f32 [V])` for the last token.
    pub fn forward_tokens(&mut self, input_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (last_h, logits, _) = self.forward_core(input_ids, false)?;
        Ok((last_h, logits))
    }

    fn project_logits_with_ttt(&self, h_vec: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let h_t = Tensor::from_slice(h_vec, (1, h), &self.device)?.to_dtype(self.compute_dtype)?;
        let mut logits = h_t
            .matmul(&self.lm_head.t()?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if self.limits.enable_ttt_adapter && !self.fast_adapter.is_empty() {
            self.fast_adapter.apply_to_logits(h_vec, &mut logits);
        }
        Ok(logits)
    }

    /// Unified core forward pass. When `speculative_pair == true` (`input_ids.len() == 2`),
    /// saves exact `t = 0` checkpoints across all stateful layers and returns optional `pos0_logits`.
    fn forward_core(
        &mut self,
        input_ids: &[u32],
        speculative_pair: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, Option<(Vec<f32>, Tensor, Tensor)>)> {
        let t0 = Instant::now();
        let seq_len = input_ids.len();
        anyhow::ensure!(seq_len > 0, "empty forward input");
        let h = self.cfg.hidden_size;
        let hc_h = self.cfg.hc_count * h;

        let mut emb_buf = Vec::with_capacity(seq_len * h);
        for &tok in input_ids {
            let row = self.store.lookup_embed_row(&self.embed_key, tok as usize, h)?;
            emb_buf.extend_from_slice(&row);
        }
        let inputs_embeds = Tensor::from_vec(emb_buf, (1, seq_len, h), &self.device)?
            .to_dtype(self.compute_dtype)?;

        let mut hidden_states = inputs_embeds.repeat((1, 1, self.cfg.hc_count))?;
        let (cos_t, sin_t, cos_f32, sin_f32) = self.compute_rope_cos_sin(self.logical_pos, seq_len)?;

        let mut max_evicted = 0usize;
        let eps = self.cfg.rms_norm_eps;
        let top_k = self.cfg.num_experts_per_tok;
        let norm_topk = self.cfg.norm_topk_prob;
        let mass_cutoff = self.limits.router_mass_cutoff;
        let sink = self.limits.kv_sink_tokens;
        let window = self.limits.kv_window_tokens;

        if speculative_pair {
            self.saved_ple_t0.clear();
        }

        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                if speculative_pair && seq_len == 2 {
                    let hs0 = hidden_states.narrow(1, 0, 1)?;
                    let hs1 = hidden_states.narrow(1, 1, 1)?;
                    let d0 = ple.forward(&hs0, &input_ids[0..1], eps)?;
                    let ck = ple.save_checkpoint();
                    self.saved_ple_t0.push((layer.layer_idx, ck));
                    let d1 = ple.forward(&hs1, &input_ids[1..2], eps)?;
                    let ple_delta = Tensor::cat(&[&d0, &d1], 1)?;
                    hidden_states = (hidden_states + ple_delta)?;
                } else {
                    let ple_delta = ple.forward(&hidden_states, input_ids, eps)?;
                    hidden_states = (hidden_states + ple_delta)?;
                }
            }

            let (attn_in, attn_inj) = layer.attn_hc.forward(&hidden_states)?;
            let attn_out = match &mut layer.attn {
                AttnBlock::Linear(lin) => lin.forward(&attn_in, speculative_pair)?,
                AttnBlock::FullQsa(qsa) => {
                    let (out, ev) = qsa.forward(
                        &attn_in,
                        &cos_t,
                        &sin_t,
                        &cos_f32,
                        &sin_f32,
                        sink,
                        window,
                        speculative_pair,
                    )?;
                    if ev > max_evicted {
                        max_evicted = ev;
                    }
                    out
                }
            };
            hidden_states = layer
                .attn_hc
                .combine(&hidden_states, &attn_out, attn_inj.as_ref().unwrap())?;

            let (mlp_in, mlp_inj) = layer.mlp_hc.forward(&hidden_states)?;
            let mlp_in_2d = mlp_in.reshape((seq_len, h))?;

            let router_logits = mlp_in_2d
                .matmul(&layer.router_w.t()?)?
                .to_dtype(DType::F32)?;
            let router_probs = candle_nn::ops::softmax_last_dim(&router_logits)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let num_exp = self.cfg.num_experts;
            let mut assignments: Vec<Vec<(usize, f32)>> = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let probs_t = &router_probs[t * num_exp..(t + 1) * num_exp];
                assignments.push(route_experts_with_mass_cutoff(
                    probs_t,
                    top_k,
                    norm_topk,
                    mass_cutoff,
                ));
            }

            let shared_out = layer.shared_expert.forward(&mlp_in_2d)?;
            let routed_out = self.expert_store.forward_routed_experts_hybrid(
                layer.layer_idx,
                &mlp_in_2d,
                &assignments,
            )?;
            let mlp_out = (routed_out + shared_out)?.reshape((1, seq_len, h))?;

            hidden_states = layer
                .mlp_hc
                .combine(&hidden_states, &mlp_out, mlp_inj.as_ref().unwrap())?;
        }

        // Keep the draft head aligned across serial fallbacks, end-of-budget
        // tokens and appended prompts in a retained session. For a fresh prompt
        // there is no hidden state preceding the first token.
        if !speculative_pair && self.mtp_ready() {
            if self.last_pre_mixer_hyper.is_some() {
                self.advance_draft_head(input_ids[0])?;
            }
            if seq_len >= 2 {
                let prefix = hidden_states.narrow(1, 0, seq_len - 1)?;
                self.run_mtp_forward(&prefix, &input_ids[1..])?;
            }
        }
        self.last_pre_mixer_hyper = Some(hidden_states.narrow(1, seq_len - 1, 1)?.reshape((1, 1, hc_h))?);

        let (mixed_final, _) = self.hc_mixer.forward(&hidden_states)?;
        self.logical_pos += seq_len;

        let final_f32_all = mixed_final
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for t in 0..seq_len {
            self.eviction_hidden_ring
                .push(final_f32_all[t * h..(t + 1) * h].to_vec());
        }
        if max_evicted > 0 {
            self.total_evicted_tokens += max_evicted as u64;
            let cap = sink + window;
            while self.eviction_hidden_ring.len() > cap && self.eviction_hidden_ring.len() > sink {
                let evicted_vec = self.eviction_hidden_ring.remove(sink);
                if self.limits.enable_quat_memory {
                    self.quat_mem.absorb_evicted(&evicted_vec);
                }
            }
        }

        let mut last_h = final_f32_all[(seq_len - 1) * h..seq_len * h].to_vec();
        if self.limits.enable_quat_memory && self.quat_mem.evicted_tokens_absorbed > 0 {
            let q_delta = self.quat_mem.readout_delta();
            for j in 0..h {
                last_h[j] += q_delta[j];
            }
        }

        let logits = self.project_logits_with_ttt(&last_h)?;

        let spec_extra = if speculative_pair && seq_len == 2 {
            let mut pos0_h = final_f32_all[0..h].to_vec();
            if self.limits.enable_quat_memory && self.quat_mem.evicted_tokens_absorbed > 0 {
                let q_delta = self.quat_mem.readout_delta();
                for j in 0..h {
                    pos0_h[j] += q_delta[j];
                }
            }
            let pos0_logits = self.project_logits_with_ttt(&pos0_h)?;
            let hyper0 = hidden_states.narrow(1, 0, 1)?.reshape((1, 1, hc_h))?;
            let hyper1 = hidden_states.narrow(1, 1, 1)?.reshape((1, 1, hc_h))?;
            Some((pos0_logits, hyper0, hyper1))
        } else {
            None
        };

        if seq_len == 1 && !speculative_pair {
            self.total_tokens_generated += 1;
            self.total_decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((last_h, logits, spec_extra))
    }

    fn rollback_second_token(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            match &mut layer.attn {
                AttnBlock::Linear(lin) => lin.rollback_to_t0(),
                AttnBlock::FullQsa(qsa) => qsa.rollback_to_t0()?,
            }
        }
        for (l_idx, ck) in &self.saved_ple_t0 {
            if let Some(ple) = &mut self.layers[*l_idx].ple {
                ple.restore_checkpoint(ck);
            }
        }
        self.logical_pos = self.logical_pos.saturating_sub(1);
        let _ = self.eviction_hidden_ring.pop();
        Ok(())
    }

    /// Runs the 1-layer official `MTP` head on `(pre_mixer_hyper [1, K, 8192], next_tokens [K])`
    /// using verified `Formula A` (`nh4 @ fc_hidden^T + ne @ fc_embedding^T`) and returns last `[H]`.
    fn run_mtp_forward(&mut self, pre_mixer_hyper: &Tensor, next_tokens: &[u32]) -> Result<Vec<f32>> {
        let k_len = next_tokens.len();
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let top_k = self.cfg.num_experts_per_tok;
        let norm_topk = self.cfg.norm_topk_prob;
        let mass_cutoff = self.limits.router_mass_cutoff;
        let sink = self.limits.kv_sink_tokens;
        let window = self.limits.kv_window_tokens;

        let mut emb_buf = Vec::with_capacity(k_len * h);
        for &tok in next_tokens {
            let row = self.store.lookup_embed_row(&self.embed_key, tok as usize, h)?;
            emb_buf.extend_from_slice(&row);
        }
        let emb_t = Tensor::from_vec(emb_buf, (1, k_len, h), &self.device)?.to_dtype(self.compute_dtype)?;

        let mtp_pos = self.mtp_head.as_ref().unwrap().mtp_pos;
        let (cos_t, sin_t, cos_f32, sin_f32) = self.compute_rope_cos_sin(mtp_pos, k_len)?;

        let mtp = self.mtp_head.as_mut().unwrap();
        let ne = grouped_rms_norm_1plus(&emb_t, &mtp.pre_fc_norm_embedding, 1, h, mtp.eps)?
            .reshape((k_len, h))?
            .matmul(&mtp.fc_embedding.t()?)?
            .reshape((1, k_len, 1, h))?;
        let nh4 = grouped_rms_norm_1plus(pre_mixer_hyper, &mtp.pre_fc_norm_hidden, hc, h, mtp.eps)?
            .reshape((k_len * hc, h))?
            .matmul(&mtp.fc_hidden.t()?)?
            .reshape((1, k_len, hc, h))?;
        let mut mtp_hyper = nh4.broadcast_add(&ne)?.reshape((1, k_len, hc * h))?;

        let (attn_in, attn_inj) = mtp.attn_hc.forward(&mtp_hyper)?;
        let (attn_out, _) =
            mtp.attn
                .forward(&attn_in, &cos_t, &sin_t, &cos_f32, &sin_f32, sink, window, false)?;
        mtp_hyper = mtp
            .attn_hc
            .combine(&mtp_hyper, &attn_out, attn_inj.as_ref().unwrap())?;

        let (mlp_in, mlp_inj) = mtp.mlp_hc.forward(&mtp_hyper)?;
        let mlp_in_2d = mlp_in.reshape((k_len, h))?;
        let router_logits = mlp_in_2d.matmul(&mtp.router_w.t()?)?.to_dtype(DType::F32)?;
        let router_probs = candle_nn::ops::softmax_last_dim(&router_logits)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let num_exp = self.cfg.num_experts;
        let mut assignments = Vec::with_capacity(k_len);
        for t in 0..k_len {
            let probs_t = &router_probs[t * num_exp..(t + 1) * num_exp];
            assignments.push(route_experts_with_mass_cutoff(
                probs_t,
                top_k,
                norm_topk,
                mass_cutoff,
            ));
        }
        let shared_out = mtp.shared_expert.forward(&mlp_in_2d)?;
        let mtp_exp_layer = mtp.mtp_expert_layer_idx;
        let routed_out =
            self.expert_store
                .forward_routed_experts_hybrid(mtp_exp_layer, &mlp_in_2d, &assignments)?;
        let mlp_out = (routed_out + shared_out)?.reshape((1, k_len, h))?;
        let mtp = self.mtp_head.as_mut().unwrap();
        mtp_hyper = mtp
            .mlp_hc
            .combine(&mtp_hyper, &mlp_out, mlp_inj.as_ref().unwrap())?;
        let (mixed, _) = mtp.hc_mixer.forward(&mtp_hyper)?;
        mtp.mtp_pos += k_len;

        let all_f32 = mixed.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(all_f32[(k_len - 1) * h..k_len * h].to_vec())
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.cfg.eos_token_id.contains(token) || matches!(token, 248044 | 248046)
    }

    // A retained chat can switch between greedy and sampling. A serial
    // segment may have skipped the draft cache. Do not splice across that gap.
    fn mtp_ready(&self) -> bool {
        self.limits.paired_mtp_allowed() && self.mtp_head.as_ref().is_some_and(|head| {
            head.mtp_pos + usize::from(self.pending_mtp_catchup.is_some())
                == self.logical_pos.saturating_sub(1)
        })
    }

    fn advance_draft_head(&mut self, committed_tok: u32) -> Result<Vec<f32>> {
        let current = self.last_pre_mixer_hyper.take().context("missing MTP prefix")?;
        if let Some((previous, token)) = self.pending_mtp_catchup.take() {
            let pair = Tensor::cat(&[&previous, &current], 1)?;
            self.run_mtp_forward(&pair, &[token, committed_tok])
        } else {
            self.run_mtp_forward(&current, &[committed_tok])
        }
    }

    /// The target sampler owns the next token. MTP only decides which part
    /// of a paired forward can be retained without recomputation.
    pub fn step_decode_auto(&mut self, committed_tok: u32, allow_bonus: bool) -> Result<Step> {
        if !allow_bonus
            || !self.mtp_ready()
            || self.last_pre_mixer_hyper.is_none()
            || !pair_fits(self.logical_pos, self.limits.kv_sink_tokens, self.limits.kv_window_tokens)
        {
            let (_, logits) = self.forward_tokens(&[committed_tok])?;
            return Ok(Step::Serial(logits));
        }

        let t_step = Instant::now();
        let mtp_h = self.advance_draft_head(committed_tok)?;
        let draft_logits = self.project_logits_with_ttt(&mtp_h)?;
        let draft_g2 = sample_top_p(&draft_logits, 0.0, 1.0);
        self.mtp_drafted_steps += 1;

        let (_, logits_pos1, extra) = self.forward_core(&[committed_tok, draft_g2], true)?;
        let (logits_pos0, hyper0, hyper1) = extra.context("missing pair logits")?;
        let target = self.sample_next_token(&logits_pos0);
        let step = Step::verified(draft_g2, target, self.is_eos(target), logits_pos1);
        if matches!(step, Step::Accepted { .. }) {
            self.mtp_accepted_tokens += 1;
            self.total_tokens_generated += 2;
            self.last_pre_mixer_hyper = Some(hyper1);
            self.pending_mtp_catchup = Some((hyper0, target));
        } else {
            self.rollback_second_token()?;
            self.total_tokens_generated += 1;
            self.last_pre_mixer_hyper = Some(hyper0);
            self.pending_mtp_catchup = None;
        }
        self.total_decode_ms += t_step.elapsed().as_secs_f64() * 1000.0;
        Ok(step)
    }

    pub fn sample_next_token(&self, logits: &[f32]) -> u32 {
        sample_top_p(logits, self.limits.temperature, self.limits.top_p)
    }

    pub fn telemetry_json(&self) -> serde_json::Value {
        let tier: TierTelemetry = self.expert_store.telemetry();
        let ple_stats: Vec<serde_json::Value> = self
            .layers
            .iter()
            .filter_map(|l| {
                l.ple.as_ref().map(|p| {
                    serde_json::json!({
                        "layer_idx": l.layer_idx,
                        "shards": p.table.num_shards(),
                        "lookups": p.table.total_lookups.load(std::sync::atomic::Ordering::Relaxed),
                        "bytes_read": p.table.total_bytes_read.load(std::sync::atomic::Ordering::Relaxed),
                        "weight_scale": p.table.weight_scale,
                    })
                })
            })
            .collect();
        let avg_tok_s = if self.total_decode_ms > 0.0 {
            (self.total_tokens_generated as f64) * 1000.0 / self.total_decode_ms
        } else {
            0.0
        };
        serde_json::json!({
            "backend": "qwen4_hyperstream_safetensors",
            "model_name": self.model_name,
            "is_fp8": self.is_fp8,
            "num_layers": self.cfg.num_hidden_layers,
            "num_experts": self.cfg.num_experts,
            "top_k": self.cfg.num_experts_per_tok,
            "logical_pos": self.logical_pos,
            "total_evicted_tokens": self.total_evicted_tokens,
            "total_tokens_generated": self.total_tokens_generated,
            "avg_decode_tok_s": avg_tok_s,
            "mapped_disk_gib": (self.store.total_mapped_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            "tier_store": tier,
            "ple_engram": ple_stats,
            "quat_memory": self.quat_mem.status_summary(),
            "ttt_adapter": {
                "revision": self.fast_adapter.revision,
                "rank": self.fast_adapter.rank,
                "active_vocab_entries": self.fast_adapter.active_vocab_count(),
                "snapshots": self.fast_adapter.snapshots.len(),
            },
            "mtp_speculative": {
                "available": self.mtp_head.is_some(),
                "requested": self.limits.enable_mtp_speculative,
                "enabled": self.mtp_ready(),
                "experimental_greedy_mtp": self.limits.experimental_greedy_mtp,
                "router_mass_cutoff": self.limits.router_mass_cutoff,
                "drafted_steps": self.mtp_drafted_steps,
                "accepted_tokens": self.mtp_accepted_tokens,
                "acceptance_rate_pct": if self.mtp_drafted_steps > 0 {
                    (self.mtp_accepted_tokens as f64) * 100.0 / (self.mtp_drafted_steps as f64)
                } else {
                    0.0
                },
            },
        })
    }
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

fn apply_partial_rope_tensor(
    x: &Tensor,   // [1, H, T, D]
    cos: &Tensor, // [T, rotary_dim]
    sin: &Tensor, // [T, rotary_dim]
    rotary_dim: usize,
) -> candle_core::Result<Tensor> {
    let (_b, _h, _t, d) = x.dims4()?;
    let half = rotary_dim / 2;
    let x_rope = x.narrow(3, 0, rotary_dim)?;
    let x1 = x_rope.narrow(3, 0, half)?;
    let x2 = x_rope.narrow(3, half, half)?;
    let rot_half = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
    let c = cos.unsqueeze(0)?.unsqueeze(0)?;
    let s = sin.unsqueeze(0)?.unsqueeze(0)?;
    let rotated = (x_rope.broadcast_mul(&c)? + rot_half.broadcast_mul(&s)?)?;
    if rotary_dim == d {
        Ok(rotated)
    } else {
        let nope = x.narrow(3, rotary_dim, d - rotary_dim)?;
        Tensor::cat(&[&rotated, &nope], 3)
    }
}

fn apply_partial_rope_inplace(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let rdim = cos.len();
    let half = rdim / 2;
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[half + i];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x1 * c - x2 * s;
        vec[half + i] = x2 * c + x1 * s;
    }
}

pub fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= GREEDY_TEMPERATURE {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let inv_t = 1.0 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cdf = 0.0f32;
    let mut cut = probs.len();
    for (i, &(_, p)) in probs.iter().enumerate() {
        cdf += p;
        if cdf >= top_p {
            cut = i + 1;
            break;
        }
    }
    probs.truncate(cut.max(1));
    let renorm: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
    let mut r = rand::random::<f32>() * renorm;
    for (idx, p) in probs {
        r -= p;
        if r <= 0.0 {
            return idx as u32;
        }
    }
    0
}

#[cfg(test)]
#[path = "mtp_cache_tests.rs"]
mod mtp_cache_tests;
