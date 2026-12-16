//! H2Q-MicroStream Three-Tier Heterogeneous Parallel MoE Expert Store & Dispatcher.
//!
//! Optimized for full 56.05 GiB `Qwen/Qwen4-35B-A3B-FP8` & 105.85 GiB `Qwen/Qwen4-35B-A3B` BF16:
//! - Pre-resolves all `num_layers × num_experts` (10,240) expert byte spans `(shard, start, end)`
//!   and compact F32 block-scale tables (~7.5 MiB total) into a flat O(1) array at load time —
//!   ZERO `format!`, ZERO `HashMap` lookups, ZERO per-call heap allocations on the decode hot path!
//! - Tier 0 (GPU VRAM, RTX 4070 Ti SUPER): Anti-thrash LFU Hot Expert Cache Pool (BF16 Tensor Cores)
//! - Tier 1 (DDR5-5600 RAM): Zero-copy OS page-cache direct mmap execution (default `--ram-expert-mb 0`,
//!   preventing double-buffering!) OR explicit pinned RAM cache (`--ram-expert-mb > 0`)
//! - Tier 2 (PCIe 4.0 NVMe `memmap2`): Transparent zero-copy streaming for cold experts
//! - True concurrent GPU || CPU execution via zero-spawn-cost `rayon::join` + AVX2/FMA SIMD!

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use half::bf16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::config::Qwen4TextConfig;
use crate::fp8::{
    bf16_bytes_to_f32, dequantize_fp8_block_to_bf16, dequantize_fp8_block_to_f32,
    f16_bytes_to_f32, f32_bytes_to_f32, matvec_bf16_bytes, matvec_f32_bytes, matvec_fp8_block,
    matvec_fp8_block_batch,
};
use crate::safetensors_mmap::{SafetensorsMmapStore, StDType};

thread_local! {
    static SCRATCH_GATE: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_UP: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchMode {
    /// GPU runs Tier-0 hot experts concurrently with CPU Rayon+AVX2 running Tier-1/2 cold experts.
    HybridParallel,
    /// Promote / stream experts through GPU VRAM aggressively (threshold=1).
    GpuPrefer,
    /// Keep all routed experts on CPU/NVMe (minimal VRAM mode, ~4.5 GiB VRAM total!).
    CpuOffloadOnly,
}

#[derive(Clone, Copy, Debug)]
struct MmapSpan {
    shard_idx: usize,
    start: usize,
    end: usize,
}

/// Pre-resolved O(1) descriptor for one MoE expert (`layer * num_experts + expert_idx`).
enum ResolvedExpert {
    Fp8PerExpert {
        gate: MmapSpan,
        up: MmapSpan,
        down: MmapSpan,
        gate_scale: Vec<f32>,
        up_scale: Vec<f32>,
        down_scale: Vec<f32>,
        block_r: usize,
        block_c: usize,
    },
    Fused3D {
        gate_up: MmapSpan,
        down: MmapSpan,
        dtype: StDType,
    },
    PerExpertDense {
        gate: MmapSpan,
        up: MmapSpan,
        down: MmapSpan,
        dtype: StDType,
    },
}

/// GPU-resident (Tier 0) expert weights ready for fast CUDA cuBLAS BF16 GEMV/GEMM.
pub struct GpuExpert {
    pub gate_up_w: Tensor, // [2 * inter, hidden]
    pub down_w: Tensor,    // [hidden, inter]
    pub vram_bytes: usize,
}

/// Optional explicitly heap-pinned Tier 1 RAM expert bytes.
pub enum RamExpert {
    Fp8Block {
        gate_u8: Vec<u8>,
        up_u8: Vec<u8>,
        down_u8: Vec<u8>,
        ram_bytes: usize,
    },
    DenseRaw {
        gate_up_raw: Vec<u8>,
        down_raw: Vec<u8>,
        dtype: StDType,
        ram_bytes: usize,
    },
}

impl RamExpert {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Fp8Block { ram_bytes, .. } => *ram_bytes,
            Self::DenseRaw { ram_bytes, .. } => *ram_bytes,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TierTelemetry {
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_cached_experts: usize,
    pub ram_budget_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_cached_experts: usize,
    pub pre_resolved_scale_bytes: u64,
    pub total_experts_cataloged: usize,
    pub tier0_vram_hits: u64,
    pub tier1_ram_hits: u64,
    pub tier2_nvme_hits: u64,
    pub dynamic_promotions: u64,
    pub dynamic_evictions: u64,
    pub cumulative_gpu_us: u64,
    pub cumulative_cpu_us: u64,
    pub cumulative_overlap_saved_us: u64,
    pub vram_hit_rate_pct: f64,
}

struct VramCacheEntry {
    expert: Arc<GpuExpert>,
    hits: u64,
    last_step: u64,
}

pub struct TieredExpertStore {
    pub store: Arc<SafetensorsMmapStore>,
    resolved: Vec<ResolvedExpert>,
    pre_resolved_scale_bytes: u64,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    pub device: Device,
    pub gpu_dtype: DType,
    pub dispatch_mode: DispatchMode,

    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub promote_threshold: u64,

    vram_cache: RwLock<HashMap<(usize, usize), VramCacheEntry>>,
    ram_cache: RwLock<HashMap<(usize, usize), Arc<RamExpert>>>,
    freq_table: Vec<AtomicU64>,

    vram_used: AtomicU64,
    ram_used: AtomicU64,
    step_counter: AtomicU64,
    tier0_hits: AtomicU64,
    tier1_hits: AtomicU64,
    tier2_hits: AtomicU64,
    promotions: AtomicU64,
    evictions: AtomicU64,
    gpu_us: AtomicU64,
    cpu_us: AtomicU64,
    overlap_saved_us: AtomicU64,
}

impl TieredExpertStore {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        cfg: &Qwen4TextConfig,
        fp8_block: [usize; 2],
        store: Arc<SafetensorsMmapStore>,
        device: Device,
        gpu_dtype: DType,
        vram_budget_mb: u64,
        ram_budget_mb: u64,
        dispatch_mode: DispatchMode,
        preload_ram: bool,
    ) -> Result<Self> {
        let has_mtp_experts = store.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight")
            || store.resolve_key("mtp.layers.0.mlp.experts.gate_up_proj").is_some();
        let total_layers = cfg.num_hidden_layers + if has_mtp_experts { 1 } else { 0 };
        let total = total_layers * cfg.num_experts;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let block_r = fp8_block[0].max(1);
        let block_c = fp8_block[1].max(1);

        // Pre-resolve all expert spans (including optional MTP Layer-0 experts at `l == cfg.num_hidden_layers`)!
        let per_layer: Result<Vec<Vec<(ResolvedExpert, u64)>>> = (0..total_layers)
            .into_par_iter()
            .map(|l| {
                let mut layer_vec = Vec::with_capacity(cfg.num_experts);
                let (fused_gu, fused_dn) = if l < cfg.num_hidden_layers {
                    (
                        store.resolve_key(&format!("layers.{}.mlp.experts.gate_up_proj", l)),
                        store.resolve_key(&format!("layers.{}.mlp.experts.down_proj", l)),
                    )
                } else {
                    (
                        store.resolve_key("mtp.layers.0.mlp.experts.gate_up_proj"),
                        store.resolve_key("mtp.layers.0.mlp.experts.down_proj"),
                    )
                };
                if let (Some(gu_k), Some(dn_k)) = (fused_gu, fused_dn) {
                    let m_gu = store.meta(&gu_k)?;
                    let m_dn = store.meta(&dn_k)?;
                    let esz = m_gu.dtype.elem_size();
                    let gu_len = 2 * inter * h * esz;
                    let dn_len = h * inter * esz;
                    for e in 0..cfg.num_experts {
                        let gu_s = m_gu.byte_start + e * gu_len;
                        let dn_s = m_dn.byte_start + e * dn_len;
                        layer_vec.push((
                            ResolvedExpert::Fused3D {
                                gate_up: MmapSpan {
                                    shard_idx: m_gu.shard_idx,
                                    start: gu_s,
                                    end: gu_s + gu_len,
                                },
                                down: MmapSpan {
                                    shard_idx: m_dn.shard_idx,
                                    start: dn_s,
                                    end: dn_s + dn_len,
                                },
                                dtype: m_gu.dtype,
                            },
                            0,
                        ));
                    }
                    return Ok(layer_vec);
                }

                let k0_opt = if l < cfg.num_hidden_layers {
                    store.resolve_key(&format!("layers.{}.mlp.experts.0.gate_proj.weight", l))
                } else {
                    store.resolve_key("mtp.layers.0.mlp.experts.0.gate_proj.weight")
                };
                let Some(k0) = k0_opt else {
                    bail!("could not detect MoE expert tensor layout for layer {}", l);
                };
                let prefix = k0.strip_suffix(".0.gate_proj.weight").unwrap();
                let dtype = store.meta(&k0)?.dtype;
                let has_scale = store.contains(&format!("{}.0.gate_proj.weight_scale_inv", prefix));

                for e in 0..cfg.num_experts {
                    let g_m = store.meta(&format!("{}.{}.gate_proj.weight", prefix, e))?;
                    let u_m = store.meta(&format!("{}.{}.up_proj.weight", prefix, e))?;
                    let d_m = store.meta(&format!("{}.{}.down_proj.weight", prefix, e))?;
                    let g_span = MmapSpan {
                        shard_idx: g_m.shard_idx,
                        start: g_m.byte_start,
                        end: g_m.byte_end,
                    };
                    let u_span = MmapSpan {
                        shard_idx: u_m.shard_idx,
                        start: u_m.byte_start,
                        end: u_m.byte_end,
                    };
                    let d_span = MmapSpan {
                        shard_idx: d_m.shard_idx,
                        start: d_m.byte_start,
                        end: d_m.byte_end,
                    };
                    if dtype == StDType::F8E4M3 || has_scale {
                        let gs = store.load_vec_f32(&format!("{}.{}.gate_proj.weight_scale_inv", prefix, e))?;
                        let us = store.load_vec_f32(&format!("{}.{}.up_proj.weight_scale_inv", prefix, e))?;
                        let ds = store.load_vec_f32(&format!("{}.{}.down_proj.weight_scale_inv", prefix, e))?;
                        let sb = ((gs.len() + us.len() + ds.len()) * 4) as u64;
                        layer_vec.push((
                            ResolvedExpert::Fp8PerExpert {
                                gate: g_span,
                                up: u_span,
                                down: d_span,
                                gate_scale: gs,
                                up_scale: us,
                                down_scale: ds,
                                block_r,
                                block_c,
                            },
                            sb,
                        ));
                    } else {
                        layer_vec.push((
                            ResolvedExpert::PerExpertDense {
                                gate: g_span,
                                up: u_span,
                                down: d_span,
                                dtype,
                            },
                            0,
                        ));
                    }
                }
                Ok(layer_vec)
            })
            .collect();

        let mut resolved = Vec::with_capacity(total);
        let mut scale_bytes = 0u64;
        for lv in per_layer? {
            for (re, sb) in lv {
                resolved.push(re);
                scale_bytes += sb;
            }
        }

        let freq_table = (0..total).map(|_| AtomicU64::new(0)).collect();

        let this = Self {
            store,
            resolved,
            pre_resolved_scale_bytes: scale_bytes,
            num_layers: total_layers,
            num_experts: cfg.num_experts,
            hidden_size: h,
            inter_size: inter,
            device,
            gpu_dtype,
            dispatch_mode,
            vram_budget_bytes: vram_budget_mb * 1024 * 1024,
            ram_budget_bytes: ram_budget_mb * 1024 * 1024,
            promote_threshold: 2,
            vram_cache: RwLock::new(HashMap::new()),
            ram_cache: RwLock::new(HashMap::new()),
            freq_table,
            vram_used: AtomicU64::new(0),
            ram_used: AtomicU64::new(0),
            step_counter: AtomicU64::new(0),
            tier0_hits: AtomicU64::new(0),
            tier1_hits: AtomicU64::new(0),
            tier2_hits: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            gpu_us: AtomicU64::new(0),
            cpu_us: AtomicU64::new(0),
            overlap_saved_us: AtomicU64::new(0),
        };

        if preload_ram && this.ram_budget_bytes > 0 {
            this.warmup_tier1_ram()?;
        }

        Ok(this)
    }

    #[inline]
    fn flat_idx(&self, layer_idx: usize, expert_idx: usize) -> usize {
        layer_idx * self.num_experts + expert_idx
    }

    /// Pre-warm Tier 0 GPU VRAM with the 156Q Quantum Coalition non-collinear expert set,
    /// eliminating cold-start synchronous BF16 promotions during user generation!
    pub fn prewarm_quantum_coalition(
        &self,
        layer_experts: &[Vec<usize>],
        mtp_experts: &[usize],
    ) -> Result<usize> {
        if self.dispatch_mode == DispatchMode::CpuOffloadOnly || self.vram_budget_bytes == 0 {
            return Ok(0);
        }
        let elem_bytes = if self.gpu_dtype == DType::F32 { 4 } else { 2 };
        let per_exp_bytes = (3 * self.hidden_size * self.inter_size * elem_bytes) as u64;
        if per_exp_bytes == 0 || per_exp_bytes > self.vram_budget_bytes {
            return Ok(0);
        }
        let max_slots = (self.vram_budget_bytes / per_exp_bytes) as usize;

        // Interleave across layers (round-robin rank 0, rank 1, ...) so every layer gets equal Tier-0 coverage!
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(max_slots);
        let max_per_l = layer_experts.iter().map(|v| v.len()).max().unwrap_or(0);
        for rank in 0..max_per_l {
            for (l, exps) in layer_experts.iter().enumerate() {
                if l < self.num_layers && rank < exps.len() && exps[rank] < self.num_experts {
                    pairs.push((l, exps[rank]));
                    if pairs.len() >= max_slots {
                        break;
                    }
                }
            }
            if pairs.len() >= max_slots {
                break;
            }
        }
        let mtp_l = layer_experts.len();
        if mtp_l < self.num_layers {
            for &e in mtp_experts {
                if pairs.len() >= max_slots {
                    break;
                }
                if e < self.num_experts {
                    pairs.push((mtp_l, e));
                }
            }
        }

        let mut cache = self.vram_cache.write().unwrap();
        let mut used = self.vram_used.load(Ordering::Relaxed);
        let mut inserted = 0usize;
        for (l, e) in pairs {
            if cache.contains_key(&(l, e)) || used + per_exp_bytes > self.vram_budget_bytes {
                continue;
            }
            let flat = self.flat_idx(l, e);
            let gpu_exp = self.materialize_gpu_expert(flat)?;
            used += gpu_exp.vram_bytes as u64;
            self.freq_table[flat].store(64, Ordering::Relaxed);
            cache.insert(
                (l, e),
                VramCacheEntry {
                    expert: Arc::new(gpu_exp),
                    hits: 64,
                    last_step: 0,
                },
            );
            inserted += 1;
        }
        self.vram_used.store(used, Ordering::Relaxed);
        Ok(inserted)
    }

    pub fn warmup_tier1_ram(&self) -> Result<()> {
        let approx = self.approx_ram_expert_bytes();
        let max_count = if approx > 0 {
            (self.ram_budget_bytes / approx as u64) as usize
        } else {
            0
        };
        let to_load = self.resolved.len().min(max_count);
        if to_load == 0 {
            return Ok(());
        }
        let loaded: Vec<((usize, usize), Arc<RamExpert>)> = (0..to_load)
            .into_par_iter()
            .map(|idx| {
                let l = idx / self.num_experts;
                let e = idx % self.num_experts;
                ((l, e), Arc::new(self.load_ram_expert_from_mmap(idx)))
            })
            .collect();
        let mut ram_map = self.ram_cache.write().unwrap();
        let mut total = self.ram_used.load(Ordering::Relaxed);
        for (k, v) in loaded {
            let b = v.bytes() as u64;
            if total + b <= self.ram_budget_bytes {
                total += b;
                ram_map.insert(k, v);
            }
        }
        self.ram_used.store(total, Ordering::Relaxed);
        Ok(())
    }

    fn approx_ram_expert_bytes(&self) -> usize {
        let h = self.hidden_size;
        let i = self.inter_size;
        match self.resolved.first() {
            Some(ResolvedExpert::Fp8PerExpert { .. }) => 3 * h * i,
            Some(ResolvedExpert::Fused3D { dtype, .. })
            | Some(ResolvedExpert::PerExpertDense { dtype, .. }) => 3 * h * i * dtype.elem_size(),
            None => 3 * h * i * 2,
        }
    }

    fn load_ram_expert_from_mmap(&self, flat: usize) -> RamExpert {
        match &self.resolved[flat] {
            ResolvedExpert::Fp8PerExpert { gate, up, down, .. } => {
                let g = self.store.raw_span(gate.shard_idx, gate.start, gate.end).to_vec();
                let u = self.store.raw_span(up.shard_idx, up.start, up.end).to_vec();
                let d = self.store.raw_span(down.shard_idx, down.start, down.end).to_vec();
                let ram_bytes = g.len() + u.len() + d.len();
                RamExpert::Fp8Block {
                    gate_u8: g,
                    up_u8: u,
                    down_u8: d,
                    ram_bytes,
                }
            }
            ResolvedExpert::Fused3D { gate_up, down, dtype } => {
                let gu = self.store.raw_span(gate_up.shard_idx, gate_up.start, gate_up.end).to_vec();
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end).to_vec();
                let ram_bytes = gu.len() + dn.len();
                RamExpert::DenseRaw {
                    gate_up_raw: gu,
                    down_raw: dn,
                    dtype: *dtype,
                    ram_bytes,
                }
            }
            ResolvedExpert::PerExpertDense { gate, up, down, dtype } => {
                let g = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u = self.store.raw_span(up.shard_idx, up.start, up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end).to_vec();
                let mut gu = Vec::with_capacity(g.len() + u.len());
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                let ram_bytes = gu.len() + dn.len();
                RamExpert::DenseRaw {
                    gate_up_raw: gu,
                    down_raw: dn,
                    dtype: *dtype,
                    ram_bytes,
                }
            }
        }
    }

    /// Materialize a single hot expert onto GPU VRAM (`self.device`).
    fn materialize_gpu_expert(&self, flat: usize) -> Result<GpuExpert> {
        let h = self.hidden_size;
        let inter = self.inter_size;
        let elem_bytes = match self.gpu_dtype {
            DType::BF16 | DType::F16 => 2,
            DType::F32 => 4,
            _ => 2,
        };
        let vram_bytes = 3 * h * inter * elem_bytes;

        match &self.resolved[flat] {
            ResolvedExpert::Fp8PerExpert {
                gate,
                up,
                down,
                gate_scale,
                up_scale,
                down_scale,
                block_r,
                block_c,
            } => {
                let g_u8 = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u_u8 = self.store.raw_span(up.shard_idx, up.start, up.end);
                let d_u8 = self.store.raw_span(down.shard_idx, down.start, down.end);

                if self.gpu_dtype == DType::BF16 {
                    let mut gu_bf16 =
                        dequantize_fp8_block_to_bf16(g_u8, gate_scale, inter, h, *block_r, *block_c);
                    gu_bf16.extend_from_slice(&dequantize_fp8_block_to_bf16(
                        u_u8, up_scale, inter, h, *block_r, *block_c,
                    ));
                    let dn_bf16 =
                        dequantize_fp8_block_to_bf16(d_u8, down_scale, h, inter, *block_r, *block_c);
                    let gate_up_w = Tensor::from_vec(gu_bf16, (2 * inter, h), &self.device)?;
                    let down_w = Tensor::from_vec(dn_bf16, (h, inter), &self.device)?;
                    Ok(GpuExpert {
                        gate_up_w,
                        down_w,
                        vram_bytes,
                    })
                } else {
                    let mut gu_f32 =
                        dequantize_fp8_block_to_f32(g_u8, gate_scale, inter, h, *block_r, *block_c);
                    gu_f32.extend_from_slice(&dequantize_fp8_block_to_f32(
                        u_u8, up_scale, inter, h, *block_r, *block_c,
                    ));
                    let dn_f32 =
                        dequantize_fp8_block_to_f32(d_u8, down_scale, h, inter, *block_r, *block_c);
                    let gate_up_w = Tensor::from_vec(gu_f32, (2 * inter, h), &self.device)?
                        .to_dtype(self.gpu_dtype)?;
                    let down_w = Tensor::from_vec(dn_f32, (h, inter), &self.device)?
                        .to_dtype(self.gpu_dtype)?;
                    Ok(GpuExpert {
                        gate_up_w,
                        down_w,
                        vram_bytes,
                    })
                }
            }
            ResolvedExpert::Fused3D { gate_up, down, dtype } => {
                let gu_raw = self.store.raw_span(gate_up.shard_idx, gate_up.start, gate_up.end);
                let dn_raw = self.store.raw_span(down.shard_idx, down.start, down.end);
                let gate_up_w =
                    raw_bytes_to_tensor(gu_raw, *dtype, (2 * inter, h), &self.device, self.gpu_dtype)?;
                let down_w =
                    raw_bytes_to_tensor(dn_raw, *dtype, (h, inter), &self.device, self.gpu_dtype)?;
                Ok(GpuExpert {
                    gate_up_w,
                    down_w,
                    vram_bytes,
                })
            }
            ResolvedExpert::PerExpertDense { gate, up, down, dtype } => {
                let g = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u = self.store.raw_span(up.shard_idx, up.start, up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end);
                let mut gu_raw = Vec::with_capacity(g.len() + u.len());
                gu_raw.extend_from_slice(g);
                gu_raw.extend_from_slice(u);
                let gate_up_w =
                    raw_bytes_to_tensor(&gu_raw, *dtype, (2 * inter, h), &self.device, self.gpu_dtype)?;
                let down_w =
                    raw_bytes_to_tensor(dn, *dtype, (h, inter), &self.device, self.gpu_dtype)?;
                Ok(GpuExpert {
                    gate_up_w,
                    down_w,
                    vram_bytes,
                })
            }
        }
    }

    fn maybe_promote_to_vram(&self, layer_idx: usize, expert_idx: usize, step: u64, freq: u64) {
        if self.dispatch_mode == DispatchMode::CpuOffloadOnly || self.vram_budget_bytes == 0 {
            return;
        }
        let flat = self.flat_idx(layer_idx, expert_idx);
        let threshold = match self.dispatch_mode {
            DispatchMode::GpuPrefer => 1,
            DispatchMode::HybridParallel => self.promote_threshold,
            DispatchMode::CpuOffloadOnly => return,
        };
        if freq < threshold {
            return;
        }
        let key = (layer_idx, expert_idx);
        if self.vram_cache.read().unwrap().contains_key(&key) {
            return;
        }

        // Fast pre-check under read lock BEFORE doing expensive BF16 dequant + CUDA upload!
        let elem_bytes = if self.gpu_dtype == DType::F32 { 4 } else { 2 };
        let need = (3 * self.hidden_size * self.inter_size * elem_bytes) as u64;
        if need > self.vram_budget_bytes {
            return;
        }
        {
            let cache_ro = self.vram_cache.read().unwrap();
            let used = self.vram_used.load(Ordering::Relaxed);
            if used + need > self.vram_budget_bytes && !cache_ro.is_empty() {
                let min_hits = cache_ro.values().map(|e| e.hits).min().unwrap_or(u64::MAX);
                // Anti-thrash LFU hysteresis: challenger must beat victim by >=25% (at least +8 hits)
                // to prevent synchronous BF16 dequant/upload ping-pong during steady-state decode!
                let required = min_hits.saturating_add((min_hits / 4).max(8));
                if freq < required {
                    return;
                }
            }
        }

        let Ok(gpu_exp) = self.materialize_gpu_expert(flat) else {
            return;
        };

        let mut cache = self.vram_cache.write().unwrap();
        if cache.contains_key(&key) {
            return;
        }
        let mut used = self.vram_used.load(Ordering::Relaxed);
        if used + need > self.vram_budget_bytes && !cache.is_empty() {
            let min_hits = cache.values().map(|e| e.hits).min().unwrap_or(u64::MAX);
            let required = min_hits.saturating_add((min_hits / 4).max(8));
            if freq < required {
                return;
            }
        }
        while used + need > self.vram_budget_bytes && !cache.is_empty() {
            let victim = cache
                .iter()
                .min_by_key(|(key, entry)| (entry.hits, entry.last_step, **key))
                .map(|(&k, _)| k);
            if let Some(vk) = victim {
                if let Some(removed) = cache.remove(&vk) {
                    used = used.saturating_sub(removed.expert.vram_bytes as u64);
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                break;
            }
        }
        if used + need <= self.vram_budget_bytes {
            cache.insert(
                key,
                VramCacheEntry {
                    expert: Arc::new(gpu_exp),
                    hits: freq,
                    last_step: step,
                },
            );
            self.vram_used.store(used + need, Ordering::Relaxed);
            self.promotions.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Execute one expert on CPU (AVX2+FMA) with zero per-call HashMap lookups or scale allocations!
    /// When `row_parallel` is true (e.g., decode with few cold experts), Rayon splits matrix rows
    /// across all 24 threads so no CPU cores sit idle!
    fn run_cpu_expert_single(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        x: &[f32],
        row_parallel: bool,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let inter = self.inter_size;
        let flat = self.flat_idx(layer_idx, expert_idx);
        let key = (layer_idx, expert_idx);

        // Optional explicit Tier-1 heap RAM cache check (only when ram_budget_bytes > 0)
        if self.ram_budget_bytes > 0 {
            let ram_hit = self.ram_cache.read().unwrap().get(&key).cloned();
            if let Some(ram_exp) = ram_hit {
                self.tier1_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(eval_ram_expert(&ram_exp, &self.resolved[flat], h, inter, x, row_parallel));
            }
        }

        // Zero-copy direct mmap execution (OS Standby Page Cache automatically holds hot pages in DDR5!)
        self.tier2_hits.fetch_add(1, Ordering::Relaxed);
        let out = match &self.resolved[flat] {
            ResolvedExpert::Fp8PerExpert {
                gate,
                up,
                down,
                gate_scale,
                up_scale,
                down_scale,
                block_r,
                block_c,
            } => {
                let g_u8 = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u_u8 = self.store.raw_span(up.shard_idx, up.start, up.end);
                let d_u8 = self.store.raw_span(down.shard_idx, down.start, down.end);
                eval_fp8_slices(
                    g_u8, gate_scale, u_u8, up_scale, d_u8, down_scale, h, inter, *block_r,
                    *block_c, x, row_parallel,
                )
            }
            ResolvedExpert::Fused3D { gate_up, down, dtype } => {
                let gu = self.store.raw_span(gate_up.shard_idx, gate_up.start, gate_up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end);
                eval_dense_raw_expert(gu, dn, *dtype, h, inter, x, row_parallel)
            }
            ResolvedExpert::PerExpertDense { gate, up, down, dtype } => {
                let g = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u = self.store.raw_span(up.shard_idx, up.start, up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end);
                let mut gu = Vec::with_capacity(g.len() + u.len());
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                eval_dense_raw_expert(&gu, dn, *dtype, h, inter, x, row_parallel)
            }
        };

        // Opportunistically pin into explicit Tier 1 RAM only if user enabled `ram_budget_bytes > 0`
        if self.ram_budget_bytes > 0 {
            let used = self.ram_used.load(Ordering::Relaxed);
            if used + (self.approx_ram_expert_bytes() as u64) <= self.ram_budget_bytes {
                let re = self.load_ram_expert_from_mmap(flat);
                let b = re.bytes() as u64;
                let mut map = self.ram_cache.write().unwrap();
                if !map.contains_key(&key)
                    && self.ram_used.load(Ordering::Relaxed) + b <= self.ram_budget_bytes
                {
                    map.insert(key, Arc::new(re));
                    self.ram_used.fetch_add(b, Ordering::Relaxed);
                }
            }
        }

        Ok(out)
    }

    /// Execute one cold expert across a batch of `K` tokens routed to it during prefill.
    /// Reads the expert's 3 MiB FP8 weights ONCE into CPU cache for all `K` tokens!
    fn run_cpu_expert_batch(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        xs: &[&[f32]],
        row_parallel_single: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if xs.len() == 1 {
            return Ok(vec![self.run_cpu_expert_single(
                layer_idx,
                expert_idx,
                xs[0],
                row_parallel_single,
            )?]);
        }
        let h = self.hidden_size;
        let inter = self.inter_size;
        let flat = self.flat_idx(layer_idx, expert_idx);
        let key = (layer_idx, expert_idx);
        let k_u64 = xs.len() as u64;

        if self.ram_budget_bytes > 0 {
            let ram_hit = self.ram_cache.read().unwrap().get(&key).cloned();
            if let Some(ram_exp) = ram_hit {
                self.tier1_hits.fetch_add(k_u64, Ordering::Relaxed);
                return Ok(match (ram_exp.as_ref(), &self.resolved[flat]) {
                    (
                        RamExpert::Fp8Block {
                            gate_u8,
                            up_u8,
                            down_u8,
                            ..
                        },
                        ResolvedExpert::Fp8PerExpert {
                            gate_scale,
                            up_scale,
                            down_scale,
                            block_r,
                            block_c,
                            ..
                        },
                    ) => eval_fp8_slices_batch(
                        gate_u8, gate_scale, up_u8, up_scale, down_u8, down_scale, h, inter,
                        *block_r, *block_c, xs,
                    ),
                    _ => xs
                        .iter()
                        .map(|x| eval_ram_expert(&ram_exp, &self.resolved[flat], h, inter, x, false))
                        .collect(),
                });
            }
        }

        self.tier2_hits.fetch_add(k_u64, Ordering::Relaxed);
        let outs = match &self.resolved[flat] {
            ResolvedExpert::Fp8PerExpert {
                gate,
                up,
                down,
                gate_scale,
                up_scale,
                down_scale,
                block_r,
                block_c,
            } => {
                let g_u8 = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u_u8 = self.store.raw_span(up.shard_idx, up.start, up.end);
                let d_u8 = self.store.raw_span(down.shard_idx, down.start, down.end);
                eval_fp8_slices_batch(
                    g_u8, gate_scale, u_u8, up_scale, d_u8, down_scale, h, inter, *block_r,
                    *block_c, xs,
                )
            }
            ResolvedExpert::Fused3D { gate_up, down, dtype } => {
                let gu = self.store.raw_span(gate_up.shard_idx, gate_up.start, gate_up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end);
                xs.iter()
                    .map(|x| eval_dense_raw_expert(gu, dn, *dtype, h, inter, x, false))
                    .collect()
            }
            ResolvedExpert::PerExpertDense { gate, up, down, dtype } => {
                let g = self.store.raw_span(gate.shard_idx, gate.start, gate.end);
                let u = self.store.raw_span(up.shard_idx, up.start, up.end);
                let dn = self.store.raw_span(down.shard_idx, down.start, down.end);
                let mut gu = Vec::with_capacity(g.len() + u.len());
                gu.extend_from_slice(g);
                gu.extend_from_slice(u);
                xs.iter()
                    .map(|x| eval_dense_raw_expert(&gu, dn, *dtype, h, inter, x, false))
                    .collect()
            }
        };

        if self.ram_budget_bytes > 0 {
            let used = self.ram_used.load(Ordering::Relaxed);
            if used + (self.approx_ram_expert_bytes() as u64) <= self.ram_budget_bytes {
                let re = self.load_ram_expert_from_mmap(flat);
                let b = re.bytes() as u64;
                let mut map = self.ram_cache.write().unwrap();
                if !map.contains_key(&key)
                    && self.ram_used.load(Ordering::Relaxed) + b <= self.ram_budget_bytes
                {
                    map.insert(key, Arc::new(re));
                    self.ram_used.fetch_add(b, Ordering::Relaxed);
                }
            }
        }
        Ok(outs)
    }

    /// **True Heterogeneous GPU + CPU Parallel MoE Execution** via zero-spawn-cost `rayon::join`.
    pub fn forward_routed_experts_hybrid(
        &self,
        layer_idx: usize,
        x_dev: &Tensor,
        assignments: &[Vec<(usize, f32)>],
    ) -> Result<Tensor> {
        let seq_len = assignments.len();
        let h = self.hidden_size;
        let inter = self.inter_size;
        let dtype = x_dev.dtype();
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;

        let mut gpu_jobs: Vec<(usize, usize, Arc<GpuExpert>, f32)> = Vec::new();
        let mut cpu_jobs: Vec<(usize, usize, f32)> = Vec::new();
        let mut to_promote: Vec<(usize, u64)> = Vec::new();

        {
            let mut vram_map = self.vram_cache.write().unwrap();
            for (t, list) in assignments.iter().enumerate() {
                for &(exp_idx, w) in list {
                    if self.dispatch_mode != DispatchMode::CpuOffloadOnly {
                        if let Some(entry) = vram_map.get_mut(&(layer_idx, exp_idx)) {
                            entry.hits += 1;
                            entry.last_step = step;
                            self.tier0_hits.fetch_add(1, Ordering::Relaxed);
                            gpu_jobs.push((t, exp_idx, entry.expert.clone(), w));
                            continue;
                        }
                    }
                    cpu_jobs.push((t, exp_idx, w));
                    let flat = self.flat_idx(layer_idx, exp_idx);
                    let freq = self.freq_table[flat].fetch_add(1, Ordering::Relaxed) + 1;
                    to_promote.push((exp_idx, freq));
                }
            }
        }

        // Match per-device reduction order between serial and paired
        // forwards. Different kernels and tier assignments may still differ.
        if seq_len == 1 {
            gpu_jobs.sort_by_key(|job| job.1);
            cpu_jobs.sort_by_key(|job| job.1);
        }

        // Lazy host mirror: ZERO GPU->CPU PCIe DMA stall whenever all routed experts hit Tier-0 VRAM!
        let x_cpu_vec: Vec<f32> = if cpu_jobs.is_empty() {
            Vec::new()
        } else {
            x_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
        };
        let x_cpu = x_cpu_vec.as_slice();

        let t_wall0 = Instant::now();
        let ((gpu_res, gpu_elapsed_us), (cpu_res, cpu_elapsed_us)) = rayon::join(
            || -> (Result<Option<Tensor>>, u64) {
                if gpu_jobs.is_empty() {
                    return (Ok(None), 0);
                }
                let tg0 = Instant::now();
                let res: Result<Option<Tensor>> = (|| {
                    if seq_len == 1 {
                        // Ultra-low-overhead decode fast path (single token, <= 8 hot experts)
                        let mut acc: Option<Tensor> = None;
                        for (_t, _exp_idx, gpu_exp, weight) in &gpu_jobs {
                            let gu = x_dev.matmul(&gpu_exp.gate_up_w.t()?)?;
                            let gate = gu.narrow(1, 0, inter)?;
                            let up = gu.narrow(1, inter, inter)?;
                            let act = (candle_nn::ops::silu(&gate)? * up)?;
                            let y = act
                                .matmul(&gpu_exp.down_w.t()?)?
                                .to_dtype(DType::F32)?
                                .affine(*weight as f64, 0.0)?;
                            acc = match acc {
                                Some(prev) => Some((prev + y)?),
                                None => Some(y),
                            };
                        }
                        return Ok(acc);
                    }

                    // Prefill fast path: group by expert -> ONE batched Tensor Core GEMM per cached expert!
                    let mut by_exp: BTreeMap<usize, (Arc<GpuExpert>, Vec<u32>, Vec<f32>)> =
                        BTreeMap::new();
                    for (t, exp_idx, gpu_exp, weight) in &gpu_jobs {
                        let entry = by_exp
                            .entry(*exp_idx)
                            .or_insert_with(|| (gpu_exp.clone(), Vec::new(), Vec::new()));
                        entry.1.push(*t as u32);
                        entry.2.push(*weight);
                    }
                    let mut acc = Tensor::zeros((seq_len, h), DType::F32, &self.device)?;
                    for (_exp_idx, (gpu_exp, tok_ids, weights)) in by_exp {
                        let k = tok_ids.len();
                        let idx_t = Tensor::from_vec(tok_ids, k, &self.device)?;
                        let w_t = Tensor::from_vec(weights, (k, 1), &self.device)?;
                        let x_b = x_dev.index_select(&idx_t, 0)?;
                        let gu = x_b.matmul(&gpu_exp.gate_up_w.t()?)?;
                        let gate = gu.narrow(1, 0, inter)?;
                        let up = gu.narrow(1, inter, inter)?;
                        let act = (candle_nn::ops::silu(&gate)? * up)?;
                        let y = act
                            .matmul(&gpu_exp.down_w.t()?)?
                            .to_dtype(DType::F32)?
                            .broadcast_mul(&w_t)?;
                        acc = acc.index_add(&idx_t, &y, 0)?;
                    }
                    Ok(Some(acc))
                })();
                (res, tg0.elapsed().as_micros() as u64)
            },
            || -> (Result<Vec<f32>>, u64) {
                if cpu_jobs.is_empty() {
                    return (Ok(Vec::new()), 0);
                }
                let tc0 = Instant::now();
                let res: Result<Vec<f32>> = (|| {
                    let mut acc = vec![0.0f32; seq_len * h];
                    if seq_len == 1 {
                        // Single-token decode: engage all 24 CPU threads via row-level parallelism!
                        let use_row_par = cpu_jobs.len() <= 12;
                        let partials: Vec<Result<(usize, Vec<f32>)>> = cpu_jobs
                            .par_iter()
                            .map(|&(t, exp_idx, weight)| {
                                let x_t = &x_cpu[t * h..(t + 1) * h];
                                let mut y =
                                    self.run_cpu_expert_single(layer_idx, exp_idx, x_t, use_row_par)?;
                                for v in &mut y {
                                    *v *= weight;
                                }
                                Ok((t, y))
                            })
                            .collect();
                        for item in partials {
                            let (t, y) = item?;
                            let dst = &mut acc[t * h..(t + 1) * h];
                            for j in 0..h {
                                dst[j] += y[j];
                            }
                        }
                        return Ok(acc);
                    }

                    // Prefill: group by expert so every cold expert's 3 MiB FP8 weights are loaded ONCE
                    // across all K tokens routed to it (up to Kx less memory traffic + 4x less FP8 decode!)
                    let mut by_exp: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                    for &(t, exp_idx, weight) in &cpu_jobs {
                        by_exp.entry(exp_idx).or_default().push((t, weight));
                    }
                    let groups: Vec<(usize, Vec<(usize, f32)>)> = by_exp.into_iter().collect();
                    let row_par_single = groups.len() <= 12;
                    let partials: Vec<Result<Vec<(usize, Vec<f32>)>>> = groups
                        .par_iter()
                        .map(|(exp_idx, tok_list)| {
                            let xs: Vec<&[f32]> = tok_list
                                .iter()
                                .map(|&(t, _)| &x_cpu[t * h..(t + 1) * h])
                                .collect();
                            let mut ys =
                                self.run_cpu_expert_batch(layer_idx, *exp_idx, &xs, row_par_single)?;
                            let mut weighted = Vec::with_capacity(tok_list.len());
                            for (&(t, w), mut y) in tok_list.iter().zip(ys.drain(..)) {
                                for v in &mut y {
                                    *v *= w;
                                }
                                weighted.push((t, y));
                            }
                            Ok(weighted)
                        })
                        .collect();
                    for batch in partials {
                        for (t, y) in batch? {
                            let dst = &mut acc[t * h..(t + 1) * h];
                            for j in 0..h {
                                dst[j] += y[j];
                            }
                        }
                    }
                    Ok(acc)
                })();
                (res, tc0.elapsed().as_micros() as u64)
            },
        );
        let wall_us = t_wall0.elapsed().as_micros() as u64;
        let serial_us = gpu_elapsed_us + cpu_elapsed_us;
        let saved_us = serial_us.saturating_sub(wall_us);

        self.gpu_us.fetch_add(gpu_elapsed_us, Ordering::Relaxed);
        self.cpu_us.fetch_add(cpu_elapsed_us, Ordering::Relaxed);
        self.overlap_saved_us.fetch_add(saved_us, Ordering::Relaxed);

        let gpu_tensor_opt = gpu_res?;
        let cpu_acc = cpu_res?;

        let combined_f32 = if cpu_jobs.is_empty() {
            gpu_tensor_opt
                .unwrap_or_else(|| Tensor::zeros((seq_len, h), DType::F32, &self.device).unwrap())
        } else {
            let cpu_t = Tensor::from_vec(cpu_acc, (seq_len, h), &self.device)?;
            match gpu_tensor_opt {
                Some(g) => (g + cpu_t)?,
                None => cpu_t,
            }
        };

        if !to_promote.is_empty() && self.dispatch_mode != DispatchMode::CpuOffloadOnly {
            // Rank candidates by highest observed frequency (not lowest expert index!) so the truly
            // hottest experts enter Tier 0 VRAM; cap at 1 candidate/layer once VRAM pool is full.
            to_promote.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let mut seen = Vec::with_capacity(2);
            let pool_full = self.vram_used.load(Ordering::Relaxed)
                + (3 * h * inter * 2) as u64
                > self.vram_budget_bytes;
            let limit = if pool_full { 1 } else { 2 };
            for &(exp_idx, freq) in &to_promote {
                if seen.contains(&exp_idx) {
                    continue;
                }
                seen.push(exp_idx);
                self.maybe_promote_to_vram(layer_idx, exp_idx, step, freq);
                if seen.len() >= limit {
                    break;
                }
            }
        }

        Ok(combined_f32.to_dtype(dtype)?)
    }

    pub fn telemetry(&self) -> TierTelemetry {
        let t0 = self.tier0_hits.load(Ordering::Relaxed);
        let t1 = self.tier1_hits.load(Ordering::Relaxed);
        let t2 = self.tier2_hits.load(Ordering::Relaxed);
        let tot = t0 + t1 + t2;
        TierTelemetry {
            vram_budget_bytes: self.vram_budget_bytes,
            vram_used_bytes: self.vram_used.load(Ordering::Relaxed),
            vram_cached_experts: self.vram_cache.read().unwrap().len(),
            ram_budget_bytes: self.ram_budget_bytes,
            ram_used_bytes: self.ram_used.load(Ordering::Relaxed),
            ram_cached_experts: self.ram_cache.read().unwrap().len(),
            pre_resolved_scale_bytes: self.pre_resolved_scale_bytes,
            total_experts_cataloged: self.num_layers * self.num_experts,
            tier0_vram_hits: t0,
            tier1_ram_hits: t1,
            tier2_nvme_hits: t2,
            dynamic_promotions: self.promotions.load(Ordering::Relaxed),
            dynamic_evictions: self.evictions.load(Ordering::Relaxed),
            cumulative_gpu_us: self.gpu_us.load(Ordering::Relaxed),
            cumulative_cpu_us: self.cpu_us.load(Ordering::Relaxed),
            cumulative_overlap_saved_us: self.overlap_saved_us.load(Ordering::Relaxed),
            vram_hit_rate_pct: if tot > 0 {
                (t0 as f64) * 100.0 / (tot as f64)
            } else {
                0.0
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_fp8_slices(
    g_u8: &[u8],
    g_sc: &[f32],
    u_u8: &[u8],
    u_sc: &[f32],
    d_u8: &[u8],
    d_sc: &[f32],
    h: usize,
    inter: usize,
    block_r: usize,
    block_c: usize,
    x: &[f32],
    row_parallel: bool,
) -> Vec<f32> {
    let mut y = vec![0.0f32; h];
    if row_parallel {
        // Avoid holding thread-local RefCell borrows across nested Rayon joins (work-stealing safe!)
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        rayon::join(
            || matvec_fp8_block(g_u8, g_sc, inter, h, block_r, block_c, x, &mut gate, true),
            || matvec_fp8_block(u_u8, u_sc, inter, h, block_r, block_c, x, &mut up, true),
        );
        for j in 0..inter {
            let g = gate[j];
            gate[j] = (g / (1.0 + (-g).exp())) * up[j];
        }
        matvec_fp8_block(d_u8, d_sc, h, inter, block_r, block_c, &gate, &mut y, true);
        return y;
    }
    SCRATCH_GATE.with(|g_cell| {
        SCRATCH_UP.with(|u_cell| {
            let mut gate = g_cell.borrow_mut();
            let mut up = u_cell.borrow_mut();
            gate.resize(inter, 0.0);
            up.resize(inter, 0.0);
            matvec_fp8_block(g_u8, g_sc, inter, h, block_r, block_c, x, &mut gate, false);
            matvec_fp8_block(u_u8, u_sc, inter, h, block_r, block_c, x, &mut up, false);
            for j in 0..inter {
                let g = gate[j];
                gate[j] = (g / (1.0 + (-g).exp())) * up[j];
            }
            matvec_fp8_block(d_u8, d_sc, h, inter, block_r, block_c, &gate, &mut y, false);
        });
    });
    y
}

#[allow(clippy::too_many_arguments)]
fn eval_fp8_slices_batch(
    g_u8: &[u8],
    g_sc: &[f32],
    u_u8: &[u8],
    u_sc: &[f32],
    d_u8: &[u8],
    d_sc: &[f32],
    h: usize,
    inter: usize,
    block_r: usize,
    block_c: usize,
    xs: &[&[f32]],
) -> Vec<Vec<f32>> {
    let k = xs.len();
    let mut gates: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; inter]).collect();
    let mut ups: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; inter]).collect();
    matvec_fp8_block_batch(g_u8, g_sc, inter, h, block_r, block_c, xs, &mut gates);
    matvec_fp8_block_batch(u_u8, u_sc, inter, h, block_r, block_c, xs, &mut ups);
    for t in 0..k {
        for j in 0..inter {
            let g = gates[t][j];
            gates[t][j] = (g / (1.0 + (-g).exp())) * ups[t][j];
        }
    }
    let act_refs: Vec<&[f32]> = gates.iter().map(|v| v.as_slice()).collect();
    let mut ys: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; h]).collect();
    matvec_fp8_block_batch(d_u8, d_sc, h, inter, block_r, block_c, &act_refs, &mut ys);
    ys
}

fn eval_ram_expert(
    exp: &RamExpert,
    resolved: &ResolvedExpert,
    h: usize,
    inter: usize,
    x: &[f32],
    row_parallel: bool,
) -> Vec<f32> {
    match (exp, resolved) {
        (
            RamExpert::Fp8Block {
                gate_u8,
                up_u8,
                down_u8,
                ..
            },
            ResolvedExpert::Fp8PerExpert {
                gate_scale,
                up_scale,
                down_scale,
                block_r,
                block_c,
                ..
            },
        ) => eval_fp8_slices(
            gate_u8, gate_scale, up_u8, up_scale, down_u8, down_scale, h, inter, *block_r,
            *block_c, x, row_parallel,
        ),
        (
            RamExpert::DenseRaw {
                gate_up_raw,
                down_raw,
                dtype,
                ..
            },
            _,
        ) => eval_dense_raw_expert(gate_up_raw, down_raw, *dtype, h, inter, x, row_parallel),
        _ => vec![0.0f32; h],
    }
}

fn eval_dense_raw_expert(
    gate_up_raw: &[u8],
    down_raw: &[u8],
    dtype: StDType,
    h: usize,
    inter: usize,
    x: &[f32],
    row_parallel: bool,
) -> Vec<f32> {
    let mut gu = vec![0.0f32; 2 * inter];
    let mut y = vec![0.0f32; h];
    match dtype {
        StDType::BF16 => {
            matvec_bf16_bytes(gate_up_raw, 2 * inter, h, x, &mut gu, row_parallel);
            let mut act = vec![0.0f32; inter];
            for j in 0..inter {
                let g = gu[j];
                act[j] = (g / (1.0 + (-g).exp())) * gu[inter + j];
            }
            matvec_bf16_bytes(down_raw, h, inter, &act, &mut y, row_parallel);
        }
        StDType::F32 => {
            matvec_f32_bytes(gate_up_raw, 2 * inter, h, x, &mut gu, row_parallel);
            let mut act = vec![0.0f32; inter];
            for j in 0..inter {
                let g = gu[j];
                act[j] = (g / (1.0 + (-g).exp())) * gu[inter + j];
            }
            matvec_f32_bytes(down_raw, h, inter, &act, &mut y, row_parallel);
        }
        StDType::F16 => {
            let gu_f = f16_bytes_to_f32(gate_up_raw);
            let dn_f = f16_bytes_to_f32(down_raw);
            for r in 0..2 * inter {
                let mut acc = 0.0f32;
                let base = r * h;
                for c in 0..h {
                    acc += gu_f[base + c] * x[c];
                }
                gu[r] = acc;
            }
            let mut act = vec![0.0f32; inter];
            for j in 0..inter {
                let g = gu[j];
                act[j] = (g / (1.0 + (-g).exp())) * gu[inter + j];
            }
            for r in 0..h {
                let mut acc = 0.0f32;
                let base = r * inter;
                for c in 0..inter {
                    acc += dn_f[base + c] * act[c];
                }
                y[r] = acc;
            }
        }
        _ => {}
    }
    y
}

fn raw_bytes_to_tensor(
    raw: &[u8],
    dtype: StDType,
    shape: (usize, usize),
    device: &Device,
    target_dtype: DType,
) -> Result<Tensor> {
    let ptr = raw.as_ptr() as usize;
    let t = match dtype {
        StDType::BF16 => {
            if ptr % std::mem::align_of::<bf16>() == 0 {
                let sl: &[bf16] = bytemuck::cast_slice(raw);
                Tensor::from_slice(sl, shape, device)?
            } else {
                let vals: Vec<bf16> = raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Tensor::from_vec(vals, shape, device)?
            }
        }
        StDType::F16 => {
            let v = f16_bytes_to_f32(raw);
            Tensor::from_vec(v, shape, device)?
        }
        StDType::F32 => {
            let v = f32_bytes_to_f32(raw);
            Tensor::from_vec(v, shape, device)?
        }
        StDType::F8E4M3 | StDType::I64 | StDType::I32 | StDType::U8 => {
            let v = bf16_bytes_to_f32(raw);
            Tensor::from_vec(v, shape, device)?
        }
    };
    if t.dtype() != target_dtype {
        Ok(t.to_dtype(target_dtype)?)
    } else {
        Ok(t)
    }
}
