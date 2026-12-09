//! Zero-Copy Multi-Shard Safetensors Memory-Mapped Store (`memmap2`).
//!
//! Mounts all 33 shards of `Qwen/Qwen4-35B-A3B` (105.85 GiB BF16) or `Qwen/Qwen4-35B-A3B-FP8`
//! (56.05 GiB FP8) in milliseconds with ZERO upfront physical RAM allocation — OS virtual memory
//! maps the NVMe files lazily and serves exact byte slices for:
//! - Hot Core tensors promoted directly onto RTX 4070 Ti SUPER GPU VRAM
//! - Warm MoE Experts promoted into DDR5 RAM or GPU LFU cache
//! - Cold MoE Experts & 20.48B N-gram PLE/Engram shards read directly from NVMe mmap!

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use crate::fp8::{bf16_bytes_to_f32, f16_bytes_to_f32, f32_bytes_to_f32, i64_bytes_to_i64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDType {
    BF16,
    F16,
    F32,
    F8E4M3,
    I64,
    I32,
    U8,
}

impl StDType {
    pub fn from_str(s: &str) -> Result<Self> {
        match s {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            other => bail!("unsupported safetensors dtype: {}", other),
        }
    }

    pub fn elem_size(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F8E4M3 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: StDType,
    pub shape: Vec<usize>,
    /// Absolute byte offset inside the mapped shard file (already includes 8 + header_len).
    pub byte_start: usize,
    pub byte_end: usize,
}

impl TensorMeta {
    pub fn num_bytes(&self) -> usize {
        self.byte_end - self.byte_start
    }

    #[allow(dead_code)]
    pub fn num_elems(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[allow(dead_code)]
pub struct SafetensorsMmapStore {
    pub model_dir: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    shards: Vec<Mmap>,
    pub tensors: HashMap<String, TensorMeta>,
    pub total_mapped_bytes: u64,
}

impl SafetensorsMmapStore {
    /// Open either a sharded HF directory (`model.safetensors.index.json`), a directory with
    /// `*.safetensors` files, or a single `.safetensors` file.
    pub fn open(model_dir: &Path) -> Result<Self> {
        let mut shard_names: Vec<String> = Vec::new();
        let index_path = model_dir.join("model.safetensors.index.json");

        if model_dir.is_file() {
            let parent = model_dir.parent().unwrap_or(Path::new(".")).to_path_buf();
            let fname = model_dir
                .file_name()
                .context("invalid safetensors file path")?
                .to_string_lossy()
                .to_string();
            return Self::open_shards(parent, vec![fname]);
        }

        if index_path.exists() {
            let raw = fs::read_to_string(&index_path)
                .with_context(|| format!("failed reading {}", index_path.display()))?;
            let idx: IndexJson = serde_json::from_str(&raw)?;
            let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
            uniq.sort();
            uniq.dedup();
            shard_names = uniq;
        } else {
            for entry in fs::read_dir(model_dir)
                .with_context(|| format!("failed listing {}", model_dir.display()))?
            {
                let entry = entry?;
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    shard_names.push(entry.file_name().to_string_lossy().to_string());
                }
            }
            shard_names.sort();
        }

        if shard_names.is_empty() {
            bail!("no .safetensors shards found in {}", model_dir.display());
        }

        Self::open_shards(model_dir.to_path_buf(), shard_names)
    }

    fn open_shards(model_dir: PathBuf, shard_names: Vec<String>) -> Result<Self> {
        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::new();
        let mut total_mapped_bytes = 0u64;

        for (shard_idx, name) in shard_names.iter().enumerate() {
            let path = model_dir.join(name);
            let file = File::open(&path)
                .with_context(|| format!("failed opening safetensors shard {}", path.display()))?;
            let file_len = file.metadata()?.len();
            total_mapped_bytes += file_len;

            // SAFETY: safetensors weight files are immutable read-only checkpoints on disk.
            let mmap = unsafe {
                Mmap::map(&file).with_context(|| format!("mmap failed for {}", path.display()))?
            };
            if mmap.len() < 8 {
                bail!("corrupt safetensors shard (too small): {}", path.display());
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8 + hdr_len;
            if data_base > mmap.len() {
                bail!(
                    "corrupt safetensors header length {} > file len {} in {}",
                    hdr_len,
                    mmap.len(),
                    path.display()
                );
            }
            let hdr_json: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&mmap[8..data_base]).with_context(|| {
                    format!("failed parsing safetensors JSON header in {}", path.display())
                })?;

            for (k, v) in hdr_json {
                if k == "__metadata__" {
                    continue;
                }
                let raw_t: RawTensorHeader = serde_json::from_value(v)
                    .with_context(|| format!("invalid tensor header for {}", k))?;
                let dtype = StDType::from_str(&raw_t.dtype)?;
                let byte_start = data_base + raw_t.data_offsets[0];
                let byte_end = data_base + raw_t.data_offsets[1];
                if byte_end > mmap.len() {
                    bail!(
                        "tensor {} offset {}..{} out of bounds for {}",
                        k,
                        byte_start,
                        byte_end,
                        path.display()
                    );
                }
                tensors.insert(
                    k,
                    TensorMeta {
                        shard_idx,
                        dtype,
                        shape: raw_t.shape,
                        byte_start,
                        byte_end,
                    },
                );
            }

            shard_paths.push(path);
            shards.push(mmap);
        }

        Ok(Self {
            model_dir,
            shard_paths,
            shards,
            tensors,
            total_mapped_bytes,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor not found in safetensors index: {}", name))
    }

    /// Zero-copy raw byte slice directly by pre-resolved `(shard_idx, byte_start, byte_end)` (O(1), zero HashMap!).
    #[inline]
    pub fn raw_span(&self, shard_idx: usize, byte_start: usize, byte_end: usize) -> &[u8] {
        &self.shards[shard_idx][byte_start..byte_end]
    }

    /// Zero-copy raw byte slice directly backed by NVMe `mmap`.
    #[allow(dead_code)]
    #[inline]
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self.meta(name)?;
        Ok(&self.shards[m.shard_idx][m.byte_start..m.byte_end])
    }

    /// Zero-copy byte sub-slice for a specific row or expert slice inside a tensor.
    #[inline]
    pub fn raw_subslice(&self, name: &str, rel_start: usize, rel_len: usize) -> Result<&[u8]> {
        let m = self.meta(name)?;
        let start = m.byte_start + rel_start;
        let end = start + rel_len;
        if end > m.byte_end {
            bail!(
                "subslice {}..{} out of bounds for tensor {} ({} bytes)",
                rel_start,
                rel_start + rel_len,
                name,
                m.num_bytes()
            );
        }
        Ok(&self.shards[m.shard_idx][start..end])
    }

    /// Read a tensor directly into a `Vec<f32>` on CPU (supports BF16, F16, F32).
    pub fn load_vec_f32(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = &self.shards[m.shard_idx][m.byte_start..m.byte_end];
        match m.dtype {
            StDType::BF16 => Ok(bf16_bytes_to_f32(raw)),
            StDType::F16 => Ok(f16_bytes_to_f32(raw)),
            StDType::F32 => Ok(f32_bytes_to_f32(raw)),
            other => bail!("cannot load_vec_f32 on tensor {} of dtype {:?}", name, other),
        }
    }

    /// Read an `I64` buffer tensor into `Vec<i64>` (used for PLE multipliers/offsets/vocab sizes).
    pub fn load_vec_i64(&self, name: &str) -> Result<Vec<i64>> {
        let m = self.meta(name)?;
        if m.dtype != StDType::I64 {
            bail!("expected I64 for {}, got {:?}", name, m.dtype);
        }
        Ok(i64_bytes_to_i64(
            &self.shards[m.shard_idx][m.byte_start..m.byte_end],
        ))
    }

    /// Load a tensor onto a Candle `Device` (CUDA GPU or CPU) with target compute `DType`.
    /// Alignment-safe: uses zero-copy `bytemuck::cast_slice` when pointer alignment matches,
    /// and safely copies unaligned mixed-dtype safetensors slices without panicking.
    pub fn load_tensor(&self, name: &str, device: &Device, target_dtype: DType) -> Result<Tensor> {
        let m = self.meta(name)?;
        let raw = &self.shards[m.shard_idx][m.byte_start..m.byte_end];
        let ptr = raw.as_ptr() as usize;
        let t = match m.dtype {
            StDType::BF16 => {
                if ptr % std::mem::align_of::<bf16>() == 0 {
                    let slice: &[bf16] = bytemuck::cast_slice(raw);
                    Tensor::from_slice(slice, m.shape.as_slice(), device)?
                } else {
                    let vals: Vec<bf16> = raw
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Tensor::from_vec(vals, m.shape.as_slice(), device)?
                }
            }
            StDType::F16 => {
                if ptr % std::mem::align_of::<f16>() == 0 {
                    let slice: &[f16] = bytemuck::cast_slice(raw);
                    Tensor::from_slice(slice, m.shape.as_slice(), device)?
                } else {
                    let vals: Vec<f16> = raw
                        .chunks_exact(2)
                        .map(|c| f16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    Tensor::from_vec(vals, m.shape.as_slice(), device)?
                }
            }
            StDType::F32 => {
                if ptr % std::mem::align_of::<f32>() == 0 {
                    let slice: &[f32] = bytemuck::cast_slice(raw);
                    Tensor::from_slice(slice, m.shape.as_slice(), device)?
                } else {
                    let vals = f32_bytes_to_f32(raw);
                    Tensor::from_vec(vals, m.shape.as_slice(), device)?
                }
            }
            other => bail!(
                "load_tensor does not directly materialize {:?} tensor {} — use FP8 dequantizer",
                other,
                name
            ),
        };
        if t.dtype() != target_dtype {
            Ok(t.to_dtype(target_dtype)?)
        } else {
            Ok(t)
        }
    }

    /// Resolve a tensor name trying both `model.language_model.*` (multimodal HF checkpoint)
    /// and `model.*` (text-only checkpoint).
    pub fn resolve_key(&self, suffix: &str) -> Option<String> {
        let candidates = [
            format!("model.language_model.{}", suffix),
            format!("model.{}", suffix),
            suffix.to_string(),
        ];
        for c in candidates {
            if self.tensors.contains_key(&c) {
                return Some(c);
            }
        }
        None
    }

    /// Read a single token embedding row `[hidden_size]` in `f32` directly from mmap (zero RAM/VRAM copy).
    pub fn lookup_embed_row(&self, key: &str, token_id: usize, hidden_size: usize) -> Result<Vec<f32>> {
        let m = self.meta(key)?;
        let esz = m.dtype.elem_size();
        let row_bytes = hidden_size * esz;
        let raw = self.raw_subslice(key, token_id * row_bytes, row_bytes)?;
        match m.dtype {
            StDType::BF16 => Ok(bf16_bytes_to_f32(raw)),
            StDType::F16 => Ok(f16_bytes_to_f32(raw)),
            StDType::F32 => Ok(f32_bytes_to_f32(raw)),
            other => bail!("unsupported embed_tokens dtype {:?}", other),
        }
    }
}
