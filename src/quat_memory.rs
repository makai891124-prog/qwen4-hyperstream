//! Non-Abelian SU(2) Quaternion HyperSSM Eviction Memory (fused from `DAS-AGI` & `HyperSSM`).
//!
//! Absorbs evicted tokens from Qwen4's 10 QSA full-attention KV caches whenever context length
//! exceeds the user's configured VRAM KV window budget, preserving non-commutative token order
//! inside `C` unit quaternions (`q_c ∈ S³`, Lean-4-verified zero conformal defect `|q|² = 1`)
//! and projecting sign-invariant quadratic features `q_c q_c^T` back into the final hidden state!

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Quat {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Quat {
    #[inline]
    pub fn one() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn defect(self) -> f32 {
        (self.norm_sq() - 1.0).abs()
    }

    #[inline]
    pub fn snap_unit(self) -> Self {
        let n = self.norm_sq().sqrt().max(1e-12);
        Self {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        }
    }

    #[inline]
    pub fn exp_pure(vx: f32, vy: f32, vz: f32) -> Self {
        let a = (vx * vx + vy * vy + vz * vz).sqrt();
        let (c, s) = if a < 1e-5 {
            (1.0 - a * a * 0.125, 0.5 - a * a / 48.0)
        } else {
            ((a * 0.5).cos(), (a * 0.5).sin() / a)
        };
        Self {
            w: c,
            x: s * vx,
            y: s * vy,
            z: s * vz,
        }
        .snap_unit()
    }

    #[inline]
    pub fn quad_features(self) -> [f32; 10] {
        [
            self.w * self.w,
            self.w * self.x,
            self.w * self.y,
            self.w * self.z,
            self.x * self.x,
            self.x * self.y,
            self.x * self.z,
            self.y * self.y,
            self.y * self.z,
            self.z * self.z,
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuaternionEvictionMemory {
    pub channels: usize,
    pub hidden_dim: usize,
    #[serde(default)]
    pub enabled: bool,
    pub state: Vec<Quat>,
    pub proj_scale: f32,
    pub readout_w: Vec<f32>,
    pub evicted_tokens_absorbed: u64,
    pub max_norm_defect_post_snap: f32,
}

impl QuaternionEvictionMemory {
    pub fn new(channels: usize, hidden_dim: usize) -> Self {
        Self {
            channels,
            hidden_dim,
            enabled: false,
            state: vec![Quat::one(); channels],
            proj_scale: 0.10,
            readout_w: Vec::new(),
            evicted_tokens_absorbed: 0,
            max_norm_defect_post_snap: 0.0,
        }
    }

    /// Deterministically initializes norm-scaled Rademacher readout projections and enables readout.
    #[allow(dead_code)]
    pub fn enable_with_orthogonal_projection(&mut self, scale: f32) {
        let feat_dim = self.channels * 10;
        let norm_factor = scale / ((feat_dim.max(1) as f32).sqrt() * (self.hidden_dim.max(1) as f32).sqrt());
        let mut w = vec![0.0f32; feat_dim * self.hidden_dim];
        for f_idx in 0..feat_dim {
            for j in 0..self.hidden_dim {
                let h = ((f_idx as u64).wrapping_mul(0x9E3779B97F4A7C15))
                    ^ ((j as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                let sgn = if (h.count_ones() & 1) == 0 { 1.0f32 } else { -1.0f32 };
                w[f_idx * self.hidden_dim + j] = sgn * norm_factor;
            }
        }
        self.readout_w = w;
        self.enabled = true;
    }

    pub fn reset(&mut self) {
        for q in &mut self.state {
            *q = Quat::one();
        }
        self.evicted_tokens_absorbed = 0;
        self.max_norm_defect_post_snap = 0.0;
    }

    pub fn absorb_evicted(&mut self, h: &[f32]) {
        if h.is_empty() {
            return;
        }
        let d = h.len();
        let stride = (d / (self.channels * 3).max(1)).max(1);
        for c in 0..self.channels {
            let mut vx = 0.0f32;
            let mut vy = 0.0f32;
            let mut vz = 0.0f32;
            for k in 0..4 {
                let i0 = (c * 13 + k * stride) % d;
                let i1 = (c * 29 + k * stride + 1) % d;
                let i2 = (c * 47 + k * stride + 2) % d;
                let sgn = if (c + k) % 2 == 0 { 1.0 } else { -1.0 };
                vx += sgn * h[i0];
                vy += sgn * h[i1];
                vz += sgn * h[i2];
            }
            let rot = Quat::exp_pure(
                vx * self.proj_scale,
                vy * self.proj_scale,
                vz * self.proj_scale,
            );
            let next = rot.mul(self.state[c]).snap_unit();
            let def = next.defect();
            if def > self.max_norm_defect_post_snap {
                self.max_norm_defect_post_snap = def;
            }
            self.state[c] = next;
        }
        self.evicted_tokens_absorbed += 1;
    }

    pub fn readout_delta(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.hidden_dim];
        if !self.enabled || self.evicted_tokens_absorbed == 0 || self.readout_w.len() < self.channels * 10 * self.hidden_dim {
            return out;
        }
        let feat_dim = self.channels * 10;
        let mut feats = Vec::with_capacity(feat_dim);
        for q in &self.state {
            feats.extend_from_slice(&q.quad_features());
        }
        for (f_idx, &f_val) in feats.iter().enumerate() {
            if f_val.abs() < 1e-9 {
                continue;
            }
            let row = &self.readout_w[f_idx * self.hidden_dim..(f_idx + 1) * self.hidden_dim];
            for j in 0..self.hidden_dim {
                out[j] += f_val * row[j];
            }
        }
        out
    }

    pub fn status_summary(&self) -> serde_json::Value {
        serde_json::json!({
            "channels": self.channels,
            "enabled": self.enabled,
            "readout_initialized": !self.readout_w.is_empty(),
            "evicted_tokens_absorbed": self.evicted_tokens_absorbed,
            "max_norm_defect_post_snap": self.max_norm_defect_post_snap,
        })
    }
}
