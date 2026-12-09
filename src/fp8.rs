//! High-Performance FP8 (E4M3FN) 128x128 Block-Scale & BF16 SIMD Matrix-Vector Kernels.
//!
//! Designed for Intel Core i7-14650HX (16C/24T, AVX2 + FMA) executing cold MoE experts directly
//! out of DDR5-5600 RAM or zero-copy NVMe `mmap` in parallel with RTX 4070 Ti SUPER GPU compute.
//!
//! Official `Qwen/Qwen4-35B-A3B-FP8` uses:
//! - E4M3FN (`F8_E4M3` in safetensors): 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits,
//!   NaN only at `0x7F` / `0xFF`, max finite value = `448.0`.
//! - Block-wise dequantization (`weight_block_size = [128, 128]`):
//!     `W_f32[r, c] = fp8_e4m3fn_to_f32(W_u8[r, c]) * scale_inv[r / 128, c / 128]`
//!   (Verified against Hugging Face FineGrainedFP8 / DeepSeek-style `weight_scale_inv` convention.)

use half::bf16;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Precomputed 256-entry exact FP8 E4M3FN -> f32 lookup table (1 KiB, fits in L1 cache permanently).
static FP8_E4M3FN_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
pub fn fp8_lut() -> &'static [f32; 256] {
    FP8_E4M3FN_LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for b in 0..256u32 {
            lut[b as usize] = decode_e4m3fn_scalar(b as u8);
        }
        lut
    })
}

/// Exact IEEE-like FP8 E4M3FN (OCP MX / NVIDIA Hopper-Ada `float8_e4m3fn`) decoder.
#[inline]
pub fn decode_e4m3fn_scalar(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as u32;
    if exp == 15 && mant == 7 {
        return 0.0; // NaN sanitized to 0 for safe dot-product accumulation
    }
    if exp == 0 {
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8) = (-1)^s * mant * 2^(-9)
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
        let scale = f32::from_bits(((exp - 7 + 127) as u32) << 23);
        sign * scale * (1.0f32 + (mant as f32) * 0.125f32)
    }
}

/// Encode f32 to FP8 E4M3FN (used by unit tests and quantization helpers).
#[allow(dead_code)]
pub fn encode_e4m3fn_scalar(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a == 0.0 {
        return sign;
    }
    let lut = fp8_lut();
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=126u8 {
        let err = (lut[code as usize] - a).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Dequantize a 2D FP8 E4M3FN matrix `[rows, cols]` with 128x128 block `scale_inv` `[s_rows, s_cols]`
/// into contiguous `f32` (used when promoting a hot expert from Tier 1/2 to GPU VRAM Tier 0).
pub fn dequantize_fp8_block_to_f32(
    weights_u8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
) -> Vec<f32> {
    let lut = fp8_lut();
    let s_cols = (cols + block_c - 1) / block_c;
    let mut out = vec![0.0f32; rows * cols];

    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
        let w_row = &weights_u8[r * cols..(r + 1) * cols];
        let sr = r / block_r;
        let s_row = &scales[sr * s_cols..];
        let mut c = 0usize;
        while c < cols {
            let sc = s_row[c / block_c];
            let end = (c + block_c).min(cols);
            for j in c..end {
                out_row[j] = lut[w_row[j] as usize] * sc;
            }
            c = end;
        }
    });
    out
}

/// Dequantize a 2D FP8 E4M3FN matrix directly into BF16 (`u16` raw bits) for compact GPU VRAM storage.
pub fn dequantize_fp8_block_to_bf16(
    weights_u8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
) -> Vec<bf16> {
    let lut = fp8_lut();
    let s_cols = (cols + block_c - 1) / block_c;
    let mut out = vec![bf16::ZERO; rows * cols];

    out.par_chunks_mut(cols).enumerate().for_each(|(r, out_row)| {
        let w_row = &weights_u8[r * cols..(r + 1) * cols];
        let sr = r / block_r;
        let s_row = &scales[sr * s_cols..];
        let mut c = 0usize;
        while c < cols {
            let sc = s_row[c / block_c];
            let end = (c + block_c).min(cols);
            for j in c..end {
                out_row[j] = bf16::from_f32(lut[w_row[j] as usize] * sc);
            }
            c = end;
        }
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fp8_block_avx2(w_row: &[u8], x: &[f32], s_row: &[f32], block_c: usize, lut: &[f32; 256]) -> f32 {
    use std::arch::x86_64::*;

    let cols = x.len();
    let mut total = 0.0f32;
    let mut c = 0usize;
    let mut sb = 0usize;

    while c < cols {
        let sc = *s_row.get_unchecked(sb);
        let end = (c + block_c).min(cols);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut j = c;

        while j + 16 <= end {
            let b = w_row.as_ptr().add(j);
            let w0 = _mm256_set_ps(
                *lut.get_unchecked(*b.add(7) as usize),
                *lut.get_unchecked(*b.add(6) as usize),
                *lut.get_unchecked(*b.add(5) as usize),
                *lut.get_unchecked(*b.add(4) as usize),
                *lut.get_unchecked(*b.add(3) as usize),
                *lut.get_unchecked(*b.add(2) as usize),
                *lut.get_unchecked(*b.add(1) as usize),
                *lut.get_unchecked(*b.add(0) as usize),
            );
            let w1 = _mm256_set_ps(
                *lut.get_unchecked(*b.add(15) as usize),
                *lut.get_unchecked(*b.add(14) as usize),
                *lut.get_unchecked(*b.add(13) as usize),
                *lut.get_unchecked(*b.add(12) as usize),
                *lut.get_unchecked(*b.add(11) as usize),
                *lut.get_unchecked(*b.add(10) as usize),
                *lut.get_unchecked(*b.add(9) as usize),
                *lut.get_unchecked(*b.add(8) as usize),
            );
            let x0 = _mm256_loadu_ps(x.as_ptr().add(j));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(j + 8));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            j += 16;
        }
        let sum_vec = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(sum_vec, 1);
        let lo = _mm256_castps256_ps128(sum_vec);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(s2, s2);
        let mut block_sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));

        while j < end {
            block_sum += *lut.get_unchecked(*w_row.get_unchecked(j) as usize) * *x.get_unchecked(j);
            j += 1;
        }
        total += block_sum * sc;
        c = end;
        sb += 1;
    }
    total
}

#[inline]
fn dot_fp8_block_scalar(w_row: &[u8], x: &[f32], s_row: &[f32], block_c: usize, lut: &[f32; 256]) -> f32 {
    let cols = x.len();
    let mut total = 0.0f32;
    let mut c = 0usize;
    let mut sb = 0usize;
    while c < cols {
        let sc = s_row[sb];
        let end = (c + block_c).min(cols);
        let mut acc = 0.0f32;
        for j in c..end {
            acc += lut[w_row[j] as usize] * x[j];
        }
        total += acc * sc;
        c = end;
        sb += 1;
    }
    total
}

/// Computes `y = W @ x` where `W` is `[rows, cols]` FP8 E4M3FN with `[block_r, block_c]` F32 scales.
/// Uses AVX2+FMA on x86_64 when available; automatically parallelized if `parallel` is true.
pub fn matvec_fp8_block(
    weights_u8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
    x: &[f32],
    out: &mut [f32],
    parallel: bool,
) {
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let lut = fp8_lut();
    let s_cols = (cols + block_c - 1) / block_c;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let compute_row = |r: usize| -> f32 {
        let w_row = &weights_u8[r * cols..(r + 1) * cols];
        let sr = r / block_r;
        let s_row = &scales[sr * s_cols..(sr + 1) * s_cols];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: feature-detected AVX2 + FMA above; slice lengths checked.
            return unsafe { dot_fp8_block_avx2(w_row, x, s_row, block_c, lut) };
        }
        dot_fp8_block_scalar(w_row, x, s_row, block_c, lut)
    };

    if parallel && rows >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = compute_row(r);
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = compute_row(r);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let cols = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut j = 0usize;
    let w_u16 = w_bytes.as_ptr() as *const u16;

    while j + 16 <= cols {
        // Load 8 u16 -> zero-extend to 8 u32 -> shift left 16 to exact f32 bits!
        let v0_16 = _mm_loadu_si128(w_u16.add(j) as *const __m128i);
        let v1_16 = _mm_loadu_si128(w_u16.add(j + 8) as *const __m128i);
        let v0_32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v0_16), 16);
        let v1_32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v1_16), 16);
        let w0 = _mm256_castsi256_ps(v0_32);
        let w1 = _mm256_castsi256_ps(v1_32);
        let x0 = _mm256_loadu_ps(x.as_ptr().add(j));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(j + 8));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        j += 16;
    }

    let sum_vec = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum_vec, 1);
    let lo = _mm256_castps256_ps128(sum_vec);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(s2, s2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf2));

    while j < cols {
        let bits = u16::from_le_bytes([*w_bytes.get_unchecked(2 * j), *w_bytes.get_unchecked(2 * j + 1)]);
        sum += f32::from_bits((bits as u32) << 16) * *x.get_unchecked(j);
        j += 1;
    }
    sum
}

/// Computes `y = W @ x` where `W` is `[rows, cols]` little-endian raw BF16 bytes (zero-copy from mmap!).
pub fn matvec_bf16_bytes(
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    parallel: bool,
) {
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let row_bytes = cols * 2;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let compute_row = |r: usize| -> f32 {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            return unsafe { dot_bf16_avx2(row, x) };
        }
        let mut acc = 0.0f32;
        for j in 0..cols {
            let bits = u16::from_le_bytes([row[2 * j], row[2 * j + 1]]);
            acc += f32::from_bits((bits as u32) << 16) * x[j];
        }
        acc
    };

    if parallel && rows >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = compute_row(r);
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = compute_row(r);
        }
    }
}

/// Computes `y = W @ x` where `W` is `[rows, cols]` little-endian raw F32 bytes.
pub fn matvec_f32_bytes(
    w_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    parallel: bool,
) {
    let row_bytes = cols * 4;
    let compute_row = |r: usize| -> f32 {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for j in 0..cols {
            let v = f32::from_le_bytes([row[4 * j], row[4 * j + 1], row[4 * j + 2], row[4 * j + 3]]);
            acc += v * x[j];
        }
        acc
    };
    if parallel && rows >= 256 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = compute_row(r);
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = compute_row(r);
        }
    }
}

/// Convert raw little-endian BF16 bytes into a `Vec<f32>`.
#[inline]
pub fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

/// Convert raw little-endian F16 bytes into a `Vec<f32>`.
#[inline]
pub fn f16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(half::f16::from_bits(bits).to_f32());
    }
    out
}

/// Convert raw little-endian F32 bytes into a `Vec<f32>`.
#[inline]
pub fn f32_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

/// Convert raw little-endian I64 bytes into a `Vec<i64>`.
#[inline]
pub fn i64_bytes_to_i64(raw: &[u8]) -> Vec<i64> {
    let n = raw.len() / 8;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(8) {
        out.push(i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3fn_exact_values() {
        assert_eq!(decode_e4m3fn_scalar(0x00), 0.0);
        assert_eq!(decode_e4m3fn_scalar(0x38), 1.0); // exp=7 (bias 7), mant=0 -> 1.0
        assert_eq!(decode_e4m3fn_scalar(0xB8), -1.0);
        assert_eq!(decode_e4m3fn_scalar(0x40), 2.0); // exp=8 -> 2.0
        assert_eq!(decode_e4m3fn_scalar(0x7E), 448.0); // exp=15, mant=6 -> 2^8 * 1.75 = 448.0
        assert_eq!(decode_e4m3fn_scalar(0x7F), 0.0); // NaN sanitized
    }

    #[test]
    fn test_matvec_fp8_avx2_matches_scalar() {
        let rows = 256;
        let cols = 256;
        let w: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + 11) % 126) as u8).collect();
        let scales = vec![0.125f32, 0.5, 0.25, 0.75]; // [2, 2] for 128x128 blocks
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let mut y_avx = vec![0.0f32; rows];
        matvec_fp8_block(&w, &scales, rows, cols, 128, 128, &x, &mut y_avx, true);

        let w_f32 = dequantize_fp8_block_to_f32(&w, &scales, rows, cols, 128, 128);
        for r in 0..rows {
            let mut ref_sum = 0.0f32;
            for c in 0..cols {
                ref_sum += w_f32[r * cols + c] * x[c];
            }
            let tol = 1e-5 * ref_sum.abs().max(1.0);
            assert!(
                (y_avx[r] - ref_sum).abs() <= tol,
                "row {} mismatch: avx={} ref={} tol={}",
                r,
                y_avx[r],
                ref_sum,
                tol
            );
        }
    }

    #[test]
    fn test_matvec_bf16_avx2_matches_scalar() {
        let rows = 128;
        let cols = 256;
        let mut w_bytes = Vec::with_capacity(rows * cols * 2);
        let mut w_f32 = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            let v = bf16::from_f32((((i % 97) as f32) - 48.0) * 0.03);
            w_f32.push(v.to_f32());
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut y = vec![0.0f32; rows];
        matvec_bf16_bytes(&w_bytes, rows, cols, &x, &mut y, false);
        for r in 0..rows {
            let mut ref_sum = 0.0f32;
            for c in 0..cols {
                ref_sum += w_f32[r * cols + c] * x[c];
            }
            assert!((y[r] - ref_sum).abs() < 1e-4);
        }
    }
}
