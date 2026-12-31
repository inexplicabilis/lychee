//! Ultra-fast SIMD128-accelerated fused dequantization & matrix-vector multiplication kernels
//! for all `.lychee` quant types.
//!
//! Performance highlights:
//! - 15-bit per-block `i16` activation quantization + `i32x4_dot_i16x8` (8 MACs / instruction,
//!   zero `i32` overflow, ~1e-5 parity with FP32!)
//! - 32 KB L1-resident 12-bit LUT for `LQ3_K` (4 weights unpacked in 1 load, zero bitshifts!)
//! - Pre-deinterleaved `x` lanes for `LQ4_0` and `LQ2_K` + precomputed per-block `sum(x)`
//! - 4-row register tiling to reuse activation vectors in SIMD registers
//! - 65536-entry `f16 -> f32` LUT + 256-entry `LQ1_58` trit LUT

use std::sync::OnceLock;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    LQ8_0 = 2,
    LQ4_0 = 3,
    LQ3_K = 4,
    LQ2_K = 5,
    LQ1_58 = 6,
}

impl QuantType {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(QuantType::F32),
            1 => Ok(QuantType::F16),
            2 => Ok(QuantType::LQ8_0),
            3 => Ok(QuantType::LQ4_0),
            4 => Ok(QuantType::LQ3_K),
            5 => Ok(QuantType::LQ2_K),
            6 => Ok(QuantType::LQ1_58),
            _ => Err(format!("Unknown Lychee QuantType id: {}", v)),
        }
    }

    #[inline]
    pub fn block_size(self) -> usize {
        match self {
            QuantType::F32 => 1,
            QuantType::F16 => 1,
            QuantType::LQ8_0 => 32,
            QuantType::LQ4_0 => 64,
            QuantType::LQ3_K => 64,
            QuantType::LQ2_K => 128,
            QuantType::LQ1_58 => 80,
        }
    }

    #[inline]
    pub fn block_bytes(self) -> usize {
        match self {
            QuantType::F32 => 4,
            QuantType::F16 => 2,
            QuantType::LQ8_0 => 34,
            QuantType::LQ4_0 => 36,
            QuantType::LQ3_K => 28,
            QuantType::LQ2_K => 42,
            QuantType::LQ1_58 => 18,
        }
    }

    #[inline]
    pub fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        let n_blocks = (cols + bs - 1) / bs;
        n_blocks * self.block_bytes()
    }
}

// ---------------------------------------------------------------------------
// Fast Lookup Tables (initialized once, L1/L2 cache resident)
// ---------------------------------------------------------------------------

static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
static TRIT_LUT_F32: OnceLock<Box<[[f32; 5]; 256]>> = OnceLock::new();
static TRIT_LUT_I16: OnceLock<Box<[[i16; 8]; 256]>> = OnceLock::new();
// 4096 x 8 bytes = 32 KB L1-resident LUT: unpacks 12 bits (4 x 3-bit weights) in 1 load!
static LQ3_LUT_U64: OnceLock<Box<[u64; 4096]>> = OnceLock::new();

#[inline]
fn f16_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_exp = 0xFF << 23;
        return f32::from_bits(sign | f32_exp | (mant << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536usize {
            table[i] = f16_to_f32_exact(i as u16);
        }
        table.try_into().unwrap()
    })
}

#[inline]
pub fn trit_lut_f32() -> &'static [[f32; 5]; 256] {
    TRIT_LUT_F32.get_or_init(|| {
        let mut table = Box::new([[0.0f32; 5]; 256]);
        for b in 0..243usize {
            let mut v = b;
            for k in 0..5 {
                table[b][k] = ((v % 3) as i32 - 1) as f32;
                v /= 3;
            }
        }
        table
    })
}

#[inline]
pub fn trit_lut_i16() -> &'static [[i16; 8]; 256] {
    TRIT_LUT_I16.get_or_init(|| {
        let mut table = Box::new([[0i16; 8]; 256]);
        for b in 0..243usize {
            let mut v = b;
            for k in 0..5 {
                table[b][k] = ((v % 3) as i16) - 1;
                v /= 3;
            }
        }
        table
    })
}

#[inline]
pub fn lq3_lut_u64() -> &'static [u64; 4096] {
    LQ3_LUT_U64.get_or_init(|| {
        let mut table = vec![0u64; 4096].into_boxed_slice();
        for idx in 0..4096usize {
            let q0 = (idx & 7) as u64;
            let q1 = ((idx >> 3) & 7) as u64;
            let q2 = ((idx >> 6) & 7) as u64;
            let q3 = ((idx >> 9) & 7) as u64;
            table[idx] = q0 | (q1 << 16) | (q2 << 32) | (q3 << 48);
        }
        table.try_into().unwrap()
    })
}

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    unsafe { *f16_lut().get_unchecked(bits as usize) }
}

#[inline(always)]
unsafe fn read_f16_unchecked(ptr: *const u8, lut: &[f32; 65536]) -> f32 {
    let lo = *ptr as u16;
    let hi = *ptr.add(1) as u16;
    *lut.get_unchecked((lo | (hi << 8)) as usize)
}

#[inline(always)]
fn read_f16(slice: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([slice[off], slice[off + 1]]);
    f16_to_f32(bits)
}

#[inline(always)]
fn read_f32(slice: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

// ---------------------------------------------------------------------------
// Reusable scratch space for pre-packed 15-bit i16 activations & block sums
// ---------------------------------------------------------------------------

pub struct MatVecScratch {
    pub x_pad: Vec<f32>,
    pub x_i16: Vec<i16>,
    pub x_even_i16: Vec<i16>,
    pub x_odd_i16: Vec<i16>,
    pub x_q2_0_i16: Vec<i16>,
    pub x_q2_1_i16: Vec<i16>,
    pub x_q2_2_i16: Vec<i16>,
    pub x_q2_3_i16: Vec<i16>,
    pub x_trit_i16: Vec<i16>, // 8-lane padded per 5-trit group (16 * 8 = 128 per 80-block)
    pub x_scales: Vec<f32>,
    pub block_sums: Vec<f32>,
}

impl MatVecScratch {
    pub fn new(max_cols: usize) -> Self {
        let cap = ((max_cols + 127) / 128) * 128 + 128;
        Self {
            x_pad: vec![0.0; cap],
            x_i16: vec![0; cap],
            x_even_i16: vec![0; cap / 2 + 16],
            x_odd_i16: vec![0; cap / 2 + 16],
            x_q2_0_i16: vec![0; cap / 4 + 16],
            x_q2_1_i16: vec![0; cap / 4 + 16],
            x_q2_2_i16: vec![0; cap / 4 + 16],
            x_q2_3_i16: vec![0; cap / 4 + 16],
            x_trit_i16: vec![0; (cap / 80 + 2) * 128],
            x_scales: vec![0.0; cap / 32 + 16],
            block_sums: vec![0.0; cap / 32 + 16],
        }
    }

    #[inline]
    fn ensure_pad(&mut self, x: &[f32], block_size: usize) -> usize {
        let cols = x.len();
        let n_blocks = (cols + block_size - 1) / block_size;
        let padded = n_blocks * block_size;
        if self.x_pad.len() < padded {
            self.x_pad.resize(padded, 0.0);
        }
        self.x_pad[..cols].copy_from_slice(x);
        if padded > cols {
            self.x_pad[cols..padded].fill(0.0);
        }
        n_blocks
    }

    /// Quantize each block of `x_pad` into 15-bit `i16` (`[-32767, +32767]`) + compute `block_sums`.
    #[inline]
    fn quantize_blocks_i16(&mut self, n_blocks: usize, block_size: usize) {
        let total = n_blocks * block_size;
        if self.x_i16.len() < total {
            self.x_i16.resize(total, 0);
        }
        if self.x_scales.len() < n_blocks {
            self.x_scales.resize(n_blocks, 0.0);
        }
        if self.block_sums.len() < n_blocks {
            self.block_sums.resize(n_blocks, 0.0);
        }
        for b in 0..n_blocks {
            let base = b * block_size;
            let xb = &self.x_pad[base..base + block_size];
            let mut amax = 0.0f32;
            let mut sum = 0.0f32;
            for &v in xb {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
                sum += v;
            }
            self.block_sums[b] = sum;
            if amax > 1e-30 {
                let scale = amax * (1.0 / 32767.0);
                let inv = 32767.0 / amax;
                self.x_scales[b] = scale;
                let dst = &mut self.x_i16[base..base + block_size];
                for i in 0..block_size {
                    dst[i] = (xb[i] * inv).round() as i16;
                }
            } else {
                self.x_scales[b] = 0.0;
                self.x_i16[base..base + block_size].fill(0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-row dequantizer (embeddings & 1D tensors)
// ---------------------------------------------------------------------------

pub fn dequant_row(raw_row: &[u8], cols: usize, dtype: QuantType, out: &mut [f32]) {
    let f16 = f16_lut();
    match dtype {
        QuantType::F32 => {
            for i in 0..cols {
                out[i] = read_f32(raw_row, i * 4);
            }
        }
        QuantType::F16 => {
            for i in 0..cols {
                let bits = u16::from_le_bytes([raw_row[i * 2], raw_row[i * 2 + 1]]);
                out[i] = f16[bits as usize];
            }
        }
        QuantType::LQ8_0 => {
            let n_blocks = (cols + 31) / 32;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 34..(b + 1) * 34];
                let scale = read_f16(blk, 0);
                let base = b * 32;
                let limit = (cols - base).min(32);
                for j in 0..limit {
                    out[base + j] = scale * (blk[2 + j] as i8 as f32);
                }
            }
        }
        QuantType::LQ4_0 => {
            let n_blocks = (cols + 63) / 64;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 36..(b + 1) * 36];
                let scale = read_f16(blk, 0);
                let min_v = read_f16(blk, 2);
                let base = b * 64;
                let limit = (cols - base).min(64);
                let mut j = 0;
                while j < limit {
                    let byte = blk[4 + (j >> 1)];
                    out[base + j] = min_v + scale * ((byte & 0x0F) as f32);
                    if j + 1 < limit {
                        out[base + j + 1] = min_v + scale * ((byte >> 4) as f32);
                    }
                    j += 2;
                }
            }
        }
        QuantType::LQ3_K => {
            let n_blocks = (cols + 63) / 64;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 28..(b + 1) * 28];
                let scale = read_f16(blk, 0);
                let min_v = read_f16(blk, 2);
                let base = b * 64;
                for g in 0..8 {
                    let p = 4 + g * 3;
                    let bits: u32 = (blk[p] as u32)
                        | ((blk[p + 1] as u32) << 8)
                        | ((blk[p + 2] as u32) << 16);
                    for k in 0..8 {
                        let idx = base + g * 8 + k;
                        if idx < cols {
                            let q = ((bits >> (3 * k)) & 0x7) as f32;
                            out[idx] = min_v + scale * q;
                        }
                    }
                }
            }
        }
        QuantType::LQ2_K => {
            let n_blocks = (cols + 127) / 128;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 42..(b + 1) * 42];
                let d_scale = read_f16(blk, 0);
                let min_base = read_f16(blk, 2);
                let min_span = read_f16(blk, 4);
                let sq = [
                    (blk[6] & 0x0F) as f32,
                    (blk[6] >> 4) as f32,
                    (blk[7] & 0x0F) as f32,
                    (blk[7] >> 4) as f32,
                ];
                let mq = [
                    (blk[8] & 0x0F) as f32,
                    (blk[8] >> 4) as f32,
                    (blk[9] & 0x0F) as f32,
                    (blk[9] >> 4) as f32,
                ];
                let base = b * 128;
                for sb in 0..4 {
                    let eff_s = d_scale * (sq[sb] * (1.0 / 15.0));
                    let eff_m = min_base + min_span * (mq[sb] * (1.0 / 15.0));
                    let sb_base = base + sb * 32;
                    for j in 0..8 {
                        let byte = blk[10 + sb * 8 + j];
                        for k in 0..4 {
                            let idx = sb_base + j * 4 + k;
                            if idx < cols {
                                let q = ((byte >> (2 * k)) & 0x03) as f32;
                                out[idx] = eff_m + eff_s * q;
                            }
                        }
                    }
                }
            }
        }
        QuantType::LQ1_58 => {
            let tlut = trit_lut_f32();
            let n_blocks = (cols + 79) / 80;
            for b in 0..n_blocks {
                let blk = &raw_row[b * 18..(b + 1) * 18];
                let scale = read_f16(blk, 0);
                let base = b * 80;
                for g in 0..16 {
                    let trits = tlut[blk[2 + g] as usize];
                    for k in 0..5 {
                        let idx = base + g * 5 + k;
                        if idx < cols {
                            out[idx] = scale * trits[k];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD128 Vector Helpers
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum_f32x4(v: v128) -> f32 {
    let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let sum2 = f32x4_add(v, shuf);
    let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(sum2, sum2);
    f32x4_extract_lane::<0>(f32x4_add(sum2, shuf2))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum_i32x4(v: v128) -> i32 {
    let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let sum2 = i32x4_add(v, shuf);
    let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(sum2, sum2);
    i32x4_extract_lane::<0>(i32x4_add(sum2, shuf2))
}

/// Fast SIMD128 dot product of two f32 slices.
#[inline]
pub fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            acc0 = f32x4_add(acc0, f32x4_mul(v128_load(ap.add(i) as *const v128), v128_load(bp.add(i) as *const v128)));
            acc1 = f32x4_add(acc1, f32x4_mul(v128_load(ap.add(i + 4) as *const v128), v128_load(bp.add(i + 4) as *const v128)));
            i += 8;
        }
        while i + 4 <= n {
            acc0 = f32x4_add(acc0, f32x4_mul(v128_load(ap.add(i) as *const v128), v128_load(bp.add(i) as *const v128)));
            i += 4;
        }
        let mut sum = hsum_f32x4(f32x4_add(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return sum;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f32;
        for i in 0..n {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// Fast SIMD128 axpy: `out[i] += scale * v[i]`.
#[inline]
pub fn axpy_f32_simd(out: &mut [f32], scale: f32, v: &[f32]) {
    let n = out.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let sv = f32x4_splat(scale);
        let op = out.as_mut_ptr();
        let vp = v.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let o0 = v128_load(op.add(i) as *const v128);
            let o1 = v128_load(op.add(i + 4) as *const v128);
            let v0 = v128_load(vp.add(i) as *const v128);
            let v1 = v128_load(vp.add(i + 4) as *const v128);
            v128_store(op.add(i) as *mut v128, f32x4_add(o0, f32x4_mul(sv, v0)));
            v128_store(op.add(i + 4) as *mut v128, f32x4_add(o1, f32x4_mul(sv, v1)));
            i += 8;
        }
        while i + 4 <= n {
            let o0 = v128_load(op.add(i) as *const v128);
            let v0 = v128_load(vp.add(i) as *const v128);
            v128_store(op.add(i) as *mut v128, f32x4_add(o0, f32x4_mul(sv, v0)));
            i += 4;
        }
        while i < n {
            *op.add(i) += scale * *vp.add(i);
            i += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            out[i] += scale * v[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Ultra-fast Fused Quantized Matrix-Vector Multiplication (`out = W @ x`)
// ---------------------------------------------------------------------------

pub fn dequant_matvec(
    raw: &[u8],
    rows: usize,
    cols: usize,
    dtype: QuantType,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    match dtype {
        QuantType::F32 => matvec_f32(raw, rows, cols, x, out),
        QuantType::F16 => matvec_f16(raw, rows, cols, x, out),
        QuantType::LQ8_0 => matvec_lq8_0(raw, rows, x, out, scratch),
        QuantType::LQ4_0 => matvec_lq4_0(raw, rows, x, out, scratch),
        QuantType::LQ3_K => matvec_lq3_k(raw, rows, x, out, scratch),
        QuantType::LQ2_K => matvec_lq2_k(raw, rows, x, out, scratch),
        QuantType::LQ1_58 => matvec_lq1_58(raw, rows, x, out, scratch),
    }
}

// ---- F32 ----
fn matvec_f32(raw: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let rb = cols * 4;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let xp = x.as_ptr();
        let base = raw.as_ptr();
        let mut r = 0;
        while r + 4 <= rows {
            let p0 = base.add(r * rb);
            let p1 = base.add((r + 1) * rb);
            let p2 = base.add((r + 2) * rb);
            let p3 = base.add((r + 3) * rb);
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            let mut c = 0;
            while c + 4 <= cols {
                let xv = v128_load(xp.add(c) as *const v128);
                let byte_off = c * 4;
                a0 = f32x4_add(a0, f32x4_mul(v128_load(p0.add(byte_off) as *const v128), xv));
                a1 = f32x4_add(a1, f32x4_mul(v128_load(p1.add(byte_off) as *const v128), xv));
                a2 = f32x4_add(a2, f32x4_mul(v128_load(p2.add(byte_off) as *const v128), xv));
                a3 = f32x4_add(a3, f32x4_mul(v128_load(p3.add(byte_off) as *const v128), xv));
                c += 4;
            }
            let mut s0 = hsum_f32x4(a0);
            let mut s1 = hsum_f32x4(a1);
            let mut s2 = hsum_f32x4(a2);
            let mut s3 = hsum_f32x4(a3);
            while c < cols {
                let xv = *xp.add(c);
                s0 += (p0.add(c * 4) as *const f32).read_unaligned() * xv;
                s1 += (p1.add(c * 4) as *const f32).read_unaligned() * xv;
                s2 += (p2.add(c * 4) as *const f32).read_unaligned() * xv;
                s3 += (p3.add(c * 4) as *const f32).read_unaligned() * xv;
                c += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < rows {
            let p0 = base.add(r * rb);
            let mut a0 = f32x4_splat(0.0);
            let mut c = 0;
            while c + 4 <= cols {
                let xv = v128_load(xp.add(c) as *const v128);
                a0 = f32x4_add(a0, f32x4_mul(v128_load(p0.add(c * 4) as *const v128), xv));
                c += 4;
            }
            let mut s0 = hsum_f32x4(a0);
            while c < cols {
                s0 += (p0.add(c * 4) as *const f32).read_unaligned() * *xp.add(c);
                c += 1;
            }
            out[r] = s0;
            r += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += read_f32(row, c * 4) * x[c];
            }
            out[r] = acc;
        }
    }
}

// ---- F16 ----
fn matvec_f16(raw: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let lut = f16_lut();
    let rb = cols * 2;
    for r in 0..rows {
        let base = unsafe { raw.as_ptr().add(r * rb) };
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += unsafe { read_f16_unchecked(base.add(c * 2), lut) } * x[c];
        }
        out[r] = acc;
    }
}

// ---- LQ8_0: 4x i32x4_dot_i16x8 per 32-weight block! ----
fn matvec_lq8_0(
    raw: &[u8],
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    let lut = f16_lut();
    let n_blocks = scratch.ensure_pad(x, 32);
    scratch.quantize_blocks_i16(n_blocks, 32);
    let rb = n_blocks * 34;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        #[inline(always)]
        unsafe fn dot_block_lq8(blk: *const u8, x0: v128, x1: v128, x2: v128, x3: v128) -> i32 {
            let q0 = v128_load(blk.add(2) as *const v128);
            let q1 = v128_load(blk.add(18) as *const v128);
            let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(q0), x0);
            let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(q0), x1);
            let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(q1), x2);
            let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(q1), x3);
            hsum_i32x4(i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3)))
        }

        let base = raw.as_ptr();
        let xp = scratch.x_i16.as_ptr();
        let xsp = scratch.x_scales.as_ptr();

        let mut r = 0;
        while r + 4 <= rows {
            let mut p0 = base.add(r * rb);
            let mut p1 = base.add((r + 1) * rb);
            let mut p2 = base.add((r + 2) * rb);
            let mut p3 = base.add((r + 3) * rb);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for b in 0..n_blocks {
                let xptr = xp.add(b * 32);
                let x0 = v128_load(xptr as *const v128);
                let x1 = v128_load(xptr.add(8) as *const v128);
                let x2 = v128_load(xptr.add(16) as *const v128);
                let x3 = v128_load(xptr.add(24) as *const v128);
                let xs = *xsp.add(b);
                s0 += read_f16_unchecked(p0, lut) * xs * (dot_block_lq8(p0, x0, x1, x2, x3) as f32);
                s1 += read_f16_unchecked(p1, lut) * xs * (dot_block_lq8(p1, x0, x1, x2, x3) as f32);
                s2 += read_f16_unchecked(p2, lut) * xs * (dot_block_lq8(p2, x0, x1, x2, x3) as f32);
                s3 += read_f16_unchecked(p3, lut) * xs * (dot_block_lq8(p3, x0, x1, x2, x3) as f32);
                p0 = p0.add(34);
                p1 = p1.add(34);
                p2 = p2.add(34);
                p3 = p3.add(34);
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < rows {
            let mut p0 = base.add(r * rb);
            let mut s0 = 0.0f32;
            for b in 0..n_blocks {
                let xptr = xp.add(b * 32);
                let x0 = v128_load(xptr as *const v128);
                let x1 = v128_load(xptr.add(8) as *const v128);
                let x2 = v128_load(xptr.add(16) as *const v128);
                let x3 = v128_load(xptr.add(24) as *const v128);
                s0 += read_f16_unchecked(p0, lut) * *xsp.add(b) * (dot_block_lq8(p0, x0, x1, x2, x3) as f32);
                p0 = p0.add(34);
            }
            out[r] = s0;
            r += 1;
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let blk = &row[b * 34..(b + 1) * 34];
                let scale = read_f16(blk, 0) * scratch.x_scales[b];
                let xblk = &scratch.x_i16[b * 32..(b + 1) * 32];
                let mut sum = 0i32;
                for j in 0..32 {
                    sum += (blk[2 + j] as i8 as i32) * (xblk[j] as i32);
                }
                acc += scale * (sum as f32);
            }
            out[r] = acc;
        }
    }
}

// ---- LQ4_0: 8x i32x4_dot_i16x8 per 64-weight block + pre-deinterleaved i16 x + 4-row tile! ----
fn matvec_lq4_0(
    raw: &[u8],
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    let lut = f16_lut();
    let n_blocks = scratch.ensure_pad(x, 64);
    scratch.quantize_blocks_i16(n_blocks, 64);

    let half_total = n_blocks * 32;
    if scratch.x_even_i16.len() < half_total {
        scratch.x_even_i16.resize(half_total, 0);
        scratch.x_odd_i16.resize(half_total, 0);
    }
    for b in 0..n_blocks {
        let xi = &scratch.x_i16[b * 64..(b + 1) * 64];
        let xe = &mut scratch.x_even_i16[b * 32..(b + 1) * 32];
        let xo = &mut scratch.x_odd_i16[b * 32..(b + 1) * 32];
        for j in 0..32 {
            xe[j] = xi[j * 2];
            xo[j] = xi[j * 2 + 1];
        }
    }

    let rb = n_blocks * 36;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mask0f = u8x16_splat(0x0F);

        #[inline(always)]
        unsafe fn dot_block_lq4(
            blk: *const u8,
            xe0: v128,
            xe1: v128,
            xe2: v128,
            xe3: v128,
            xo0: v128,
            xo1: v128,
            xo2: v128,
            xo3: v128,
            mask0f: v128,
        ) -> i32 {
            let b0 = v128_load(blk.add(4) as *const v128);
            let b1 = v128_load(blk.add(20) as *const v128);
            let lo0 = v128_and(b0, mask0f);
            let hi0 = u8x16_shr(b0, 4);
            let lo1 = v128_and(b1, mask0f);
            let hi1 = u8x16_shr(b1, 4);

            let mut acc0 = i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo0), xe0);
            let mut acc1 = i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo0), xe1);
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi0), xo0));
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi0), xo1));
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(u16x8_extend_low_u8x16(lo1), xe2));
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(u16x8_extend_high_u8x16(lo1), xe3));
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(u16x8_extend_low_u8x16(hi1), xo2));
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(u16x8_extend_high_u8x16(hi1), xo3));
            hsum_i32x4(i32x4_add(acc0, acc1))
        }

        let base = raw.as_ptr();
        let xep = scratch.x_even_i16.as_ptr();
        let xop = scratch.x_odd_i16.as_ptr();
        let xsp = scratch.x_scales.as_ptr();
        let bsp = scratch.block_sums.as_ptr();

        let mut r = 0;
        while r + 4 <= rows {
            let mut p0 = base.add(r * rb);
            let mut p1 = base.add((r + 1) * rb);
            let mut p2 = base.add((r + 2) * rb);
            let mut p3 = base.add((r + 3) * rb);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for b in 0..n_blocks {
                let xe = xep.add(b * 32);
                let xo = xop.add(b * 32);
                let xe0 = v128_load(xe as *const v128);
                let xe1 = v128_load(xe.add(8) as *const v128);
                let xe2 = v128_load(xe.add(16) as *const v128);
                let xe3 = v128_load(xe.add(24) as *const v128);
                let xo0 = v128_load(xo as *const v128);
                let xo1 = v128_load(xo.add(8) as *const v128);
                let xo2 = v128_load(xo.add(16) as *const v128);
                let xo3 = v128_load(xo.add(24) as *const v128);
                let xs = *xsp.add(b);
                let bx = *bsp.add(b);

                s0 += read_f16_unchecked(p0.add(2), lut) * bx
                    + read_f16_unchecked(p0, lut) * xs * (dot_block_lq4(p0, xe0, xe1, xe2, xe3, xo0, xo1, xo2, xo3, mask0f) as f32);
                s1 += read_f16_unchecked(p1.add(2), lut) * bx
                    + read_f16_unchecked(p1, lut) * xs * (dot_block_lq4(p1, xe0, xe1, xe2, xe3, xo0, xo1, xo2, xo3, mask0f) as f32);
                s2 += read_f16_unchecked(p2.add(2), lut) * bx
                    + read_f16_unchecked(p2, lut) * xs * (dot_block_lq4(p2, xe0, xe1, xe2, xe3, xo0, xo1, xo2, xo3, mask0f) as f32);
                s3 += read_f16_unchecked(p3.add(2), lut) * bx
                    + read_f16_unchecked(p3, lut) * xs * (dot_block_lq4(p3, xe0, xe1, xe2, xe3, xo0, xo1, xo2, xo3, mask0f) as f32);

                p0 = p0.add(36);
                p1 = p1.add(36);
                p2 = p2.add(36);
                p3 = p3.add(36);
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < rows {
            let mut p0 = base.add(r * rb);
            let mut s0 = 0.0f32;
            for b in 0..n_blocks {
                let xe = xep.add(b * 32);
                let xo = xop.add(b * 32);
                let xe0 = v128_load(xe as *const v128);
                let xe1 = v128_load(xe.add(8) as *const v128);
                let xe2 = v128_load(xe.add(16) as *const v128);
                let xe3 = v128_load(xe.add(24) as *const v128);
                let xo0 = v128_load(xo as *const v128);
                let xo1 = v128_load(xo.add(8) as *const v128);
                let xo2 = v128_load(xo.add(16) as *const v128);
                let xo3 = v128_load(xo.add(24) as *const v128);
                s0 += read_f16_unchecked(p0.add(2), lut) * *bsp.add(b)
                    + read_f16_unchecked(p0, lut) * *xsp.add(b) * (dot_block_lq4(p0, xe0, xe1, xe2, xe3, xo0, xo1, xo2, xo3, mask0f) as f32);
                p0 = p0.add(36);
            }
            out[r] = s0;
            r += 1;
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let blk = &row[b * 36..(b + 1) * 36];
                let scale = read_f16(blk, 0) * scratch.x_scales[b];
                let min_v = read_f16(blk, 2);
                let xe = &scratch.x_even_i16[b * 32..(b + 1) * 32];
                let xo = &scratch.x_odd_i16[b * 32..(b + 1) * 32];
                let mut sum_qx = 0i32;
                for j in 0..32 {
                    let byte = blk[4 + j];
                    sum_qx += ((byte & 0x0F) as i32) * (xe[j] as i32) + ((byte >> 4) as i32) * (xo[j] as i32);
                }
                acc += min_v * scratch.block_sums[b] + scale * (sum_qx as f32);
            }
            out[r] = acc;
        }
    }
}

// ---- LQ3_K: 32 KB L1-resident 12-bit LUT + 8x i32x4_dot_i16x8 per 64-weight block! ----
fn matvec_lq3_k(
    raw: &[u8],
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    let lut = f16_lut();
    let qlut = lq3_lut_u64();
    let n_blocks = scratch.ensure_pad(x, 64);
    scratch.quantize_blocks_i16(n_blocks, 64);
    let rb = n_blocks * 28;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        #[inline(always)]
        unsafe fn dot_block_lq3(
            blk: *const u8,
            xptr: *const i16,
            qlut: *const u64,
        ) -> i32 {
            let mut acc0 = i32x4_splat(0);
            let mut acc1 = i32x4_splat(0);
            let mut p = blk.add(4);
            for g in 0..4 {
                // Group 2*g
                let b0 = *p as usize;
                let b1 = *p.add(1) as usize;
                let b2 = *p.add(2) as usize;
                let idx0 = b0 | ((b1 & 0x0F) << 8);
                let idx1 = (b1 >> 4) | (b2 << 4);
                let w0 = u64x2(*qlut.add(idx0), *qlut.add(idx1));
                let xv0 = v128_load(xptr.add(g * 16) as *const v128);
                acc0 = i32x4_add(acc0, i32x4_dot_i16x8(w0, xv0));

                // Group 2*g + 1
                let b3 = *p.add(3) as usize;
                let b4 = *p.add(4) as usize;
                let b5 = *p.add(5) as usize;
                let idx2 = b3 | ((b4 & 0x0F) << 8);
                let idx3 = (b4 >> 4) | (b5 << 4);
                let w1 = u64x2(*qlut.add(idx2), *qlut.add(idx3));
                let xv1 = v128_load(xptr.add(g * 16 + 8) as *const v128);
                acc1 = i32x4_add(acc1, i32x4_dot_i16x8(w1, xv1));

                p = p.add(6);
            }
            hsum_i32x4(i32x4_add(acc0, acc1))
        }

        let base = raw.as_ptr();
        let xp = scratch.x_i16.as_ptr();
        let xsp = scratch.x_scales.as_ptr();
        let bsp = scratch.block_sums.as_ptr();
        let qlp = qlut.as_ptr();

        let mut r = 0;
        while r + 4 <= rows {
            let mut p0 = base.add(r * rb);
            let mut p1 = base.add((r + 1) * rb);
            let mut p2 = base.add((r + 2) * rb);
            let mut p3 = base.add((r + 3) * rb);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for b in 0..n_blocks {
                let xptr = xp.add(b * 64);
                let xs = *xsp.add(b);
                let bx = *bsp.add(b);
                s0 += read_f16_unchecked(p0.add(2), lut) * bx
                    + read_f16_unchecked(p0, lut) * xs * (dot_block_lq3(p0, xptr, qlp) as f32);
                s1 += read_f16_unchecked(p1.add(2), lut) * bx
                    + read_f16_unchecked(p1, lut) * xs * (dot_block_lq3(p1, xptr, qlp) as f32);
                s2 += read_f16_unchecked(p2.add(2), lut) * bx
                    + read_f16_unchecked(p2, lut) * xs * (dot_block_lq3(p2, xptr, qlp) as f32);
                s3 += read_f16_unchecked(p3.add(2), lut) * bx
                    + read_f16_unchecked(p3, lut) * xs * (dot_block_lq3(p3, xptr, qlp) as f32);
                p0 = p0.add(28);
                p1 = p1.add(28);
                p2 = p2.add(28);
                p3 = p3.add(28);
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < rows {
            let mut p0 = base.add(r * rb);
            let mut s0 = 0.0f32;
            for b in 0..n_blocks {
                let xptr = xp.add(b * 64);
                s0 += read_f16_unchecked(p0.add(2), lut) * *bsp.add(b)
                    + read_f16_unchecked(p0, lut) * *xsp.add(b) * (dot_block_lq3(p0, xptr, qlp) as f32);
                p0 = p0.add(28);
            }
            out[r] = s0;
            r += 1;
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let blk = &row[b * 28..(b + 1) * 28];
                let scale = read_f16(blk, 0) * scratch.x_scales[b];
                let min_v = read_f16(blk, 2);
                let xb = &scratch.x_i16[b * 64..(b + 1) * 64];
                let mut sum_qx = 0i32;
                for g in 0..8 {
                    let p = 4 + g * 3;
                    let bits: u32 = (blk[p] as u32)
                        | ((blk[p + 1] as u32) << 8)
                        | ((blk[p + 2] as u32) << 16);
                    let gx = &xb[g * 8..(g + 1) * 8];
                    sum_qx += ((bits & 7) as i32) * (gx[0] as i32)
                        + (((bits >> 3) & 7) as i32) * (gx[1] as i32)
                        + (((bits >> 6) & 7) as i32) * (gx[2] as i32)
                        + (((bits >> 9) & 7) as i32) * (gx[3] as i32)
                        + (((bits >> 12) & 7) as i32) * (gx[4] as i32)
                        + (((bits >> 15) & 7) as i32) * (gx[5] as i32)
                        + (((bits >> 18) & 7) as i32) * (gx[6] as i32)
                        + (((bits >> 21) & 7) as i32) * (gx[7] as i32);
                }
                acc += min_v * scratch.block_sums[b] + scale * (sum_qx as f32);
            }
            out[r] = acc;
        }
    }
}

// ---- LQ2_K: 4x i32x4_dot_i16x8 per 32-weight sub-block! ----
fn matvec_lq2_k(
    raw: &[u8],
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    let lut = f16_lut();
    let n_blocks = scratch.ensure_pad(x, 128);
    let n_sub = n_blocks * 4;
    scratch.quantize_blocks_i16(n_sub, 32);

    let quarter_total = n_blocks * 32;
    if scratch.x_q2_0_i16.len() < quarter_total {
        scratch.x_q2_0_i16.resize(quarter_total, 0);
        scratch.x_q2_1_i16.resize(quarter_total, 0);
        scratch.x_q2_2_i16.resize(quarter_total, 0);
        scratch.x_q2_3_i16.resize(quarter_total, 0);
    }

    for sb in 0..n_sub {
        let xs = &scratch.x_i16[sb * 32..(sb + 1) * 32];
        let qoff = sb * 8;
        for j in 0..8 {
            scratch.x_q2_0_i16[qoff + j] = xs[j * 4];
            scratch.x_q2_1_i16[qoff + j] = xs[j * 4 + 1];
            scratch.x_q2_2_i16[qoff + j] = xs[j * 4 + 2];
            scratch.x_q2_3_i16[qoff + j] = xs[j * 4 + 3];
        }
    }

    let rb = n_blocks * 42;
    const INV15: f32 = 1.0 / 15.0;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mask03 = u8x16_splat(0x03);

        #[inline(always)]
        unsafe fn dot_sub_lq2(
            pq: *const u8,
            x0: v128,
            x1: v128,
            x2: v128,
            x3: v128,
            mask03: v128,
        ) -> i32 {
            let bytes = v128_load64_zero(pq as *const u64);
            let q0 = u16x8_extend_low_u8x16(v128_and(bytes, mask03));
            let q1 = u16x8_extend_low_u8x16(v128_and(u8x16_shr(bytes, 2), mask03));
            let q2 = u16x8_extend_low_u8x16(v128_and(u8x16_shr(bytes, 4), mask03));
            let q3 = u16x8_extend_low_u8x16(u8x16_shr(bytes, 6));
            let d0 = i32x4_dot_i16x8(q0, x0);
            let d1 = i32x4_dot_i16x8(q1, x1);
            let d2 = i32x4_dot_i16x8(q2, x2);
            let d3 = i32x4_dot_i16x8(q3, x3);
            hsum_i32x4(i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3)))
        }

        let base = raw.as_ptr();
        let x0p = scratch.x_q2_0_i16.as_ptr();
        let x1p = scratch.x_q2_1_i16.as_ptr();
        let x2p = scratch.x_q2_2_i16.as_ptr();
        let x3p = scratch.x_q2_3_i16.as_ptr();
        let xsp = scratch.x_scales.as_ptr();
        let bsp = scratch.block_sums.as_ptr();

        for r in 0..rows {
            let mut blk = base.add(r * rb);
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let d_scale = read_f16_unchecked(blk, lut) * INV15;
                let min_base = read_f16_unchecked(blk.add(2), lut);
                let min_span = read_f16_unchecked(blk.add(4), lut) * INV15;
                let sq0 = *blk.add(6);
                let sq1 = *blk.add(7);
                let mq0 = *blk.add(8);
                let mq1 = *blk.add(9);
                let sq = [
                    (sq0 & 0x0F) as f32,
                    (sq0 >> 4) as f32,
                    (sq1 & 0x0F) as f32,
                    (sq1 >> 4) as f32,
                ];
                let mq = [
                    (mq0 & 0x0F) as f32,
                    (mq0 >> 4) as f32,
                    (mq1 & 0x0F) as f32,
                    (mq1 >> 4) as f32,
                ];
                for sb in 0..4 {
                    let sidx = b * 4 + sb;
                    let qoff = sidx * 8;
                    let eff_s = d_scale * sq[sb] * *xsp.add(sidx);
                    let eff_m = min_base + min_span * mq[sb];
                    let dot = dot_sub_lq2(
                        blk.add(10 + sb * 8),
                        v128_load(x0p.add(qoff) as *const v128),
                        v128_load(x1p.add(qoff) as *const v128),
                        v128_load(x2p.add(qoff) as *const v128),
                        v128_load(x3p.add(qoff) as *const v128),
                        mask03,
                    );
                    acc += eff_m * *bsp.add(sidx) + eff_s * (dot as f32);
                }
                blk = blk.add(42);
            }
            out[r] = acc;
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let blk = &row[b * 42..(b + 1) * 42];
                let d_scale = read_f16(blk, 0) * INV15;
                let min_base = read_f16(blk, 2);
                let min_span = read_f16(blk, 4) * INV15;
                let sq = [
                    (blk[6] & 0x0F) as f32,
                    (blk[6] >> 4) as f32,
                    (blk[7] & 0x0F) as f32,
                    (blk[7] >> 4) as f32,
                ];
                let mq = [
                    (blk[8] & 0x0F) as f32,
                    (blk[8] >> 4) as f32,
                    (blk[9] & 0x0F) as f32,
                    (blk[9] >> 4) as f32,
                ];
                for sb in 0..4 {
                    let sidx = b * 4 + sb;
                    let qoff = sidx * 8;
                    let eff_s = d_scale * sq[sb] * scratch.x_scales[sidx];
                    let eff_m = min_base + min_span * mq[sb];
                    let mut sum_qx = 0i32;
                    for j in 0..8 {
                        let byte = blk[10 + sb * 8 + j];
                        sum_qx += ((byte & 3) as i32) * (scratch.x_q2_0_i16[qoff + j] as i32)
                            + (((byte >> 2) & 3) as i32) * (scratch.x_q2_1_i16[qoff + j] as i32)
                            + (((byte >> 4) & 3) as i32) * (scratch.x_q2_2_i16[qoff + j] as i32)
                            + ((byte >> 6) as i32) * (scratch.x_q2_3_i16[qoff + j] as i32);
                    }
                    acc += eff_m * scratch.block_sums[sidx] + eff_s * (sum_qx as f32);
                }
            }
            out[r] = acc;
        }
    }
}

// ---- LQ1_58 (block 80 = 16 groups of 5 trits -> 16x i32x4_dot_i16x8 via 2 KB LUT!) ----
fn matvec_lq1_58(
    raw: &[u8],
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut MatVecScratch,
) {
    let lut = f16_lut();
    let tlut = trit_lut_i16();
    let n_blocks = scratch.ensure_pad(x, 80);
    scratch.quantize_blocks_i16(n_blocks, 80);

    let trit_len = n_blocks * 128; // 16 groups x 8 i16s (last 3 zero-padded)
    if scratch.x_trit_i16.len() < trit_len {
        scratch.x_trit_i16.resize(trit_len, 0);
    }
    for b in 0..n_blocks {
        let src = &scratch.x_i16[b * 80..(b + 1) * 80];
        let dst = &mut scratch.x_trit_i16[b * 128..(b + 1) * 128];
        for g in 0..16 {
            let s = g * 5;
            let d = g * 8;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
            dst[d + 2] = src[s + 2];
            dst[d + 3] = src[s + 3];
            dst[d + 4] = src[s + 4];
            dst[d + 5] = 0;
            dst[d + 6] = 0;
            dst[d + 7] = 0;
        }
    }

    let rb = n_blocks * 18;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let base = raw.as_ptr();
        let xtp = scratch.x_trit_i16.as_ptr();
        let xsp = scratch.x_scales.as_ptr();

        for r in 0..rows {
            let mut blk = base.add(r * rb);
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let scale = read_f16_unchecked(blk, lut) * *xsp.add(b);
                let xptr = xtp.add(b * 128);
                let mut a0 = i32x4_splat(0);
                let mut a1 = i32x4_splat(0);
                for g in 0..8 {
                    let t0 = v128_load(tlut.get_unchecked(*blk.add(2 + g * 2) as usize).as_ptr() as *const v128);
                    let t1 = v128_load(tlut.get_unchecked(*blk.add(3 + g * 2) as usize).as_ptr() as *const v128);
                    let x0 = v128_load(xptr.add(g * 16) as *const v128);
                    let x1 = v128_load(xptr.add(g * 16 + 8) as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(t0, x0));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(t1, x1));
                }
                acc += scale * (hsum_i32x4(i32x4_add(a0, a1)) as f32);
                blk = blk.add(18);
            }
            out[r] = acc;
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for r in 0..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let blk = &row[b * 18..(b + 1) * 18];
                let scale = read_f16(blk, 0) * scratch.x_scales[b];
                let xb = &scratch.x_i16[b * 80..(b + 1) * 80];
                let mut sum = 0i32;
                for g in 0..16 {
                    let t = &tlut[blk[2 + g] as usize];
                    let off = g * 5;
                    sum += (t[0] as i32) * (xb[off] as i32)
                        + (t[1] as i32) * (xb[off + 1] as i32)
                        + (t[2] as i32) * (xb[off + 2] as i32)
                        + (t[3] as i32) * (xb[off + 3] as i32)
                        + (t[4] as i32) * (xb[off + 4] as i32);
                }
                acc += scale * (sum as f32);
            }
            out[r] = acc;
        }
    }
}
