//! Compute kernels of the network: a direct 3x3 convolution on zero-padded NHWC buffers and a
//! dense layer. The convolution has an AVX2/FMA path (chosen at run time, register-blocked over
//! 4 pixels x 16 output channels) and a portable fallback; `tests` checks they agree.
//!
//! Buffers: an activation of `c` channels on an `s` x `s` crop is stored as
//! `[(s + 2) * (s + 2)][c]` with a zero border, so every 3x3 tap is in bounds. Kernels write
//! only the interior; the border is zeroed once when the buffer is created.

/// Weight layout of a convolution: `[9][cin][cout]` (tap `ky * 3 + kx`).
pub struct ConvArgs<'a> {
    pub batch: usize,
    pub s: usize,
    pub cin: usize,
    pub cout: usize,
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub relu: bool,
}

#[inline]
pub fn padded_len(s: usize, c: usize) -> usize {
    (s + 2) * (s + 2) * c
}

/// `out = act(conv(inp) + b [+ residual])`; `inp`, `out`, `residual` are padded NHWC batches.
pub fn conv3x3(a: &ConvArgs, inp: &[f32], out: &mut [f32], residual: Option<&[f32]>) {
    debug_assert!(inp.len() >= a.batch * padded_len(a.s, a.cin));
    debug_assert!(out.len() >= a.batch * padded_len(a.s, a.cout));
    #[cfg(target_arch = "x86_64")]
    {
        if a.cout % 16 == 0 && avx2_fma() {
            unsafe { conv3x3_avx2(a, inp, out, residual) };
            return;
        }
    }
    conv3x3_generic(a, inp, out, residual);
}

#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::env::var_os("ZSAZ_NO_SIMD").is_none()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
    })
}

/// Whether the SIMD path is in use (for reports).
pub fn simd_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn conv3x3_generic(a: &ConvArgs, inp: &[f32], out: &mut [f32], residual: Option<&[f32]>) {
    let (s, cin, cout) = (a.s, a.cin, a.cout);
    let sp = s + 2;
    let in_len = padded_len(s, cin);
    let out_len = padded_len(s, cout);
    let mut acc = vec![0.0f32; cout];
    for bi in 0..a.batch {
        let inp = &inp[bi * in_len..(bi + 1) * in_len];
        for y in 0..s {
            for x in 0..s {
                acc.copy_from_slice(&a.b[..cout]);
                for ky in 0..3 {
                    for kx in 0..3 {
                        let q = ((y + ky) * sp + x + kx) * cin;
                        let wt = &a.w[(ky * 3 + kx) * cin * cout..];
                        for ci in 0..cin {
                            let v = inp[q + ci];
                            if v == 0.0 {
                                continue;
                            }
                            let wr = &wt[ci * cout..(ci + 1) * cout];
                            for (acc, &w) in acc.iter_mut().zip(wr) {
                                *acc += v * w;
                            }
                        }
                    }
                }
                let o = bi * out_len + ((y + 1) * sp + x + 1) * cout;
                for co in 0..cout {
                    let mut v = acc[co];
                    if let Some(r) = residual {
                        v += r[o + co];
                    }
                    if a.relu && v < 0.0 {
                        v = 0.0;
                    }
                    out[o + co] = v;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv3x3_avx2(a: &ConvArgs, inp: &[f32], out: &mut [f32], residual: Option<&[f32]>) {
    use std::arch::x86_64::*;
    let (s, cin, cout) = (a.s, a.cin, a.cout);
    let sp = s + 2;
    let in_len = padded_len(s, cin);
    let out_len = padded_len(s, cout);
    let ip = inp.as_ptr();
    let wp = a.w.as_ptr();
    let op = out.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    for bi in 0..a.batch {
        let ib = ip.add(bi * in_len);
        for y in 0..s {
            let mut x = 0;
            while x < s {
                let np = (s - x).min(4); // pixels in this group
                for cb in (0..cout).step_by(16) {
                    let b0 = _mm256_loadu_ps(a.b.as_ptr().add(cb));
                    let b1 = _mm256_loadu_ps(a.b.as_ptr().add(cb + 8));
                    let mut acc = [[b0, b1]; 4];
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let tap = ky * 3 + kx;
                            let row = ib.add(((y + ky) * sp + x + kx) * cin);
                            let wt = wp.add(tap * cin * cout + cb);
                            if np == 4 {
                                for ci in 0..cin {
                                    let w0 = _mm256_loadu_ps(wt.add(ci * cout));
                                    let w1 = _mm256_loadu_ps(wt.add(ci * cout + 8));
                                    let v0 = _mm256_broadcast_ss(&*row.add(ci));
                                    let v1 = _mm256_broadcast_ss(&*row.add(cin + ci));
                                    let v2 = _mm256_broadcast_ss(&*row.add(2 * cin + ci));
                                    let v3 = _mm256_broadcast_ss(&*row.add(3 * cin + ci));
                                    acc[0][0] = _mm256_fmadd_ps(v0, w0, acc[0][0]);
                                    acc[0][1] = _mm256_fmadd_ps(v0, w1, acc[0][1]);
                                    acc[1][0] = _mm256_fmadd_ps(v1, w0, acc[1][0]);
                                    acc[1][1] = _mm256_fmadd_ps(v1, w1, acc[1][1]);
                                    acc[2][0] = _mm256_fmadd_ps(v2, w0, acc[2][0]);
                                    acc[2][1] = _mm256_fmadd_ps(v2, w1, acc[2][1]);
                                    acc[3][0] = _mm256_fmadd_ps(v3, w0, acc[3][0]);
                                    acc[3][1] = _mm256_fmadd_ps(v3, w1, acc[3][1]);
                                }
                            } else {
                                for ci in 0..cin {
                                    let w0 = _mm256_loadu_ps(wt.add(ci * cout));
                                    let w1 = _mm256_loadu_ps(wt.add(ci * cout + 8));
                                    for (k, acc) in acc.iter_mut().enumerate().take(np) {
                                        let v = _mm256_broadcast_ss(&*row.add(k * cin + ci));
                                        acc[0] = _mm256_fmadd_ps(v, w0, acc[0]);
                                        acc[1] = _mm256_fmadd_ps(v, w1, acc[1]);
                                    }
                                }
                            }
                        }
                    }
                    for (k, acc) in acc.iter().enumerate().take(np) {
                        let o = bi * out_len + ((y + 1) * sp + x + 1 + k) * cout + cb;
                        let (mut r0, mut r1) = (acc[0], acc[1]);
                        if let Some(res) = residual {
                            r0 = _mm256_add_ps(r0, _mm256_loadu_ps(res.as_ptr().add(o)));
                            r1 = _mm256_add_ps(r1, _mm256_loadu_ps(res.as_ptr().add(o + 8)));
                        }
                        if a.relu {
                            r0 = _mm256_max_ps(r0, zero);
                            r1 = _mm256_max_ps(r1, zero);
                        }
                        _mm256_storeu_ps(op.add(o), r0);
                        _mm256_storeu_ps(op.add(o + 8), r1);
                    }
                }
                x += np;
            }
        }
    }
}

/// `out[r] = W x[r] + b` for `rows` inputs; `w` is `[inp][out]`.
pub fn dense(rows: usize, inp: usize, outw: usize, x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma() {
            unsafe { dense_avx2(rows, inp, outw, x, w, b, out) };
            return;
        }
    }
    dense_generic(rows, inp, outw, x, w, b, out);
}

#[inline(always)]
fn dense_generic(rows: usize, inp: usize, outw: usize, x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let o = &mut out[r * outw..(r + 1) * outw];
        o.copy_from_slice(&b[..outw]);
        let xr = &x[r * inp..(r + 1) * inp];
        for (i, &v) in xr.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let wr = &w[i * outw..(i + 1) * outw];
            for (acc, &wv) in o.iter_mut().zip(wr) {
                *acc += v * wv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_avx2(rows: usize, inp: usize, outw: usize, x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    // The same loops, compiled with AVX2 enabled so they vectorise over the output width.
    dense_generic(rows, inp, outw, x, w, b, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_conv_matches_generic() {
        let mut rng = zsbots::rng::Rng64::new(4);
        for &(s, cin, cout, batch) in &[(5usize, 15usize, 16usize, 2usize), (7, 16, 32, 1), (6, 3, 16, 3)] {
            let mut inp = vec![0.0f32; batch * padded_len(s, cin)];
            for b in 0..batch {
                for y in 0..s {
                    for x in 0..s {
                        for c in 0..cin {
                            inp[b * padded_len(s, cin) + ((y + 1) * (s + 2) + x + 1) * cin + c] = rng.next_f64() as f32 - 0.5;
                        }
                    }
                }
            }
            let res: Vec<f32> = (0..batch * padded_len(s, cout)).map(|_| rng.next_f64() as f32 - 0.5).collect();
            let w: Vec<f32> = (0..9 * cin * cout).map(|_| rng.next_f64() as f32 - 0.5).collect();
            let b: Vec<f32> = (0..cout).map(|_| rng.next_f64() as f32 - 0.5).collect();
            let a = ConvArgs { batch, s, cin, cout, w: &w, b: &b, relu: true };
            let mut o1 = vec![0.0f32; batch * padded_len(s, cout)];
            let mut o2 = o1.clone();
            conv3x3(&a, &inp, &mut o1, Some(&res));
            conv3x3_generic(&a, &inp, &mut o2, Some(&res));
            let diff = o1.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "s {s} cin {cin} cout {cout}: {diff}");
        }
    }
}
