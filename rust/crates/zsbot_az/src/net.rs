//! Network inference in Rust (no Python at play time): the policy/value network trained by
//! `src/zsa0/az` (PyTorch), loaded from a safetensors file.
//!
//! # Architecture (must match `src/zsa0/az/model.py`)
//!
//! ```text
//! planes [P, S, S] --conv3x3--> C  (+ Linear(scalars) broadcast over the crop) --ReLU-->
//!   blocks x [conv3x3 -> ReLU -> conv3x3, + skip, ReLU]
//! head input = [mean over the crop, max over the crop, centre cell, up, down, left, right
//!               neighbour cells] (7C) ++ ReLU(Linear(scalars)) (E)
//! h = ReLU(Linear(7C + E -> H))
//! policy = Linear(H -> 5)   value = Linear(H -> 4) (placement logits)   aux = Linear(H -> 4)
//! ```
//!
//! Batch norm is folded into the convolutions by the exporter, so a file holds only conv
//! weights/biases and dense layers (PyTorch layouts: conv `[out, in, 3, 3]`, dense `[out, in]`)
//! plus the [`NetConfig`] as JSON in the safetensors metadata (`"config"`).
//!
//! # Why a hand-rolled engine
//!
//! The nets that fit the play-time budget are tiny (a few MFLOP), so per-call overhead and
//! allocation matter as much as raw GEMM speed. This path allocates nothing per call (buffers
//! live in a [`Workspace`]), runs on the calling thread, and computes convolutions directly on
//! zero-padded NHWC buffers ([`crate::kernels`], AVX2/FMA register-blocked). The im2col +
//! `matrixmultiply::sgemm` path ([`Backend::Im2colGemm`]) is kept as a cross-check and for the
//! speed comparison in the crate docs.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

use crate::features::{FEATURE_VERSION, N_ACTIONS, N_SCALARS};
use crate::kernels;

pub const N_VALUE: usize = 4;
/// Aux outputs: score gain over the next 20 and 100 ticks (transformed), capture within 20 ticks
/// (logit), discounted points to come ([`NetOut::ret`]).
pub const N_AUX: usize = 4;
/// Placement utilities (1st .. 4th): the expected value of these is the value the search uses.
pub const PLACEMENT_UTILITY: [f32; 4] = [1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetConfig {
    #[serde(default = "default_format")]
    pub format: String,
    pub feature_version: u32,
    pub radius: usize,
    pub planes: usize,
    pub scalars: usize,
    pub channels: usize,
    pub blocks: usize,
    pub embed: usize,
    pub hidden: usize,
}

fn default_format() -> String {
    "zsaz-net-1".to_string()
}

impl NetConfig {
    pub fn new(radius: usize, channels: usize, blocks: usize, embed: usize, hidden: usize) -> NetConfig {
        NetConfig {
            format: default_format(),
            feature_version: FEATURE_VERSION,
            radius,
            planes: crate::features::plane::COUNT,
            scalars: N_SCALARS,
            channels,
            blocks,
            embed,
            hidden,
        }
    }

    /// The sizes measured for the play-time budget (same as `NET_PRESETS` in Python).
    pub fn preset(name: &str) -> Option<NetConfig> {
        match name {
            "tiny" => Some(NetConfig::new(5, 16, 1, 32, 64)),
            "small" => Some(NetConfig::new(6, 32, 2, 64, 128)),
            "medium" => Some(NetConfig::new(8, 48, 3, 64, 128)),
            _ => None,
        }
    }

    pub fn side(&self) -> usize {
        2 * self.radius + 1
    }

    /// Floating-point operations per evaluation (multiply-adds count two).
    pub fn flops(&self) -> f64 {
        let px = (self.side() * self.side()) as f64;
        let c = self.channels as f64;
        let stem = px * 9.0 * self.planes as f64 * c * 2.0;
        let blocks = self.blocks as f64 * 2.0 * px * 9.0 * c * c * 2.0;
        let head = (self.scalars as f64 * (c + self.embed as f64)
            + (7.0 * c + self.embed as f64) * self.hidden as f64
            + self.hidden as f64 * (N_ACTIONS + N_VALUE + N_AUX) as f64)
            * 2.0;
        stem + blocks + head
    }

    pub fn params(&self) -> usize {
        let c = self.channels;
        let mut n = c * self.planes * 9 + c;
        n += self.blocks * 2 * (c * c * 9 + c);
        n += c * self.scalars + c;
        n += self.embed * self.scalars + self.embed;
        n += self.hidden * (7 * c + self.embed) + self.hidden;
        n += (N_ACTIONS + N_VALUE + N_AUX) * (self.hidden + 1);
        n
    }

    pub fn check(&self) -> Result<(), String> {
        if self.feature_version != FEATURE_VERSION {
            return Err(format!(
                "network expects feature version {}, this build encodes version {FEATURE_VERSION}",
                self.feature_version
            ));
        }
        if self.planes != crate::features::plane::COUNT || self.scalars != N_SCALARS {
            return Err(format!(
                "network expects {} planes / {} scalars, the encoder makes {} / {N_SCALARS}",
                self.planes,
                self.scalars,
                crate::features::plane::COUNT
            ));
        }
        if self.radius == 0 || self.radius > 25 || self.channels == 0 || self.hidden == 0 {
            return Err(format!("bad network config {self:?}"));
        }
        Ok(())
    }
}

/// One evaluation's raw outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NetOut {
    pub policy: [f32; N_ACTIONS],
    pub value: [f32; N_VALUE],
    pub aux: [f32; N_AUX],
}

impl NetOut {
    /// Softmax of the policy logits over the actions in `legal` (bit mask); zero elsewhere.
    pub fn priors(&self, legal: u8) -> [f32; N_ACTIONS] {
        let mut p = [0.0f32; N_ACTIONS];
        let mut max = f32::NEG_INFINITY;
        for a in 0..N_ACTIONS {
            if legal & (1 << a) != 0 {
                max = max.max(self.policy[a]);
            }
        }
        if max == f32::NEG_INFINITY {
            return p;
        }
        let mut sum = 0.0;
        for a in 0..N_ACTIONS {
            if legal & (1 << a) != 0 {
                p[a] = (self.policy[a] - max).exp();
                sum += p[a];
            }
        }
        for v in p.iter_mut() {
            *v /= sum;
        }
        p
    }

    /// Placement probabilities (softmax of the value logits).
    pub fn placement(&self) -> [f32; N_VALUE] {
        let max = self.value.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0.0f32; N_VALUE];
        let mut sum = 0.0;
        for k in 0..N_VALUE {
            p[k] = (self.value[k] - max).exp();
            sum += p[k];
        }
        for v in p.iter_mut() {
            *v /= sum;
        }
        p
    }

    /// Predicted discounted points to come, in units of `search::POINTS` (`selfplay::returns`).
    pub fn ret(&self) -> f32 {
        self.aux[3]
    }

    /// Expected placement utility in `[-1, 1]`.
    pub fn utility(&self) -> f32 {
        let p = self.placement();
        (0..N_VALUE).map(|k| p[k] * PLACEMENT_UTILITY[k]).sum()
    }
}

struct Conv {
    cin: usize,
    cout: usize,
    /// `[9][cin][cout]`, row-major (tap `ky * 3 + kx`).
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Dense {
    inp: usize,
    out: usize,
    /// `[inp][out]`, row-major.
    w: Vec<f32>,
    b: Vec<f32>,
}

/// How convolutions are computed (both give the same result up to rounding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Direct 3x3 convolution on padded NHWC buffers (`kernels`, AVX2/FMA when available).
    Direct,
    /// im2col + `matrixmultiply::sgemm` (kept for comparison).
    Im2colGemm,
}

/// Loaded weights. Immutable; share one between threads (`Arc<Net>`), each with its own
/// [`Workspace`].
pub struct Net {
    pub config: NetConfig,
    stem: Conv,
    inject: Dense,
    blocks: Vec<(Conv, Conv)>,
    embed: Dense,
    fc: Dense,
    policy: Dense,
    value: Dense,
    aux: Dense,
    /// Free-form metadata from the file (generation, training step, ...).
    pub meta: BTreeMap<String, String>,
    pub backend: Backend,
}

/// Per-thread scratch buffers, grown on demand.
#[derive(Default)]
pub struct Workspace {
    /// Input planes as padded NHWC.
    xin: Vec<f32>,
    x: Vec<f32>,
    t: Vec<f32>,
    u: Vec<f32>,
    col: Vec<f32>,
    tmp: Vec<f32>,
    bias: Vec<f32>,
    sv: Vec<f32>,
    feat: Vec<f32>,
    h: Vec<f32>,
    o: Vec<f32>,
    /// `(batch capacity, side, channels, planes)` the padded buffers were zeroed for.
    shape: (usize, usize, usize, usize),
}

fn grow(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

fn relu(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
}

/// `c[m, n] = a[m, k] * b[k, n] + c` (all row-major, contiguous).
#[inline]
fn gemm_acc(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    unsafe {
        matrixmultiply::sgemm(m, k, n, 1.0, a.as_ptr(), k as isize, 1, b.as_ptr(), n as isize, 1, 1.0, c.as_mut_ptr(), n as isize, 1);
    }
}

impl Dense {
    /// `out[r] = W x[r] + bias` for `rows` inputs of width `inp`.
    fn forward(&self, rows: usize, x: &[f32], out: &mut [f32]) {
        kernels::dense(rows, self.inp, self.out, x, &self.w, &self.b, out);
    }

    fn from_torch(w: &[f32], b: &[f32], out: usize, inp: usize) -> Dense {
        let mut wt = vec![0.0; inp * out];
        for o in 0..out {
            for i in 0..inp {
                wt[i * out + o] = w[o * inp + i];
            }
        }
        Dense { inp, out, w: wt, b: b.to_vec() }
    }
}

impl Conv {
    /// PyTorch `[out, in, 3, 3]` -> `[9][in][out]`.
    fn from_torch(w: &[f32], b: &[f32], cout: usize, cin: usize) -> Conv {
        let mut m = vec![0.0; 9 * cin * cout];
        for co in 0..cout {
            for ci in 0..cin {
                for t in 0..9 {
                    m[(t * cin + ci) * cout + co] = w[(co * cin + ci) * 9 + t];
                }
            }
        }
        Conv { cin, cout, w: m, b: b.to_vec() }
    }

    fn args<'a>(&'a self, batch: usize, s: usize, bias: &'a [f32], relu: bool) -> kernels::ConvArgs<'a> {
        kernels::ConvArgs { batch, s, cin: self.cin, cout: self.cout, w: &self.w, b: bias, relu }
    }
}

/// im2col over padded NHWC input: rows = interior pixels `(b, y, x)`, columns
/// `(ky * 3 + kx) * c + ci`.
fn im2col_padded(batch: usize, c: usize, s: usize, input: &[f32], col: &mut [f32]) {
    let k = c * 9;
    let sp = s + 2;
    let len = kernels::padded_len(s, c);
    for b in 0..batch {
        for y in 0..s {
            for x in 0..s {
                let r = (b * s + y) * s + x;
                let row = &mut col[r * k..(r + 1) * k];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let src = b * len + ((y + ky) * sp + x + kx) * c;
                        row[(ky * 3 + kx) * c..(ky * 3 + kx + 1) * c].copy_from_slice(&input[src..src + c]);
                    }
                }
            }
        }
    }
}

/// The im2col + GEMM equivalent of [`kernels::conv3x3`]; `bias` holds one row per sample when
/// `per_sample_bias`.
#[allow(clippy::too_many_arguments)]
fn conv_gemm(
    conv: &Conv,
    batch: usize,
    s: usize,
    bias: &[f32],
    per_sample_bias: bool,
    inp: &[f32],
    out: &mut [f32],
    residual: Option<&[f32]>,
    col: &mut Vec<f32>,
    tmp: &mut Vec<f32>,
) {
    let m = batch * s * s;
    let (cin, cout) = (conv.cin, conv.cout);
    grow(col, m * 9 * cin);
    grow(tmp, m * cout);
    im2col_padded(batch, cin, s, inp, col);
    for r in 0..m {
        let b = if per_sample_bias { r / (s * s) } else { 0 };
        tmp[r * cout..(r + 1) * cout].copy_from_slice(&bias[b * cout..(b + 1) * cout]);
    }
    gemm_acc(m, 9 * cin, cout, col, &conv.w, tmp);
    let sp = s + 2;
    let len = kernels::padded_len(s, cout);
    for b in 0..batch {
        for y in 0..s {
            for x in 0..s {
                let r = (b * s + y) * s + x;
                let o = b * len + ((y + 1) * sp + x + 1) * cout;
                for co in 0..cout {
                    let mut v = tmp[r * cout + co];
                    if let Some(res) = residual {
                        v += res[o + co];
                    }
                    out[o + co] = v.max(0.0);
                }
            }
        }
    }
}

/// The header and data section of a safetensors file: `(header JSON, data bytes)`. Every length
/// is checked, so a corrupt or hostile file gives an error, never a panic (a header length near
/// `u64::MAX` used to wrap `8 + n`; review finding, `tests/review_sys_poison.rs`).
pub fn split_safetensors(bytes: &[u8]) -> Result<(Value, &[u8]), String> {
    if bytes.len() < 8 {
        return Err("file too short for safetensors".into());
    }
    let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let end = usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_add(8))
        .filter(|&end| end <= bytes.len())
        .ok_or("safetensors header longer than the file")?;
    let header: Value = serde_json::from_slice(&bytes[8..end]).map_err(|e| format!("safetensors header: {e}"))?;
    Ok((header, &bytes[end..]))
}

/// One tensor entry of a safetensors header: `(dtype, shape, element count, data bytes)`, with
/// the offsets and the shape checked against the data section.
pub fn tensor_entry<'a>(name: &str, v: &Value, data: &'a [u8]) -> Result<(String, Vec<usize>, usize, &'a [u8]), String> {
    let dtype = v["dtype"].as_str().unwrap_or("").to_string();
    let mut shape = Vec::new();
    for x in v["shape"].as_array().ok_or(format!("{name}: no shape"))? {
        let d = x.as_u64().and_then(|d| usize::try_from(d).ok()).ok_or(format!("{name}: bad shape entry {x}"))?;
        shape.push(d);
    }
    let count = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or(format!("{name}: shape {shape:?} overflows"))?;
    let off = v["data_offsets"].as_array().ok_or(format!("{name}: no data_offsets"))?;
    if off.len() != 2 {
        return Err(format!("{name}: data_offsets must be [begin, end], got {} entries", off.len()));
    }
    let bound = |x: &Value| x.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or(format!("{name}: bad data offset {x}"));
    let (a, b) = (bound(&off[0])?, bound(&off[1])?);
    if b > data.len() || a > b {
        return Err(format!("{name}: data_offsets out of range"));
    }
    Ok((dtype, shape, count, &data[a..b]))
}

/// Minimal safetensors reader: name -> (shape, f32 data), and the string metadata.
#[allow(clippy::type_complexity)]
pub fn read_safetensors(bytes: &[u8]) -> Result<(BTreeMap<String, (Vec<usize>, Vec<f32>)>, BTreeMap<String, String>), String> {
    let (header, data) = split_safetensors(bytes)?;
    let mut tensors = BTreeMap::new();
    let mut meta = BTreeMap::new();
    let obj = header.as_object().ok_or("safetensors header is not an object")?;
    for (name, v) in obj {
        if name == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (k, s) in m {
                    meta.insert(k.clone(), s.as_str().unwrap_or("").to_string());
                }
            }
            continue;
        }
        let (dtype, shape, count, raw) = tensor_entry(name, v, data)?;
        let values: Vec<f32> = match dtype.as_str() {
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "U8" => raw.iter().map(|&x| x as f32).collect(),
            "I32" => raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        if values.len() != count {
            return Err(format!("{name}: {} values for shape {shape:?}", values.len()));
        }
        tensors.insert(name.clone(), (shape, values));
    }
    Ok((tensors, meta))
}

/// IEEE half -> single.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e: u32 = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Single -> IEEE half, round to nearest even (overflow to infinity).
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1u32 << shift) - 1);
        let mut out = (m >> shift) as u16;
        if rest > half || (rest == half && out & 1 == 1) {
            out += 1;
        }
        return sign | out;
    }
    let mut out = ((e as u32) << 10 | (man >> 13)) as u16;
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && out & 1 == 1) {
        out += 1; // may carry into the exponent, which is correct
    }
    sign | out
}

impl Net {
    pub fn load(path: &Path) -> Result<Net, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Net::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Net, String> {
        let (tensors, meta) = read_safetensors(bytes)?;
        let config: NetConfig = serde_json::from_str(meta.get("config").ok_or("no 'config' in the metadata")?)
            .map_err(|e| format!("config: {e}"))?;
        config.check()?;
        let get = |name: &str, shape: &[usize]| -> Result<&Vec<f32>, String> {
            let (s, v) = tensors.get(name).ok_or(format!("missing tensor {name}"))?;
            if s != shape {
                return Err(format!("{name}: shape {s:?}, expected {shape:?}"));
            }
            Ok(v)
        };
        let (p, f, c, e, h) = (config.planes, config.scalars, config.channels, config.embed, config.hidden);
        let stem = Conv::from_torch(get("stem.weight", &[c, p, 3, 3])?, get("stem.bias", &[c])?, c, p);
        let inject = Dense::from_torch(get("inject.weight", &[c, f])?, get("inject.bias", &[c])?, c, f);
        let mut blocks = Vec::new();
        for i in 0..config.blocks {
            let conv = |k: usize| -> Result<Conv, String> {
                Ok(Conv::from_torch(
                    get(&format!("blocks.{i}.conv{k}.weight"), &[c, c, 3, 3])?,
                    get(&format!("blocks.{i}.conv{k}.bias"), &[c])?,
                    c,
                    c,
                ))
            };
            blocks.push((conv(1)?, conv(2)?));
        }
        let embed = Dense::from_torch(get("embed.weight", &[e, f])?, get("embed.bias", &[e])?, e, f);
        let fc = Dense::from_torch(get("fc.weight", &[h, 7 * c + e])?, get("fc.bias", &[h])?, h, 7 * c + e);
        let policy = Dense::from_torch(get("policy.weight", &[N_ACTIONS, h])?, get("policy.bias", &[N_ACTIONS])?, N_ACTIONS, h);
        let value = Dense::from_torch(get("value.weight", &[N_VALUE, h])?, get("value.bias", &[N_VALUE])?, N_VALUE, h);
        let aux = Dense::from_torch(get("aux.weight", &[N_AUX, h])?, get("aux.bias", &[N_AUX])?, N_AUX, h);
        Ok(Net { config, stem, inject, blocks, embed, fc, policy, value, aux, meta, backend: Backend::Direct })
    }

    /// A randomly initialised net (benchmarks and tests).
    pub fn random(config: NetConfig, seed: u64) -> Net {
        let mut rng = zsbots::rng::Rng64::new(seed);
        let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| (rng.next_f64() as f32 * 2.0 - 1.0) * scale).collect() };
        let (p, f, c, e, h) = (config.planes, config.scalars, config.channels, config.embed, config.hidden);
        let conv = |rnd: &mut dyn FnMut(usize, f32) -> Vec<f32>, cin: usize| {
            let s = (1.0 / (9.0 * cin as f32)).sqrt();
            Conv::from_torch(&rnd(c * cin * 9, s), &rnd(c, 0.1), c, cin)
        };
        let dense = |rnd: &mut dyn FnMut(usize, f32) -> Vec<f32>, out: usize, inp: usize| {
            let s = (1.0 / inp as f32).sqrt();
            Dense::from_torch(&rnd(out * inp, s), &rnd(out, 0.1), out, inp)
        };
        let stem = conv(&mut rnd, p);
        let inject = dense(&mut rnd, c, f);
        let blocks = (0..config.blocks).map(|_| (conv(&mut rnd, c), conv(&mut rnd, c))).collect();
        let embed = dense(&mut rnd, e, f);
        let fc = dense(&mut rnd, h, 7 * c + e);
        let policy = dense(&mut rnd, N_ACTIONS, h);
        let value = dense(&mut rnd, N_VALUE, h);
        let aux = dense(&mut rnd, N_AUX, h);
        Net { config, stem, inject, blocks, embed, fc, policy, value, aux, meta: BTreeMap::new(), backend: Backend::Direct }
    }

    /// Input planes per sample.
    pub fn plane_len(&self) -> usize {
        self.config.planes * self.config.side() * self.config.side()
    }

    /// Evaluates `batch` samples: `planes` is `[batch, P, S, S]`, `scalars` `[batch, F]`.
    pub fn forward(&self, ws: &mut Workspace, batch: usize, planes: &[f32], scalars: &[f32], out: &mut [NetOut]) {
        let cfg = &self.config;
        let s = cfg.side();
        let sp = s + 2;
        let px = s * s;
        let c = cfg.channels;
        let p = cfg.planes;
        let f = cfg.scalars;
        assert!(planes.len() >= batch * self.plane_len() && scalars.len() >= batch * f && out.len() >= batch);
        let in_len = kernels::padded_len(s, p);
        let act_len = kernels::padded_len(s, c);
        if ws.shape.1 != s || ws.shape.2 != c || ws.shape.3 != p || ws.shape.0 < batch {
            // (Re)zero the padded buffers: the kernels only ever write the interior.
            let nb = batch.max(ws.shape.0);
            ws.xin.clear();
            ws.xin.resize(nb * in_len, 0.0);
            for v in [&mut ws.x, &mut ws.t, &mut ws.u] {
                v.clear();
                v.resize(nb * act_len, 0.0);
            }
            ws.shape = (nb, s, c, p);
        }
        grow(&mut ws.bias, batch * c);
        grow(&mut ws.sv, batch * c.max(cfg.embed));
        let feat_w = 7 * c + cfg.embed;
        grow(&mut ws.feat, batch * feat_w);
        grow(&mut ws.h, batch * cfg.hidden);
        grow(&mut ws.o, batch * 8);

        // Input planes NCHW -> padded NHWC.
        for b in 0..batch {
            let src = &planes[b * p * px..(b + 1) * p * px];
            let dst = &mut ws.xin[b * in_len..(b + 1) * in_len];
            for y in 0..s {
                for x in 0..s {
                    let o = ((y + 1) * sp + x + 1) * p;
                    for ch in 0..p {
                        dst[o + ch] = src[ch * px + y * s + x];
                    }
                }
            }
        }
        // Stem: conv + (bias + Linear(scalars)) per sample, ReLU.
        self.inject.forward(batch, scalars, &mut ws.sv);
        for b in 0..batch {
            for ch in 0..c {
                ws.bias[b * c + ch] = self.stem.b[ch] + ws.sv[b * c + ch];
            }
        }
        match self.backend {
            Backend::Direct => {
                for b in 0..batch {
                    let args = self.stem.args(1, s, &ws.bias[b * c..(b + 1) * c], true);
                    kernels::conv3x3(&args, &ws.xin[b * in_len..(b + 1) * in_len], &mut ws.x[b * act_len..(b + 1) * act_len], None);
                }
                for (c1, c2) in &self.blocks {
                    kernels::conv3x3(&c1.args(batch, s, &c1.b, true), &ws.x, &mut ws.t, None);
                    kernels::conv3x3(&c2.args(batch, s, &c2.b, true), &ws.t, &mut ws.u, Some(&ws.x));
                    std::mem::swap(&mut ws.x, &mut ws.u);
                }
            }
            Backend::Im2colGemm => {
                conv_gemm(&self.stem, batch, s, &ws.bias, true, &ws.xin, &mut ws.x, None, &mut ws.col, &mut ws.tmp);
                for (c1, c2) in &self.blocks {
                    conv_gemm(c1, batch, s, &c1.b, false, &ws.x, &mut ws.t, None, &mut ws.col, &mut ws.tmp);
                    conv_gemm(c2, batch, s, &c2.b, false, &ws.t, &mut ws.u, Some(&ws.x), &mut ws.col, &mut ws.tmp);
                    std::mem::swap(&mut ws.x, &mut ws.u);
                }
            }
        }

        // Head features.
        let r = cfg.radius;
        let at = |y: usize, x: usize| ((y + 1) * sp + x + 1) * c;
        let cells = [at(r, r), at(r - 1, r), at(r + 1, r), at(r, r - 1), at(r, r + 1)];
        self.embed.forward(batch, scalars, &mut ws.sv);
        relu(&mut ws.sv[..batch * cfg.embed]);
        for b in 0..batch {
            let feat = &mut ws.feat[b * feat_w..(b + 1) * feat_w];
            let x = &ws.x[b * act_len..(b + 1) * act_len];
            let (mean, rest) = feat.split_at_mut(c);
            let (max, rest) = rest.split_at_mut(c);
            mean.fill(0.0);
            max.copy_from_slice(&x[at(0, 0)..at(0, 0) + c]);
            for y in 0..s {
                for xx in 0..s {
                    let o = at(y, xx);
                    let row = &x[o..o + c];
                    for ch in 0..c {
                        mean[ch] += row[ch];
                        if row[ch] > max[ch] {
                            max[ch] = row[ch];
                        }
                    }
                }
            }
            let inv = 1.0 / px as f32;
            for v in mean.iter_mut() {
                *v *= inv;
            }
            for (k, &o) in cells.iter().enumerate() {
                rest[k * c..(k + 1) * c].copy_from_slice(&x[o..o + c]);
            }
            rest[5 * c..5 * c + cfg.embed].copy_from_slice(&ws.sv[b * cfg.embed..(b + 1) * cfg.embed]);
        }
        self.fc.forward(batch, &ws.feat, &mut ws.h);
        relu(&mut ws.h[..batch * cfg.hidden]);
        self.policy.forward(batch, &ws.h, &mut ws.o);
        for b in 0..batch {
            out[b].policy.copy_from_slice(&ws.o[b * N_ACTIONS..(b + 1) * N_ACTIONS]);
        }
        self.value.forward(batch, &ws.h, &mut ws.o);
        for b in 0..batch {
            out[b].value.copy_from_slice(&ws.o[b * N_VALUE..(b + 1) * N_VALUE]);
        }
        self.aux.forward(batch, &ws.h, &mut ws.o);
        for b in 0..batch {
            out[b].aux.copy_from_slice(&ws.o[b * N_AUX..(b + 1) * N_AUX]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 0.333, 1e-5, 65504.0, -2.5e-3, 3.14159] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
        for h in 0..=0xffffu16 {
            let f = f16_to_f32(h);
            if f.is_finite() {
                assert_eq!(f32_to_f16(f), h, "{h:#x} {f}");
            }
        }
    }

    /// Both backends agree, and a sample's output does not depend on its batch.
    #[test]
    fn backends_agree_and_batches_are_independent() {
        let cfg = NetConfig::new(3, 16, 2, 8, 12);
        let mut net = Net::random(cfg.clone(), 3);
        let mut rng = zsbots::rng::Rng64::new(9);
        let n = 3;
        let planes: Vec<f32> = (0..n * net.plane_len()).map(|_| rng.next_f64() as f32).collect();
        let scalars: Vec<f32> = (0..n * cfg.scalars).map(|_| rng.next_f64() as f32 - 0.5).collect();
        let mut a = vec![NetOut::default(); n];
        let mut b = vec![NetOut::default(); n];
        let mut ws = Workspace::default();
        net.forward(&mut ws, n, &planes, &scalars, &mut a);
        net.backend = Backend::Im2colGemm;
        net.forward(&mut ws, n, &planes, &scalars, &mut b);
        for k in 0..n {
            for i in 0..N_ACTIONS {
                assert!((a[k].policy[i] - b[k].policy[i]).abs() < 1e-4, "{a:?} {b:?}");
            }
        }
        net.backend = Backend::Direct;
        let mut one = vec![NetOut::default(); 1];
        let mut ws1 = Workspace::default();
        net.forward(&mut ws1, 1, &planes[net.plane_len()..], &scalars[cfg.scalars..], &mut one);
        for i in 0..N_ACTIONS {
            assert!((one[0].policy[i] - a[1].policy[i]).abs() < 1e-5);
        }
        // A bigger batch after a smaller one (buffer regrowth keeps the zero border).
        let mut c3 = vec![NetOut::default(); n];
        net.forward(&mut ws1, n, &planes, &scalars, &mut c3);
        for k in 0..n {
            for i in 0..N_ACTIONS {
                assert!((c3[k].policy[i] - a[k].policy[i]).abs() < 1e-5);
            }
        }
    }
}
