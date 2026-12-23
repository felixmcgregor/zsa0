//! Training-data shards: one gzip-compressed safetensors file per game
//! (`g000123.safetensors.gz`), read by `src/zsa0/az/shards.py`.
//!
//! | tensor          | dtype | shape            | meaning                                              |
//! |-----------------|-------|------------------|------------------------------------------------------|
//! | `planes`        | F16   | `[N, P, S, S]`   | spatial input (see `features`)                       |
//! | `scalars`       | F16   | `[N, 210]`       | scalar input                                         |
//! | `policy`        | F32   | `[N, 5]`         | search visit distribution (or the teacher's one-hot) |
//! | `legal`         | U8    | `[N]`            | legal-action bit mask                                |
//! | `policy_weight` | F32   | `[N]`            | 0 = no policy target (fast search, unknown action)   |
//! | `placement`     | U8    | `[N]`            | final place 0..3 (value target)                      |
//! | `aux`           | F32   | `[N, 4]`         | score gain next 20 / 100 ticks (transformed), capture within 20, discounted points to come |
//! | `meta`          | I32   | `[N, 4]`         | game index, tick, animal, source (0 self-play, 1 teacher) |
//!
//! `__metadata__["zsaz"]` is a JSON object (format, feature layout incl. the augmentation
//! groups, generator config, game summary). F16 halves the size of the (sparse, binary or
//! `[0, 1]`-valued) inputs; the precision loss (< 5e-4 relative) is far below label noise.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

use serde_json::{json, Value};

use crate::features::{N_ACTIONS, N_SCALARS};
use crate::net::{f16_to_f32, f32_to_f16, N_AUX};

pub const SHARD_FORMAT: &str = "zsaz-shard-2";

pub const SOURCE_SELFPLAY: i32 = 0;
pub const SOURCE_TEACHER: i32 = 1;

/// Columnar sample storage.
#[derive(Clone, Debug, Default)]
pub struct Samples {
    pub plane_len: usize,
    pub planes: Vec<u16>,
    pub scalars: Vec<u16>,
    pub policy: Vec<f32>,
    pub legal: Vec<u8>,
    pub policy_weight: Vec<f32>,
    pub placement: Vec<u8>,
    pub aux: Vec<f32>,
    pub meta: Vec<i32>,
}

impl Samples {
    pub fn new(plane_len: usize) -> Samples {
        Samples { plane_len, ..Samples::default() }
    }

    pub fn len(&self) -> usize {
        self.legal.len()
    }

    pub fn is_empty(&self) -> bool {
        self.legal.is_empty()
    }

    /// Adds a sample with its inputs and policy target; `placement` and `aux` are filled in
    /// later (see [`Samples::set_targets`]).
    pub fn push(&mut self, planes: &[f32], scalars: &[f32], policy: &[f32; N_ACTIONS], legal: u8, policy_weight: f32, meta: [i32; 4]) {
        assert_eq!(planes.len(), self.plane_len);
        assert_eq!(scalars.len(), N_SCALARS);
        self.planes.extend(planes.iter().map(|&v| f32_to_f16(v)));
        self.scalars.extend(scalars.iter().map(|&v| f32_to_f16(v)));
        self.policy.extend_from_slice(policy);
        self.legal.push(legal);
        self.policy_weight.push(policy_weight);
        self.placement.push(0);
        self.aux.extend_from_slice(&[0.0; N_AUX]);
        self.meta.extend_from_slice(&meta);
    }

    pub fn set_targets(&mut self, k: usize, placement: u8, aux: [f32; N_AUX]) {
        self.placement[k] = placement;
        self.aux[k * N_AUX..(k + 1) * N_AUX].copy_from_slice(&aux);
    }

    pub fn meta_of(&self, k: usize) -> [i32; 4] {
        [self.meta[4 * k], self.meta[4 * k + 1], self.meta[4 * k + 2], self.meta[4 * k + 3]]
    }

    pub fn planes_f32(&self, k: usize) -> Vec<f32> {
        self.planes[k * self.plane_len..(k + 1) * self.plane_len].iter().map(|&h| f16_to_f32(h)).collect()
    }

    pub fn scalars_f32(&self, k: usize) -> Vec<f32> {
        self.scalars[k * N_SCALARS..(k + 1) * N_SCALARS].iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// Serialises to (uncompressed) safetensors bytes. `side` is the crop side `S`.
    pub fn to_safetensors(&self, side: usize, meta: &Value) -> Vec<u8> {
        let n = self.len();
        let planes = self.plane_len / (side * side);
        assert_eq!(planes * side * side, self.plane_len);
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("planes", "F16", vec![n, planes, side, side], self.planes.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("scalars", "F16", vec![n, N_SCALARS], self.scalars.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("policy", "F32", vec![n, N_ACTIONS], self.policy.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("legal", "U8", vec![n], self.legal.clone()),
            ("policy_weight", "F32", vec![n], self.policy_weight.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("placement", "U8", vec![n], self.placement.clone()),
            ("aux", "F32", vec![n, N_AUX], self.aux.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("meta", "I32", vec![n, 4], self.meta.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ];
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), json!({ "zsaz": meta.to_string() }));
        let mut offset = 0usize;
        for (name, dtype, shape, data) in &tensors {
            header.insert((*name).into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.len()]}));
            offset += data.len();
        }
        let mut h = Value::Object(header).to_string().into_bytes();
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + h.len() + offset);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
        }
        out
    }

    /// Writes a gzip-compressed shard atomically (temporary file + rename).
    pub fn write(&self, path: &Path, side: usize, meta: &Value) -> std::io::Result<()> {
        let bytes = self.to_safetensors(side, meta);
        let tmp = path.with_extension("tmp");
        {
            let f = std::fs::File::create(&tmp)?;
            let mut gz = flate2::write::GzEncoder::new(std::io::BufWriter::new(f), flate2::Compression::new(3));
            gz.write_all(&bytes)?;
            gz.finish()?.flush()?;
        }
        std::fs::rename(&tmp, path)
    }

    /// Reads a shard written by [`Samples::write`]; returns the samples and the metadata.
    pub fn read(path: &Path) -> Result<(Samples, Value), String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut bytes = Vec::new();
        flate2::read::GzDecoder::new(f).read_to_end(&mut bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Samples::from_safetensors(&bytes)
    }

    pub fn from_safetensors(bytes: &[u8]) -> Result<(Samples, Value), String> {
        // Lengths and offsets are checked there (corrupt files give errors, not panics).
        let (header, data) = crate::net::split_safetensors(bytes).map_err(|e| format!("shard: {e}"))?;
        let meta: Value = header["__metadata__"]["zsaz"].as_str().map_or(Value::Null, |s| serde_json::from_str(s).unwrap_or(Value::Null));
        let mut raw: BTreeMap<String, (Vec<usize>, &[u8])> = BTreeMap::new();
        for (name, t) in header.as_object().ok_or("shard header is not an object")? {
            if name == "__metadata__" {
                continue;
            }
            let (_, shape, _, bytes) = crate::net::tensor_entry(name, t, data)?;
            raw.insert(name.clone(), (shape, bytes));
        }
        let get = |name: &str| raw.get(name).ok_or(format!("missing tensor {name}"));
        let (pshape, pbytes) = get("planes")?;
        if pshape.is_empty() {
            return Err("planes: empty shape".into());
        }
        let plane_len = pshape[1..].iter().product();
        let u16s = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>();
        let f32s = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>();
        let i32s = |b: &[u8]| b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<i32>>();
        let s = Samples {
            plane_len,
            planes: u16s(pbytes),
            scalars: u16s(get("scalars")?.1),
            policy: f32s(get("policy")?.1),
            legal: get("legal")?.1.to_vec(),
            policy_weight: f32s(get("policy_weight")?.1),
            placement: get("placement")?.1.to_vec(),
            aux: f32s(get("aux")?.1),
            meta: i32s(get("meta")?.1),
        };
        Ok((s, meta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_round_trip() {
        let side = 3;
        let pl = 2 * side * side;
        let mut s = Samples::new(pl);
        for k in 0..5 {
            let planes: Vec<f32> = (0..pl).map(|i| ((i + k) % 3) as f32 * 0.5).collect();
            let scalars: Vec<f32> = (0..N_SCALARS).map(|i| (i as f32 - 80.0) / 100.0).collect();
            s.push(&planes, &scalars, &[0.1, 0.2, 0.3, 0.4, 0.0], 0b1111, k as f32, [7, k as i32, 2, 0]);
            s.set_targets(k, (k % 4) as u8, [0.5, -0.25, 1.0, 1.75]);
        }
        let dir = std::env::temp_dir().join(format!("zsaz-shard-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g000001.safetensors.gz");
        s.write(&path, side, &json!({"format": SHARD_FORMAT})).unwrap();
        let (r, meta) = Samples::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(meta["format"], SHARD_FORMAT);
        assert_eq!(r.len(), 5);
        assert_eq!(r.plane_len, pl);
        assert_eq!(r.planes, s.planes);
        assert_eq!(r.scalars, s.scalars);
        assert_eq!(r.policy, s.policy);
        assert_eq!(r.policy_weight, s.policy_weight);
        assert_eq!(r.placement, s.placement);
        assert_eq!(r.aux, s.aux);
        assert_eq!(r.meta, s.meta);
        assert_eq!(r.meta_of(3), [7, 3, 2, 0]);
        let sc = r.scalars_f32(0);
        assert!((sc[0] + 0.8).abs() < 1e-3);
    }
}
