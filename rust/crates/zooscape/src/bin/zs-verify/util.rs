//! Small helpers shared by the verifier modes.

use serde_json::Value;
use std::path::PathBuf;

/// splitmix64: the verifier's own randomness (deliberately not the engine's generator).
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn new(seed: u64) -> SplitMix {
        SplitMix(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        // Multiply-shift; the bias is irrelevant for test drivers.
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    pub fn range(&mut self, low: i64, high_exclusive: i64) -> i64 {
        low + self.below((high_exclusive - low) as u64) as i64
    }

    pub fn chance(&mut self, p: f64) -> bool {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) < p
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for k in (1..items.len()).rev() {
            items.swap(k, self.below(k as u64 + 1) as usize);
        }
    }
}

/// The repository root (the crate lives in `<repo>/rust/crates/zooscape`).
pub fn repo_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .nth(3)
        .map(PathBuf::from)
        .unwrap_or(manifest)
}

/// Strict JSON equality: like `==`, except that numbers must also agree in representation
/// (an integer never equals a float, `1` != `1.0`) and floats are compared by bit pattern
/// (`0.0` != `-0.0`). Object key order is not significant.
pub fn strict_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(l), Value::Number(r)) => match (l.is_f64(), r.is_f64()) {
            (true, true) => l.as_f64().map(f64::to_bits) == r.as_f64().map(f64::to_bits),
            (false, false) => number_as_i128(l) == number_as_i128(r),
            _ => false,
        },
        (Value::Array(l), Value::Array(r)) => {
            l.len() == r.len() && l.iter().zip(r).all(|(a, b)| strict_eq(a, b))
        }
        (Value::Object(l), Value::Object(r)) => {
            l.len() == r.len()
                && l.iter()
                    .all(|(key, a)| r.get(key).is_some_and(|b| strict_eq(a, b)))
        }
        _ => left == right,
    }
}

fn number_as_i128(n: &serde_json::Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
}

/// Differences between two JSON values as `(path, left, right)`, depth first, at most `limit`,
/// by [`strict_eq`].
pub fn json_diff(left: &Value, right: &Value, limit: usize) -> Vec<(String, Value, Value)> {
    fn walk(
        path: &str,
        left: &Value,
        right: &Value,
        limit: usize,
        out: &mut Vec<(String, Value, Value)>,
    ) {
        if out.len() >= limit || strict_eq(left, right) {
            return;
        }
        match (left, right) {
            (Value::Object(l), Value::Object(r)) => {
                let mut keys: Vec<&String> = l.keys().chain(r.keys()).collect();
                keys.sort();
                keys.dedup();
                for key in keys {
                    let sub = format!("{path}.{key}");
                    match (l.get(key), r.get(key)) {
                        (Some(a), Some(b)) => walk(&sub, a, b, limit, out),
                        (a, b) => {
                            let missing = || Value::String("<missing>".into());
                            if out.len() < limit {
                                out.push((
                                    sub,
                                    a.cloned().unwrap_or_else(missing),
                                    b.cloned().unwrap_or_else(missing),
                                ));
                            }
                        }
                    }
                }
            }
            (Value::Array(l), Value::Array(r)) => {
                if l.len() != r.len() {
                    out.push((format!("{path}.length"), l.len().into(), r.len().into()));
                }
                for (k, (a, b)) in l.iter().zip(r.iter()).enumerate() {
                    walk(&format!("{path}[{k}]"), a, b, limit, out);
                }
            }
            (Value::String(l), Value::String(r)) if l.len() == r.len() && l.len() > 16 => {
                // Map rows: point at the first differing column.
                let column = l.bytes().zip(r.bytes()).position(|(a, b)| a != b).unwrap_or(0);
                out.push((
                    format!("{path}@col{column}"),
                    Value::String(l.clone()),
                    Value::String(r.clone()),
                ));
            }
            _ => out.push((path.to_string(), left.clone(), right.clone())),
        }
    }
    let mut out = Vec::new();
    walk("", left, right, limit, &mut out);
    out
}

/// `"A..B"` (inclusive), `"N"` or a comma separated mix of both.
pub fn parse_seeds(text: &str) -> Result<Vec<i32>, String> {
    let mut seeds = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once("..") {
            let a: i32 = a.parse().map_err(|_| format!("bad seed range '{part}'"))?;
            let b: i32 = b.parse().map_err(|_| format!("bad seed range '{part}'"))?;
            if b < a {
                return Err(format!("empty seed range '{part}'"));
            }
            seeds.extend(a..=b);
        } else {
            seeds.push(part.parse().map_err(|_| format!("bad seed '{part}'"))?);
        }
    }
    Ok(seeds)
}

/// Standard base64 (with or without `=` padding; whitespace ignored), `None` if malformed.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut buffer = 0u32;
    let mut bits = 0;
    for c in text.bytes().filter(|c| !c.is_ascii_whitespace()) {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return None,
        } as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(out)
}
