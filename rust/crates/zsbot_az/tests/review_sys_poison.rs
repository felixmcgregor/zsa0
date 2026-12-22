//! Adversarial review (search and systems lens): corrupt model files.
//!
//! In its own test binary because `zsbot_az::bot::load_cached` is a process-wide cache.
//! `cargo test --release -p zsbot_az --test review_sys_poison -- --nocapture`

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use zsbot_az::net::{Net, NetConfig};

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../runs/az/smoke/best.safetensors");

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zsaz-review-sys-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn safetensors_with_header(header: &str) -> Vec<u8> {
    let mut h = header.as_bytes().to_vec();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&[0u8; 64]);
    out
}

fn config_json() -> String {
    serde_json::to_string(&NetConfig::preset("tiny").unwrap()).unwrap()
}

/// Truncated or garbage files must give an error (they do: refuted part).
#[test]
fn truncated_and_garbage_model_files_give_errors() {
    let good = std::fs::read(MODEL).ok();
    if let Some(bytes) = &good {
        for cut in [0usize, 4, 7, 9, 100, bytes.len() / 2, bytes.len() - 1] {
            let r = catch_unwind(|| Net::from_bytes(&bytes[..cut]));
            assert!(matches!(r, Ok(Err(_))), "truncated at {cut}: {:?}", r.map(|x| x.err()));
        }
    }
    let r = catch_unwind(|| Net::from_bytes(b"this is not a safetensors file at all"));
    assert!(matches!(r, Ok(Err(_))));
}

/// Defect suspected: header fields that parse as JSON but are malformed (a short
/// `data_offsets` array, a header length near `u64::MAX`) panic in `read_safetensors` instead of
/// returning an error.
#[test]
fn malformed_headers_give_errors_not_panics() {
    let cfg = config_json().replace('"', "\\\"");
    let short_offsets = safetensors_with_header(&format!(
        r#"{{"__metadata__":{{"config":"{cfg}"}},"stem.bias":{{"dtype":"F32","shape":[16],"data_offsets":[0]}}}}"#
    ));
    let mut huge_len = (u64::MAX - 3).to_le_bytes().to_vec();
    huge_len.extend_from_slice(&[b'{'; 32]);
    let mut panics = Vec::new();
    for (name, bytes) in [("data_offsets [0]", short_offsets), ("header length u64::MAX-3", huge_len)] {
        let r = catch_unwind(AssertUnwindSafe(|| Net::from_bytes(&bytes).map(|_| ())));
        println!("{name}: {}", match &r {
            Ok(Ok(())) => "loaded".to_string(),
            Ok(Err(e)) => format!("error: {e}"),
            Err(_) => "PANIC".to_string(),
        });
        if r.is_err() {
            panics.push(name);
        }
    }
    assert!(panics.is_empty(), "panicked instead of returning an error: {panics:?}");
}

/// Defect suspected (failure cascade): `load_cached` holds the global cache mutex while it
/// parses the file, so a panic during one bot's model load poisons the mutex, and every later
/// `builtin:az` in the same process (other seats, later arena games, even with a valid model)
/// fails at `lock().unwrap()`.
#[test]
fn a_panicking_model_load_does_not_break_later_loads() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model at {MODEL}");
        return;
    }
    let cfg = config_json().replace('"', "\\\"");
    let bad = scratch("short_offsets.safetensors");
    std::fs::write(
        &bad,
        safetensors_with_header(&format!(
            r#"{{"__metadata__":{{"config":"{cfg}"}},"stem.bias":{{"dtype":"F32","shape":[16],"data_offsets":[0]}}}}"#
        )),
    )
    .unwrap();
    let first = catch_unwind(|| zsbot_az::bot::load_cached(bad.to_str().unwrap()).map(|_| ()));
    println!("corrupt model load: {}", if first.is_err() { "panicked".to_string() } else { format!("{:?}", first.as_ref().unwrap()) });
    let later = catch_unwind(|| zsbot_az::bot::load_cached(MODEL).map(|_| ()));
    println!("valid model load afterwards: {}", match &later {
        Ok(Ok(())) => "ok".to_string(),
        Ok(Err(e)) => format!("error {e}"),
        Err(_) => "PANIC (poisoned mutex)".to_string(),
    });
    std::fs::remove_file(&bad).ok();
    assert!(matches!(later, Ok(Ok(()))), "a valid model can no longer be loaded in this process");
}
