//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::time::Duration;

use zsaz::positions::write_row;
use zsaz::queue::{BatchStatus, EvalQueue, OUT_WIDTH};
use zsbot_az::net::{Net, NetConfig, NetOut, Workspace};

/// Serves `q` with `net` until the queue is finished or shut down; returns the batches served.
pub fn serve(q: &EvalQueue, net: &Net, cap: usize) -> u64 {
    let (pl, ns) = (q.plane_len, q.n_scalars);
    let mut planes = vec![0.0f32; cap * pl];
    let mut scalars = vec![0.0f32; cap * ns];
    let mut outs = vec![NetOut::default(); cap];
    let mut flat = vec![0.0f32; cap * OUT_WIDTH];
    let mut ws = Workspace::default();
    let mut batches = 0;
    loop {
        let b = q.next_batch_into(&mut planes, &mut scalars, Duration::from_millis(2), 1).unwrap();
        match b.status {
            BatchStatus::Batch => {
                let n = b.n_rows;
                net.forward(&mut ws, n, &planes[..n * pl], &scalars[..n * ns], &mut outs[..n]);
                for k in 0..n {
                    write_row(&outs[k], &mut flat[k * OUT_WIDTH..(k + 1) * OUT_WIDTH]);
                }
                if let Err(e) = q.submit(&b.ids, &flat[..n * OUT_WIDTH]) {
                    // Only legitimate when the queue was shut down while we computed.
                    assert!(q.is_shutdown(), "{e}");
                    return batches;
                }
                batches += 1;
            }
            BatchStatus::Empty => {}
            BatchStatus::Finished | BatchStatus::Shutdown(_) => return batches,
        }
    }
}

/// Writes a random tiny net as an exported safetensors file (F32 tensors, config metadata).
pub fn write_random_model(path: &std::path::Path) {
    let cfg = NetConfig::preset("tiny").unwrap();
    let (p, f, c, e, h) = (cfg.planes, cfg.scalars, cfg.channels, cfg.embed, cfg.hidden);
    let mut shapes: Vec<(String, Vec<usize>)> = vec![("stem.weight".into(), vec![c, p, 3, 3]), ("stem.bias".into(), vec![c])];
    for i in 0..cfg.blocks {
        for k in 1..=2 {
            shapes.push((format!("blocks.{i}.conv{k}.weight"), vec![c, c, 3, 3]));
            shapes.push((format!("blocks.{i}.conv{k}.bias"), vec![c]));
        }
    }
    for (name, out, inp) in [("inject", c, f), ("embed", e, f), ("fc", h, 7 * c + e), ("policy", 5, h), ("value", 4, h), ("aux", 4, h)] {
        shapes.push((format!("{name}.weight"), vec![out, inp]));
        shapes.push((format!("{name}.bias"), vec![out]));
    }
    let mut rng = zsbots::rng::Rng64::new(3);
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::json!({"config": serde_json::to_string(&cfg).unwrap()}));
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in &shapes {
        let n: usize = shape.iter().product();
        let scale = 1.0 / (shape[1..].iter().product::<usize>().max(1) as f32).sqrt();
        let start = data.len();
        for _ in 0..n {
            data.extend_from_slice(&((rng.next_f64() as f32 * 2.0 - 1.0) * scale).to_le_bytes());
        }
        header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut h = serde_json::Value::Object(header).to_string().into_bytes();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).unwrap();
}
