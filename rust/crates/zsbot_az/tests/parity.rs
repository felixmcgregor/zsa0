//! Rust forward pass vs PyTorch on a committed fixture: `fixtures/parity_net.safetensors` (a
//! net with random weights and batch-norm statistics, exported with BN folded by
//! `zsa0.az.export`) and 100 inputs with the PyTorch outputs (`parity_vectors.safetensors.gz`,
//! made by `zsa0.az.export.parity_vectors`). `tests/zsa0_tests/az` checks the same fixture on
//! the PyTorch side and runs `zs-az-tool parity` on freshly exported nets of all three sizes.

use std::io::Read;
use std::path::Path;

use zsbot_az::net::{read_safetensors, Backend, Net, NetOut, Workspace};

#[test]
fn rust_forward_matches_pytorch_on_100_inputs() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut net = Net::load(&dir.join("parity_net.safetensors")).expect("fixture net");
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(dir.join("parity_vectors.safetensors.gz")).unwrap()).read_to_end(&mut bytes).unwrap();
    let (t, _) = read_safetensors(&bytes).unwrap();
    let n = t["planes"].0[0];
    assert!(n >= 100);
    let (planes, scalars) = (&t["planes"].1, &t["scalars"].1);
    let pl = net.plane_len();
    let f = net.config.scalars;
    for backend in [Backend::Direct, Backend::Im2colGemm] {
        net.backend = backend;
        let mut out = vec![NetOut::default(); n];
        let mut ws = Workspace::default();
        let (mut i, mut b) = (0, 1);
        while i < n {
            let k = b.min(n - i);
            net.forward(&mut ws, k, &planes[i * pl..(i + k) * pl], &scalars[i * f..(i + k) * f], &mut out[i..i + k]);
            i += k;
            b = b % 7 + 1;
        }
        let mut worst = 0.0f32;
        for (j, o) in out.iter().enumerate() {
            for (name, got, width) in [("policy", &o.policy[..], 5), ("value", &o.value[..], 4), ("aux", &o.aux[..], 3)] {
                let want = &t[name].1[j * width..(j + 1) * width];
                for (a, b) in got.iter().zip(want) {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        println!("{backend:?}: max |rust - torch| = {worst:e} over {n} inputs");
        assert!(worst <= 1e-4, "{backend:?}: parity {worst}");
    }
}
