"""AlphaZero-style training pipeline for Zooscape on the exact simulator.

Rust (`rust/crates/zsbot_az`) does everything that touches the game: features, network
inference, PUCT search, self-play/teacher data (`zs-az-selfplay`), the bot (`builtin:az`) and
the arena (`zs-az-arena`). This package trains the network in PyTorch and drives the generation
loop:

* `config`: Pydantic configs (`NetConfig` is shared with Rust through the exported file).
* `model`: the network; `export`: batch-norm folding, safetensors export, parity vectors.
* `shards`: reading the self-play shards; `train`: one training phase.
* `campaign`: the generation loop (`python -m zsa0.az.campaign run ...`), resumable.
"""
