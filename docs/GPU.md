# The AlphaZero campaign on a GPU machine

The AlphaZero pipeline (`rust/crates/zsbot_az`, `src/zsa0/az`) was built on a machine without a
GPU. This page moves its training campaign to a Linux machine with an NVIDIA GPU: setup,
benchmark, smoke run, full run, resuming, and bringing the trained net back for the arena
against sisterbottina.

```sh
cd zsa0                                   # with the AlphaZero code and the sisterbottina port, see "The checkout"
scripts/gpu/setup.sh                      # checks, installs, builds, tests, GPU parity, short benchmark
.venv/bin/python scripts/gpu/bench.py     # 5-10 min: which self-play backend, minutes per generation
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign run --name gpu-smoke --preset smoke
PYTHONPATH=src nohup .venv/bin/python -m zsa0.az.campaign run --name gpu-v1 --preset gpu \
  > runs/az/gpu-v1.out 2>&1 &
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign status --name gpu-v1
```

`setup.sh` prints the last three commands with the flags that suit the machine.

**The CUDA path first ran on 22 December 2026**, on a laptop with a GeForce GTX 1660 Ti (Turing, 6 GB):
the GPU tests passed, the GPU's outputs matched the Rust network within the tolerances of
`python -m zsa0.az.gpu parity`, and a training campaign ran overnight.
[Measured on a GTX 1660 Ti](#measured-on-a-gtx-1660-ti) has the numbers. Other GPUs are untested, so
read `setup.sh`'s summary before starting a long run.

Only training changes machine. The competition bot (`builtin:az`, `zs-az-bot`) keeps its
hand-written Rust CPU inference, and gates and evaluations still play the bot on the CPU.

## What the GPU speeds up, and what it does not

| Step | Where it runs | GPU effect |
|---|---|---|
| Training (`train.py`) | PyTorch, on CUDA when available, in bf16 where the GPU has it (`TrainConfig.device`, `amp`) | Large: on the development CPU the tiny net trained at 1-6 steps/s (batch 512, depending on the load), 11-67 min per 4000-step generation. On a GPU it should take minutes at most; `bench.py` measures it |
| Self-play network evaluation | `zsaz` batched evaluator: the game threads stay in Rust, a Python batcher runs one PyTorch forward pass for the states of many games | Up to 3-4x more simulations per CPU core for the tiny net, whose evaluations take 67-77% of the time of CPU self-play: of 0.55-0.7 ms per simulation, search, game simulation and encoding are only 0.13-0.23 ms (development CPU). That is the ceiling, for a GPU that answers at once; `bench.py` measures the real gain. Larger for bigger nets: a batch-4 call costs about 5 ms (small) or 27 ms (medium) on one CPU thread |
| Self-play search and game simulation | CPU, one game per thread | None. The GPU machine's cores help here |
| Gates and evaluations (`zs-az-arena`) | CPU, the bot's own inference | None. With the `gpu` preset they use all cores |
| The competition bot | CPU | Unchanged |

So the default tiny net gains from all three: training on the GPU, batched self-play, and the
machine's cores, which limit self-play once the network is off the CPU. Batched GPU self-play is
also what makes the small and medium nets affordable to train. `scripts/gpu/bench.py` measures
this on the machine you have.

## Prerequisites

* Linux x86_64 with an NVIDIA GPU and its driver. The locked PyTorch (2.4.1 from PyPI) is a
  CUDA 12.1 build: it needs driver 525.60 or newer and no CUDA toolkit. Blackwell GPUs
  (compute capability 10.x/12.x, such as the RTX 50 series) need PyTorch 2.7 or newer built with
  CUDA 12.8 and driver 570 or newer. `setup.sh` installs that build when it detects such a GPU.
* Windows works only through WSL2 (Ubuntu). Use the normal Windows NVIDIA driver, and do not
  install a Linux driver inside WSL. Clone into the Linux file system (`~/...`): under
  `/mnt/c` builds are very slow.
* A C toolchain, curl and git (Ubuntu: `sudo apt-get install -y build-essential curl git`).
  Rust 1.87 or newer (rustup) and uv: `setup.sh` installs both in your home directory after
  asking.
* About 10 GB of disk (the venv with its CUDA libraries is 5.5 GB, the two Rust build
  directories about 0.4 GB each, plus the uv and cargo caches and the campaign's shards).
* About 19 GB of free RAM for the full replay window of the `gpu` preset (loading it peaks at
  15 GB). With less, the campaign trains on fewer of the older games and says so in its log.
* Python 3.11 or 3.12: PyO3 0.21, which builds the `zsaz` extension, stops at 3.12. `setup.sh`
  installs 3.11.6 (`.python-version`) through uv, or keeps a `.venv` that has 3.11 or 3.12.
* No .NET and no other repository.

### The checkout

Clone the branch. It has everything the campaign needs, including the Rust port of sisterbottina
(`rust/crates/zsbot_sister`), which the `gpu` and `default` presets use as the teacher of
generation 0 and as the opponent of the evaluations:

```sh
git clone -b exact-sim https://github.com/felixmcgregor/zsa0.git
```

To take uncommitted work along, copy the working tree instead, from the directory above the
repository:

```sh
rsync -a --exclude '/rust/target*' --exclude '/.venv' --exclude '/runs' zsa0/ gpubox:zsa0/
```

## Setup

```sh
cd zsa0
scripts/gpu/setup.sh          # --yes: no prompts for user-level installs; --help for the rest
```

The script runs these steps. It is idempotent: run it again after a `git pull` or an
interruption.

1. Checks the system (WSL2, cores, memory, disk) and the GPU. With `nvidia-smi` it reports the
   name, VRAM, driver, compute capability and the highest CUDA version the driver supports. It
   warns when the driver is too old, and when there is no GPU it says so and carries on, with
   everything on the CPU.
2. Checks for a C toolchain, curl and git. A missing system package gets the `apt-get` command
   printed, and the script runs it only after you type `y` (`--yes` does not count for sudo).
3. Rust. If missing, it installs rustup in `~/.rustup` and `~/.cargo` after asking, and updates
   a toolchain older than 1.87.
4. uv. If missing, it installs uv in `~/.local/bin` after asking. Then it
   creates `.venv` with the Python of `.python-version` (3.11.6), unless there is one with 3.11
   or 3.12, and runs `uv sync --no-install-project`, which installs the locked dependencies (CUDA PyTorch from
   PyPI) without building the root project. The code runs from `src/` with `PYTHONPATH=src`.
   On a Blackwell GPU it then installs a newer PyTorch from the CUDA 12.8 index. A CUDA check
   follows.
5. Checks whether `zsbot_sister` is the real port (above).
6. Builds the campaign binaries (`zs-az-selfplay`, `zs-az-arena`, `zs-az-bot`, `zs-az-tool`)
   into `rust/target-az`, the campaign's default `target_dir`.
7. Runs `cargo test --release -p zsbot_az` and `-p zsbot_az_py` (not `zooscape`; that suite is
   long and needs nothing from the GPU).
8. Builds the `zsaz` extension into `rust/target-gpu`, where `src/zsa0/az/gpu.py` finds it. A
   campaign that uses it builds it again when it starts, so it always matches the source.
9. Runs `pytest tests/zsa0_tests/az`: with a GPU this includes training on CUDA in mixed and full
   precision and loading the result on the CPU.
10. Compares batched evaluation on the GPU with the bot's CPU network
    (`python -m zsa0.az.gpu parity`, below), runs `bench.py --quick`, and prints the campaign
    commands with the flags the benchmark recommends.

Logs are in `runs/az-gpu/setup/`. A failed test, parity check or benchmark is reported at the
end and does not stop the script. To build the extension by hand:

```sh
cd rust && PYO3_PYTHON=$PWD/../.venv/bin/python CARGO_TARGET_DIR=target-gpu \
  cargo build --release -p zsbot_az_py --features extension-module
```

`python -m zsa0.az.gpu info` prints the device, the PyTorch and CUDA versions, and which `zsaz`
build it loads. (`maturin develop -m rust/crates/zsbot_az_py/Cargo.toml` can install the
extension into the venv instead, but that copy then goes stale when the source changes.)

## Benchmark

```sh
.venv/bin/python scripts/gpu/bench.py            # tiny, small and medium nets, about 5-10 min
.venv/bin/python scripts/gpu/bench.py --quick    # tiny net, short runs (setup.sh runs this)
```

1. **Training:** steps/s of the `train.py` step at batch 512, 1024 and 2048, in fp32 and with
   mixed precision (bf16, or fp16 before Ampere). The campaign's default, `TrainConfig.amp = "auto"`,
   is bf16 on GPUs that have it and fp32 on older ones, where fp16 was slower (below). Set
   `train.amp` in the campaign config to override it.
2. **Inference:** PyTorch evaluations/s against batch size (4 to 4096), next to the Rust
   kernels on one CPU thread.
3. **Self-play:** simulations/s and games/hour against the number of game threads (0.5 to 4
   times the cores), with batched GPU evaluation, and up to one thread per core with the Rust CPU
   generator. A batched game thread sleeps while its evaluation runs, so the best count is well
   above the number of cores. The searches
   are the same as in self-play (64/16 simulations, playout-cap randomisation), but nothing is
   recorded, and each point covers only the first ticks of its games. For the real rate, compare the
   `games_per_hour` of whole games: `zs-az-selfplay` against `python -m zsa0.az.gpu selfplay`.

At the end it prints a recommendation: the self-play backend, game threads and `--max-batch` as
campaign flags, and an estimate of the minutes per generation of the `gpu` preset. The full results go to `runs/az-gpu/bench-<host>-<time>.json`.
Use the batcher's `mean_batch_rows`, `busy_share` and `hint` to choose `--game-threads`. Mostly
idle with small batches means there are too few game threads or too few cores: add threads while
cores are free (`top`).
Saturated means the GPU is the limit: use a larger batch, AMP or a smaller net.

For reference, on the development machine (14 logical CPUs, loaded by other jobs, no GPU), the
CPU backend reached 270-320 games/hour with 4 threads. Batched self-play on the CPU is only a
plumbing check: PyTorch's overhead per call makes it several times slower than the Rust kernels.

The default of 4 game threads per core has not been measured on a GPU. If the benchmark's best
count is its largest, try more with `--threads` (at most 256, the generator's limit).

### Measured on a GTX 1660 Ti

Laptop with an NVIDIA GeForce GTX 1660 Ti Mobile (Turing, chip TU116, 1,536 CUDA cores, no Tensor or RT
cores, no native bf16, 6 GB) and an Intel i7-9750H (6 cores, 12 threads). PyTorch 2.4.1 with CUDA 12.1,
driver 580. Measured on 23 December 2026 with nothing else running, in fp32.

| | wide (48k weights, the campaign's net) | small | medium |
|---|---|---|---|
| Training, batch 512: GPU / CPU steps per second | 126 / 24.4 (**5.2×**) | 51.3 / 6.46 (**7.9×**) | 14.4 / 1.56 (**9.2×**) |
| Training, batch 1024: GPU / CPU steps per second | 85.5 / 13.2 (**6.5×**) | 27.2 / 2.74 (**9.9×**) | 7.39 / 0.60 (**12×**) |
| Inference, batch 4096: GPU evaluations per second | 373k | 123k | 27.8k |
| Inference, Rust on one CPU thread | 33.7k | 5.1k | 1.0k |

- **CPU training** used 6 threads, one per core. For the wide net, all 12 CPU threads together reach 126k
  evaluations per second in Rust, a third of the GPU.
- **Whole self-play games** with the campaign's network and settings: 1,886 games per hour on the GPU (176
  games, 176 game threads) against 1,157 on the CPU (36 games, 12 threads), **1.6×**. The GPU was 33 % busy.
  The CPU threads that play the games, and the one Python process that feeds the GPU, are the limit.
- **A whole generation** of 176 games and 3,000 training steps at batch 1024 takes about 6 minutes this
  way and would take about 13 on the CPU alone.
- **fp16 is slower than fp32 here:** 1.7 to 3.2 times in training and 2 to 4 times in inference at large
  batches. `amp = "auto"` therefore means fp32 on GPUs without native bf16.

## Smoke run

```sh
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign run --name gpu-smoke --preset smoke
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign status --name gpu-smoke
```

The smoke run goes through every step at small scale: behaviour cloning from the greedy bot,
then three small AlphaZero generations of self-play, training, gate and promotion. It uses at
most 4 game threads, as on the laptop, but the same backend and precision as the full run, so it
shows whether the GPU path works end to end. In `status`, the self-play steps should say
`"backend": "torch"` and the training steps `"device": "cuda"`.

### Self-play backends

| `--selfplay-backend` | What runs |
|---|---|
| `auto` (default) | `torch` when there is a CUDA device, else `rust` |
| `torch` | Batched self-play: many game threads, one PyTorch forward pass for all of them, on the GPU if there is one |
| `rust` | The CPU generator `zs-az-selfplay`, with the bot's own inference on every thread |

`auto` does not know which one is faster on your machine (a weak GPU next to many cores
may lose), so use the backend the benchmark recommends. Both write the same kind of shards, so a campaign can
switch between runs. `--selfplay-backend`, `--game-threads` and `--max-batch` apply to one run and
are not written to `config.json`. Teacher data has no network and always uses the CPU generator.

## Full run

```sh
PYTHONPATH=src nohup .venv/bin/python -m zsa0.az.campaign run --name gpu-v1 --preset gpu \
  > runs/az/gpu-v1.out 2>&1 &
```

The `gpu` preset (`gpu_config` in `src/zsa0/az/config.py`) is the `default` campaign, with the
same net (tiny), search, teacher and promotion rule, sized for a dedicated machine:

| | `default` | `gpu` |
|---|---|---|
| Self-play games per generation (64/16 simulations) | 200 | 400 |
| Training batch, learning rate (4000 steps per generation) | 512, 1e-3 | 1024, 1.4e-3 |
| Replay window | newest 1M samples | newest 1.5M samples |
| Generator threads | 4 | all cores |
| Game threads of the `torch` backend | 4 x cores, at most 256 | 4 x cores, at most 256 |
| Gate (48 games) and evaluation (20 games) at once | 4 and 4 | cores / 2 and cores - 1 |

Both start with 256 games of sisterbottina against itself and behaviour cloning, then run 20
generations. After each, the best net plays 20 games against three sisterbottinas: those `eval`
lines in `status` are the progress that matters here.

The gate plays four searching bots per game on the CPU and can take as long as the self-play. If
the time per generation is too long, set `gate.games` to 0: every new net is then promoted, as in
AlphaZero, and the evaluations still show the progress.

For other settings, write a config and pass it with `--config`. It only applies when the campaign
is created. For example, no gate, or the small net:

```sh
PYTHONPATH=src .venv/bin/python -c "
from zsa0.az.config import NET_PRESETS, gpu_config
c = gpu_config()
c.gate.games = 0
# c.net = NET_PRESETS['small'].model_copy()
open('runs/az-gpu/my-config.json', 'w').write(c.model_dump_json(indent=2))"
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign run --name gpu-v2 --config runs/az-gpu/my-config.json
```

**The campaign of 22 December 2026** (`beam1`, results in [RESULTS.md](../RESULTS.md#e-az-campaign)) used the
wide net, beam search as the teacher and no gate. Its settings are in `scripts/gpu/beam1.json`, in the form
they had from generation 5 on. To repeat it from the start, or to continue the original on the same machine
from its last network:

```sh
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign run --name beam1-repeat --config scripts/gpu/beam1.json
PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign run --name beam1
```

Before committing to a bigger net, keep the bot's budget in mind: it evaluates the net on one
CPU thread within 150 ms per move, which allows about 250 simulations with the tiny net on the
laptop but only about 30 with the small one.

Progress: `campaign status --name gpu-v1`, `runs/az/gpu-v1/campaign.log`, and for batched
self-play `runs/az/gpu-v1/data/genNNN/batched.log`, where a line every 10 s gives
the finished games, `states_per_s` (game states sent for evaluation, about one per simulation),
`evals_per_s` (one per animal, so four times that), mean batch size, batcher busy share and GPU
utilisation. `games` stays at 0 until the first games end, which takes minutes: `states_per_s`
shows that the run is working. `status` also works before the first step has finished, and shows
how many games the current step has played. `nvidia-smi -l 2` shows the GPU itself.

## Resume

Run the same command again. If the campaign is still running, this only says so (`campaign NAME is
already running (pid N)`): one process at a time holds `runs/az/<name>/lock`. Every finished step is recorded in `state.json` and skipped. The
generator skips games whose shard already exists, so interrupted self-play continues where it
stopped. An interrupted training step starts again. To stop a run, press Ctrl-C in its terminal
or signal the campaign process (`kill -INT PID` or `kill PID`). The batched self-play child is
stopped as well: the batcher shuts the queue down, every game thread abandons its game, and
the shards already written are complete (each is written to a temporary file and renamed).
`--generations N` raises the number of generations of an existing campaign.

To continue a campaign on another machine, stop it, copy `runs/az/<name>/` there and run the same
command; the checkout may be in another place there.
Checkpoints written on a GPU load on a machine without one, and the shards have the same format
whichever backend wrote them.

## Outputs

Everything goes to `runs/az/<name>/` (layout as in `src/zsa0/az/campaign.py`):

* `config.json`, `state.json` (finished steps, current best), `metrics.jsonl` (one line per step
  with its numbers; self-play adds `backend`, batched self-play also the batcher report), `campaign.log`;
* `data/teacher/`, `data/genNNN/`: shards (`gNNNNNN.safetensors.gz`, one per game), `games.jsonl`,
  `generator.json`, and for batched self-play `batched.log`;
* `genNNN/`: `ckpt.pt`, `net.safetensors`, `train.jsonl`;
* `gates/genNNN/`, `evals/genNNN/`: arena results;
* `best.safetensors`: the current best net, in the format the Rust bot loads.

Benchmarks and setup logs go to `runs/az-gpu/`.

## Bringing the net back for the arena against sisterbottina

```sh
# on the laptop, from the repository root
mkdir -p runs/az/gpu-v1 && scp gpubox:zsa0/runs/az/gpu-v1/best.safetensors runs/az/gpu-v1/
# copy the whole directory instead (rsync -a gpubox:zsa0/runs/az/gpu-v1/ runs/az/gpu-v1/) to keep metrics and gates
```

The arena binary with the Rust port of sisterbottina (`builtin:sister-rs`, which needs the
`sister` feature):

```sh
cd rust && CARGO_TARGET_DIR=target-az cargo build --release -p zsbot_az --features sister --bin zs-az-arena && cd ..
rust/target-az/release/zs-az-arena run \
  --players builtin:az:model=$PWD/runs/az/gpu-v1/best.safetensors builtin:sister-rs builtin:sister-rs builtin:sister-rs \
  --games 16 --seed 5000 --rotate-seats --jobs 4 --out runs/arena/az-gpu-v1-vs-sister
```

`builtin:az` searches for its 150 ms budget by default (`ms=150`); add `,sims=N` for a fixed
number of simulations per move. The C# sisterbottina can play through the bridge instead
(`stdio:sisterbottina=dotnet $ZSA0_ROOT/dotnet/out/botbridge/BotBridge.dll`, after
`dotnet/BotBridge/build.sh`). On the real engine (`dotnet/out/engine`), `zs-az-bot` plays
through the stdio shim:

```sh
scripts/engine_match.py --players \
  "stdio:az=$PWD/rust/target-az/release/zs-az-bot builtin:az:model=$PWD/runs/az/gpu-v1/best.safetensors" \
  native:sisterbottina native:sisterbottina native:sisterbottina --games 16 --rotate-seats
```

As everywhere in this project, simulator results and real-engine results are reported
separately (`RESULTS.md`).

## Troubleshooting

**Driver too old.** `torch.cuda.is_available()` is False, often with "The NVIDIA driver on your
system is too old". The CUDA 12.1 build needs driver 525.60 or newer, and the CUDA 12.8 build
(Blackwell) needs 570 or newer. Update it (Ubuntu: `sudo ubuntu-drivers install`, or the
`nvidia-driver-5xx` package), reboot, and run `setup.sh` again.

**Several GPUs.** The campaign uses one: CUDA's first, normally the fastest. To choose another, put
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N` in front of `setup.sh`, `bench.py` and the
campaign command, with N as `nvidia-smi` numbers them. Without that, PyTorch 2.4 cannot tell which
GPU of `nvidia-smi` it uses, and `batched.log` leaves out the utilisation.

**"non-finite ..." errors.** Training or self-play stops when the network gives NaN or infinity,
rather than spoil the generations after it. Training in fp16 (only when `train.amp` asks for it) can
overflow: set it to `"auto"` or `"off"` in the campaign's `config.json` and run the command again.

**CUDA not visible.** If `nvidia-smi` fails, the kernel module is not loaded. After a kernel update,
Ubuntu may lack the prebuilt module for the new kernel: install the `linux-modules-nvidia-...` package
that matches the driver and the kernel flavour (such as `linux-modules-nvidia-580-open-generic-hwe-24.04`)
and run `sudo modprobe nvidia-uvm`. Otherwise reboot after a
driver install, and with Secure Boot on, enrol the module key or turn Secure Boot off. If
`nvidia-smi` works but PyTorch sees no GPU, check `CUDA_VISIBLE_DEVICES` (unset it or give a
valid index), that `.venv` has a CUDA build (`python -m zsa0.az.gpu info` shows `cuda_build`;
`+cpu` means a CPU wheel got installed), and inside containers that the NVIDIA container runtime
is in use (`--gpus all`).

**WSL2.** `nvidia-smi` is `/usr/lib/wsl/lib/nvidia-smi` and must work inside WSL before
anything else. The driver is the Windows one. WSL gets half the RAM by default; raise it with
`memory=` in `%UserProfile%\.wslconfig` if training runs out. Keep the clone under `~`.

**Out of GPU memory.** Lower `--max-batch` (batched self-play) or `train.batch_size` in
`config.json` of the campaign, and check `nvidia-smi` for other processes on the GPU. Before starting batched
self-play, the campaign returns the memory its in-process training cached. The nets are small,
and `bench.py` reports the peak memory of every training configuration (`max_mem_mib`).

**Python version / PyO3.** An error such as "the configured Python interpreter version (3.13)
is newer than PyO3's maximum supported version (3.12)" means the build picked up the wrong
Python. Use the 3.11 venv (`uv venv --python 3.11 .venv`, or rerun `setup.sh`), and set
`PYO3_PYTHON=$PWD/.venv/bin/python` for cargo builds.

**`zsaz` import errors.** "... is not the zsaz Python module" means `libzsaz.so` was built
without the Python entry point. A plain `cargo build` or `cargo test -p zsbot_az_py` writes
such a library into the same target directory. Rebuild with `--features extension-module`
("Setup"); a campaign does so by itself. `ZSAZ_LIB=/path/to/libzsaz.so` overrides which build is
loaded, for campaigns too.

**"this campaign plays builtin:sister-rs, but ..."** The checkout is older than the
sisterbottina port and has only a placeholder in `rust/crates/zsbot_sister`: run `git pull`.
`--no-sister` starts a campaign that uses the greedy bot instead.

**`uv sync` and `uv run`.** `uv sync` puts the locked PyTorch back over the Blackwell build, and
plain `uv run` builds the root project first. Run things with `.venv/bin/python` and
`PYTHONPATH=src`, and rerun `setup.sh` after a sync.

**Batched self-play is slow.** Read the hint in `batched.log`, then compare with the CPU backend in
`bench.py`, and switch with `--selfplay-backend rust` if that is faster. The default number of PyTorch CPU threads is 1.
More threads contend with the game threads (`--torch-threads` in `python -m zsa0.az.gpu selfplay`).

## How batched evaluation works

Each game thread runs the self-play code of `zsbot_az::selfplay` unchanged. Its evaluator
(`BatchedEvaluator` in `zsbot_az_py`) encodes the state exactly as the CPU `NetEvaluator` does,
queues the rows (4 animals per simulation) and blocks. The batcher (`src/zsa0/az/gpu.py`) takes
whatever is queued, up to `--max-batch` rows. It waits at most `--timeout-us` for the first row
and returns early once every live game thread is waiting. It copies the batch from pinned host
buffers to the GPU with non-blocking copies, runs the model under `torch.inference_mode` and
autocast (batch norm folded into the convolutions), and hands the raw outputs back. The game
thread then computes priors and values exactly as `NetEvaluator` does.

* Requests carry unique ids and their own buffers, so replies cannot reach the wrong game
  thread, and the queue validates every reply.
* The queue reports `finished` when all game threads are done. Any exception in the batcher,
  Ctrl-C included, shuts the queue down, every waiting or later evaluation fails, and the game
  threads abort.
* In fp32 on the CPU the batched outputs match the Rust network to within 5e-6. That is enough to
  tip a near-tie in a search now and then, and that game then continues differently: with a
  trained net, 5 of 6 games of 500 ticks were identical to the CPU generator's, bit for bit, and
  the sixth was identical for 444 ticks. On a GPU, TF32 and mixed precision round more coarsely,
  so more games will differ.
  `python -m zsa0.az.gpu parity --device cuda` measures the difference: raw outputs in fp32
  (tolerance 1e-4), priors and values in half precision (`--amp bf16` or `fp16`, tolerance 5e-2).

Batched and CPU self-play share the generator code: `zsbot_az::selfplay::run_with` takes the
evaluator of each game thread as an argument, and `run` calls it with the CPU `NetEvaluator`.
