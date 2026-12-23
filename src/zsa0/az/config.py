"""Configuration models of the AlphaZero pipeline (Pydantic, the repository convention).

`NetConfig` is shared with Rust: it is stored as JSON in the exported safetensors metadata and
parsed by `zsbot_az::net::NetConfig`, so field names and meaning must stay in step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

# Must match rust/crates/zsbot_az/src/features.rs (checked by tests/zsa0_tests/az against
# `zs-az-tool layout`).
FEATURE_VERSION = 2
N_PLANES = 15
N_SCALARS = 210
N_ACTIONS = 5
N_VALUE = 4
N_AUX = 4
ACTIONS = ("up", "down", "left", "right", "use")
# Utility of finishing 1st..4th; the search maximises its expectation.
PLACEMENT_UTILITY = (1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUST_DIR = REPO_ROOT / "rust"
DEFAULT_TARGET_DIR = RUST_DIR / "target-az"
RUNS_DIR = REPO_ROOT / "runs" / "az"


class NetConfig(BaseModel):
    """Network shape. See `src/zsa0/az/model.py` and `zsbot_az::net`."""

    format: str = "zsaz-net-1"
    feature_version: int = FEATURE_VERSION
    radius: int = 5
    planes: int = N_PLANES
    scalars: int = N_SCALARS
    channels: int = 16
    blocks: int = 1
    embed: int = 32
    hidden: int = 64

    @property
    def side(self) -> int:
        return 2 * self.radius + 1


# The three sizes measured for the play-time budget (see the zsbot_az crate docs).
NET_PRESETS: dict[str, NetConfig] = {
    "tiny": NetConfig(radius=5, channels=16, blocks=1, embed=32, hidden=64),
    # tiny's convolutions with a larger dense part, which costs little: the convolutions are ~95%
    # of tiny's arithmetic.
    "wide": NetConfig(radius=5, channels=16, blocks=1, embed=64, hidden=128),
    "small": NetConfig(radius=6, channels=32, blocks=2, embed=64, hidden=128),
    "medium": NetConfig(radius=8, channels=48, blocks=3, embed=64, hidden=128),
}


class LossWeights(BaseModel):
    policy: float = 1.0
    value: float = 1.0
    aux_gain20: float = 0.25
    aux_gain100: float = 0.25
    aux_capture: float = 0.25
    # Discounted points to come: the leaf value of the points search, so a full weight.
    aux_return: float = 1.0


class TrainConfig(BaseModel):
    """One training phase over a set of shards."""

    steps: int = 2000
    batch_size: int = 512
    lr: float = 2e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    threads: int = 4
    device: str = "auto"  # "auto" picks CUDA when available
    # Autocast of the network on CUDA: "auto" (bf16 where the GPU has it, else fp32: `gpu.amp_dtype`), "bf16", "fp16" or "off". The CPU always trains in fp32.
    amp: str = "auto"
    # Random x/y mirrors (valid: generated maps are mirror-symmetric).
    augment: bool = True
    holdout_fraction: float = 0.05  # by game id
    eval_every: int = 500
    seed: int = 1
    loss: LossWeights = Field(default_factory=LossWeights)
    # Samples from teacher bots (source != 0) are weighted by this in the policy loss.
    teacher_policy_weight: float = 1.0
    # Teacher samples are subsampled (at random, seeded) to at most this fraction of the
    # training set when self-play data is present (None: no cap). The campaign sets it per
    # generation from `CampaignConfig.teacher_share` (see there).
    teacher_max_share: Optional[float] = None
    max_samples: Optional[int] = None  # cap on samples loaded (newest first)


class SelfPlayConfig(BaseModel):
    """Self-play generation (`zs-az-selfplay`; field names match `zsbot_az::selfplay::GenConfig`,
    except the first five, which choose and tune the backend: `zsa0.az.backend`)."""

    # Where the network runs: "rust" (the CPU generator), "torch" (evaluations batched across
    # games in PyTorch) or "auto" (torch when CUDA is available, else rust).
    backend: str = "auto"
    device: str = "auto"  # torch backend: "auto" picks CUDA when available
    amp: str = "auto"  # torch backend on CUDA: auto | bf16 | fp16 | off
    max_batch: int = 1024  # torch backend: rows per forward pass, 4 per simulation
    game_threads: int = 0  # torch backend: 0 = 4 x cores (at most 256)

    games: int = 32
    threads: int = 4  # rust backend: 0 = all cores
    sims: int = 64  # full searches (policy targets)
    fast_sims: int = 16  # playout-cap randomisation: cheap searches
    full_prob: float = 0.25
    record_prob: float = 1.0  # per animal, of full-search ticks
    # Per animal, of fast-search ticks (value/aux targets only).
    fast_record_prob: float = 0.05
    c_puct: float = 1.5
    fpu: float = 0.2
    fpu_visits: float = 1.0  # with points: virtual visits of the node's own value behind `fpu`
    dirichlet_alpha: float = 0.5
    dirichlet_frac: float = 0.25
    max_depth: int = 64
    # Weights of points and placement in the search value (`zsbot_az::search`, "Points").
    points_w: float = 0.0
    place_w: float = 1.0
    prior_temp: float = 1.0  # temperature of the network's priors in the search
    temperature: float = 1.0
    temperature_late: float = 0.3
    temperature_ticks: int = 50
    max_ticks: Optional[int] = None
    # Other bots that may take seats (registry or stdio specs, e.g. "builtin:greedy"), and the
    # chance that a seat is given to one of them.
    opponents: list[str] = Field(default_factory=list)
    opponent_prob: float = 0.0
    budget_ms: int = 150
    seed_base: int = 1_000_000


class TeacherConfig(BaseModel):
    """Behaviour-cloning data for generation 0 (`zs-az-selfplay` in teacher mode)."""

    spec: str = "builtin:greedy"
    games: int = 64
    record_prob: float = 0.25
    threads: int = 4  # 0 = all cores
    seed_base: int = 2_000_000


class GateConfig(BaseModel):
    """New net vs current best in the arena: two seats each, rotated, `--timing fixed`, and
    `sims` simulations per move as fixed work (the bot ignores the clock when `sims > 0`), so
    results do not depend on machine load: two runs of the same 2-game gate at 64 simulations
    took 82 s and 43 s and gave identical results and bot notes, with 64 simulations on all
    6,384 moves. (Reproducible for the same model paths: the arena seeds each bot from its spec
    string, path included, so the same nets in another directory play partly different games.)
    Generation g plays seeds `seed + 1000 g` (fresh seeds every generation).

    Promotion is a one-sided test on the per-game placement-utility difference d = new - best:
    promote when the lower `confidence` bound of mean(d) (Student t) exceeds `threshold`. An
    equally strong net then passes 5% of the time instead of ~45% (the earlier rule promoted
    on the point estimate). The bound needs mean(d) > t * sd / sqrt(games); the smoke gates
    measured sd 0.53 (pre-fix run) to 0.82 (rerun), i.e. 0.13-0.20 with 48 games and 0.19-0.28
    with 24. `games = 0` skips the gate and promotes every new net (AlphaZero's "always
    replace")."""

    games: int = 16
    sims: int = 64
    jobs: int = 1  # parallel games; 0 = from the cores (`backend.arena_jobs`)
    max_ticks: Optional[int] = None
    seed: int = 77_000
    threshold: float = 0.0
    confidence: float = 0.95  # one-sided; 0.5 reproduces "promote when mean > threshold"


class EvalConfig(BaseModel):
    """Optional monitoring after each generation: the best net against fixed opponents."""

    games: int = 0  # 0 = off
    opponent: str = "builtin:greedy"
    sims: int = 64
    jobs: int = 1  # parallel games; 0 = from the cores (`backend.arena_jobs`)
    seed: int = 88_000


class CampaignConfig(BaseModel):
    """The generation loop: (teacher data -> behaviour cloning) then, per generation,
    self-play with the best net -> train on the replay window -> export -> gate -> promote.

    The defaults are the recommended full campaign; `smoke_config` is the small version used
    to verify the pipeline. Choices and measured costs (development CPU, <= 4 threads, load
    15-25):

    * net `tiny`: the bot plays on the CPU, where the 150 ms budget buys ~250 simulations with
      tiny (106 us per evaluation) and ~30 with small (0.9 ms).
    * teacher `builtin:sister-rs` (the exact Rust port of sisterbottina, needs the `sister`
      cargo feature): 256 games, ~14 min at ~1,100-1,200 games/h; behaviour cloning 6,000 steps.
    * self-play 200 games per generation at 64/16 simulations: 198-322 games/h, 37-61 min.
    * training 4,000 steps at 4.4-6 steps/s: 11-15 min.
    * gate 48 games at 64 simulations, 4 at a time: 22-41 min. With the per-game spread of the
      smoke gates (sd 0.53-0.97) it promotes a net better by +0.2 utility 42-79% of the time,
      an equal one 5%. `gate.games = 0` (always promote, as AlphaZero) saves this time.
    * evaluation 20 games against three sister-rs at 64 simulations: ~8 min; the progress
      measure that matters for the project's question.

    That is ~1.3-2 h per generation, ~26-40 h for 20 (a third less without the gate). On a GPU machine
    training takes minutes and self-play and arena games scale with the CPU cores
    (docs/GPU.md, `gpu_config`)."""

    name: str = "default"
    generations: int = 20
    net: NetConfig = Field(default_factory=lambda: NET_PRESETS["tiny"].model_copy())
    teacher: Optional[TeacherConfig] = Field(
        default_factory=lambda: TeacherConfig(spec="builtin:sister-rs", games=256)
    )
    selfplay: SelfPlayConfig = Field(default_factory=lambda: SelfPlayConfig(games=200))
    train: TrainConfig = Field(
        default_factory=lambda: TrainConfig(steps=4000, lr=1e-3, max_samples=1_000_000)
    )
    bootstrap_train: TrainConfig = Field(
        default_factory=lambda: TrainConfig(steps=6000)
    )
    gate: GateConfig = Field(
        default_factory=lambda: GateConfig(games=48, sims=64, jobs=4)
    )
    eval: EvalConfig = Field(
        default_factory=lambda: EvalConfig(
            games=20, opponent="builtin:sister-rs", sims=64, jobs=4
        )
    )
    window: int = 4  # generations of self-play data in the replay window
    # Keep the bootstrap (teacher) data in the replay window, capped: in generation g >= 1 it is
    # subsampled to at most `teacher_share * teacher_share_decay ** (g - 1)` of the training set
    # (25%, 12.5%, 6%, ... by default). Uncapped, greedy one-hot imitation was 74% of the
    # policy-loss weight of smoke generation 1 and 45% of generation 2.
    keep_teacher_data: bool = True
    teacher_share: float = 0.25
    teacher_share_decay: float = 0.5
    # Cargo target directory, relative to the repository root, so that a campaign directory can be
    # copied to a checkout elsewhere (`campaign.resolve_target_dir`).
    target_dir: str = str(DEFAULT_TARGET_DIR.relative_to(REPO_ROOT))
    # zsbot_az cargo features of the campaign's binaries: "sister" adds `builtin:sister-rs`,
    # the Rust port of sisterbottina (teacher, evaluation opponent, self-play opponent). Every
    # preset uses the same features, so campaigns sharing `target_dir` share the binaries.
    cargo_features: list[str] = Field(default_factory=lambda: ["sister"])


def smoke_config(name: str = "smoke") -> CampaignConfig:
    """A small campaign on <= 4 threads that exercises every step: behaviour cloning from
    greedy, then three small AlphaZero generations. Training uses 2 threads: on a shared,
    oversubscribed machine 2 PyTorch threads trained the tiny net faster than 4 (3.8 vs
    3.1 steps/s at load average ~39)."""
    return CampaignConfig(
        name=name,
        generations=3,
        teacher=TeacherConfig(games=64, record_prob=0.25),
        selfplay=SelfPlayConfig(
            games=8, sims=32, fast_sims=8, full_prob=0.25, fast_record_prob=0.05, game_threads=4
        ),
        train=TrainConfig(
            steps=600, eval_every=200, lr=1e-3, max_samples=64_000, threads=2
        ),
        bootstrap_train=TrainConfig(steps=1500, eval_every=500, threads=2),
        gate=GateConfig(games=8, sims=16),
        eval=EvalConfig(),  # off
        window=2,
    )


def gpu_config(name: str = "gpu") -> CampaignConfig:
    """The default campaign for a dedicated GPU machine (docs/GPU.md): the same net, teacher,
    search and gate rules, with thread and job counts taken from the machine (0) and more data:

    * 400 self-play games per generation instead of 200 (~920k samples, 2,300 per game).
    * training batch 1024 instead of 512 at the same steps, so twice the samples drawn, as the
      data doubles; the learning rates grow by sqrt(2). At equal samples drawn, batch 1024 at
      sqrt(2) x lr learned as well as 512 on the smoke data (behaviour cloning, held out: policy
      CE 0.1025 vs 0.1029, value CE 0.584 vs 0.582); batch 2048 at 2 x lr did worse on the value
      (0.610).
    * `max_samples` 1.5M (6 GB loaded, 12 GB at the peak of loading); the campaign lowers it by
      itself on a machine with less free memory.

    The sizes come from CPU measurements; `scripts/gpu/bench.py` estimates the minutes per
    generation on the machine at hand."""
    return CampaignConfig(
        name=name,
        teacher=TeacherConfig(spec="builtin:sister-rs", games=256, threads=0),
        selfplay=SelfPlayConfig(games=400, threads=0),
        train=TrainConfig(steps=4000, batch_size=1024, lr=1.4e-3, max_samples=1_500_000),
        bootstrap_train=TrainConfig(steps=6000, batch_size=1024, lr=2.8e-3),
        gate=GateConfig(games=48, sims=64, jobs=0),
        eval=EvalConfig(games=20, opponent="builtin:sister-rs", sims=64, jobs=0),
    )


PRESETS = {"default": CampaignConfig, "smoke": smoke_config, "gpu": gpu_config}
