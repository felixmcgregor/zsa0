"""src/zsa0/viewer/record_engine.py on a tiny synthetic real-engine game (no engine needed)."""

import copy
import gzip
import importlib.util
import json
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "src" / "zsa0" / "viewer"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"viewer_{name}", VIEWER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


record_engine = load("record_engine")
build = load("build")

BEAM = "aaaaaaaa-0000-0000-0000-000000000000"
SISTER = "bbbbbbbb-0000-0000-0000-000000000000"

# 5x5: walls round the edge, cages (4) at (1,1) and (3,3), zookeeper spawn (3) at (2,2), pellets.
GRID = ["11111", "14221", "12321", "12241", "11111"]


def game_state(tick: int, grid: list[str], beam: tuple, sister: tuple) -> dict:
    """One line of gameLogs.log.gz: cells x-major, animals in the engine's (not the seat) order."""
    cells = [{"X": x, "Y": y, "Content": int(grid[y][x])} for x in range(5) for y in range(5)]

    def animal(token, nickname, spawn, at):
        (x, y), score = at
        return {
            "Id": token, "Nickname": nickname, "X": x, "Y": y, "SpawnX": spawn[0], "SpawnY": spawn[1],
            "Score": score, "CapturedCounter": 0, "DistanceCovered": tick, "IsViable": (x, y) != spawn,
            "HeldPowerUp": None, "ActivePowerUp": None,
        }  # fmt: skip

    return {
        "TimeStamp": f"2026-12-21T12:00:0{tick}.0Z",
        "Tick": tick,
        "Cells": cells,
        "Animals": [animal(SISTER, "sisterbottina", (3, 3), sister), animal(BEAM, "beam", (1, 1), beam)],
        "Zookeepers": [{"Id": "z1", "Nickname": "Keeper", "X": 2, "Y": 2, "SpawnX": 2, "SpawnY": 2}],
    }


def make_run(tmp_path: Path) -> tuple[Path, dict]:
    eaten = ["11111", "14021", "12321", "12241", "11111"]
    lines = [
        game_state(1, GRID, ((1, 1), 0), ((3, 3), 0)),
        game_state(2, eaten, ((2, 1), 64), ((3, 3), 0)),
        game_state(3, eaten, ((2, 1), 64), ((3, 2), 64)),
    ]
    logs = tmp_path / "run" / "game_000" / "logs"
    logs.mkdir(parents=True)
    with gzip.open(logs / "gameLogs.log.gz", "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(line) + "\n" for line in lines)
    record = {
        "game": 0, "seed": 7, "tick_ms": 200, "max_ticks": 3, "map": "generate:5|1|0.0|0.5", "ok": True,
        "engine": {"ticks": 3}, "duty_cycle_overruns": 0, "id_source": "callback",
        "players": [
            {"seat": 0, "spec": "stdio:beam", "name": "beam", "token": BEAM, "score": 128, "captured": 0,
             "power_ups_used": 0, "placement": 1},
            {"seat": 1, "spec": "native:sisterbottina", "name": "sisterbottina", "token": SISTER, "score": 64,
             "captured": 0, "power_ups_used": 0, "placement": 2},
        ],
    }  # fmt: skip
    (tmp_path / "run" / "results.jsonl").write_text(json.dumps(record) + "\n")
    return tmp_path / "run", record


def test_converts_ticks_seats_and_final_result(tmp_path):
    run_dir, record = make_run(tmp_path)
    header, states = record_engine.convert_game(run_dir / "game_000", record, {})

    # Log line Tick T is the state after tick T-1; the final tick comes from the result.
    assert [s["tick"] for s in states] == [0, 1, 2, 3]
    # Seat order by token, although the log lists sisterbottina first.
    assert header["players"] == [{"name": "beam", "kind": "stdio"}, {"name": "sisterbottina", "kind": "native"}]
    assert header["engine"]["animal_order"] == [1, 0]
    assert (states[1]["animals"][0]["x"], states[1]["animals"][0]["y"], states[1]["animals"][0]["score"]) == (2, 1, 64)
    assert states[1]["cells"][1] == "14021"  # x-major cells turned into rows
    assert states[0]["zookeepers"] == [{"x": 2, "y": 2}]
    # Final frame: the engine's final scores, everything else as the tick before.
    assert [a["score"] for a in states[3]["animals"]] == [128, 64]
    assert [(a["x"], a["y"]) for a in states[3]["animals"]] == [(a["x"], a["y"]) for a in states[2]["animals"]]
    assert states[3]["cells"] == states[2]["cells"]

    problems, facts = record_engine.check_game(header, states, record)
    assert problems == []
    assert facts["final_delta"] == [64, 0]
    assert facts["placements_checked"] == 2


def test_checks_catch_jumps_and_wrong_results(tmp_path):
    run_dir, record = make_run(tmp_path)
    header, states = record_engine.convert_game(run_dir / "game_000", record, {})
    jumped = copy.deepcopy(states)
    jumped[2]["animals"][1]["y"] = 1  # (3, 3) -> (3, 1): two cells in one tick
    problems, _ = record_engine.check_game(header, jumped, record)
    assert any("jumped" in text for text in problems)
    wrong = copy.deepcopy(record)
    wrong["players"][0]["placement"] = 2
    problems, _ = record_engine.check_game(header, states, wrong)
    assert any("placement" in text for text in problems)


def test_placements_break_ties_like_the_engine():
    # GameOver: OrderBy(Score).Reverse() over the engine's animal order.
    assert record_engine.engine_placements([5, 7, 5, 7], [0, 2, 3, 1]) == [4, 1, 3, 2]
    assert record_engine.engine_placements([9, 3, 6, 1], [3, 2, 1, 0]) == [1, 3, 2, 4]


def test_replay_file_round_trips_through_build(tmp_path):
    run_dir, record = make_run(tmp_path)
    header, states = record_engine.convert_game(run_dir / "game_000", record, {})
    path = tmp_path / "g.replay.jsonl.gz"
    record_engine.write_replay(path, header, states)
    lines = [json.loads(text) for text in gzip.open(path, "rt", encoding="utf-8")]
    assert lines[0]["source"] == "engine"
    assert [bool(line.get("result_frame")) for line in lines[1:]] == [False, False, False, True]
    read_header, read_states, _ = build.read_replay(path)
    assert read_states == states
    data = build.build_data(read_header, read_states, [None] * len(read_states), "t")
    assert data["n"] == 4 and data["header"]["source"] == "engine"


def test_index_lists_games(tmp_path):
    run_dir, record = make_run(tmp_path)
    run = {"players": [{"spec": "native:sisterbottina"}, {"spec": "stdio:beam"}], "seeds": [7]}
    index = tmp_path / "index.html"
    record_engine.write_index(index, "demo", run, {0: record}, {0: "g000_seed7.html"}, {})
    page = index.read_text()
    assert 'href="g000_seed7.html"' in page and "1 of 1 games finished" in page
    assert "<th class=\"left\">beam</th>" in page and "prefers-color-scheme: dark" in page
