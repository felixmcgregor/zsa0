#!/usr/bin/env python3
"""Writes the engine-fix lockstep scenarios: regressions for the divergences fixed after the
engine review (settings binding, BOM world files, exceptions the engine throws while playing,
non-finite settings). `zs-verify suite` runs every file here (see zs-verify `scenarios.rs`):
overlays (`ov_*.json`) as batches of games, scripts (`sc_*.json`) once, maps (`map_*.txt`) as
`file:` worlds; `settings_binding.json` is the binding corpus (gen_settings_corpus.py).

    gen_scenarios.py [path to EC2025/Zooscape/StarterWorlds]   (copies World1.txt, read only)
"""
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
SMALL = "generate:21|2|0.5|0.5"
NEVER = {"Mean": 1000, "StdDev": 0, "Min": 1000, "Max": 1000}
ONE = {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1}


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def check_map(rows):
    assert len({len(r) for r in rows}) == 1 and len(rows) == len(rows[0]), "map must be square"
    text = "".join(rows)
    assert text.count("4") == 4 and text.count("3") == 1
    return "string:" + "\n".join(rows)


# ------------------------------------------------ binding: what the real host binds, in games
# Comments, trailing commas, a lower-case wrapper, case-insensitive keys, colon paths and the
# Int32Converter / DoubleConverter string forms (hex, '#', '&h', whitespace, trailing NUL).
(HERE / "ov_binder_syntax.json").write_text("""// engine-fix: .NET configuration syntax in a real game
{
  "gamesettings": {
    /* block comment */ "worldmap": "generate:21|2|0.5|0.5",
    "MAXTICKS": "0x1F4", // 500
    "powerUps:spawnInterval": {"mean": " 9 ", "stdDev": "2.5", "MIN": "#3", "max": "&h10"},
    "PowerUps": {"DistanceFromPlayers": "+2", "distanceFromOtherPowerUps": "3\\u0000"},
    "scoreStreak": {"multiplierGrowthFactor": ".5", "Max": "3.", "resetGrace": "\\u00a02\\t"},
    "Obstacles": {"SpawnInterval": {"Mean": 12, "StdDev": "1E+0", "Min": 4, "Max": 20},},
  },
  "MaxTicks": 9999,
}
""", encoding="utf-8")

# Case variants of type names: with this many configuration leaves the unstable List.Sort keeps
# the canonical spellings, and the variants' values land on the canonical entries.
write("ov_binder_types_case.json", {
    "WorldMap": SMALL, "MaxTicks": 500,
    "PowerUps": {"SpawnInterval": {"Mean": 6, "StdDev": 2, "Min": 2, "Max": 10},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2,
                 "Types": {"scavenger": {"RarityWeight": 3, "Value": 1, "Duration": 2},
                           "POWERPELLET": {"Value": 9},
                           "BigMooseJuice": {"RarityWeight": 1}}},
})

# An entry whose value does not convert is dropped silently (BindDictionary swallows the
# error): no ChameleonCloak at all, a scalar for Scavenger is ignored (it has children).
write("ov_binder_types_dropped.json", {
    "WorldMap": SMALL, "MaxTicks": 500,
    "PowerUps": {"SpawnInterval": {"Mean": 5, "StdDev": 2, "Min": 2, "Max": 9},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2,
                 "Types": {"ChameleonCloak": {"Duration": "forever"}, "Scavenger": "x"}},
})

# The same overlay file with a UTF-8 byte order mark (AddJsonStream's StreamReader skips it).
(HERE / "ov_bom_overlay.json").write_bytes(
    b"\xef\xbb\xbf" + json.dumps({"WorldMap": SMALL, "MaxTicks": 300, "PointsPerPellet": 3}).encode())

# ------------------------------------------------ non-finite doubles (oracle prints them now)
write("ov_nan_powerup_stddev.json", {
    "WorldMap": SMALL, "MaxTicks": 400,
    "PowerUps": {"SpawnInterval": {"Mean": 8, "StdDev": "NaN", "Min": 2, "Max": 20}},
})
write("ov_nan_obstacle_stddev.json", {
    "WorldMap": SMALL, "MaxTicks": 400,
    "Obstacles": {"SpawnInterval": {"Mean": 8, "StdDev": "-nan", "Min": 2, "Max": 20}},
})
write("ov_nan_zookeeper_stddev.json", {
    "WorldMap": SMALL, "MaxTicks": 400,
    "Zookeepers": {"SpawnInterval": {"Mean": 30, "StdDev": "NaN", "Min": 10, "Max": 60}, "Max": 3},
})
write("ov_nan_respawn_stddev.json", {
    "WorldMap": SMALL, "MaxTicks": 400,
    "PelletRespawn": {"SpawnInterval": {"Mean": 10, "StdDev": "NaN", "Min": 3, "Max": 30}},
})
write("ov_infinite_stddev.json", {
    "WorldMap": SMALL, "MaxTicks": 400,
    "PowerUps": {"SpawnInterval": {"Mean": 8, "StdDev": "Infinity", "Min": 2, "Max": 20}},
    "Obstacles": {"SpawnInterval": {"Mean": 8, "StdDev": "-Infinity", "Min": 2, "Max": 20}},
    "Zookeepers": {"SpawnInterval": {"Mean": 30, "StdDev": "RAW", "Min": 10, "Max": 60}, "Max": 3},
    "PelletRespawn": {"SpawnInterval": {"Mean": 10, "StdDev": "+Infinity", "Min": 3, "Max": 30}},
})
# the number 1e400 (a JSON number that double.Parse turns into +Infinity)
path = HERE / "ov_infinite_stddev.json"
path.write_text(path.read_text(encoding="utf-8").replace('"RAW"', "1e400"), encoding="utf-8")
write("ov_streak_nan.json", {
    "WorldMap": SMALL, "MaxTicks": 300,
    "ScoreStreak": {"MultiplierGrowthFactor": "NaN", "Max": 4, "ResetGrace": 2},
})
write("ov_streak_infinite.json", {
    "WorldMap": SMALL, "MaxTicks": 300,
    "ScoreStreak": {"MultiplierGrowthFactor": 1e308, "Max": "Infinity", "ResetGrace": 2},
})

# ------------------------------------------------ exceptions thrown while playing
# Types without BigMooseJuice: the first pellet eaten throws KeyNotFoundException.
write("ov_fail_missing_bmj.json", {
    "WorldMap": SMALL, "MaxTicks": 300,
    "PowerUps": {"Types": {"BigMooseJuice": {"Value": "x"}}},
})
# Types without PowerPellet: eating (or scavenging) a power pellet throws; power pellets spawn
# often here, but none of the PowerPellet type (its weight entry is gone).
# The map (review-spawning/map_file_plain.txt) has four power pellets and initial power-ups.
PLAIN_MAP = check_map((HERE.parent / "review-spawning" / "map_file_plain.txt")
                      .read_text(encoding="utf-8").replace("\r", "").split())
write("ov_fail_missing_power_pellet.json", {
    "WorldMap": PLAIN_MAP, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 4, "StdDev": 1, "Min": 1, "Max": 8},
                 "DistanceFromPlayers": 1, "DistanceFromOtherPowerUps": 1,
                 "Types": {"PowerPellet": {"Duration": "x"}, "Scavenger": {"RarityWeight": 30}}},
})
# No Empty/Pellet cell: the first spawn search throws ArgumentOutOfRangeException after one
# draw (power-up search first, or the obstacle search when only its timer is due).
NO_SPAWN_CELLS = check_map(["11111", "14541", "15351", "14541", "11111"])
write("ov_fail_no_spawn_cells_powerup.json", {
    "WorldMap": NO_SPAWN_CELLS, "MaxTicks": 50,
    "PowerUps": {"SpawnInterval": ONE}, "Obstacles": {"SpawnInterval": ONE},
})
write("ov_fail_no_spawn_cells_obstacle.json", {
    "WorldMap": NO_SPAWN_CELLS, "MaxTicks": 50,
    "PowerUps": {"SpawnInterval": NEVER}, "Obstacles": {"SpawnInterval": ONE},
})
# ... and when no search is due in tick 1, the game simply ends then (it has no pellets).
write("ov_no_spawn_cells_ends.json", {
    "WorldMap": NO_SPAWN_CELLS, "MaxTicks": 50,
    "PowerUps": {"SpawnInterval": NEVER}, "Obstacles": {"SpawnInterval": NEVER},
})

# Scripts: animal 0 (cage (1,0)) steps left onto the scavenger at (0,0), then uses it while
# blocked (the wrap target (8,0) is a wall), so nothing is eaten before ProcessScavenger scans
# x 0..2 (outer) and y 0..2 (inner): the first pellet or power pellet decides which lookup
# throws. The other animals have no commands; the zookeeper is walled in.
def scavenger_map(first):
    return check_map([
        "742111221",
        first + "22111222",
        "212141122",
        "111111111",
        "111131111",
        "111111111",
        "221141212",
        "222111522",
        "222111241",
    ])


def scavenger_script(first, types, seed):
    return {
        "settings": {
            "WorldMap": scavenger_map(first),
            "PowerUps": {"SpawnInterval": NEVER,
                         "Types": dict(types, Scavenger={"Value": 2, "Duration": 3})},
            "Obstacles": {"SpawnInterval": NEVER},
        },
        "map": None, "seed": seed,
        "ticks": [[[0, 3]], [[0, 5]], [], []],
    }


DROP = {"Value": "not a number"}
# power pellet first, PowerPellet missing: GetPowerPelletScore() throws 'PowerPellet'
write("sc_fail_scavenger_power_pellet_first.json",
      scavenger_script("5", {"PowerPellet": DROP, "BigMooseJuice": DROP}, 21))
# power pellet first, only BigMooseJuice missing: the score works, Types["BigMooseJuice"] throws
write("sc_fail_scavenger_power_pellet_bmj.json",
      scavenger_script("5", {"BigMooseJuice": DROP}, 22))
# pellet first, both missing: 'BigMooseJuice'
write("sc_fail_scavenger_pellet_first.json",
      scavenger_script("2", {"PowerPellet": DROP, "BigMooseJuice": DROP}, 23))
# control: nothing missing, the scavenger scores normally
write("sc_scavenger_blocked_control.json", scavenger_script("5", {}, 24))


# Using a held power-up whose type is not in Types: GetActivePowerUp throws ArgumentException.
def unknown_active(seed):
    script = scavenger_script("2", {}, seed)
    script["settings"]["PowerUps"]["Types"] = {"Scavenger": {"Duration": "x"}}
    return script


write("sc_fail_unknown_active_power_up.json", unknown_active(25))

# ------------------------------------------------ world files read like File.ReadAllText
plain = (HERE.parent / "review-spawning" / "map_file_plain.txt").read_bytes()
(HERE / "map_utf16le_bom.txt").write_bytes(b"\xff\xfe" + plain.decode("utf-8").encode("utf-16-le"))
(HERE / "map_utf8_bom_lf.txt").write_bytes(b"\xef\xbb\xbf" + plain.replace(b"\r\n", b"\n"))
if len(sys.argv) > 1:
    shutil.copyfile(pathlib.Path(sys.argv[1]) / "World1.txt", HERE / "map_starter_world1.txt")
print("written to", HERE)
