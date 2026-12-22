#!/usr/bin/env python3
"""Writes the review-spawning lockstep scenarios (settings overlays and zs-verify scripts).

Slice: GameStateService constructor + ProcessSpawning, GlobalSeededRandomizer
(NormalNextDouble / NextWeightedValue / GetRandomElement), PowerUpService, ProcessPowerUps /
ActivatePowerUp / ProcessScavenger / ProcessChameleonCloak, settings binding.
Run ./run.sh afterwards. Maps are validated here (square, 4 cages, 1 zookeeper spawn).
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
INT_MIN, INT_MAX = -(2**31), 2**31 - 1


def check_map(rows):
    assert len({len(r) for r in rows}) == 1 and len(rows) == len(rows[0]), "map must be square"
    text = "".join(rows)
    assert text.count("4") == 4 and text.count("3") == 1, (text.count("4"), text.count("3"))
    return "string:" + "\n".join(rows)


def cages(rows):
    """Animal spawn points in the engine's order: x outer, y inner."""
    n = len(rows)
    return [(x, y) for x in range(n) for y in range(n) if rows[y][x] == "4"]


def spawn_cells(rows):
    return sum(row.count("0") + row.count("2") for row in rows)


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1) + "\n")


def script(settings, seed, ticks, map_=None):
    return {"settings": settings, "map": map_, "seed": seed, "ticks": ticks}


# ---------------------------------------------------------------- overlays (randomized batches)
SMALL = "generate:21|2|0.5|0.5"
write("ov_players_overflow.json", {
    # distance * distance wraps: 46341^2 < 0, 65535^2 = -131071 -> no animal is "within"
    # box bound x + 2147483640 overflows for x > 7 -> empty box outside the top-left 8x8
    "WorldMap": SMALL, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 46341, "DistanceFromOtherPowerUps": 1},
    "Obstacles": {"SpawnInterval": {"Mean": 2, "StdDev": 1, "Min": 1, "Max": 4},
                  "DistanceFromPlayers": 65535, "DistanceFromPlayerSpawnPoints": 2147483640},
    "PelletRespawn": {"SpawnInterval": {"Mean": 15, "StdDev": 4, "Min": 8, "Max": 25}},
    "Zookeepers": {"SpawnInterval": {"Mean": 40, "StdDev": 8, "Min": 25, "Max": 55}, "Max": 5},
})
write("ov_negative_dist.json", {
    # -3 -> distSquared 9; box distance -1 / -5 -> empty box; int.MinValue^2 wraps to 0
    "WorldMap": "generate:31|11|1|1", "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 2, "StdDev": 1, "Min": 1, "Max": 4},
                 "DistanceFromPlayers": -3, "DistanceFromOtherPowerUps": -1},
    "Obstacles": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                  "DistanceFromPlayers": INT_MIN, "DistanceFromPlayerSpawnPoints": -5},
})
write("ov_box_overflow.json", {
    # x + 2147483637 overflows for x > 10: the box is the whole map only for x <= 10 and y <= 10
    "MaxTicks": 800,
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2147483637},
    "Obstacles": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                  "DistanceFromPlayers": 46341, "DistanceFromPlayerSpawnPoints": INT_MAX},
})
write("ov_timers_nonpositive.json", {
    # timers <= 0: "--t > 0" fails every tick; negative values are stored and dumped
    "MaxTicks": 500,
    "PowerUps": {"SpawnInterval": {"Mean": 0, "StdDev": 2, "Min": -3, "Max": 2},
                 "DistanceFromPlayers": 3, "DistanceFromOtherPowerUps": 3},
    "Obstacles": {"SpawnInterval": {"Mean": -1, "StdDev": 2, "Min": -4, "Max": 1}},
    "Zookeepers": {"SpawnInterval": {"Mean": 1, "StdDev": 3, "Min": -2, "Max": 4}, "Max": 7},
})
write("ov_respawn_zero.json", {
    # respawn key == current tick: processed in the same tick (blocked unless captured)
    "WorldMap": SMALL, "MaxTicks": 800,
    "PelletRespawn": {"SpawnInterval": {"Mean": 0, "StdDev": 0, "Min": 0, "Max": 0}},
    "Zookeepers": {"SpawnInterval": {"Mean": 10, "StdDev": 3, "Min": 5, "Max": 15}, "Max": 6},
    "PowerUps": {"SpawnInterval": {"Mean": 8, "StdDev": 2, "Min": 3, "Max": 13},
                 "DistanceFromPlayers": 3, "DistanceFromOtherPowerUps": 3},
})
write("ov_respawn_one.json", {
    "WorldMap": SMALL, "MaxTicks": 800,
    "PelletRespawn": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1}},
})
write("ov_respawn_negative.json", {
    # keys in the past are never processed and stay in PelletsToRespawn; (int) truncates to 0
    "WorldMap": SMALL, "MaxTicks": 500,
    "PelletRespawn": {"SpawnInterval": {"Mean": -2, "StdDev": 3, "Min": -6, "Max": 2}},
})
write("ov_zk_max1.json", {
    # Zookeepers.Count >= Max: the zookeeper timer is never decremented
    "MaxTicks": 300,
    "Zookeepers": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5}, "Max": 1},
})
write("ov_zk_max2.json", {
    "MaxTicks": 300,
    "Zookeepers": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5}, "Max": 2},
})
write("ov_scavenger_order.json", {
    # every AddToScore of a tick gets a different multiplier (Max never reached), so the
    # x-outer/y-inner order of ProcessScavenger and pellet vs power pellet points show
    "WorldMap": "generate:31|11|1|1", "MaxTicks": 800, "PointsPerPellet": 7,
    "ScoreStreak": {"MultiplierGrowthFactor": 0.0137, "Max": 1000, "ResetGrace": 60},
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 1,
                 "Types": {"PowerPellet": {"RarityWeight": 6, "Value": 13, "Duration": 0},
                           "Scavenger": {"RarityWeight": 8, "Value": 3, "Duration": 6},
                           "ChameleonCloak": {"RarityWeight": 1, "Value": 0, "Duration": 4},
                           "BigMooseJuice": {"RarityWeight": 2, "Value": 4, "Duration": 3}}},
})
write("ov_durations_edge.json", {
    # Duration <= 0 still processes once; Scavenger box beyond the map; negative BMJ bonus
    "WorldMap": SMALL, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2,
                 "Types": {"PowerPellet": {"RarityWeight": 2, "Value": -3, "Duration": 0},
                           "Scavenger": {"RarityWeight": 5, "Value": 60, "Duration": -2},
                           "ChameleonCloak": {"RarityWeight": 5, "Value": 0, "Duration": 0},
                           "BigMooseJuice": {"RarityWeight": 5, "Value": -3, "Duration": 1}}},
})
write("ov_weights_mixed.json", {
    # weights <= 0 are dropped; PowerPellet/Scavenger tie keeps dictionary order
    "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 4, "StdDev": 1, "Min": 2, "Max": 6},
                 "DistanceFromPlayers": 4, "DistanceFromOtherPowerUps": 4,
                 "Types": {"BigMooseJuice": {"RarityWeight": 0},
                           "ChameleonCloak": {"RarityWeight": -5},
                           "PowerPellet": {"RarityWeight": 3},
                           "Scavenger": {"RarityWeight": 3}}},
})
write("ov_weights_ones.json", {
    # total 4, ">=" cursor: BigMooseJuice for choice 0 and 1, Scavenger never
    "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 4, "StdDev": 1, "Min": 2, "Max": 6},
                 "DistanceFromPlayers": 4, "DistanceFromOtherPowerUps": 4,
                 "Types": {"BigMooseJuice": {"RarityWeight": 1}, "ChameleonCloak": {"RarityWeight": 1},
                           "PowerPellet": {"RarityWeight": 1}, "Scavenger": {"RarityWeight": 1}}},
})

# 15x15 hand map with power-ups already on it (digits 5..8 are not spawn cells)
P = [
    "111111111111111",
    "140222212222041",
    "102252212522201",
    "122111212111221",
    "122162222261221",
    "122212121212221",
    "112222282222211",
    "122272232722221",
    "112222282222211",
    "122212121212221",
    "122162222261221",
    "122111212111221",
    "102252212522201",
    "140222212222041",
    "111111111111111",
]
P_MAP = check_map(P)
S_P = spawn_cells(P)
write("ov_initial_powerups.json", {
    "WorldMap": P_MAP, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 4, "StdDev": 1, "Min": 2, "Max": 6},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2},
    "PelletRespawn": {"SpawnInterval": {"Mean": 20, "StdDev": 5, "Min": 10, "Max": 30}},
    "Zookeepers": {"SpawnInterval": {"Mean": 60, "StdDev": 10, "Min": 40, "Max": 80}, "Max": 3},
})
# sum of weights == number of spawn cells: the type draw r<S> merges into the search's run
w = [S_P // 2, S_P // 4, S_P // 8]
w.append(S_P - sum(w))
write("ov_w_equals_s.json", {
    "WorldMap": P_MAP, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 1,
                 "Types": {"PowerPellet": {"RarityWeight": w[0]}, "ChameleonCloak": {"RarityWeight": w[1]},
                           "Scavenger": {"RarityWeight": w[2]}, "BigMooseJuice": {"RarityWeight": w[3]}}},
    "PelletRespawn": {"SpawnInterval": {"Mean": 20, "StdDev": 5, "Min": 10, "Max": 30}},
})

# ---------------------------------------------------------------- scripts (deterministic)
# A: the power-up lands on the only pellet (the only spawn cell) -> no pellets -> game over
M = ["11111", "14341", "11211", "14141", "11111"]
M_MAP = check_map(M)
assert spawn_cells(M) == 1
write("sc_last_pellet_powerup.json", script(
    {"WorldMap": M_MAP,
     "PowerUps": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1},
                  "DistanceFromPlayers": 1}},
    7, [[], [], []]))
# B: same map, the only cell is within distance of the animals: both searches fail every
# tick drawing Next(0, 1) until the timeout (rng_log "r1*k")
write("sc_one_cell_searches_fail.json", script(
    {"WorldMap": M_MAP, "MaxTicks": 6,
     "PowerUps": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1},
                  "DistanceFromPlayers": 2},
     "Obstacles": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1}}},
    8, [[]] * 6))

# C: banker's rounding of a spawn timer that is exactly x.5 (seeds found offline with the
# exact DotNetRandom; generated competition map, so the map-seed Next() comes first)
HUGE = {"Mean": 0, "StdDev": 2147483648, "Min": INT_MIN, "Max": INT_MAX}
for name, seed in [("sc_banker_powerup_timer.json", 24757265),
                   ("sc_banker_obstacle_timer.json", 1178217)]:
    write(name, script({"PowerUps": {"SpawnInterval": HUGE}, "Obstacles": {"SpawnInterval": HUGE}},
                       seed, [[]] * 5))

# D: Scavenger at two corners: the box is clipped at the edges, never wrapped, and scanned
# x outer / y inner (the power pellet position makes the two scan orders score differently)
g = [["1"] * 9 for _ in range(9)]


def put(cells, c):
    for x, y in cells:
        g[y][x] = c


put([(1, 0), (7, 8), (4, 2), (4, 6)], "4")  # cages: top-left (1,0), bottom-right (7,8), 2 walled in
put([(4, 4)], "3")  # zookeeper, walled in
put([(0, 0), (8, 8)], "7")  # the two scavengers (picked up in tick 1)
# inside the clipped boxes [0..2]^2 and [6..8]^2 ((1,2) and (7,6) stay walls)
put([(2, 0), (0, 1), (1, 1), (2, 1), (2, 2), (6, 6), (8, 6), (7, 7), (8, 7), (6, 8)], "2")
put([(0, 2), (6, 7)], "5")  # power pellets: 2nd in x-outer order, 5th / 3rd in y-outer order
# only inside a box that wrapped around the edges
put([(7, 0), (8, 0), (7, 1), (8, 1), (7, 2), (8, 2), (0, 7), (1, 7), (2, 7), (0, 8), (1, 8),
     (2, 8), (0, 6), (1, 6), (6, 0), (6, 1)], "2")
OPEN = ["".join(row) for row in g]
O_MAP = check_map(OPEN)
order = cages(OPEN)
a_tl, a_br = order.index((1, 0)), order.index((7, 8))
UP, DOWN, LEFT, RIGHT, USE = 1, 2, 3, 4, 5
ticks = [
    [[a_tl, LEFT], [a_br, RIGHT]],   # step onto the scavengers (picked up)
    [[a_tl, RIGHT], [a_br, LEFT]],   # push into the own cage: blocked, stay in the corner
    [[a_tl, USE], [a_br, USE]],      # activate; the move stays blocked
    [], [],                          # repeated UseItem; scavenging 3 ticks in the corners
    [[a_tl, LEFT], [a_br, RIGHT]],   # wrap around the edges and eat
    [[a_tl, DOWN], [a_br, UP]], [], [], [],
]
write("sc_scavenger_corners.json", script(
    {"WorldMap": O_MAP, "PointsPerPellet": 17,
     "ScoreStreak": {"MultiplierGrowthFactor": 0.37, "Max": 2.9, "ResetGrace": 1},
     "PowerUps": {"SpawnInterval": {"Mean": 1000, "StdDev": 0, "Min": 1000, "Max": 1000},
                  "Types": {"Scavenger": {"Value": 2, "Duration": 3},
                            "PowerPellet": {"Value": 7}}},
     "Obstacles": {"SpawnInterval": {"Mean": 1000, "StdDev": 0, "Min": 1000, "Max": 1000}}},
    11, ticks))

# E: power-ups spawn under an animal that stands still (distance wraps), and it picks them up
# without moving; one power-up per tick, no box exclusion, failing obstacle searches
Q = [
    "411111114",
    "111111111",
    "140222221",  # cage (1,2), X = (2,2)
    "111212121",
    "122222221",
    "121212121",
    "122212221",
    "111131111",
    "411111111",
]
Q_MAP = check_map(Q)
qa = cages(Q).index((1, 2))
for seed in range(1, 21):
    write(f"sc_powerup_under_animal_s{seed:02d}.json", script(
        {"WorldMap": Q_MAP, "MaxTicks": 80,
         "PowerUps": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1},
                      "DistanceFromPlayers": 46341, "DistanceFromOtherPowerUps": -1},
         "Obstacles": {"SpawnInterval": {"Mean": 1, "StdDev": 0, "Min": 1, "Max": 1}}},
        seed, [[[qa, RIGHT]], [[qa, UP]], [[qa, USE]]] + [[]] * 77))

# F: Zookeepers.Max 0: the initial zookeeper exists, the timer never moves
write("sc_zk_max0.json", script(
    {"MaxTicks": 40, "Zookeepers": {"SpawnInterval": {"Mean": 2, "StdDev": 1, "Min": 1, "Max": 3},
                                    "Max": 0}},
    5, [[[0, 4], [1, 3], [2, 1], [3, 2]]] + [[]] * 39))

# G: "file:" maps. File.ReadAllText strips a UTF-8 byte order mark (the engine's own
# StarterWorlds/*.txt start with one); run.sh plays the same map with and without it.
(HERE / "map_file_plain.txt").write_text("\r\n".join(P) + "\r\n")
(HERE / "map_file_bom.txt").write_bytes(b"\xef\xbb\xbf" + ("\r\n".join(P) + "\r\n").encode())

# H: Scavenger box bounds overflow: x + 2147483640 wraps for x > 7, so only an animal with
# x <= 7 and y <= 7 scavenges (the whole map); everywhere else the box is empty
write("ov_scavenger_overflow.json", {
    "WorldMap": SMALL, "MaxTicks": 600,
    "PowerUps": {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5},
                 "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 2,
                 "Types": {"Scavenger": {"RarityWeight": 20, "Value": 2147483640, "Duration": 6}}},
})

# I: settings the Rust engine refuses up front while the C# starts the game and throws at the
# first power-up spawn (NextWeightedValue: no weight > 0 / checked Sum overflow)
FAST_PU = {"SpawnInterval": {"Mean": 3, "StdDev": 1, "Min": 1, "Max": 5}}
write("ov_rej_weights_overflow.json", {"MaxTicks": 300, "PowerUps": {**FAST_PU, "Types": {
    "PowerPellet": {"RarityWeight": 2147483647}, "Scavenger": {"RarityWeight": 1}}}})
write("ov_rej_weights_none.json", {"MaxTicks": 300, "PowerUps": {**FAST_PU, "Types": {
    "PowerPellet": {"RarityWeight": 0}, "Scavenger": {"RarityWeight": -1},
    "ChameleonCloak": {"RarityWeight": 0}, "BigMooseJuice": {"RarityWeight": 0}}}})
# non-square "file:" maps (P without two rows / two columns): the C# constructor throws
# IndexOutOfRange, the Rust engine refuses them
(HERE / "map_nonsquare_tall.txt").write_text(
    "\r\n".join(r for i, r in enumerate(P) if i not in (5, 9)) + "\r\n")
(HERE / "map_nonsquare_wide.txt").write_text(
    "\r\n".join(r[:5] + r[6:9] + r[10:] for r in P) + "\r\n")
# overlays only for Settings::with_overlay vs the .NET binder (not usable by zs-verify, which
# takes the oracle's bound settings): camelCase keys (binder: case-insensitive, Rust: silently
# ignored) and string values (binder: converted, Rust: rejected)
write("ov_binder_camel_case.json", {"maxTicks": 333, "powerUps": {"distanceFromPlayers": 7}})
write("ov_binder_strings.json", {"MaxTicks": "444", "PowerUps": {"SpawnInterval": {"StdDev": "2.5"}}})

print(f"spawn cells: P map {S_P} (weights {w}), M map {spawn_cells(M)}, Q map {spawn_cells(Q)}")
print(f"OPEN cages {cages(OPEN)} -> animals {a_tl}, {a_br}; Q cages {cages(Q)} -> animal {qa}")
