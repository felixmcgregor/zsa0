#!/usr/bin/env python3
"""Run matches on the real, unmodified Zooscape engine (dotnet/out/engine) and collect results.

    engine_match.py --players SPEC SPEC SPEC SPEC [--games N] [--seed S | --seeds a,b,c]
                    [--tick-ms 200] [--max-ticks 2000] [--map 'generate:51|6|0.0|0.5']
                    [--out DIR] [--port P] [--jobs J] [--shuffle-seats | --rotate-seats]
                    [--diff-logs] [--full-logs] [--id-source callback|nickname]
                    [--shim-args 'ARGS']

A player SPEC is one of

    native:sisterbottina          the submitted bot itself (dotnet/out/sisterbottina)
    refbot                        the engine's ReferenceBot (dotnet/out/refbot)
    stdio:<name>=<shell command>  any docs/BOT_PROTOCOL.md bot, run through dotnet/out/shim.
                                  The command runs with `sh -c` in the player's own run directory,
                                  so use absolute paths ($ZSA0_ROOT is the repository root).

Every game gets its own directory <out>/game_NNN/ with the engine's console log, the engine's
log files and one working directory per player. One JSON line per game is appended to
<out>/results.jsonl and a per-spec summary is printed at the end.

Seats. A player's seat is the order in which it registers with the engine (seat 0 gets the map's
first spawn point). Players are started one at a time and the next one only once the engine has
logged the previous registration, so the seat order is exactly the order given (or the shuffled /
rotated one).

Who is who. The engine's final log lists placements by nickname only, and the submitted bot
hard-codes its nickname, so two of them cannot be told apart there. The engine does report
(token, final score, placement) per player in its tournament "cloud callback"; by default the
runner sets ENVIRONMENT to a non-Development value and points API_URL at a local HTTP listener to
receive it, then joins it with the final log on the placement. ENVIRONMENT is only read by the
engine's CloudSettings, so the game itself is untouched. `--id-source nickname` runs with
ENVIRONMENT=Development exactly like the EC2025 experiment scripts and maps by nickname (players
sharing a nickname are then only attributed up to a permutation, which is flagged per player).

Ports. The engine hard-codes port 5001, but Kestrel's endpoint configuration takes precedence
over that (`Kestrel__Endpoints__Http__Url`), so --port / --jobs run unmodified engines side by
side on ports P, P+1, ...
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import datetime
import http.server
import json
import math
import os
import queue
import random
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = ROOT / "dotnet" / "out"
ENGINE_DIR = PUBLISHED / "engine"
ENGINE_DLL = ENGINE_DIR / "Zooscape.dll"
SHIM_DLL = PUBLISHED / "shim" / "SignalRShim.dll"
REFBOT_DLL = PUBLISHED / "refbot" / "ReferenceBot.dll"
# native:<bot> -> (publish dir, dll, nickname the bot hard-codes)
NATIVE_BOTS = {"sisterbottina": (PUBLISHED / "sisterbottina", "NETCoreBot.dll", "sisterbottina")}

ENGINE_DEFAULT_PORT = 5001
DEFAULT_MAP = "generate:51|6|0.0|0.5"
# The engine's own console template with milliseconds added to the timestamp, so command arrival
# times can be read off the log. Only the timestamp format differs from appsettings.json.
LOG_TEMPLATE = "[{Timestamp:HH:mm:ss.fff} {Level:u3}] {Message:lj}{NewLine}{Exception}"

LINE_RE = re.compile(r"^\[(\d\d):(\d\d):(\d\d)(?:\.(\d+))? ([A-Z]{3})\] (.*)$")
FINAL_RE = re.compile(r"^(\d+): (.*), Score: (-?\d+), Captured: (\d+), Power Ups Used: (\d+)$")
TICK_RE = re.compile(r"^Game tick (\d+), Duration = ([\d.]+) / \d+, Duty Cycle = ([\d.]+)")
COMMAND_RE = re.compile(r"^Command \((\w+)\) enqueued for bot \((.*)\)\. Queue length: (\d+)$")
REGISTERED_RE = re.compile(r"\] Animal \((.*)\) added to game world\.$", re.MULTILINE)

STOP = threading.Event()  # set on Ctrl-C / SIGTERM: every game cleans up and returns


class GameFailed(Exception):
    pass


# --------------------------------------------------------------------------- players


@dataclasses.dataclass(frozen=True)
class Player:
    index: int  # position in --players
    kind: str  # native | refbot | stdio
    spec: str  # label used in results and in the summary
    name: str  # nickname the player registers with
    command: str = ""  # stdio: the shell command of the bot
    bot: str = ""  # native: key of NATIVE_BOTS


def parse_players(specs: list[str]) -> list[Player]:
    raw: list[tuple[str, str, str, str, str]] = []
    for text in specs:
        if text.startswith("native:"):
            bot = text[len("native:") :]
            if bot not in NATIVE_BOTS:
                raise ValueError(f"unknown native bot '{bot}' (known: {', '.join(NATIVE_BOTS)})")
            raw.append(("native", text, NATIVE_BOTS[bot][2], "", bot))
        elif text == "refbot":
            raw.append(("refbot", "refbot", "refbot", "", ""))
        elif text.startswith("stdio:"):
            name, sep, command = text[len("stdio:") :].partition("=")
            if not sep or not command.strip():
                raise ValueError(f"'{text}': expected stdio:<name>=<shell command>")
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", name):
                raise ValueError(f"'{name}': bot names are 1-32 characters of [A-Za-z0-9_.-]")
            raw.append(("stdio", f"stdio:{name}", name, command.strip(), ""))
        else:
            raise ValueError(
                f"'{text}': expected native:sisterbottina, refbot or stdio:<name>=<shell command>"
            )

    # Wherever the runner chooses the nickname it is made unique, so the engine's logs can be
    # read by nickname. The native bot's nickname is compiled in and cannot be changed.
    fixed = {name for kind, _, name, _, _ in raw if kind == "native"}
    wanted = collections.Counter(name for kind, _, name, _, _ in raw if kind != "native")
    numbered: collections.Counter[str] = collections.Counter()
    players = []
    for index, (kind, spec, name, command, bot) in enumerate(raw):
        if kind != "native" and (wanted[name] > 1 or name in fixed):
            numbered[name] += 1
            name = f"{name}{numbered[name]}"
        players.append(Player(index, kind, spec, name, command, bot))

    chosen = [p.name for p in players if p.kind != "native"]
    if len(set(chosen)) != len(chosen) or fixed & set(chosen):
        raise ValueError(f"nicknames are not unique ({', '.join(chosen)}); rename a stdio bot")
    return players


# --------------------------------------------------------------------------- processes


def dotnet_exe() -> str:
    local = Path.home() / ".dotnet" / "dotnet"
    return str(local) if local.exists() else (shutil.which("dotnet") or "dotnet")


def base_env() -> dict[str, str]:
    """The caller's environment without anything that would leak settings into a game."""
    drop_exact = {
        "Token", "REGISTRATION_TOKEN", "RunnerPort", "RunnerIP", "RUNNER_IPV4", "BOT_NICKNAME",
        "LOG_DIR", "ENVIRONMENT", "API_URL", "API_KEY", "MATCH_ID", "PUSH_LOGS_TO_S3",
    }  # fmt: skip
    drop_prefix = ("GameSettings__", "GameLogsConfiguration__", "Kestrel__", "Serilog__", "SignalR__")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in drop_exact and not key.startswith(drop_prefix)
    }
    env.update(DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", HUSKY="0")
    # So that `dotnet ...` works in a stdio bot's command with a user-local SDK install.
    local_dotnet = Path.home() / ".dotnet"
    if local_dotnet.is_dir() and str(local_dotnet) not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = str(local_dotnet) + os.pathsep + env.get("PATH", "")
    return env


def session_pids(sid: int) -> list[int]:
    """Pids of every live process in session `sid`.

    Each process the runner starts is the leader of a new session, and a session id cannot be
    reused while a member is alive, so this finds exactly that process and its descendants: the
    runner never signals anything it did not start.
    """
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as handle:
                stat = handle.read().decode("ascii", "replace")
        except OSError:
            continue
        # pid (comm) state ppid pgrp session ...; comm may contain spaces and parentheses.
        fields = stat[stat.rfind(")") + 2 :].split()
        if len(fields) > 3 and fields[0] != "Z" and int(fields[3]) == sid:
            pids.append(int(entry))
    return pids


def signal_session(sid: int, signum: int) -> None:
    for pid in session_pids(sid):
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass


class Processes:
    """The processes of one game."""

    def __init__(self) -> None:
        self.started: list[subprocess.Popen] = []

    def spawn(self, argv: list[str], cwd: Path, env: dict[str, str], log: Path) -> subprocess.Popen:
        with open(log, "ab") as out:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.started.append(proc)
        return proc

    def stop(self, procs: list[subprocess.Popen], grace: float = 2.0) -> list[int]:
        """SIGTERM, then SIGKILL, the given processes and their descendants.

        Returns the pids of the processes that had to be signalled at all.
        """
        signalled = [p.pid for p in procs if session_pids(p.pid)]
        for sid in signalled:
            signal_session(sid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            for p in procs:
                p.poll()
            if not any(session_pids(sid) for sid in signalled):
                break
            time.sleep(0.05)
        for sid in signalled:
            signal_session(sid, signal.SIGKILL)
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        return signalled

    def stop_all(self) -> None:
        self.stop(self.started)

    def leftovers(self) -> list[int]:
        return [pid for p in self.started for pid in session_pids(p.pid)]


def port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


def tail(path: Path, lines: int = 8) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


# --------------------------------------------------------------------------- cloud callback


class CallbackListener:
    """Receives the engine's tournament callbacks (POSTed JSON) on a local port."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payloads: dict[str, list[dict]] = collections.defaultdict(list)
        listener = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 (http.server naming)
                body = self._read_body()
                try:
                    payload = json.loads(body.decode("utf-8-sig"))
                except ValueError:
                    payload = None
                if isinstance(payload, dict):
                    with listener._lock:
                        listener._payloads[self.path].append(payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def _read_body(self) -> bytes:
                # HttpClient sends the object content chunked (no Content-Length).
                if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                    body = b""
                    while True:
                        size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            while self.rfile.readline().strip():
                                pass
                            return body
                        body += self.rfile.read(size)
                        self.rfile.readline()
                return self.rfile.read(int(self.headers.get("Content-Length", "0")))

            def log_message(self, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def url(self, key: str) -> str:
        return f"http://127.0.0.1:{self.port}/{key}"

    def payloads(self, key: str) -> list[dict]:
        with self._lock:
            return list(self._payloads.get("/" + key, []))

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def lower_keys(obj: dict) -> dict:
    return {str(key).lower(): value for key, value in obj.items()}


def placements_by_token(payloads: list[dict]) -> dict[str, tuple[int, int]]:
    """token -> (placement, final score) from the engine's "finished" callback."""
    for payload in map(lower_keys, payloads):
        if payload.get("matchstatus") != "finished":
            continue
        result = {}
        for player in map(lower_keys, payload.get("players") or []):
            token = str(player.get("gameplayerid", "")).lower()
            result[token] = (int(player.get("placement", 0)), int(player.get("finalscore", 0)))
        return result
    return {}


# --------------------------------------------------------------------------- engine log


def summarise(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def rank(q: float) -> float:  # nearest rank, as the shim does
        return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]

    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "p50": round(rank(0.50), 3),
        "p95": round(rank(0.95), 3),
        "max": round(ordered[-1], 3),
    }


def parse_engine_log(path: Path) -> dict:
    """Everything the runner needs from the engine's console log."""
    info: dict = {
        "seed": None,
        "game_over": False,
        "error": None,
        "final": [],  # {placement, name, score, captured, power_ups_used} in log order
        "ticks": 0,
        "duty_cycle_overruns": 0,
        "pellets_left": None,
        "longest_tick_ms": None,
        "average_tick_ms": None,
        "command_latency_ms": {},  # nickname -> summary of (command enqueued - last tick line)
    }
    latency: dict[str, list[float]] = collections.defaultdict(list)
    commands: collections.Counter[str] = collections.Counter()
    queued_behind: collections.Counter[str] = collections.Counter()
    last_tick_at = None
    day = 0.0
    previous = None
    has_millis = False

    try:
        text = path.read_text(errors="replace")
    except OSError:
        return info

    for line in text.splitlines():
        match = LINE_RE.match(line)
        if not match:
            continue
        hours, minutes, seconds, fraction, level, message = match.groups()
        now = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        if fraction:
            has_millis = True
            now += float("0." + fraction)
        if previous is not None and now + day < previous - 43200:
            day += 86400  # the log crossed midnight
        now += day
        previous = now

        if (tick := TICK_RE.match(message)) is not None:
            info["ticks"] = int(tick.group(1))
            last_tick_at = now
        elif (command := COMMAND_RE.match(message)) is not None:
            name = command.group(2)
            commands[name] += 1
            if int(command.group(3)) > 1:
                queued_behind[name] += 1
            if last_tick_at is not None:
                latency[name].append((now - last_tick_at) * 1000)
        elif (final := FINAL_RE.match(message)) is not None and info["game_over"]:
            info["final"].append(
                {
                    "placement": int(final.group(1)),
                    "name": final.group(2),
                    "score": int(final.group(3)),
                    "captured": int(final.group(4)),
                    "power_ups_used": int(final.group(5)),
                }
            )
        elif message.startswith("Starting game engine with seed:"):
            info["seed"] = int(message.rsplit(":", 1)[1])
        elif message.startswith("Game end conditions met."):
            info["game_over"] = True
            if (left := re.search(r"There are (\d+) pellets left", message)) is not None:
                info["pellets_left"] = int(left.group(1))
        elif (over := re.match(r"There were (\d+) ticks that exceeded the duty cycle", message)):
            info["duty_cycle_overruns"] = int(over.group(1))
        elif (longest := re.match(r"The longest running tick was (\d+) with a duration of ([\d.]+)ms", message)):
            info["longest_tick_ms"] = float(longest.group(2))
        elif (average := re.match(r"Average tick duration ([\d.]+)ms", message)) is not None:
            info["average_tick_ms"] = float(average.group(1))
        elif level in ("ERR", "FTL") and info["error"] is None and (
            message.startswith(("Game failed", "Error starting host", "Timeout waiting"))
        ):
            info["error"] = message

    # The engine publishes no state for the last tick and logs no tick line for it.
    if info["game_over"]:
        info["ticks"] += 1
    for name in commands:
        entry = {"commands": commands[name], "queued_behind": queued_behind[name]}
        if has_millis:
            entry.update(summarise(latency[name]))
        info["command_latency_ms"][name] = entry
    return info


# --------------------------------------------------------------------------- one game


@dataclasses.dataclass
class Run:
    args: argparse.Namespace
    out: Path
    players: list[Player]
    callbacks: CallbackListener | None
    ports: queue.Queue
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    native_dirs: dict = dataclasses.field(default_factory=dict)

    def native_dir(self, bot: str, port: int) -> Path:
        """A private copy of a native bot's publish directory with RunnerPort set to `port`.

        The bot reads the port from the appsettings.json next to its dll and nothing else, so
        the published directory itself is never edited. One copy per port is enough: the bot only
        reads from it (its debug files go to its working directory).
        """
        with self.lock:
            key = (bot, port)
            if key not in self.native_dirs:
                source = NATIVE_BOTS[bot][0]
                target = self.out / "_botbin" / f"{bot}_port{port}"
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(source, target)
                settings_path = target / "appsettings.json"
                settings = json.loads(settings_path.read_text(encoding="utf-8-sig"))
                settings["RunnerPort"] = str(port)
                settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
                self.native_dirs[key] = target
            return self.native_dirs[key]


def player_command(run: Run, player: Player, port: int, token: str, pdir: Path) -> tuple[list[str], dict[str, str]]:
    args = run.args
    env = base_env()
    env["Token"] = token
    env["ZSA0_ROOT"] = str(ROOT)
    dotnet = dotnet_exe()

    if player.kind == "native":
        bot_dir = run.native_dir(player.bot, port)
        return [dotnet, str(bot_dir / NATIVE_BOTS[player.bot][1])], env

    if player.kind == "refbot":
        # ReferenceBot layers environment variables over its appsettings.json.
        env["RunnerPort"] = str(port)
        env["BOT_NICKNAME"] = player.name
        return [dotnet, str(REFBOT_DLL)], env

    argv = [
        dotnet, str(SHIM_DLL),
        "--url", f"http://localhost:{port}/bothub",
        "--nickname", player.name,
        "--token", token,
        "--tick-ms", str(args.tick_ms),
        "--stats-file", str(pdir / "shim_stats.json"),
        "--child-log", str(pdir / "child.log"),
        "--ready-timeout-ms", str(int(args.ready_timeout * 1000)),
    ]  # fmt: skip
    argv += shlex.split(args.shim_args)
    argv += ["--", "/bin/sh", "-c", player.command]
    return argv, env


def engine_env(run: Run, gdir: Path, seed: int, port: int, callback_key: str | None) -> dict[str, str]:
    args = run.args
    env = base_env()
    env.update(
        {
            "GameSettings__TickDuration": str(args.tick_ms),
            "GameSettings__MaxTicks": str(args.max_ticks),
            # The engine gives up when the bots have not all registered by then; the runner's own
            # (shorter) limits are what normally ends a game that does not start.
            "GameSettings__StartGameTimeout": str(int(len(run.players) * args.start_timeout + 120)),
            "GameSettings__WorldMap": args.map,
            "GameSettings__Seed": str(seed),
            "GameLogsConfiguration__FullLogsEnabled": "true" if args.full_logs else "false",
            "GameLogsConfiguration__DiffLogsEnabled": "true" if args.diff_logs else "false",
            "GameLogsConfiguration__PushLogsToS3": "false",
            "LOG_DIR": str(gdir / "logs"),
            "Serilog__WriteTo__0__Args__outputTemplate": LOG_TEMPLATE,
        }
    )
    if len(run.players) != 4:
        env["GameSettings__NumberOfBots"] = str(len(run.players))
    if port != ENGINE_DEFAULT_PORT:
        env["Kestrel__Endpoints__Http__Url"] = f"http://*:{port}"
    if callback_key is not None and run.callbacks is not None:
        # Anything but "Development" makes CloudIntegrationService post its callbacks.
        env["ENVIRONMENT"] = "LocalCallback"
        env["API_URL"] = run.callbacks.url(callback_key)
        env["API_KEY"] = "local"
        env["MATCH_ID"] = callback_key
    else:
        env["ENVIRONMENT"] = "Development"
    return env


def wait_until(condition, timeout: float, poll: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        if condition():
            return True
        if STOP.is_set():
            raise GameFailed("interrupted")
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll)


def registered_count(engine_log: Path) -> int:
    try:
        return len(REGISTERED_RE.findall(engine_log.read_text(errors="replace")))
    except OSError:
        return 0


def run_game(run: Run, game: int, seed: int, order: list[Player]) -> dict:
    args = run.args
    gdir = run.out / f"game_{game:03d}"
    if gdir.exists():
        shutil.rmtree(gdir)
    (gdir / "logs").mkdir(parents=True)
    engine_log = gdir / "engine.log"
    port = run.ports.get()
    callback_key = f"cb/{uuid.uuid4().hex}/{game}" if run.callbacks is not None else None

    seats = []
    for seat, player in enumerate(order):
        seats.append(
            {
                "seat": seat,
                "player": player.index,
                "spec": player.spec,
                "name": player.name,
                "token": str(uuid.uuid4()),
                "score": None,
                "captured": None,
                "power_ups_used": None,
                "placement": None,
            }
        )

    record: dict = {
        "game": game,
        "seed": seed,
        "tick_ms": args.tick_ms,
        "max_ticks": args.max_ticks,
        "map": args.map,
        "port": port,
        "ok": False,
        "players": seats,
        "engine_log": str(engine_log),
        "duty_cycle_overruns": None,
    }

    procs = Processes()
    player_procs: list[subprocess.Popen] = []
    started_at = time.time()
    try:
        if port_accepts(port):
            raise GameFailed(f"port {port} is already in use")

        engine = procs.spawn(
            [dotnet_exe(), str(ENGINE_DLL)],
            ENGINE_DIR,
            engine_env(run, gdir, seed, port, callback_key),
            engine_log,
        )
        record["engine_pid"] = engine.pid

        def engine_listening() -> bool:
            if engine.poll() is not None:
                raise GameFailed(f"engine exited during start-up:\n{tail(engine_log)}")
            return port_accepts(port)

        if not wait_until(engine_listening, args.engine_start_timeout):
            raise GameFailed(f"engine did not listen on port {port} within {args.engine_start_timeout:.0f}s")
        # A bind failure (the port taken by someone else between the check and the bind) ends
        # the engine right after it started the game service; make sure this one is ours.
        time.sleep(0.3)
        if engine.poll() is not None:
            raise GameFailed(f"engine exited during start-up:\n{tail(engine_log)}")

        for entry, player in zip(seats, order):
            pdir = gdir / "players" / f"{entry['seat']}_{player.name}"
            pdir.mkdir(parents=True)
            entry["dir"] = str(pdir)
            argv, env = player_command(run, player, port, entry["token"], pdir)
            (pdir / "command.txt").write_text(shlex.join(argv) + "\n")
            proc = procs.spawn(argv, pdir, env, pdir / "output.log")
            player_procs.append(proc)
            entry["pid"] = proc.pid

            def registered(proc=proc, entry=entry, player=player, pdir=pdir) -> bool:
                if registered_count(engine_log) > entry["seat"]:
                    return True
                if proc.poll() is not None:
                    raise GameFailed(
                        f"seat {entry['seat']} ({player.spec}) exited with code {proc.returncode}"
                        f" before registering:\n{tail(pdir / 'output.log')}"
                    )
                if engine.poll() is not None:
                    raise GameFailed(f"engine exited while players were registering:\n{tail(engine_log)}")
                return False

            if not wait_until(registered, args.start_timeout):
                raise GameFailed(
                    f"seat {entry['seat']} ({player.spec}) did not register within {args.start_timeout:.0f}s"
                )

        # All registered: the engine starts ticking on its own and exits after the last tick.
        budget = args.max_ticks * args.tick_ms / 1000.0 * args.game_timeout_factor + 60.0
        game_started = time.monotonic()
        if not wait_until(lambda: engine.poll() is not None, budget, poll=0.1):
            raise GameFailed(f"engine still running {budget:.0f}s after the game started")
        record["game_seconds"] = round(time.monotonic() - game_started, 2)

        # Shims and bots leave on their own once the hub is gone; give them a moment to do so
        # (the shim writes its statistics on the way out).
        wait_until(lambda: all(p.poll() is not None for p in player_procs), args.exit_grace)
        collect(run, record, engine_log, callback_key)
    except GameFailed as failure:
        record["error"] = str(failure)
    except Exception as failure:  # a bug in the runner must not leave processes behind
        record["error"] = f"runner error: {failure!r}"
    finally:
        stopped = procs.stop(procs.started)
        for entry, proc in zip(seats, player_procs):
            entry["exit_code"] = proc.returncode
            entry["stopped_by_runner"] = proc.pid in stopped
            stats_file = Path(entry.get("dir", gdir)) / "shim_stats.json"
            if stats_file.is_file():
                try:
                    entry["shim_stats"] = json.loads(stats_file.read_text())
                except ValueError:
                    pass
        record["leftover_pids"] = procs.leftovers()
        record["wall_seconds"] = round(time.time() - started_at, 2)
        run.ports.put(port)

    if not record["ok"]:
        record["failed"] = True
    return record


def collect(run: Run, record: dict, engine_log: Path, callback_key: str | None) -> None:
    """Fill in placements from the engine's final log and attribute them to the seats."""
    info = parse_engine_log(engine_log)
    record["duty_cycle_overruns"] = info["duty_cycle_overruns"]
    record["engine"] = {
        key: info[key] for key in ("seed", "ticks", "pellets_left", "average_tick_ms", "longest_tick_ms")
    }
    record["command_latency_ms"] = info["command_latency_ms"]
    seats = record["players"]

    if not info["game_over"]:
        raise GameFailed(f"engine exited without finishing the game: {info['error'] or tail(engine_log, 4)}")
    final = info["final"]
    if len(final) != len(seats):
        raise GameFailed(f"engine log lists {len(final)} placements, expected {len(seats)}")
    if info["seed"] != record["seed"]:
        raise GameFailed(f"engine ran seed {info['seed']}, expected {record['seed']}")

    by_placement = {line["placement"]: line for line in final}
    by_token = placements_by_token(run.callbacks.payloads(callback_key)) if callback_key else {}

    def assign(entry: dict, line: dict, attribution: str) -> None:
        entry.update(
            score=line["score"],
            captured=line["captured"],
            power_ups_used=line["power_ups_used"],
            placement=line["placement"],
            attribution=attribution,
        )

    # 1) Exact: the engine's own (token, placement, final score), joined on the placement.
    exact = len(by_token) == len(seats) and len(by_placement) == len(seats)
    if exact:
        for entry in seats:
            placement, score = by_token.get(entry["token"].lower(), (None, None))
            line = by_placement.get(placement)
            if line is None or line["score"] != score or line["name"] != entry["name"]:
                exact = False
                break
    if exact:
        for entry in seats:
            assign(entry, by_placement[by_token[entry["token"].lower()][0]], "token")
        record["id_source"] = "callback"
        record["ok"] = True
        return

    # 2) By nickname. Players sharing a nickname (several native bots) get that nickname's
    #    lines in placement order: right as a set, arbitrary as to which seat got which line.
    if callback_key:
        record["warning"] = "no usable engine callback; placements attributed by nickname"
    lines_by_name = collections.defaultdict(list)
    for line in final:
        lines_by_name[line["name"]].append(line)
    seats_by_name = collections.defaultdict(list)
    for entry in seats:
        seats_by_name[entry["name"]].append(entry)
    if {n: len(v) for n, v in lines_by_name.items()} != {n: len(v) for n, v in seats_by_name.items()}:
        raise GameFailed(
            f"engine log nicknames {sorted(lines_by_name)} do not match the players {sorted(seats_by_name)}"
        )
    for name, entries in seats_by_name.items():
        for entry, line in zip(entries, lines_by_name[name]):
            assign(entry, line, "nickname" if len(entries) == 1 else "nickname-ambiguous")
    record["id_source"] = "nickname"
    record["ok"] = True


# --------------------------------------------------------------------------- batch


def describe(record: dict) -> str:
    head = f"game {record['game']:>3} seed {record['seed']} port {record['port']}"
    if not record["ok"]:
        return f"{head}: FAILED - {record.get('error', 'unknown error').splitlines()[0]}"
    ranked = sorted(record["players"], key=lambda e: e["placement"])
    body = "  ".join(f"{e['placement']}.{e['name']}[s{e['seat']}]={e['score']}" for e in ranked)
    return (
        f"{head}: {body}  ({record.get('game_seconds', 0):.0f}s,"
        f" {record['duty_cycle_overruns']} duty-cycle overruns)"
    )


def print_summary(records: list[dict]) -> None:
    good = [r for r in records if r["ok"]]
    print(f"\n{len(good)} of {len(records)} games completed")
    if not good:
        return
    per_spec: dict[str, list[dict]] = collections.defaultdict(list)
    # Engine-log figures are per nickname; players sharing one (native bots) are pooled there, so
    # each nickname is counted once per game.
    commands: collections.Counter[str] = collections.Counter()
    queued_behind: collections.Counter[str] = collections.Counter()
    latency_sum: collections.Counter[str] = collections.Counter()
    latency_n: collections.Counter[str] = collections.Counter()
    skipped: collections.Counter[str] = collections.Counter()
    for record in good:
        counted = set()
        for entry in record["players"]:
            spec = entry["spec"]
            per_spec[spec].append(entry)
            skipped[spec] += (entry.get("shim_stats") or {}).get("skipped_ticks", 0)
            by_name = record.get("command_latency_ms", {}).get(entry["name"])
            if by_name and entry["name"] not in counted:
                counted.add(entry["name"])
                commands[spec] += by_name["commands"]
                queued_behind[spec] += by_name["queued_behind"]
                if by_name.get("n"):
                    latency_sum[spec] += by_name["n"] * by_name["mean"]
                    latency_n[spec] += by_name["n"]

    header = (
        f"{'spec':<28}{'games':>6}{'mean score':>12}{'mean place':>12}{'wins':>6}"
        f"{'captures':>10}{'cmd ms':>8}{'queued%':>9}{'skipped':>9}"
    )
    print(header)
    print("-" * len(header))
    for spec in sorted(per_spec, key=lambda s: statistics.fmean(e["placement"] for e in per_spec[s])):
        entries = per_spec[spec]
        command_ms = f"{latency_sum[spec] / latency_n[spec]:.1f}" if latency_n[spec] else "-"
        queued = f"{100 * queued_behind[spec] / commands[spec]:.1f}" if commands[spec] else "-"
        shim = any(e.get("shim_stats") for e in entries)
        print(
            f"{spec:<28}{len(entries):>6}"
            f"{statistics.fmean(e['score'] for e in entries):>12.0f}"
            f"{statistics.fmean(e['placement'] for e in entries):>12.2f}"
            f"{sum(1 for e in entries if e['placement'] == 1):>6}"
            f"{statistics.fmean(e['captured'] for e in entries):>10.2f}"
            f"{command_ms:>8}{queued:>9}{(str(skipped[spec]) if shim else '-'):>9}"
        )
    print(
        "games: player-games. From the engine log: cmd ms = mean time from a state being published"
        " to the player's command reaching the hub; queued% = commands that arrived while an"
        " earlier one was still queued, i.e. are applied a tick late. skipped: states a shim"
        " never forwarded to its bot."
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--players", nargs="+", required=True, metavar="SPEC", help="1 to 4 player specs, in seat order")
    parser.add_argument("--games", type=int, help="number of games (default: one per seed, else 1)")
    parser.add_argument("--seed", type=int, help="seed of the first game; game i uses seed+i")
    parser.add_argument("--seeds", help="comma-separated seeds; reused cyclically when --games is larger")
    parser.add_argument("--tick-ms", type=int, default=200)
    parser.add_argument("--max-ticks", type=int, default=2000)
    parser.add_argument("--map", default=DEFAULT_MAP, help=f"GameSettings.WorldMap (default {DEFAULT_MAP})")
    parser.add_argument("--out", type=Path, help="output directory (default runs/engine/<timestamp>)")
    parser.add_argument("--port", type=int, default=ENGINE_DEFAULT_PORT, help="engine port of the first job (default 5001)")
    parser.add_argument("--jobs", type=int, default=1, help="games run side by side, on ports P..P+J-1")
    seats = parser.add_mutually_exclusive_group()
    seats.add_argument("--shuffle-seats", action="store_true", help="random seat order per game (reproducible)")
    seats.add_argument("--rotate-seats", action="store_true", help="rotate the seat order by one every game")
    parser.add_argument("--diff-logs", action="store_true", help="have the engine write gameDiffLogs.log.gz")
    parser.add_argument("--full-logs", action="store_true", help="have the engine write gameLogs.log.gz")
    parser.add_argument(
        "--id-source", choices=("callback", "nickname"), default="callback",
        help="how placements are attributed to seats (see the module docstring)",
    )  # fmt: skip
    parser.add_argument(
        "--shim-args", default="", metavar="'ARGS'",
        help="extra SignalRShim options for every stdio player, e.g. '--trace-file trace.jsonl'"
        " (relative paths land in the player's run directory)",
    )  # fmt: skip
    parser.add_argument("--start-timeout", type=float, default=60.0, help="seconds each player gets to register")
    parser.add_argument("--ready-timeout", type=float, default=30.0, help="seconds a stdio bot gets to answer 'ready'")
    parser.add_argument("--engine-start-timeout", type=float, default=30.0)
    parser.add_argument("--game-timeout-factor", type=float, default=1.5, help="allowed game time = max_ticks*tick_ms*factor + 60s")
    parser.add_argument("--exit-grace", type=float, default=5.0, help="seconds players get to exit after the engine did")
    args = parser.parse_args(argv)

    if not 1 <= len(args.players) <= 4:
        parser.error("--players takes 1 to 4 specs")
    if args.seed is not None and args.seeds is not None:
        parser.error("--seed and --seeds are mutually exclusive")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    return args


def game_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        count = args.games or len(seeds)
        seeds = [seeds[i % len(seeds)] for i in range(count)]
    elif args.seed is not None:
        seeds = [args.seed + i for i in range(args.games or 1)]
    else:
        fresh = random.SystemRandom()
        seeds = [fresh.randint(1, 2_000_000_000) for _ in range(args.games or 1)]
    if any(seed <= 0 for seed in seeds):
        raise ValueError("seeds must be positive (the engine replaces seed <= 0 by a random one)")
    return seeds


def seat_order(args: argparse.Namespace, players: list[Player], game: int, seed: int) -> list[Player]:
    order = list(players)
    if args.shuffle_seats:
        random.Random(seed * 1_000_003 + game).shuffle(order)
    elif args.rotate_seats:
        shift = game % len(order)
        order = order[shift:] + order[:shift]
    return order


def check_builds(players: list[Player]) -> None:
    needed = {ENGINE_DLL: "the engine (published by the lead)"}
    for player in players:
        if player.kind == "native":
            directory, dll, _ = NATIVE_BOTS[player.bot]
            needed[directory / dll] = f"native:{player.bot}"
        elif player.kind == "refbot":
            needed[REFBOT_DLL] = "dotnet/RefBot/build.sh"
        else:
            needed[SHIM_DLL] = "dotnet/SignalRShim/build.sh"
    missing = [f"{path}  ({what})" for path, what in needed.items() if not path.is_file()]
    if missing:
        raise SystemExit("missing builds:\n  " + "\n  ".join(missing))


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        players = parse_players(args.players)
        seeds = game_seeds(args)
    except ValueError as problem:
        raise SystemExit(f"engine_match: {problem}")
    check_builds(players)

    out = args.out or ROOT / "runs" / "engine" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    (out / "run.json").write_text(
        json.dumps(
            {
                "argv": argv,
                "players": [dataclasses.asdict(p) for p in players],
                "seeds": seeds,
                "started": datetime.datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
        + "\n"
    )

    ports: queue.Queue = queue.Queue()
    for job in range(args.jobs):
        ports.put(args.port + job)
    run = Run(
        args=args,
        out=out,
        players=players,
        callbacks=CallbackListener() if args.id_source == "callback" else None,
        ports=ports,
    )

    def interrupt(signum, frame):  # noqa: ARG001
        STOP.set()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)

    print(f"{len(seeds)} game(s), {args.jobs} at a time, output in {out}", flush=True)
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = []
        for game, seed in enumerate(seeds):
            order = seat_order(args, players, game, seed)
            futures.append(pool.submit(guarded_game, run, game, seed, order))
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            if record is None:
                continue
            records.append(record)
            with open(results_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(describe(record), flush=True)

    if run.callbacks is not None:
        run.callbacks.close()
    shutil.rmtree(out / "_botbin", ignore_errors=True)

    records.sort(key=lambda r: r["game"])
    print_summary(records)
    print(f"results: {results_path}")
    if STOP.is_set():
        print("interrupted", file=sys.stderr)
        return 130
    return 0 if records and all(r["ok"] for r in records) else 1


def guarded_game(run: Run, game: int, seed: int, order: list[Player]) -> dict | None:
    if STOP.is_set():
        return None  # not started: nothing to record
    return run_game(run, game, seed, order)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
