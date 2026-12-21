# Bot stdio protocol

One protocol for every bot process, whatever it is written in:

* `dotnet/BotBridge` wraps sisterbottina (the submitted C# bot) behind it,
* `zs-bot` (Rust) speaks it natively,
* `zs-arena` drives external bots with it inside the Rust simulator,
* `dotnet/SignalRShim` translates the real engine's SignalR messages to it.

JSON lines over stdin/stdout, UTF-8, one object per line. Anything a bot wants to log goes to
**stderr**; stdout carries protocol lines only.

A bot only ever receives what the real engine's `GameState` SignalR payload contains — nothing
hidden (no streaks, queues, zookeeper targets, timers).

## Messages

Driver → bot, first line:

```json
{"type": "init", "bot_id": "<guid of this bot's animal>", "tick_ms": 200}
```

Bot → driver:

```json
{"type": "ready", "name": "<bot name>"}
```

Then, for every tick the engine publishes (the state *after* tick `T` was processed):

```json
{"type": "state", "tick": 17,
 "cells": ["1111...", "..."],
 "animals": [
   {"id": "<guid>", "nickname": "a", "x": 3, "y": 1, "spawn_x": 1, "spawn_y": 1,
    "score": 640, "captured": 0, "distance": 12, "viable": true,
    "held": null, "active": null}
 ],
 "zookeepers": [
   {"id": "<guid>", "nickname": "z", "x": 25, "y": 25, "spawn_x": 25, "spawn_y": 25}
 ]}
```

* `cells[y]` is a string of digits; character `x` is the engine's `CellContents` integer of
  `(x, y)` (`0 Empty, 1 Wall, 2 Pellet, 3 ZookeeperSpawn, 4 AnimalSpawn, 5 PowerPellet,
  6 ChameleonCloak, 7 Scavenger, 8 BigMooseJuice`).
* `animals` and `zookeepers` are in the order the engine sends them.
* `held` is `null` or a `PowerUpType` integer (`0 PowerPellet, 1 ChameleonCloak, 2 Scavenger,
  3 BigMooseJuice`); `active` is `null` or `{"type": t, "ticks": n, "value": v}`.

Bot → driver, exactly one reply per `state`:

```json
{"type": "action", "tick": 17, "action": 4, "ms": 3.2}
```

`action` is `1 Up, 2 Down, 3 Left, 4 Right, 5 UseItem`, or `null` for "send nothing this tick"
(the engine then repeats the animal's last command). `ms` is the bot's own measured think time.

Driver → bot at the end (optional), after which the bot exits; EOF on stdin also means exit:

```json
{"type": "end"}
```

## Reconstructing the engine payload

A bridge that needs the original SignalR object model must rebuild `Cells` as a flat list in the
engine's order — `x` outer, `y` inner: `(0,0), (0,1), …, (0,H-1), (1,0), …` — because that is the
order `GameState.Cells` has on the wire.
