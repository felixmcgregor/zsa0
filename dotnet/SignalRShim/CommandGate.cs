using System.Text.Json;

namespace SignalRShim;

/// <summary>
/// Keeps the engine's command queue of this animal from backing up.
///
/// The engine pops one queued command per animal per tick and repeats the last one when the
/// queue is empty. A command that reaches the hub just after a pop therefore waits a whole tick,
/// and if the next command is sent as usual it queues up behind it: from then on every command is
/// applied one tick late, until the animal is captured (the engine clears the queue) or a tick
/// goes by without a command. It happens at the start of every game (the engine's first tick
/// overruns, so the first states arrive in a burst) and whenever engine or bot stall briefly.
///
/// Timing cannot tell reliably whether a command made the pop (neither the pop nor the arrival
/// is visible to a client), so the gate looks at what the animal did: after a command was sent,
/// the next state must show its effect - the animal on the cell the command moves it to, or the
/// held power-up gone. If it does not, the command is still queued, and nothing further is sent
/// until a state shows the effect. Sending nothing for that tick is exactly what drains a backlog.
///
/// What it cannot see: a command into a wall, a command equal to the direction the animal is
/// already moving in. Those are taken as done, which is harmless: if a backlog exists it shows at
/// the next turn and is drained there.
/// </summary>
internal sealed class CommandGate(string botId, bool enabled, Action<string> log)
{
    private readonly record struct Own(
        bool Found,
        int Tick,
        int X,
        int Y,
        int Captured,
        bool Holding,
        int ActiveTicks
    );

    private sealed class Sent(int action, int afterTick)
    {
        public readonly int Action = action;
        public readonly int AfterTick = afterTick; // newest state known when it was sent
        public int Checks;
    }

    // A command still without effect after this many states is given up on (lost, or the
    // prediction is wrong) rather than blocking every later command. One state is the normal
    // case of a command that just missed a pop; three covers the start of a game, where the
    // engine runs its second and third tick back to back after the first one overran.
    private const int MaxChecks = 3;

    private readonly object _lock = new();
    private bool[]? _blocked; // walls and cages, row-major; neither ever changes during a game
    private int _width;
    private int _height;
    private Own _previous;
    private int _latestTick = -1;
    private Sent? _outstanding;
    private int _logged;

    /// <summary>Commands whose effect was missing from the state after they were sent.</summary>
    public int NotApplied { get; private set; }

    /// <summary>Commands given up on after <see cref="MaxChecks"/> states without effect.</summary>
    public int GivenUp { get; private set; }

    /// <summary>Commands not sent because the previous one had not taken effect yet.</summary>
    public int Held { get; private set; }

    /// <summary>Every state, in arrival order, before the worker gets to see it.</summary>
    public void OnState(JsonElement state, int tick)
    {
        Own own = ReadOwn(state, tick);
        lock (_lock)
        {
            if (_blocked == null)
                ReadMap(state);
            Check(own);
            _previous = own;
            _latestTick = tick;
        }
    }

    /// <summary>
    /// Asks to send <paramref name="action"/> now. False: the previous command has not taken
    /// effect yet, do not send. True: send it (and call <see cref="SendFailed"/> if that fails).
    /// </summary>
    public bool TryBegin(int action)
    {
        lock (_lock)
        {
            if (!enabled)
                return true;
            if (_outstanding != null)
            {
                Held++;
                return false;
            }
            _outstanding = new Sent(action, _latestTick);
            return true;
        }
    }

    public void SendFailed()
    {
        lock (_lock)
            _outstanding = null;
    }

    private void Check(Own now)
    {
        if (_outstanding is not { } sent || now.Tick <= sent.AfterTick)
            return;

        Own before = _previous;
        if (!now.Found || !before.Found || before.Tick != now.Tick - 1)
        {
            _outstanding = null; // nothing to compare with: do not hold anything back
            return;
        }

        // A capture empties the engine's queue, whatever was in it.
        if (now.Captured != before.Captured || Applied(sent.Action, before, now))
        {
            _outstanding = null;
            return;
        }

        if (sent.Checks++ == 0)
            NotApplied++;
        bool giveUp = sent.Checks >= MaxChecks;
        if (giveUp)
        {
            GivenUp++;
            _outstanding = null;
        }
        if (_logged++ < 40)
        {
            log(
                $"tick {now.Tick}: command {sent.Action} (sent after state {sent.AfterTick}) not applied:"
                    + $" animal went ({before.X},{before.Y}) -> ({now.X},{now.Y})"
                    + (giveUp ? "; giving up on it" : "; holding the next command back")
            );
        }
    }

    /// <summary>Does <paramref name="now"/> show the effect of the command on <paramref name="before"/>?</summary>
    private bool Applied(int action, Own before, Own now)
    {
        if (action == 5)
        {
            // UseItem: the held power-up is gone (or a new activation replaced the running one, if
            // the animal picked up another power-up in the same tick).
            return !before.Holding || !now.Holding || now.ActiveTicks > before.ActiveTicks;
        }

        (int dx, int dy) = action switch
        {
            1 => (0, -1),
            2 => (0, 1),
            3 => (-1, 0),
            4 => (1, 0),
            _ => (0, 0),
        };
        if (_blocked == null || _width == 0 || _height == 0 || (dx == 0 && dy == 0))
            return true;

        // GameStateService.MoveAnimal: wrap around the edges, stay put if the cell is not traversable.
        int x = ((before.X + dx) % _width + _width) % _width;
        int y = ((before.Y + dy) % _height + _height) % _height;
        if (_blocked[y * _width + x])
            return true; // a move into a wall shows nothing either way
        return now.X == x && now.Y == y;
    }

    private Own ReadOwn(JsonElement state, int tick)
    {
        if (Wire.TryGet(state, "animals", out var animals) && animals.ValueKind == JsonValueKind.Array)
        {
            foreach (var animal in animals.EnumerateArray())
            {
                if (!string.Equals(Wire.String(animal, "id"), botId, StringComparison.OrdinalIgnoreCase))
                    continue;
                bool holding =
                    Wire.TryGet(animal, "heldPowerUp", out var held)
                    && held.ValueKind is JsonValueKind.Number or JsonValueKind.String;
                int activeTicks =
                    Wire.TryGet(animal, "activePowerUp", out var active)
                    && active.ValueKind == JsonValueKind.Object
                        ? Wire.Int(active, "ticksRemaining") ?? 0
                        : 0;
                return new Own(
                    true,
                    tick,
                    Wire.Int(animal, "x") ?? 0,
                    Wire.Int(animal, "y") ?? 0,
                    Wire.Int(animal, "capturedCounter") ?? 0,
                    holding,
                    activeTicks
                );
            }
        }
        return new Own(false, tick, 0, 0, 0, false, 0);
    }

    private void ReadMap(JsonElement state)
    {
        if (!Wire.TryGet(state, "cells", out var cells) || cells.ValueKind != JsonValueKind.Array)
            return;

        var walls = new List<(int X, int Y)>();
        int maxX = -1;
        int maxY = -1;
        foreach (var cell in cells.EnumerateArray())
        {
            int? x = Wire.Int(cell, "x");
            int? y = Wire.Int(cell, "y");
            if (x is not >= 0 || y is not >= 0)
                continue;
            maxX = Math.Max(maxX, x.Value);
            maxY = Math.Max(maxY, y.Value);
            int content = Wire.TryGet(cell, "content", out var c)
                ? Wire.Enum(c, StateConverter.CellNames) ?? 0
                : 0;
            if (content is 1 or 4) // Wall, AnimalSpawn: the two contents nobody can walk onto
                walls.Add((x.Value, y.Value));
        }

        _width = maxX + 1;
        _height = maxY + 1;
        _blocked = new bool[Math.Max(0, _width * _height)];
        foreach (var (x, y) in walls)
            _blocked[y * _width + x] = true;
    }
}
