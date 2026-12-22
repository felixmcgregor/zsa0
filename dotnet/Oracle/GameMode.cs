using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Zooscape.Application.Config;
using Zooscape.Application.Services;
using Zooscape.Domain.Enums;
using Zooscape.Domain.Interfaces;
using Zooscape.Domain.Models;
using Zooscape.Domain.Utilities;

namespace Zsa0.Oracle;

/// <summary>
/// <c>oracle game</c>: one full game on the real engine objects, driven in lockstep over
/// stdin/stdout. The tick itself is the unmodified <c>WorkerService.GameLoop</c>; this class only
/// wires the objects up like Program.cs does, feeds commands in, and dumps state out.
/// </summary>
internal sealed class GameMode
{
    private readonly GameOptions _options;
    private readonly GameSettings _settings;
    private readonly IOptions<GameSettings> _gameOptions;

    private readonly GlobalSeededRandomizer _randomizer;
    private readonly CountingRandom? _counter;
    private readonly SpawnFailureProbe _probe = new();
    private readonly PlacementRecorder _placements = new();
    private readonly GameStateService _gameState;

    // Everything per animal is indexed by registration order.
    private readonly Guid[] _guids;
    private readonly IAnimal[] _animals;
    private readonly AnimalQueue<AnimalCommand>[] _queues;
    private readonly Queue<AnimalCommand>[] _pending;
    private readonly Dictionary<Guid, int> _indexOfGuid = [];

    private readonly StreamReader _stdin = new(
        Console.OpenStandardInput(),
        new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
        detectEncodingFromByteOrderMarks: false,
        bufferSize: 1 << 16
    );
    private readonly CancellationTokenSource _stdinClosed = new();
    private readonly List<int> _enqueueResults = [];
    private DateTime _lastTimeStamp = DateTime.MinValue;

    public static async Task<int> Run(string[] args)
    {
        var options = GameOptions.Parse(args);
        var settings = EngineSettings.Load(options);
        return await new GameMode(options, settings).Play();
    }

    private GameMode(GameOptions options, GameSettings settings)
    {
        _options = options;
        _settings = settings;
        _gameOptions = Options.Create(settings);

        if (options.SearchCap > 0)
            WarmUpSpawnSearches(_gameOptions, options.Seed);

        // The randomizer is created, and its Random swapped, before anything else exists: the
        // GameStateService constructor already draws from it (map seed, three spawn timers).
        _randomizer = new GlobalSeededRandomizer(options.Seed);
        if (!options.RawRng)
        {
            _counter = new CountingRandom(options.Seed, options.SearchCap);
            EngineInternals.SetRandom(_randomizer, _counter);
        }

        // Same objects, same order of dependencies as the registrations in Program.cs. The engine
        // host replaces a seed <= 0 by a random one; here the seed is used as given.
        try
        {
            var powerUpService = new PowerUpService(
                NullLogger<PowerUpService>.Instance,
                _gameOptions,
                _randomizer
            );
            var obstacleService = new ObstacleService(
                NullLogger<ObstacleService>.Instance,
                _gameOptions,
                _randomizer
            );
            var animalFactory = new AnimalFactory(_gameOptions);
            _gameState = new GameStateService(
                _gameOptions,
                _probe,
                powerUpService,
                obstacleService,
                animalFactory,
                _randomizer
            );
        }
        catch (Exception e)
        {
            throw new OracleInputException(
                $"game: the engine cannot be constructed with these settings: {e.GetType().Name}: {e.Message}"
            );
        }

        var count = settings.NumberOfBots;
        _guids =
            options.Guids
            ?? Enumerable.Range(1, Math.Max(count, 0)).Select(i => new Guid($"00000000-0000-0000-0000-{i:D12}")).ToArray();
        if (_guids.Length != count)
            throw new OracleInputException(
                $"game: --guids has {_guids.Length} entries but NumberOfBots is {count}"
            );

        _animals = new IAnimal[count];
        _queues = new AnimalQueue<AnimalCommand>[count];
        _pending = new Queue<AnimalCommand>[count];
        for (var i = 0; i < count; i++)
        {
            Zooscape.Domain.Utilities.Result<IAnimal> added;
            try
            {
                added = _gameState.AddAnimal(_guids[i], $"animal{i}");
            }
            catch (Exception e)
            {
                throw new OracleInputException(
                    $"game: the engine failed to add animal {i}: {e.GetType().Name}: {e.Message}"
                );
            }
            if (!added.IsSuccess)
                throw new OracleInputException($"game: the engine refused animal {i}: {added.Error}");
            _animals[i] = added.Value!;
            _queues[i] = EngineInternals.CommandQueue(_animals[i]);
            _pending[i] = EngineInternals.PendingCommands(_queues[i]);
            _indexOfGuid[_guids[i]] = i;
        }

        // WorkerService.ExecuteAsync: "Add one zookeeper to game world for a start".
        var zookeeper = _gameState.AddZookeeper();
        if (!zookeeper.IsSuccess)
            throw new OracleInputException($"game: the engine refused the first zookeeper: {zookeeper.Error}");
    }

    /// <summary>
    /// For --search-cap only. The first spawn-cell search of a process also pays for JIT-compiling
    /// the search code, which alone can take longer than the engine's 10 ms and then ends that
    /// search after a single draw. Compile it beforehand on a throwaway engine instance (own world,
    /// own Random), so that the cap and not the compiler decides when a search gives up.
    /// </summary>
    private static void WarmUpSpawnSearches(IOptions<GameSettings> gameOptions, int seed)
    {
        try
        {
            var randomizer = new GlobalSeededRandomizer(seed);
            EngineInternals.SetRandom(randomizer, new CountingRandom(seed));
            var state = new GameStateService(
                gameOptions,
                new SpawnFailureProbe(),
                new PowerUpService(NullLogger<PowerUpService>.Instance, gameOptions, randomizer),
                new ObstacleService(NullLogger<ObstacleService>.Instance, gameOptions, randomizer),
                new AnimalFactory(gameOptions),
                randomizer
            );
            for (var i = 0; i < gameOptions.Value.NumberOfBots; i++)
                state.AddAnimal(Guid.NewGuid(), "warm-up");
            state.AddZookeeper();

            // Both searches every round: the first ones find a cell, later power-up searches run
            // into the timeout because the map fills up, which exercises the loop a few hundred times.
            var budget = Stopwatch.StartNew();
            for (var round = 0; round < 8 && budget.ElapsedMilliseconds < 60; round++)
            {
                EngineInternals.SetTicksUntilPowerUp(state, 1);
                EngineInternals.SetTicksUntilObstacle(state, 1);
                state.ProcessSpawning();
            }
        }
        catch (Exception)
        {
            // Whatever is wrong with these settings will show up in the real game.
        }
        finally
        {
            // The warm-up must leave no trace in the engine's static state.
            EngineInternals.ClearTrackedExecutionTimes();
        }
    }

    private async Task<int> Play()
    {
        WriteInit();

        // Commands for tick 1 arrive before the loop starts.
        if (!ReadCommands())
            return 0;

        var worker = new WorkerService(
            logger: NullLogger<WorkerService>.Instance,
            gameSettingsOptions: _gameOptions,
            gameLogsConfigOptions: Options.Create(
                new GameLogsConfiguration
                {
                    PushLogsToS3 = false,
                    FullLogsEnabled = false,
                    DiffLogsEnabled = false,
                }
            ),
            rng: _randomizer,
            zookeeperService: new ZookeeperService(_gameOptions),
            gameStateService: _gameState,
            signalREventDispatcher: new LockstepDispatcher(OnTickCompleted),
            cloudEventDispatcher: _placements,
            logStateEventDispatcher: new NullDispatcher(),
            logDiffStateEventDispatcher: new NullDispatcher(),
            applicationLifetime: new NullApplicationLifetime()
        );

        try
        {
            await worker.GameLoop(_stdinClosed.Token);
        }
        catch (OperationCanceledException) when (_stdinClosed.IsCancellationRequested)
        {
            // stdin was closed between two ticks: the driver is done with this game.
            return 0;
        }

        // GameLoop returns only from its end-of-game branch (which skips the dispatcher).
        WriteTick(final: true);
        return 0;
    }

    /// <summary>End of a tick that did not end the game: report it, then wait for the next commands.</summary>
    private void OnTickCompleted()
    {
        WriteTick(final: false);
        if (!ReadCommands())
            _stdinClosed.Cancel();
    }

    #region Commands in

    /// <returns>false on end of input.</returns>
    private bool ReadCommands()
    {
        _enqueueResults.Clear();

        var line = _stdin.ReadLine();
        if (line == null)
            return false;

        // Parse and validate the whole line before touching the engine.
        var commands = new List<(int Animal, BotAction Action)>();
        try
        {
            using var document = JsonDocument.Parse(line);
            if (
                document.RootElement.ValueKind != JsonValueKind.Object
                || !document.RootElement.TryGetProperty("cmds", out var cmds)
                || cmds.ValueKind != JsonValueKind.Array
            )
            {
                throw new OracleInputException($"game: expected {{\"cmds\": [[animal_index, action], ...]}}, got: {line}");
            }
            foreach (var cmd in cmds.EnumerateArray())
            {
                if (
                    cmd.ValueKind != JsonValueKind.Array
                    || cmd.GetArrayLength() != 2
                    || cmd[0].ValueKind != JsonValueKind.Number
                    || cmd[1].ValueKind != JsonValueKind.Number
                    || !cmd[0].TryGetInt32(out var animal)
                    || !cmd[1].TryGetInt32(out var action)
                )
                {
                    throw new OracleInputException($"game: a command must be [animal_index, action], got: {cmd.GetRawText()}");
                }
                if (animal < 0 || animal >= _animals.Length)
                    throw new OracleInputException($"game: animal index {animal} out of range 0..{_animals.Length - 1}");
                // The hub drops anything that is not a defined BotAction before it reaches the game.
                if (!Enum.IsDefined(typeof(BotAction), action))
                    throw new OracleInputException($"game: action {action} is not one of 1..5");
                commands.Add((animal, (BotAction)action));
            }
        }
        catch (JsonException e)
        {
            throw new OracleInputException($"game: command line is not valid JSON ({e.Message}): {line}");
        }

        foreach (var (animal, action) in commands)
            _enqueueResults.Add(Enqueue(animal, action));
        return true;
    }

    /// <returns>The queue length reported by the engine, or -1 if it rejected the command.</returns>
    private int Enqueue(int animal, BotAction action)
    {
        // A tick's commands are processed in order of AnimalCommand.TimeStamp, which the command
        // takes from DateTime.UtcNow when the engine creates it. Waiting for the clock to move past
        // the previous command's stamp makes that order the order of the driver's list.
        if (DateTime.UtcNow <= _lastTimeStamp)
        {
            var waiting = Stopwatch.StartNew();
            while (DateTime.UtcNow <= _lastTimeStamp)
            {
                if (waiting.Elapsed > TimeSpan.FromSeconds(10))
                    throw new InvalidOperationException("The system clock does not advance; command order would be undefined.");
            }
        }

        var result = _gameState.EnqueueCommand(_guids[animal], new BotCommand { Action = action });
        if (!result.IsSuccess)
            return -1;

        var timeStamp = _pending[animal].Last().TimeStamp;
        if (timeStamp <= _lastTimeStamp)
            throw new InvalidOperationException("The system clock stepped backwards while enqueueing; command order would be undefined.");
        _lastTimeStamp = timeStamp;
        return result.Value;
    }

    #endregion

    #region Lines out

    private void WriteInit()
    {
        var constructionLog = _counter?.TakeLog() ?? "";
        Out.JsonLine(w =>
        {
            w.WriteStartObject();
            w.WriteString("type", "init");
            w.WriteNumber("seed", _options.Seed);

            w.WritePropertyName("settings");
            w.WriteStartObject();
            using (var document = JsonSerializer.SerializeToDocument(_settings, Out.SerializerOptions))
            {
                foreach (var property in document.RootElement.EnumerateObject())
                    property.WriteTo(w);
            }
            WritePowerUpTypesOrder(w);
            w.WriteEndObject();

            w.WriteString("map", string.Join('\n', CellRows()));
            w.WriteNumber("spawn_cells", EngineInternals.ObjectSpawnCells(_gameState).Count);

            // GameStateService.Animals is what the tick iterates over: a fresh Dictionary copied
            // from the world's ConcurrentDictionary, in that dictionary's enumeration order.
            w.WriteStartArray("engine_animal_order");
            foreach (var guid in _gameState.Animals.Keys)
                w.WriteNumberValue(_indexOfGuid[guid]);
            w.WriteEndArray();

            w.WritePropertyName("state");
            WriteState(w);

            // Extras beyond the documented minimum.
            WritePowerUpTypesOrder(w);
            w.WriteString("rng_log", constructionLog);
            w.WriteStartArray("guids");
            foreach (var guid in _guids)
                w.WriteStringValue(guid.ToString());
            w.WriteEndArray();
            w.WriteNumber("search_cap", _options.SearchCap);

            w.WriteEndObject();
        });
    }

    private void WritePowerUpTypesOrder(Utf8JsonWriter w)
    {
        w.WriteStartArray("power_up_types_order");
        foreach (var name in _settings.PowerUps.Types.Keys)
            w.WriteStringValue(name);
        w.WriteEndArray();
    }

    private void WriteTick(bool final)
    {
        var log = _counter?.TakeLog() ?? "";
        Out.JsonLine(w =>
        {
            w.WriteStartObject();
            w.WriteString("type", final ? "end" : "tick");

            w.WritePropertyName("state");
            WriteState(w);

            w.WriteString("rng_log", log);

            w.WriteStartArray("enqueue");
            foreach (var result in _enqueueResults)
                w.WriteNumberValue(result);
            w.WriteEndArray();

            if (final)
            {
                w.WriteStartArray("ranking");
                foreach (var guid in _placements.Ranking)
                    w.WriteNumberValue(_indexOfGuid[guid]);
                w.WriteEndArray();

                w.WritePropertyName("winners");
                WriteWinners(w);
            }

            // Extra: which spawn-cell searches gave up (timed out) in this tick.
            w.WriteStartArray("failed_searches");
            if (_probe.PowerUpSearchFailed)
                w.WriteStringValue("powerup");
            if (_probe.ObstacleSearchFailed)
                w.WriteStringValue("obstacle");
            w.WriteEndArray();

            w.WriteEndObject();
        });
        _probe.Reset();
    }

    private void WriteWinners(Utf8JsonWriter w)
    {
        List<IAnimal> winners;
        try
        {
            winners = new ScoreService().OrderedWinners(_animals.ToList());
        }
        catch (Exception)
        {
            // "There is no single winner after all win conditions have been applied" (or no animals).
            w.WriteNullValue();
            return;
        }
        w.WriteStartArray();
        foreach (var animal in winners)
            w.WriteNumberValue(Array.IndexOf(_animals, animal));
        w.WriteEndArray();
    }

    /// <summary>Row y as a string of digits, character x = contents of (x, y).</summary>
    private IEnumerable<string> CellRows()
    {
        // World.Cells is indexed [x, y].
        var cells = _gameState.World.Cells;
        var columns = cells.GetLength(0);
        var rows = cells.GetLength(1);
        var row = new char[columns];
        for (var y = 0; y < rows; y++)
        {
            for (var x = 0; x < columns; x++)
                row[x] = (char)('0' + (int)cells[x, y]);
            yield return new string(row);
        }
    }

    private void WriteState(Utf8JsonWriter w)
    {
        w.WriteStartObject();
        w.WriteNumber("tick", _gameState.TickCounter);

        w.WriteStartArray("cells");
        foreach (var row in CellRows())
            w.WriteStringValue(row);
        w.WriteEndArray();

        w.WriteStartArray("animals");
        for (var i = 0; i < _animals.Length; i++)
        {
            var animal = _animals[i];
            w.WriteStartObject();
            w.WriteNumber("x", animal.Location.X);
            w.WriteNumber("y", animal.Location.Y);
            w.WriteNumber("spawn_x", animal.SpawnPoint.X);
            w.WriteNumber("spawn_y", animal.SpawnPoint.Y);
            w.WriteNumber("dir", (int)animal.CurrentDirection);
            w.WriteNumber("score", animal.Score);
            w.WriteNumber("captured", animal.CapturedCounter);
            w.WriteNumber("distance", animal.DistanceCovered);
            w.WriteBoolean("viable", animal.IsViable);
            w.WriteNumber("ticks_on_spawn", animal.TicksOnSpawn);

            if (animal.HeldPowerUp is { } held)
                w.WriteNumber("held", (int)held);
            else
                w.WriteNull("held");

            if (animal.ActivePowerUp is { } active)
            {
                w.WriteStartObject("active");
                w.WriteNumber("type", (int)active.Type);
                w.WriteNumber("ticks", active.TicksRemaining);
                // A double in the engine, always holding the integer PowerUpParameters.Value.
                w.WriteNumber("value", active.Value);
                w.WriteEndObject();
            }
            else
            {
                w.WriteNull("active");
            }

            w.WritePropertyName("streak_mult");
            Out.WriteDouble(w, animal.ScoreStreak.Multiplier);
            w.WriteNumber("streak_missed", animal.ScoreStreak.MissedPellets);
            w.WriteNumber("power_ups_used", animal.PowerUpsUsed);

            w.WriteStartArray("queue");
            foreach (var command in _pending[i])
                w.WriteNumberValue((int)command.Action);
            w.WriteEndArray();

            if (EngineInternals.LastCommand(_queues[i]) is { } last)
                w.WriteNumber("last_cmd", (int)last.Action);
            else
                w.WriteNull("last_cmd");

            w.WriteBoolean("has_first_cmd", animal.FirstCommandTimeStamp != null);
            w.WriteEndObject();
        }
        w.WriteEndArray();

        w.WriteStartArray("zookeepers");
        // The world's Dictionary, enumerated like the tick does: insertion (= spawn) order.
        foreach (var zookeeper in _gameState.Zookeepers.Values)
        {
            w.WriteStartObject();
            w.WriteNumber("x", zookeeper.Location.X);
            w.WriteNumber("y", zookeeper.Location.Y);
            w.WriteNumber("dir", (int)zookeeper.CurrentDirection);
            if (zookeeper.CurrentTarget is { } target)
                w.WriteNumber("target", Array.IndexOf(_animals, target));
            else
                w.WriteNull("target");
            w.WriteNumber("ticks_since_target", zookeeper.TicksSinceTargetCalculated);
            w.WriteEndObject();
        }
        w.WriteEndArray();

        w.WriteNumber("ticks_until_powerup", EngineInternals.TicksUntilPowerUp(_gameState));
        w.WriteNumber("ticks_until_obstacle", EngineInternals.TicksUntilObstacle(_gameState));
        w.WriteNumber("ticks_until_zookeeper", EngineInternals.TicksUntilZookeeper(_gameState));

        w.WriteStartArray("respawn");
        foreach (var (tick, pellets) in _gameState.PelletsToRespawn.OrderBy(entry => entry.Key))
        {
            w.WriteStartArray();
            w.WriteNumberValue(tick);
            w.WriteStartArray();
            foreach (var pellet in pellets)
            {
                w.WriteStartArray();
                w.WriteNumberValue(pellet.X);
                w.WriteNumberValue(pellet.Y);
                w.WriteEndArray();
            }
            w.WriteEndArray();
            w.WriteEndArray();
        }
        w.WriteEndArray();

        w.WriteNumber("rng_calls", _counter?.Calls ?? -1);
        w.WriteEndObject();
    }

    #endregion
}
