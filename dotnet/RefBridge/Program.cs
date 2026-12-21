// RefBridge: the engine's ReferenceBot (EC2025/ReferenceBot, its BotService unmodified) behind the
// stdio protocol of docs/BOT_PROTOCOL.md. It stands in for the bot's own Program.cs, which does:
//
//   var botService = new BotService();
//   connection.On<Guid>("Registered", id => botService.SetBotId(id));
//   connection.On<GameState>("GameState", gs => botCommand = botService.ProcessState(gs));
//   while (connected) {                       // busy loop on the main thread
//       if (botCommand == null || botCommand.Action < Up || botCommand.Action > UseItem) continue;
//       await connection.SendAsync("BotCommand", botCommand); botCommand = null;
//   }
//
// i.e. one BotService per process (its `static Random _random = new(21)` is therefore per bot, as
// in the competition where every bot is its own process), ProcessState once per received state in
// order, and its result sent only if the action is Up..UseItem. An exception inside ProcessState
// (e.g. its own animal missing from the state) is swallowed by the SignalR client, so that tick
// sends nothing; the bridge reports it as action null.
//
// Modelled on dotnet/BotBridge (same stdio handling, same state reconstruction).

using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ReferenceBot.Enums;
using ReferenceBot.Models;
using ReferenceBot.Services;

namespace RefBridge;

public static class Program
{
    // The nickname of the bot's appsettings.json ("BotNickname").
    private const string BotName = "ReferenceBot";

    private const string Usage =
        "usage: RefBridge [--log-stderr] [--workdir <dir>]\n"
        + "  --log-stderr     forward the bot's own console output to stderr (default: discard)\n"
        + "  --workdir <dir>  directory to run the bot in (default: the current directory)\n"
        + "Speaks docs/BOT_PROTOCOL.md on stdin/stdout.";

    private static TextWriter _err = TextWriter.Null;
    private static bool _warnedId;
    private static bool _warnedMissing;

    public static int Main(string[] args)
    {
        // The bot calls Console.Clear() every state. On Unix the runtime writes terminal control
        // sequences straight to the stdout handle when it believes a terminal is attached; keep it
        // from ever doing that to the protocol stream (same precautions as BotBridge). All of these
        // are read lazily, so set them before touching Console.
        Environment.SetEnvironmentVariable("NO_COLOR", "1");
        Environment.SetEnvironmentVariable("DOTNET_SYSTEM_CONSOLE_ALLOW_ANSI_COLOR_REDIRECTION", null);
        Environment.SetEnvironmentVariable("TERM", "dumb");

        _err = Console.Error;

        bool logStderr = false;
        string? workdir = null;
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg == "--log-stderr")
                logStderr = true;
            else if (arg == "--workdir" && i + 1 < args.Length)
                workdir = args[++i];
            else if (arg.StartsWith("--workdir=", StringComparison.Ordinal))
                workdir = arg["--workdir=".Length..];
            else if (arg is "-h" or "--help")
            {
                _err.WriteLine(Usage);
                return 0;
            }
            else
            {
                Note($"bad argument: {arg}");
                _err.WriteLine(Usage);
                return 2;
            }
        }

        // Protocol I/O uses the raw standard streams; Console.Out / Console.In are taken away from
        // the bot before it runs, so nothing it prints or reads can touch them.
        using Stream stdout = Console.OpenStandardOutput();
        using var stdin = new StreamReader(
            Console.OpenStandardInput(),
            new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            detectEncodingFromByteOrderMarks: true,
            bufferSize: 1 << 16
        );
        Console.SetOut(logStderr ? _err : TextWriter.Null);
        Console.SetIn(TextReader.Null);

        if (workdir != null)
            Directory.SetCurrentDirectory(Directory.CreateDirectory(workdir).FullName);

        try
        {
            return Run(stdin, stdout);
        }
        catch (IOException e)
        {
            Note($"I/O error, exiting: {e.Message}");
            return 1;
        }
        catch (Exception e)
        {
            Note($"fatal: {e}");
            return 1;
        }
    }

    private static int Run(StreamReader stdin, Stream stdout)
    {
        string? line = ReadMessage(stdin);
        if (line == null)
            return 0;

        Guid botId;
        try
        {
            using JsonDocument init = JsonDocument.Parse(line);
            if (TypeOf(init.RootElement) != "init")
                throw new FormatException("first message must be {\"type\":\"init\",...}");
            botId = ParseId(init.RootElement.GetProperty("bot_id"));
        }
        catch (Exception e)
            when (e is JsonException or FormatException or KeyNotFoundException or InvalidOperationException)
        {
            Note($"bad init message: {e.Message}");
            return 2;
        }

        var bot = new BotService();
        bot.SetBotId(botId);
        WriteLine(stdout, $"{{\"type\":\"ready\",\"name\":\"{BotName}\"}}");

        while ((line = ReadMessage(stdin)) != null)
        {
            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(line);
            }
            catch (JsonException e)
            {
                Note($"ignoring unparseable line: {e.Message}");
                continue;
            }

            using (doc)
            {
                JsonElement root = doc.RootElement;
                string? type = TypeOf(root);
                if (type == "end")
                    break;
                if (type != "state")
                {
                    Note($"ignoring message of type '{type}'");
                    continue;
                }

                int tick =
                    root.TryGetProperty("tick", out JsonElement t)
                    && t.ValueKind == JsonValueKind.Number
                    && t.TryGetInt32(out int tv)
                        ? tv
                        : 0;

                // Every state gets exactly one reply, whatever goes wrong.
                BotAction? action = null;
                double ms = 0;
                GameState? state = null;
                try
                {
                    state = BuildState(root, tick, botId);
                }
                catch (Exception e)
                {
                    Note($"tick {tick}: bad state message: {e.Message}");
                }

                if (state != null)
                {
                    var sw = Stopwatch.StartNew();
                    try
                    {
                        BotCommand? cmd = bot.ProcessState(state);
                        // Same filter as the send loop in the bot's Program.cs.
                        if (cmd != null && cmd.Action >= BotAction.Up && cmd.Action <= BotAction.UseItem)
                            action = cmd.Action;
                    }
                    catch (Exception e)
                    {
                        Note($"tick {tick}: ProcessState threw: {e.GetType().Name}: {e.Message}");
                    }
                    ms = sw.Elapsed.TotalMilliseconds;
                }

                WriteLine(
                    stdout,
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"{{\"type\":\"action\",\"tick\":{tick},\"action\":{(action is { } a ? ((int)a).ToString(CultureInfo.InvariantCulture) : "null")},\"ms\":{ms:0.###}}}"
                    )
                );
            }
        }

        return 0;
    }

    private static GameState BuildState(JsonElement root, int tick, Guid botId)
    {
        JsonElement rowsEl = root.GetProperty("cells");
        int height = rowsEl.GetArrayLength();
        var rows = new string[height];
        int n = 0;
        foreach (JsonElement r in rowsEl.EnumerateArray())
            rows[n++] = r.GetString() ?? throw new FormatException("cells row is null");
        int width = height == 0 ? 0 : rows[0].Length;

        // The engine's wire order: x outer, y inner. The bot's power-up tie-break and its random
        // pellet index both depend on this order. Fresh Cell objects every tick, as after a
        // SignalR deserialisation (the bot keeps a reference to its target cell).
        var cells = new List<Cell>(width * height);
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                string row = rows[y];
                if (row.Length != width)
                    throw new FormatException($"cells row {y} has length {row.Length}, expected {width}");
                int content = row[x] - '0';
                if ((uint)content > 9)
                    throw new FormatException($"cells[{y}][{x}] is not a digit");
                cells.Add(new Cell { X = x, Y = y, Content = (CellContent)content });
            }
        }

        var animals = new List<Animal>();
        bool seenSelf = false;
        foreach (JsonElement a in root.GetProperty("animals").EnumerateArray())
        {
            var animal = new Animal
            {
                Id = ParseId(a.GetProperty("id")),
                X = a.GetProperty("x").GetInt32(),
                Y = a.GetProperty("y").GetInt32(),
                SpawnX = a.GetProperty("spawn_x").GetInt32(),
                SpawnY = a.GetProperty("spawn_y").GetInt32(),
                Score = a.GetProperty("score").GetInt32(),
                CapturedCounter = a.GetProperty("captured").GetInt32(),
                DistanceCovered = a.GetProperty("distance").GetInt32(),
                IsViable = a.GetProperty("viable").GetBoolean(),
            };
            if (a.TryGetProperty("held", out JsonElement held) && held.ValueKind != JsonValueKind.Null)
                animal.HeldPowerUp = (PowerUpType)held.GetInt32();
            if (a.TryGetProperty("active", out JsonElement active) && active.ValueKind != JsonValueKind.Null)
                animal.ActivePowerUp = new ActivePowerUp
                {
                    Type = (PowerUpType)active.GetProperty("type").GetInt32(),
                    TicksRemaining = active.GetProperty("ticks").GetInt32(),
                    Value = active.GetProperty("value").GetDouble(),
                };
            seenSelf |= animal.Id == botId;
            animals.Add(animal);
        }

        var zookeepers = new List<Zookeeper>();
        foreach (JsonElement z in root.GetProperty("zookeepers").EnumerateArray())
            zookeepers.Add(
                new Zookeeper
                {
                    Id = ParseId(z.GetProperty("id")),
                    X = z.GetProperty("x").GetInt32(),
                    Y = z.GetProperty("y").GetInt32(),
                    SpawnX = z.GetProperty("spawn_x").GetInt32(),
                    SpawnY = z.GetProperty("spawn_y").GetInt32(),
                }
            );

        if (!seenSelf && !_warnedMissing)
        {
            _warnedMissing = true;
            Note($"tick {tick}: no animal with the init bot_id {botId} in the state; the bot will throw");
        }

        return new GameState
        {
            TimeStamp = DateTime.UtcNow,
            Tick = tick,
            Cells = cells,
            Animals = animals,
            Zookeepers = zookeepers,
        };
    }

    // Ids are GUIDs in the protocol. A driver that uses other strings still gets a working bot:
    // the bot only ever compares ids for equality, so any stable string -> Guid mapping will do.
    private static Guid ParseId(JsonElement el)
    {
        string s = el.GetString() ?? throw new FormatException("id is null");
        if (Guid.TryParse(s, out Guid id))
            return id;
        if (!_warnedId)
        {
            _warnedId = true;
            Note($"id '{s}' is not a GUID; mapping non-GUID ids by hash");
        }
        return new Guid(MD5.HashData(Encoding.UTF8.GetBytes(s)));
    }

    private static string? TypeOf(JsonElement root) =>
        root.ValueKind == JsonValueKind.Object
        && root.TryGetProperty("type", out JsonElement t)
        && t.ValueKind == JsonValueKind.String
            ? t.GetString()
            : null;

    private static string? ReadMessage(StreamReader stdin)
    {
        string? line;
        while ((line = stdin.ReadLine()) != null)
        {
            if (!string.IsNullOrWhiteSpace(line))
                return line;
        }
        return null;
    }

    private static void WriteLine(Stream stdout, string json)
    {
        // One write per line, so a protocol line is never interleaved with anything.
        byte[] bytes = Encoding.UTF8.GetBytes(json + "\n");
        stdout.Write(bytes, 0, bytes.Length);
        stdout.Flush();
    }

    private static void Note(string text)
    {
        var sb = new StringBuilder();
        foreach (string line in text.Split('\n'))
            sb.Append("[refbridge] ").Append(line.TrimEnd('\r')).Append('\n');
        _err.Write(sb.ToString());
    }
}
