// BotBridge: sisterbottina's unmodified BotService behind the stdio protocol of
// docs/BOT_PROTOCOL.md. It stands in for the bot's own Program.cs, which does this:
//
//   var botService = new BotService();
//   connection.On<Guid>("Registered", id => botService.SetBotId(id));
//   connection.On<GameState>("GameState", gs => botCommand = botService.ProcessState(gs));
//   while (connected) {                       // busy loop on the main thread
//       if (botCommand == null || botCommand.Action < Up || botCommand.Action > UseItem) continue;
//       await connection.SendAsync("BotCommand", botCommand); botCommand = null;
//   }
//
// i.e. one BotService for the whole game, ProcessState called once per received state, strictly
// in order, and its result sent only if the action is Up..UseItem (the bot returns Wait = 6 for
// "send nothing"). An exception inside ProcessState is swallowed by the SignalR client, so that
// tick simply sends nothing; the bridge reports it as action null.

using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using NETCoreBot.Enums;
using NETCoreBot.Models;
using NETCoreBot.Services;

namespace BotBridge;

public static class Program
{
    // The nickname the bot's Program.cs registers with (hard-coded there).
    private const string BotName = "sisterbottina";

    private const string Usage =
        "usage: BotBridge [--log-stderr] [--workdir <dir>]\n"
        + "  --log-stderr     forward the bot's own console output to stderr (default: discard)\n"
        + "  --workdir <dir>  directory to run the bot in (default: a fresh temp directory)\n"
        + "Speaks docs/BOT_PROTOCOL.md on stdin/stdout.";

    // BotService starts its dead-end analysis with Task.Run on the first state and picks the
    // result up on the first later call that finds the task completed. See WaitForBackgroundWork.
    private static readonly FieldInfo? DeadEndsTaskField = typeof(BotService).GetField(
        "_deadEndsTask",
        BindingFlags.Instance | BindingFlags.NonPublic
    );

    private static TextWriter _err = TextWriter.Null;
    private static bool _warnedId;
    private static bool _warnedMissing;

    public static int Main(string[] args)
    {
        // The bot sets Console.ForegroundColor and calls Console.ResetColor. On Unix those do not
        // go through Console.Out: the runtime writes ANSI sequences straight to the stdout handle
        // whenever it thinks colour is wanted (stdout is a terminal, or the ALLOW_ANSI variable is
        // set), which would corrupt the protocol stream. The first two variables are what it
        // consults; TERM=dumb additionally stops the keypad sequence it sends to a terminal when
        // the console is first used. All are read lazily, so fix them before touching Console.
        Environment.SetEnvironmentVariable("NO_COLOR", "1");
        Environment.SetEnvironmentVariable(
            "DOTNET_SYSTEM_CONSOLE_ALLOW_ANSI_COLOR_REDIRECTION",
            null
        );
        Environment.SetEnvironmentVariable("TERM", "dumb");

        _err = Console.Error;

        bool logStderr = false;
        string? workdir = null;
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg == "--log-stderr")
            {
                logStderr = true;
            }
            else if (arg == "--workdir" && i + 1 < args.Length)
            {
                workdir = args[++i];
            }
            else if (arg.StartsWith("--workdir=", StringComparison.Ordinal))
            {
                workdir = arg["--workdir=".Length..];
            }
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
        // the bot before it is constructed, so nothing it prints or reads can touch them.
        using Stream stdout = Console.OpenStandardOutput();
        // BOM detection on: a .NET driver whose Process.StandardInput uses Encoding.UTF8 starts
        // the stream with a byte order mark.
        using var stdin = new StreamReader(
            Console.OpenStandardInput(),
            new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            detectEncodingFromByteOrderMarks: true,
            bufferSize: 1 << 16
        );
        Console.SetOut(logStderr ? _err : TextWriter.Null);
        Console.SetIn(TextReader.Null);

        // BotService can dump caught_*/scavenger_*/moose_*.json into the working directory (only
        // when its _isDebug is flipped, but keep the repo safe regardless).
        string dir = workdir != null
            ? Directory.CreateDirectory(workdir).FullName
            : Directory.CreateTempSubdirectory("botbridge-").FullName;
        Directory.SetCurrentDirectory(dir);

        try
        {
            return Run(stdin, stdout);
        }
        catch (IOException e)
        {
            // The driver went away; nothing left to talk to.
            Note($"I/O error, exiting: {e.Message}");
            return 1;
        }
        catch (Exception e)
        {
            // A bug in the bridge itself (bot exceptions never get here): exit with a code
            // instead of letting the runtime abort.
            Note($"fatal: {e}");
            return 1;
        }
        finally
        {
            if (workdir == null)
                RemoveIfEmpty(dir);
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
            // tick_ms is not used: the bot has no notion of the tick length. Its searches are
            // bounded by step counts, not by time.
        }
        catch (Exception e)
            when (e is JsonException or FormatException or KeyNotFoundException or InvalidOperationException)
        {
            Note($"bad init message: {e.Message}");
            return 2;
        }

        if (DeadEndsTaskField == null)
            Note("BotService has no _deadEndsTask field; its background work will not be awaited");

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
                        if (
                            cmd != null
                            && cmd.Action >= BotAction.Up
                            && cmd.Action <= BotAction.UseItem
                        )
                            action = cmd.Action;
                    }
                    catch (Exception e)
                    {
                        sw.Stop();
                        Note($"tick {tick}: ProcessState threw: {e}");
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

                WaitForBackgroundWork(bot);
            }
        }

        return 0;
    }

    // In a real game the next state arrives a tick (200 ms) later, by which time the dead-end
    // task started during the first ProcessState has long finished (it takes a few ms), so the
    // bot has its dead-end set from its second state on. A driver that runs faster than real time
    // on a busy machine could deliver the next state while the task is still running, and the bot
    // would keep searching with _deadEnds == null, where some of its code paths throw. Waiting
    // here, after the reply has been sent, guarantees the native ordering without touching the bot.
    private static void WaitForBackgroundWork(BotService bot)
    {
        if (DeadEndsTaskField?.GetValue(bot) is not Task task || task.IsCompleted)
            return;
        // Not task.Wait(): a faulted task must stay unobserved here, exactly as the bot would
        // find it on its next call.
        if (!((IAsyncResult)task).AsyncWaitHandle.WaitOne(TimeSpan.FromSeconds(10)))
            Note("dead-end task still running after 10 s; carrying on");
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

        // The engine's wire order: x outer, y inner. Fresh Cell objects every tick, as after a
        // SignalR deserialisation: the bot keeps references to its last ten states.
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
                cells.Add(
                    new Cell
                    {
                        X = x,
                        Y = y,
                        Content = (CellContent)content,
                    }
                );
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
            Note($"tick {tick}: no animal with the init bot_id {botId} in the state; the bot will not find itself");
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

    // The bridge's own diagnostics: every line is prefixed, so that they can be told apart from
    // the bot's output when --log-stderr puts both on stderr.
    private static void Note(string text)
    {
        var sb = new StringBuilder();
        foreach (string line in text.Split('\n'))
            sb.Append("[botbridge] ").Append(line.TrimEnd('\r')).Append('\n');
        _err.Write(sb.ToString());
    }

    private static void RemoveIfEmpty(string dir)
    {
        try
        {
            Directory.SetCurrentDirectory(Path.GetTempPath());
            Directory.Delete(dir, recursive: false);
        }
        catch (IOException)
        {
            Note($"the bot left files in {dir}");
        }
        catch (UnauthorizedAccessException) { }
    }
}
