using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading.Channels;
using Microsoft.AspNetCore.SignalR.Client;
using Microsoft.AspNetCore.SignalR.Protocol;
using Microsoft.Extensions.DependencyInjection;

namespace SignalRShim;

/// <summary>The command the hub's BotCommand method takes: {"action": n} on the wire.</summary>
internal sealed class BotCommand
{
    public int Action { get; set; }
}

internal sealed class Series
{
    private readonly List<double> _values = [];

    public void Add(double v) => _values.Add(v);

    public void Write(Utf8JsonWriter w, string name)
    {
        w.WriteStartObject(name);
        w.WriteNumber("n", _values.Count);
        if (_values.Count > 0)
        {
            var sorted = _values.ToArray();
            Array.Sort(sorted);
            w.WriteNumber("min", Round(sorted[0]));
            w.WriteNumber("mean", Round(sorted.Average()));
            w.WriteNumber("p50", Round(Rank(sorted, 0.50)));
            w.WriteNumber("p95", Round(Rank(sorted, 0.95)));
            w.WriteNumber("p99", Round(Rank(sorted, 0.99)));
            w.WriteNumber("max", Round(sorted[^1]));
        }
        w.WriteEndObject();
    }

    // Nearest-rank percentile.
    private static double Rank(double[] sorted, double q) =>
        sorted[Math.Clamp((int)Math.Ceiling(q * sorted.Length) - 1, 0, sorted.Length - 1)];

    private static double Round(double v) => Math.Round(v, 3);
}

internal sealed class Shim(Options opt)
{
    private static readonly UTF8Encoding Utf8 = new(encoderShouldEmitUTF8Identifier: false);

    private readonly record struct Pending(JsonElement State, int Tick, long ReceivedAt, double EngineToShimMs);

    private readonly CancellationTokenSource _run = new();
    private readonly TaskCompletionSource<string?> _registered = new(
        TaskCreationOptions.RunContinuationsAsynchronously
    );
    private readonly Channel<string> _childLines = Channel.CreateUnbounded<string>(
        new UnboundedChannelOptions { SingleReader = true, SingleWriter = true }
    );
    private readonly ArrayBufferWriter<byte> _buffer = new(8192);
    private readonly object _statsLock = new();

    private readonly JsonHubProtocol _protocol = new();
    private readonly List<int> _skippedTicks = []; // first few, for the statistics
    private readonly List<int> _lateTicks = [];

    // Latest-state-wins hand-over to the worker: the newest state the worker has not taken yet
    // waits in _next and replaces whatever waited there before. The worker takes it when it is
    // free: at once when it is idle, after the child's answer when it is busy, and only once it
    // starts at all (with --init-after-registered states arrive while the child is still loading).
    // So a state is only ever dropped because a newer one arrived before the child could be asked
    // about it, the child is never asked about a state older than the newest one, and nothing
    // queues up.
    private readonly object _slotLock = new();
    private readonly SemaphoreSlim _wake = new(0);
    private bool _wakePending; // _wake has been released for the state in _next
    private Pending? _next;

    private HubConnection? _conn;
    private Process? _child;
    private Stream? _childIn;
    private Task _stdoutPump = Task.CompletedTask;
    private Task _stderrPump = Task.CompletedTask;
    private StreamWriter? _childLogWriter;
    private StreamWriter? _trace;
    private CommandGate _gate = new(opt.Token, !opt.NoQueueGuard, Log);

    private volatile bool _signalled;
    private volatile bool _childGone; // stdout closed or stdin broken: nothing more to ask it
    private volatile int _latestTick = -1;
    private string? _closedError;
    private string? _disconnectReason;
    private string _botId = "";
    private string? _registeredId;
    private string? _childName;
    private double? _readyMs;
    private int? _childDiedAtTick;
    private bool _childKilled;
    private int? _childExitCode;
    private int _unexpectedLines;

    // Statistics (guarded by _statsLock where both the hub thread and the worker touch them).
    private int _ticksSeen;
    private int _firstTick = -1;
    private int _lastTick = -1;
    private JsonElement _lastState;
    private int _forwarded;
    private int _replies;
    private int _commandsSent;
    private int _nullActions;
    private int _invalidActions;
    private int _lateCommands;
    private int _sendFailures;
    private int _staleReplies;
    private int _notForwardedChildGone;
    private int _supersededDropped;
    private double _warmupMs;
    private readonly Series _latencyMs = new(); // state received -> command sent
    private readonly Series _queueMs = new(); // state received -> handed to the child
    private readonly Series _childMs = new(); // handed to the child -> reply read
    private readonly Series _childReportedMs = new(); // the child's own "ms"
    private readonly Series _engineToShimMs = new(); // payload TimeStamp -> state received

    public async Task<int> RunAsync()
    {
        using var sigterm = PosixSignalRegistration.Create(PosixSignal.SIGTERM, OnSignal);
        using var sigint = PosixSignalRegistration.Create(PosixSignal.SIGINT, OnSignal);

        int exit = ExitCodes.Ok;
        try
        {
            if (opt.TraceFile != null)
                _trace = new StreamWriter(opt.TraceFile, append: false, Utf8);
            StartChild();
            BuildConnection();
            // While the child loads: compile the per-tick code paths now rather than during the
            // first ticks of the game.
            long warmupStarted = Stopwatch.GetTimestamp();
            Warmup.Run(_protocol);
            _warmupMs = Stopwatch.GetElapsedTime(warmupStarted).TotalMilliseconds;
            if (!opt.InitAfterRegistered)
                await InitChildAsync(opt.Token);
            await ConnectAsync();
            await RegisterAsync();
            if (opt.InitAfterRegistered)
                await InitChildAsync(_botId);
            await PumpAsync();
        }
        catch (ShimException e)
        {
            Log(e.Message);
            exit = e.Code;
        }
        catch (OperationCanceledException)
        {
            // The connection closed or a signal arrived while starting up.
        }
        catch (Exception e)
        {
            Log($"unexpected error: {e}");
            exit = ExitCodes.ChildDied;
        }

        await ShutdownChildAsync();
        await CloseConnectionAsync();
        _trace?.Dispose();

        if (_signalled)
            exit = ExitCodes.Signalled;
        else if (exit == ExitCodes.Ok && _childDiedAtTick != null)
            exit = ExitCodes.ChildDied;
        else if (exit == ExitCodes.Ok && _ticksSeen == 0)
        {
            // The hub went away before it published a single state (engine stopped or timed out
            // waiting for the other bots): that is not a game that was played to its end.
            Log("the connection closed before the game started" + (_closedError != null ? $": {_closedError}" : ""));
            exit = ExitCodes.NoGame;
        }

        EmitStats(exit);
        return exit;
    }

    private void OnSignal(PosixSignalContext context)
    {
        context.Cancel = true; // we shut down ourselves so the child is stopped and stats are printed
        _signalled = true;
        _run.Cancel();
    }

    private static void Log(string message) => Console.Error.WriteLine($"shim: {message}");

    // ---------------------------------------------------------------- child process

    private void StartChild()
    {
        var psi = new ProcessStartInfo
        {
            FileName = opt.Child[0],
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Utf8,
            StandardErrorEncoding = Utf8,
        };
        for (int i = 1; i < opt.Child.Count; i++)
            psi.ArgumentList.Add(opt.Child[i]);

        if (opt.ChildLog != null)
        {
            _childLogWriter = new StreamWriter(opt.ChildLog, append: false, Utf8)
            {
                AutoFlush = true,
            };
        }

        try
        {
            _child = Process.Start(psi) ?? throw new InvalidOperationException("no process");
        }
        catch (Exception e)
        {
            throw new ShimException(
                ExitCodes.ChildNotReady,
                $"cannot start child '{opt.Child[0]}': {e.Message}"
            );
        }

        // Raw stream: protocol lines are written as UTF-8 bytes without a BOM.
        _childIn = _child.StandardInput.BaseStream;
        _stdoutPump = Task.Run(PumpChildStdoutAsync);
        _stderrPump = Task.Run(PumpChildStderrAsync);
    }

    private async Task PumpChildStdoutAsync()
    {
        try
        {
            var reader = _child!.StandardOutput;
            while (await reader.ReadLineAsync() is { } line)
                _childLines.Writer.TryWrite(line);
        }
        catch (Exception e)
        {
            Log($"reading child stdout failed: {e.Message}");
        }
        finally
        {
            _childLines.Writer.TryComplete();
        }
    }

    private async Task PumpChildStderrAsync()
    {
        try
        {
            var reader = _child!.StandardError;
            while (await reader.ReadLineAsync() is { } line)
            {
                if (_childLogWriter != null)
                    _childLogWriter.WriteLine(line);
                else
                    Console.Error.WriteLine(line);
            }
        }
        catch (Exception)
        {
            // The child is gone; nothing left to pass through.
        }
    }

    /// <summary>Next stdout line of the child, or null once it closed stdout.</summary>
    private async ValueTask<string?> ReadChildLineAsync(CancellationToken ct)
    {
        var reader = _childLines.Reader;
        while (await reader.WaitToReadAsync(ct))
        {
            if (reader.TryRead(out string? line))
                return line;
        }
        return null;
    }

    private async Task WriteChildAsync(ReadOnlyMemory<byte> line, CancellationToken ct)
    {
        await _childIn!.WriteAsync(line, ct);
        await _childIn.FlushAsync(ct);
    }

    private async Task InitChildAsync(string botId)
    {
        var started = Stopwatch.GetTimestamp();
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(_run.Token);
        timeout.CancelAfter(opt.ReadyTimeoutMs);

        _buffer.Clear();
        using (var w = new Utf8JsonWriter(_buffer))
        {
            w.WriteStartObject();
            w.WriteString("type", "init");
            w.WriteString("bot_id", botId);
            w.WriteNumber("tick_ms", opt.TickMs);
            w.WriteEndObject();
        }
        _buffer.Write("\n"u8);

        try
        {
            await WriteChildAsync(_buffer.WrittenMemory, timeout.Token);
            while (true)
            {
                string? line = await ReadChildLineAsync(timeout.Token);
                if (line == null)
                {
                    await WaitForChildExitAsync(500);
                    throw new ShimException(
                        ExitCodes.ChildNotReady,
                        $"child exited before \"ready\" (exit code {ChildExitCodeText()})"
                    );
                }

                if (ProtocolLine.TryParse(line, out var msg) && msg.Type == "ready")
                {
                    _childName = msg.Name;
                    _readyMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                    return;
                }
                NoteUnexpectedLine(line, "waiting for \"ready\"");
            }
        }
        catch (IOException e)
        {
            throw new ShimException(ExitCodes.ChildNotReady, $"child closed stdin: {e.Message}");
        }
        catch (OperationCanceledException) when (!_run.IsCancellationRequested)
        {
            throw new ShimException(
                ExitCodes.ChildNotReady,
                $"child did not answer \"ready\" within {opt.ReadyTimeoutMs} ms"
            );
        }
    }

    private void NoteUnexpectedLine(string line, string context)
    {
        if (++_unexpectedLines <= 5)
        {
            string shown = line.Length > 200 ? line[..200] + "..." : line;
            Log($"ignoring unexpected child line while {context}: {shown}");
        }
    }

    private async Task<bool> WaitForChildExitAsync(int milliseconds)
    {
        if (_child == null || _child.HasExited)
            return true;
        using var cts = new CancellationTokenSource(milliseconds);
        try
        {
            await _child.WaitForExitAsync(cts.Token);
            return true;
        }
        catch (OperationCanceledException)
        {
            return false;
        }
    }

    private string ChildExitCodeText() =>
        _child is { HasExited: true } ? _child.ExitCode.ToString() : "unknown";

    private async Task ShutdownChildAsync()
    {
        if (_child == null)
            return;

        try
        {
            if (!_child.HasExited)
            {
                try
                {
                    // "end", then EOF: either is enough for a bot to exit.
                    using var cts = new CancellationTokenSource(500);
                    await WriteChildAsync("{\"type\":\"end\"}\n"u8.ToArray(), cts.Token);
                }
                catch (Exception)
                {
                    // stdin already closed
                }
                try
                {
                    _childIn?.Close();
                }
                catch (Exception)
                {
                    // ignored
                }

                if (!await WaitForChildExitAsync(opt.EndGraceMs))
                {
                    _childKilled = true;
                    try
                    {
                        _child.Kill(entireProcessTree: true);
                    }
                    catch (Exception e)
                    {
                        Log($"killing the child failed: {e.Message}");
                    }
                    await WaitForChildExitAsync(2000);
                }
            }

            if (_child.HasExited)
                _childExitCode = _child.ExitCode;
        }
        catch (Exception e)
        {
            Log($"stopping the child failed: {e.Message}");
        }

        // Let the last stderr lines through before the statistics line.
        await Task.WhenAny(Task.WhenAll(_stdoutPump, _stderrPump), Task.Delay(1000));
        _childLogWriter?.Dispose();
    }

    // ---------------------------------------------------------------- hub connection

    private void BuildConnection()
    {
        // The default JSON protocol, as one instance of our own so Warmup can exercise the very
        // object (and serializer caches) the connection will use.
        var builder = new HubConnectionBuilder().WithUrl(opt.Url);
        builder.Services.AddSingleton<IHubProtocol>(_protocol);
        _conn = builder.Build();

        // The engine answers Register with the animal's id (a GUID; null for visualisers).
        _conn.On<JsonElement>(
            "Registered",
            id => _registered.TrySetResult(id.ValueKind == JsonValueKind.String ? id.GetString() : null)
        );

        _conn.On<JsonElement>("GameState", OnGameState);

        _conn.On<JsonElement>(
            "Disconnect",
            reason =>
            {
                _disconnectReason = reason.ToString();
                Log($"server sent disconnect with reason: {_disconnectReason}");
                _run.Cancel();
            }
        );

        _conn.Closed += error =>
        {
            _closedError = error?.Message;
            _run.Cancel();
            return Task.CompletedTask;
        };
    }

    private async Task ConnectAsync()
    {
        var started = Stopwatch.StartNew();
        while (true)
        {
            try
            {
                await _conn!.StartAsync(_run.Token);
                return;
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                if (started.ElapsedMilliseconds >= opt.ConnectTimeoutMs)
                {
                    throw new ShimException(
                        ExitCodes.ConnectFailed,
                        $"cannot connect to {opt.Url}: {e.Message}"
                    );
                }
                await Task.Delay(250, _run.Token);
            }
        }
    }

    private async Task RegisterAsync()
    {
        try
        {
            await _conn!.InvokeAsync("Register", opt.Token, opt.Nickname, _run.Token);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            throw new ShimException(ExitCodes.RegisterFailed, $"Register failed: {e.Message}");
        }

        // The engine stays silent when it rejects a registration (game full, duplicate token).
        var done = await Task.WhenAny(
            _registered.Task,
            Task.Delay(opt.RegisterTimeoutMs, _run.Token)
        );
        if (done != _registered.Task)
        {
            _run.Token.ThrowIfCancellationRequested();
            throw new ShimException(
                ExitCodes.RegisterFailed,
                $"the hub did not confirm the registration within {opt.RegisterTimeoutMs} ms"
                    + " (game full, or the token is already registered?)"
            );
        }

        _registeredId = await _registered.Task;
        _botId = _registeredId ?? opt.Token;
        if (!string.Equals(_botId, opt.Token, StringComparison.OrdinalIgnoreCase))
            _gate = new CommandGate(_botId, !opt.NoQueueGuard, Log);
        if (
            !opt.InitAfterRegistered
            && !string.Equals(_botId, opt.Token, StringComparison.OrdinalIgnoreCase)
        )
        {
            // Cannot happen with the EC2025 engine (it echoes the token). If it ever does the child
            // was initialised with the wrong id, which is worth being loud about.
            Log($"WARNING: hub registered id {_botId} but the child was initialised with {opt.Token}");
        }
    }

    private async Task CloseConnectionAsync()
    {
        if (_conn == null)
            return;
        try
        {
            using var cts = new CancellationTokenSource(2000);
            await _conn.StopAsync(cts.Token);
        }
        catch (Exception)
        {
            // already closed
        }
        try
        {
            await _conn.DisposeAsync();
        }
        catch (Exception)
        {
            // ignored
        }
    }

    // ---------------------------------------------------------------- game loop

    /// <summary>Runs on the hub's receive loop: must only record and hand over.</summary>
    private void OnGameState(JsonElement state)
    {
        long receivedAt = Stopwatch.GetTimestamp();
        DateTime receivedUtc = DateTime.UtcNow;
        int tick = Wire.Int(state, "tick") ?? -1;
        double engineToShimMs = double.NaN;

        lock (_statsLock)
        {
            _ticksSeen++;
            if (_firstTick < 0)
                _firstTick = tick;
            _lastTick = tick;
            _lastState = state;
            // Only meaningful when engine and shim share a clock (same machine).
            if (
                Wire.TryGet(state, "timeStamp", out var stamp)
                && stamp.ValueKind == JsonValueKind.String
                && stamp.TryGetDateTime(out DateTime sentUtc)
            )
            {
                engineToShimMs = (receivedUtc - sentUtc.ToUniversalTime()).TotalMilliseconds;
                _engineToShimMs.Add(engineToShimMs);
            }
        }

        _gate.OnState(state, tick);
        _latestTick = tick;

        var pending = new Pending(state, tick, receivedAt, engineToShimMs);
        lock (_slotLock)
        {
            if (_next is { } superseded && _skippedTicks.Count < 20)
                _skippedTicks.Add(superseded.Tick);
            _next = pending;
            if (!_wakePending)
            {
                _wakePending = true;
                _wake.Release();
            }
        }
    }

    private async Task PumpAsync()
    {
        var ct = _run.Token;
        try
        {
            while (true)
            {
                await _wake.WaitAsync(ct);
                Pending current;
                lock (_slotLock)
                {
                    _wakePending = false;
                    if (_next is not { } newest)
                        continue;
                    current = newest;
                    _next = null;
                }
                await HandleStateAsync(current, ct);
            }
        }
        catch (OperationCanceledException)
        {
            // connection closed (game over) or signal
        }
    }

    private async Task HandleStateAsync(Pending pending, CancellationToken ct)
    {
        if (_childGone)
        {
            _notForwardedChildGone++;
            return;
        }

        _buffer.Clear();
        StateConverter.Write(pending.State, _buffer);
        _buffer.Write("\n"u8);

        long forwardedAt = Stopwatch.GetTimestamp();
        try
        {
            await WriteChildAsync(_buffer.WrittenMemory, ct);
        }
        catch (IOException)
        {
            ChildGone(pending.Tick);
            return;
        }
        _forwarded++;

        ProtocolLine reply;
        while (true)
        {
            string? line = await ReadChildLineAsync(ct);
            if (line == null)
            {
                ChildGone(pending.Tick);
                return;
            }

            if (!ProtocolLine.TryParse(line, out reply) || reply.Type != "action")
            {
                NoteUnexpectedLine(line, $"waiting for the action of tick {pending.Tick}");
                continue;
            }

            if (reply.Tick is int replyTick && replyTick != pending.Tick)
            {
                _staleReplies++;
                continue;
            }
            break;
        }

        long repliedAt = Stopwatch.GetTimestamp();
        double queueMs = Stopwatch.GetElapsedTime(pending.ReceivedAt, forwardedAt).TotalMilliseconds;
        double thinkMs = Stopwatch.GetElapsedTime(forwardedAt, repliedAt).TotalMilliseconds;
        _replies++;
        _queueMs.Add(queueMs);
        _childMs.Add(thinkMs);
        if (reply.Ms is double ms)
            _childReportedMs.Add(ms);

        string outcome = await DecideAndSendAsync(pending, reply.Action, thinkMs, ct);

        double totalMs = Stopwatch.GetElapsedTime(pending.ReceivedAt).TotalMilliseconds;
        if (outcome is "sent" or "sent-late")
            _latencyMs.Add(totalMs);
        if (opt.Verbose)
            Log($"tick {pending.Tick}: action {reply.Action?.ToString() ?? "null"} {outcome} after {totalMs:F2} ms");
        if (_trace != null)
        {
            _trace.WriteLine(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"{{\"tick\":{pending.Tick},\"engine_to_shim_ms\":{Number(pending.EngineToShimMs)},\"queue_ms\":{queueMs:F3},\"think_ms\":{thinkMs:F3},\"action\":{reply.Action?.ToString(CultureInfo.InvariantCulture) ?? "null"},\"outcome\":\"{outcome}\",\"total_ms\":{totalMs:F3},\"latest_tick\":{_latestTick}}}"
                )
            );
        }
    }

    private static string Number(double value) =>
        double.IsFinite(value) ? value.ToString("F3", CultureInfo.InvariantCulture) : "null";

    /// <summary>What happens to the child's answer; returns the outcome for the log and trace.</summary>
    private async Task<string> DecideAndSendAsync(
        Pending pending,
        int? answer,
        double thinkMs,
        CancellationToken ct
    )
    {
        if (answer is not int action)
        {
            _nullActions++;
            return "null";
        }

        // Same filter as the bots' send loops (Up..UseItem); the hub would reject anything else.
        if (action < 1 || action > 5)
        {
            _invalidActions++;
            Log($"tick {pending.Tick}: child sent invalid action {action}, nothing sent");
            return "invalid";
        }

        // A newer state already arrived: the engine has moved on, this command lands a tick late.
        bool late = _latestTick > pending.Tick;

        // A quick child is about to answer the newer state as well: send that answer, not this one.
        // (A slow child's late answers are still sent, or it would never get a command out.)
        if (late && thinkMs < opt.TickMs * 0.25)
        {
            _supersededDropped++;
            return "superseded";
        }

        // The previous command has visibly not been applied yet: a second one would queue up
        // behind it in the engine and delay everything after it by a tick.
        if (!_gate.TryBegin(action))
            return "held";

        try
        {
            await _conn!.SendAsync("BotCommand", new BotCommand { Action = action }, ct);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            _gate.SendFailed();
            _sendFailures++;
            return "send-failed";
        }

        _commandsSent++;
        if (late)
        {
            _lateCommands++;
            if (_lateTicks.Count < 20)
                _lateTicks.Add(pending.Tick);
        }
        return late ? "sent-late" : "sent";
    }

    private void ChildGone(int tick)
    {
        _childGone = true;
        // Only a death while the game is still running counts; at shutdown the wait is cancelled
        // before the child is told to stop.
        if (!_run.IsCancellationRequested)
        {
            _childDiedAtTick = tick;
            Log($"child closed its stdout at tick {tick}; staying connected without sending commands");
        }
    }

    // ---------------------------------------------------------------- statistics

    private void EmitStats(int exit)
    {
        using var stream = new MemoryStream();
        using (
            var w = new Utf8JsonWriter(
                stream,
                new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }
            )
        )
        {
            lock (_statsLock)
            {
                w.WriteStartObject();
                w.WriteString("type", "shim_stats");
                w.WriteString("nickname", opt.Nickname);
                w.WriteString("token", opt.Token);
                w.WriteString("registered_id", _registeredId);
                w.WriteString("child_name", _childName);
                w.WriteNumber("exit_code", exit);
                w.WriteNumber("ticks_seen", _ticksSeen);
                w.WriteNumber("first_tick", _firstTick);
                w.WriteNumber("last_tick", _lastTick);
                w.WriteNumber("states_forwarded", _forwarded);
                w.WriteNumber("replies", _replies);
                w.WriteNumber("commands_sent", _commandsSent);
                w.WriteNumber("null_actions", _nullActions);
                w.WriteNumber("invalid_actions", _invalidActions);
                // Every state the hub delivered that the child was never asked about.
                w.WriteNumber("skipped_ticks", _ticksSeen - _forwarded);
                // Ticks the hub itself never delivered (a jump in the tick numbers).
                w.WriteNumber(
                    "tick_gaps",
                    _ticksSeen > 0 ? _lastTick - _firstTick + 1 - _ticksSeen : 0
                );
                WriteTicks(w, "skipped_first", _skippedTicks);
                w.WriteNumber("late_commands", _lateCommands);
                WriteTicks(w, "late_first", _lateTicks);
                // Answers not sent: the state was superseded before a quick child answered it /
                // the previous command had not been applied yet (CommandGate).
                w.WriteNumber("superseded_dropped", _supersededDropped);
                w.WriteNumber("held_commands", _gate.Held);
                // Commands whose effect was missing from the next state (arrived after the pop).
                w.WriteNumber("commands_not_applied", _gate.NotApplied);
                w.WriteNumber("commands_given_up", _gate.GivenUp);
                w.WriteBoolean("queue_guard", !opt.NoQueueGuard);
                w.WriteNumber("send_failures", _sendFailures);
                w.WriteNumber("stale_replies", _staleReplies);
                w.WriteNumber("unexpected_child_lines", _unexpectedLines);
                _latencyMs.Write(w, "latency_ms");
                _childMs.Write(w, "child_think_ms");
                _childReportedMs.Write(w, "child_reported_ms");
                _queueMs.Write(w, "queue_ms");
                _engineToShimMs.Write(w, "engine_to_shim_ms");

                w.WriteNumber("warmup_ms", Math.Round(_warmupMs, 1));
                w.WriteStartObject("child");
                if (_readyMs is double ready)
                    w.WriteNumber("ready_ms", Math.Round(ready, 1));
                else
                    w.WriteNull("ready_ms");
                if (_childExitCode is int code)
                    w.WriteNumber("exit_code", code);
                else
                    w.WriteNull("exit_code");
                w.WriteBoolean("killed", _childKilled);
                if (_childDiedAtTick is int died)
                    w.WriteNumber("died_at_tick", died);
                else
                    w.WriteNull("died_at_tick");
                w.WriteNumber("not_forwarded_after_death", _notForwardedChildGone);
                w.WriteEndObject();

                w.WriteString("closed_error", _closedError);
                w.WriteString("disconnect_reason", _disconnectReason);
                WriteLastSeen(w);
                w.WriteEndObject();
            }
        }

        string json = Utf8.GetString(stream.ToArray());
        Console.Error.WriteLine(json);
        if (opt.StatsFile != null)
        {
            try
            {
                File.WriteAllText(opt.StatsFile, json + "\n", Utf8);
            }
            catch (Exception e)
            {
                Log($"cannot write {opt.StatsFile}: {e.Message}");
            }
        }
    }

    private static void WriteTicks(Utf8JsonWriter w, string name, List<int> ticks)
    {
        w.WriteStartArray(name);
        foreach (int tick in ticks)
            w.WriteNumberValue(tick);
        w.WriteEndArray();
    }

    /// <summary>
    /// This animal in the last state the hub delivered. The engine does not publish the state of
    /// the final tick, so this is one tick short of the engine's own final log.
    /// </summary>
    private void WriteLastSeen(Utf8JsonWriter w)
    {
        if (
            _lastState.ValueKind != JsonValueKind.Object
            || !Wire.TryGet(_lastState, "animals", out var animals)
            || animals.ValueKind != JsonValueKind.Array
        )
        {
            w.WriteNull("last_seen");
            return;
        }

        foreach (var animal in animals.EnumerateArray())
        {
            if (
                !string.Equals(
                    Wire.String(animal, "id"),
                    _botId,
                    StringComparison.OrdinalIgnoreCase
                )
            )
                continue;
            w.WriteStartObject("last_seen");
            w.WriteNumber("tick", _lastTick);
            w.WriteNumber("score", Wire.Long(animal, "score") ?? 0);
            w.WriteNumber("captured", Wire.Int(animal, "capturedCounter") ?? 0);
            w.WriteNumber("distance", Wire.Int(animal, "distanceCovered") ?? 0);
            w.WriteEndObject();
            return;
        }
        w.WriteNull("last_seen");
    }
}
