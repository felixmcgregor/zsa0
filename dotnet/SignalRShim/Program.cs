// SignalRShim: lets any bot that speaks docs/BOT_PROTOCOL.md play on the real Zooscape engine.
//
//   dotnet SignalRShim.dll --url http://localhost:5001/bothub --nickname NAME [--token GUID]
//                          [options] -- <child command and args...>
//
// The hub side mirrors the submitted bot's Program.cs (EC2025_submit/ec-bot-2025): connect,
// handle Registered / GameState / Disconnect, Register(token, nickname), then one BotCommand per
// GameState. The decision comes from the child process instead of an in-process BotService.
//
// Deliberate differences from that loop:
//   * no busy-wait: the bot spins on `while (connected) { if (cmd == null) continue; ... }`, the
//     shim sleeps until a state arrives;
//   * latest-state-wins: the bot's handler processes every state in arrival order however late it
//     is; the shim only ever forwards the newest state and counts the ones it dropped;
//   * no command backlog: the engine pops one queued command per animal per tick, so two commands
//     that reach it between two pops leave one behind in the queue and every later command is
//     then applied a tick late. The bot's loop has no defence against that; the shim does not
//     send the answer to a state that was already superseded when a quick child answered it, and
//     holds a command back while the previous one has visibly not been applied (CommandGate.cs);
//   * no automatic reconnect: the engine keys registrations by connection id, so a reconnected
//     client could not send commands anyway. A closed connection ends the game for the shim.
namespace SignalRShim;

internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        Options options;
        try
        {
            options = Options.Parse(args);
        }
        catch (ArgumentException e)
        {
            Console.Error.WriteLine($"shim: {e.Message}");
            Console.Error.WriteLine(Options.Usage);
            return ExitCodes.Usage;
        }

        if (options.Help)
        {
            Console.Out.WriteLine(Options.Usage);
            return 0;
        }

        return await new Shim(options).RunAsync();
    }
}

internal static class ExitCodes
{
    public const int Ok = 0;
    public const int ChildDied = 1; // the child exited in the middle of the game
    public const int Usage = 2;
    public const int ChildNotReady = 3; // could not start the child, or it never said "ready"
    public const int ConnectFailed = 4;
    public const int RegisterFailed = 5;
    public const int NoGame = 6; // the connection closed before the first game state
    public const int Signalled = 143;
}

internal sealed class ShimException(int code, string message) : Exception(message)
{
    public int Code { get; } = code;
}
