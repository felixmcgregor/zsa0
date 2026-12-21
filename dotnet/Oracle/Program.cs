using System.Globalization;

namespace Zsa0.Oracle;

internal static class Program
{
    private const string Usage =
        "usage: oracle <mode> ...\n"
        + "  rng <seed | -> <n>             golden vectors for System.Random(seed)\n"
        + "  map <seed | -> <spec>          map for a map seed, spec = size|teleports|smoothness|openness\n"
        + "  astar                          A* queries, request JSON on stdin\n"
        + "  game --seed <int> [...]        lockstep game on the real engine\n"
        + "  selftest [seeds] [calls]       checks the counting Random against the plain one\n"
        + "see docs/ORACLE_PROTOCOL.md";

    public static async Task<int> Main(string[] args)
    {
        // As in the engine's Program.cs: number parsing must not depend on the machine's locale.
        CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

        // stdout carries protocol bytes only (written through Out); anything that still goes
        // through Console.Out ends up on stderr.
        Console.SetOut(Console.Error);

        try
        {
            if (args.Length == 0)
                throw new OracleInputException(Usage);

            var rest = args[1..];
            return args[0] switch
            {
                "rng" => RngMode.Run(rest),
                "map" => MapMode.Run(rest),
                "astar" => AStarMode.Run(rest),
                "game" => await GameMode.Run(rest),
                "selftest" => SelfTestMode.Run(rest),
                _ => throw new OracleInputException($"unknown mode '{args[0]}'\n{Usage}"),
            };
        }
        catch (OracleInputException e)
        {
            Out.Flush();
            Console.Error.WriteLine($"oracle: {e.Message}");
            return 2;
        }
        catch (Exception e)
        {
            Out.Flush();
            Console.Error.WriteLine($"oracle: unexpected failure: {e}");
            return 1;
        }
    }
}
