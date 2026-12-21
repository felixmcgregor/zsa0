using System.Globalization;
using System.Reflection;
using Zooscape.Application.Services;

namespace Zsa0.Oracle;

/// <summary>
/// <c>oracle map &lt;seed&gt; &lt;spec&gt;</c>: the map the engine generates for a map seed.
/// </summary>
internal static class MapMode
{
    public static int Run(string[] args)
    {
        if (args.Length != 2)
            throw new OracleInputException("usage: oracle map <seed | -> <size|teleports|smoothness|openness>");

        var spec = args[1];
        if (args[0] != "-")
        {
            Out.RawLine(Generate(spec, ParseSeed(args[0])));
            return 0;
        }

        // Batch form: one seed per stdin line, one JSON object per stdout line.
        string? line;
        while ((line = Console.In.ReadLine()) != null)
        {
            line = line.Trim();
            if (line.Length == 0)
                continue;
            var seed = ParseSeed(line);
            var map = Generate(spec, seed);
            Out.JsonLine(w =>
            {
                w.WriteStartObject();
                w.WriteNumber("seed", seed);
                w.WriteString("map", map);
                w.WriteEndObject();
            });
        }
        return 0;
    }

    private static int ParseSeed(string text)
    {
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var seed))
            throw new OracleInputException($"map: seed must be a 32-bit integer, got '{text}'");
        return seed;
    }

    /// <summary>
    /// Goes through the engine's own private <c>GameStateService.GenerateMap(values, seed)</c>, i.e.
    /// the exact spec parsing, validation (seed != 0, odd size) and
    /// <c>new Map(size, smoothness, openness, teleports, seed).ToString()</c> used for
    /// <c>WorldMap = "generate:..."</c>.
    /// </summary>
    public static string Generate(string spec, int seed)
    {
        var generateMap =
            typeof(GameStateService).GetMethod(
                "GenerateMap",
                BindingFlags.NonPublic | BindingFlags.Static,
                [typeof(string), typeof(int)]
            ) ?? throw new MissingMethodException(nameof(GameStateService), "GenerateMap");
        try
        {
            return (string)generateMap.Invoke(null, [spec, seed])!;
        }
        catch (TargetInvocationException e) when (e.InnerException is ArgumentException inner)
        {
            throw new OracleInputException($"map: the engine rejects this request: {inner.Message}");
        }
    }
}
