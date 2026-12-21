using System.Globalization;
using System.Text.Json;

namespace Zsa0.Oracle;

/// <summary>
/// <c>oracle rng &lt;seed&gt; &lt;n&gt;</c>: golden vectors for the seeded <c>System.Random</c>.
/// </summary>
internal static class RngMode
{
    private static readonly int[] Maxes = [1, 2, 3, 4, 7, 10, 22, 100, 1289, 65536, 2147483647];

    private static readonly (int Min, int Max)[] Ranges =
    [
        (0, 1),
        (0, 4),
        (1, 13),
        (0, 1289),
        (-5, 5),
        (0, 2147483647),
        (-2147483648, 2147483647),
    ];

    public static int Run(string[] args)
    {
        if (args.Length != 2)
            throw new OracleInputException("usage: oracle rng <seed | -> <n>");

        if (!int.TryParse(args[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out var n) || n < 0)
            throw new OracleInputException($"rng: <n> must be a non-negative integer, got '{args[1]}'");

        if (args[0] != "-")
        {
            Emit(ParseSeed(args[0]), n);
            return 0;
        }

        // Batch form: one seed per stdin line, one JSON object per stdout line.
        string? line;
        while ((line = Console.In.ReadLine()) != null)
        {
            line = line.Trim();
            if (line.Length > 0)
                Emit(ParseSeed(line), n);
        }
        return 0;
    }

    private static int ParseSeed(string text)
    {
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var seed))
            throw new OracleInputException($"rng: seed must be a 32-bit integer, got '{text}'");
        return seed;
    }

    private static void Emit(int seed, int n)
    {
        Out.JsonLine(w =>
        {
            w.WriteStartObject();
            w.WriteNumber("seed", seed);

            // Each array starts from a fresh generator.
            var rng = new Random(seed);
            w.WriteStartArray("next");
            for (var i = 0; i < n; i++)
                w.WriteNumberValue(rng.Next());
            w.WriteEndArray();

            rng = new Random(seed);
            w.WriteStartArray("next_double_bits");
            for (var i = 0; i < n; i++)
                w.WriteNumberValue(BitConverter.DoubleToUInt64Bits(rng.NextDouble()));
            w.WriteEndArray();

            rng = new Random(seed);
            w.WriteStartArray("next_max");
            for (var i = 0; i < n; i++)
            {
                var max = Maxes[i % Maxes.Length];
                w.WriteStartArray();
                w.WriteNumberValue(max);
                w.WriteNumberValue(rng.Next(max));
                w.WriteEndArray();
            }
            w.WriteEndArray();

            rng = new Random(seed);
            w.WriteStartArray("next_range");
            for (var i = 0; i < n; i++)
            {
                var (min, max) = Ranges[i % Ranges.Length];
                w.WriteStartArray();
                w.WriteNumberValue(min);
                w.WriteNumberValue(max);
                w.WriteNumberValue(rng.Next(min, max));
                w.WriteEndArray();
            }
            w.WriteEndArray();

            rng = new Random(seed);
            w.WriteStartArray("mixed");
            for (var i = 0; i < n; i++)
            {
                w.WriteStartArray();
                switch (i % 4)
                {
                    case 0:
                        w.WriteStringValue("n");
                        w.WriteNumberValue(0);
                        w.WriteNumberValue(rng.Next());
                        break;
                    case 1:
                        w.WriteStringValue("d");
                        w.WriteNumberValue(0);
                        w.WriteNumberValue(BitConverter.DoubleToUInt64Bits(rng.NextDouble()));
                        break;
                    case 2:
                    {
                        var max = Maxes[i % Maxes.Length];
                        w.WriteStringValue("m");
                        w.WriteNumberValue(max);
                        w.WriteNumberValue(rng.Next(max));
                        break;
                    }
                    default:
                    {
                        var index = i % Ranges.Length;
                        var (min, max) = Ranges[index];
                        w.WriteStringValue("r");
                        w.WriteNumberValue(index);
                        w.WriteNumberValue(rng.Next(min, max));
                        break;
                    }
                }
                w.WriteEndArray();
            }
            w.WriteEndArray();

            w.WriteEndObject();
        });
    }
}
