using System.Globalization;
using Zooscape.Domain.Utilities;

namespace Zsa0.Oracle;

/// <summary>
/// <c>oracle selftest [seeds] [calls]</c>: drives two <c>GlobalSeededRandomizer</c>s with the same
/// seed through the same random sequence of calls of their public API, one untouched and one whose
/// private Random was replaced by <see cref="CountingRandom"/>, and checks that every result is
/// bit-identical, that the call count is right and that the run-length log decodes to the calls
/// that were made. Exit code 0 only if nothing differs.
/// </summary>
internal static class SelfTestMode
{
    private static readonly int[] EdgeSeeds =
    [
        0,
        1,
        -1,
        2,
        42,
        1234,
        int.MaxValue,
        int.MaxValue - 1,
        int.MinValue,
        int.MinValue + 1,
    ];

    private static readonly int[] Maxes = [1, 2, 3, 22, 100, 1289, 65536, int.MaxValue];

    public static int Run(string[] args)
    {
        var seeds = args.Length > 0 ? Parse(args[0]) : 200;
        var calls = args.Length > 1 ? Parse(args[1]) : 20000;
        if (args.Length > 2)
            throw new OracleInputException("usage: oracle selftest [seeds] [calls]");

        var weights = new Dictionary<string, int>
        {
            ["BigMooseJuice"] = 4,
            ["ChameleonCloak"] = 6,
            ["PowerPellet"] = 10,
            ["Scavenger"] = 2,
        };
        var elements = Enumerable.Range(0, 1289).ToList();

        long valueMismatches = 0;
        long countMismatches = 0;
        long logMismatches = 0;
        long totalCalls = 0;
        var typeOk = true;

        var allSeeds = EdgeSeeds.Concat(Enumerable.Range(3, seeds)).Distinct().Take(seeds).ToList();
        foreach (var seed in allSeeds)
        {
            var plain = new GlobalSeededRandomizer(seed);
            var wrapped = new GlobalSeededRandomizer(seed);
            // What the engine itself creates must be exactly System.Random (the seeded legacy
            // algorithm); a subclass would use a different implementation.
            typeOk &= EngineInternals.GetRandom(plain).GetType() == typeof(Random);
            var counter = new CountingRandom(seed);
            EngineInternals.SetRandom(wrapped, counter);

            var chooser = new Random(unchecked(seed * 31 + 7));
            var expectedTokens = new List<string>(calls * 2);
            long expectedCalls = 0;

            for (var k = 0; k < calls; k++)
            {
                switch (chooser.Next(6))
                {
                    case 0:
                        if (plain.Next() != wrapped.Next())
                            valueMismatches++;
                        expectedTokens.Add("n");
                        expectedCalls++;
                        break;
                    case 1:
                        if (Bits(plain.NextDouble()) != Bits(wrapped.NextDouble()))
                            valueMismatches++;
                        expectedTokens.Add("d");
                        expectedCalls++;
                        break;
                    case 2:
                    {
                        var max = Maxes[chooser.Next(Maxes.Length)];
                        if (plain.Next(0, max) != wrapped.Next(0, max))
                            valueMismatches++;
                        expectedTokens.Add($"r{max}");
                        expectedCalls++;
                        break;
                    }
                    case 3:
                        // Spawn timers: two NextDouble() each.
                        if (
                            Bits(plain.NormalNextDouble(50, 7.5, 25, 75))
                            != Bits(wrapped.NormalNextDouble(50, 7.5, 25, 75))
                        )
                        {
                            valueMismatches++;
                        }
                        expectedTokens.Add("d");
                        expectedTokens.Add("d");
                        expectedCalls += 2;
                        break;
                    case 4:
                        // Power-up type: one Next(0, total weight).
                        if (plain.NextWeightedValue(weights) != wrapped.NextWeightedValue(weights))
                            valueMismatches++;
                        expectedTokens.Add("r22");
                        expectedCalls++;
                        break;
                    default:
                        // Spawn cell: one Next(0, count).
                        if (plain.GetRandomElement(elements) != wrapped.GetRandomElement(elements))
                            valueMismatches++;
                        expectedTokens.Add("r1289");
                        expectedCalls++;
                        break;
                }
            }

            if (counter.Calls != expectedCalls)
                countMismatches++;
            if (!Decode(counter.TakeLog()).SequenceEqual(expectedTokens))
                logMismatches++;
            totalCalls += expectedCalls;
        }

        var ok = valueMismatches == 0 && countMismatches == 0 && logMismatches == 0 && typeOk;
        Out.JsonLine(w =>
        {
            w.WriteStartObject();
            w.WriteBoolean("ok", ok);
            w.WriteNumber("seeds", allSeeds.Count);
            w.WriteNumber("rng_calls_compared", totalCalls);
            w.WriteNumber("value_mismatches", valueMismatches);
            w.WriteNumber("count_mismatches", countMismatches);
            w.WriteNumber("log_mismatches", logMismatches);
            w.WriteBoolean("engine_random_is_system_random", typeOk);
            w.WriteEndObject();
        });
        return ok ? 0 : 1;
    }

    private static ulong Bits(double value) => BitConverter.DoubleToUInt64Bits(value);

    private static int Parse(string text) =>
        int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value) && value > 0
            ? value
            : throw new OracleInputException($"selftest: expected a positive integer, got '{text}'");

    /// <summary>Expands "d*4 r1289*3 r22" into one token per call.</summary>
    private static IEnumerable<string> Decode(string log)
    {
        foreach (var item in log.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            var star = item.IndexOf('*');
            var token = star < 0 ? item : item[..star];
            var count = star < 0 ? 1 : long.Parse(item[(star + 1)..], CultureInfo.InvariantCulture);
            for (long i = 0; i < count; i++)
                yield return token;
        }
    }
}
