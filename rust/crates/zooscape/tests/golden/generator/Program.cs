// Golden-data generator for the Rust ports in rust/crates/zooscape/src/engine:
//   dotnet_random.rs  <- System.Random(seed)
//   mapgen.rs         <- Zooscape.MapGenerator.Map
//   astar.rs          <- Zooscape.Domain.Algorithms.Pathfinding.AStar
// It runs the real, unmodified engine classes and writes JSON-lines files that
// rust/crates/zooscape/tests/primitives_*.rs replay.
//
//   GoldenGen <outdir> small [rng] [maps] [astar]   the subset checked into tests/golden/
//   GoldenGen <outdir> full  [rng] [maps] [astar]   the large dev-time cross-check set
//
// With no part named, all three are written (rng.jsonl, maps.jsonl + map_hashes.jsonl,
// astar.jsonl). Everything is deterministic (fixed seeds), so re-running reproduces the files
// byte for byte.
//
// Build and run (never without HUSKY=0 and an artifacts path outside EC2025: the EC2025 projects
// would otherwise install git hooks and write bin/obj into that checkout):
//
//   export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0
//   dotnet build GoldenGen.csproj -c Release --artifacts-path <zsa0>/dotnet/artifacts/rust-primitives
//   dotnet <zsa0>/dotnet/artifacts/rust-primitives/bin/GoldenGen/release/GoldenGen.dll <outdir> small

using System.Globalization;
using System.Text;
using Zooscape.Domain.Algorithms.Pathfinding;
using Zooscape.Domain.Interfaces;
using Zooscape.Domain.Models;
using Zooscape.Domain.ValueObjects;
using Zooscape.MapGenerator;

internal sealed class NoAnimals : IAnimalFactory
{
    public Animal CreateAnimal(Guid id, string nickname, GridCoords spawnPoint, int queueSize) =>
        throw new NotSupportedException();
}

internal static class Program
{
    private static int Main(string[] args)
    {
        CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

        var parts = args.Skip(2).ToArray();
        if (
            args.Length < 2
            || (args[1] != "small" && args[1] != "full")
            || parts.Any(p => p != "rng" && p != "maps" && p != "astar")
        )
        {
            Console.Error.WriteLine("usage: GoldenGen <outdir> small|full [rng] [maps] [astar]");
            return 2;
        }
        var outDir = args[0];
        var full = args[1] == "full";
        Directory.CreateDirectory(outDir);

        if (parts.Length == 0 || parts.Contains("rng"))
            WriteRng(System.IO.Path.Combine(outDir, "rng.jsonl"), full);
        if (parts.Length == 0 || parts.Contains("maps"))
            WriteMaps(
                System.IO.Path.Combine(outDir, "maps.jsonl"),
                System.IO.Path.Combine(outDir, "map_hashes.jsonl"),
                full
            );
        if (parts.Length == 0 || parts.Contains("astar"))
            WriteAStar(System.IO.Path.Combine(outDir, "astar.jsonl"), full);
        return 0;
    }

    // ------------------------------------------------------------------ System.Random

    private static readonly int[] EdgeSeeds =
    [
        0, 1, -1, 2, 42, int.MaxValue, int.MinValue, -2147483647, 2147483646, -2,
        161803398, -161803398, 161803399, 161803397, 1289, 123456789,
    ];

    private static readonly int[] Maxes =
    [
        0, 1, 2, 3, 4, 7, 10, 22, 100, 1289, 65536, 1000000007, int.MaxValue,
    ];

    // Ranges wider than int.MaxValue take Random's "large range" code path.
    private static readonly (int Min, int Max)[] Ranges =
    [
        (0, 0), (5, 5), (0, 1), (0, 4), (1, 13), (0, 1289), (-5, 5),
        (0, int.MaxValue), (1, int.MaxValue), (int.MinValue, -1),
        (int.MinValue, int.MaxValue), (-1, int.MaxValue), (int.MinValue, 0),
        (-2147483647, 2147483647), (-1000000000, 1500000000),
        (int.MinValue, int.MinValue), (int.MaxValue, int.MaxValue),
    ];

    private static void WriteRng(string file, bool full)
    {
        var seeds = new List<(int Seed, int N)>();
        foreach (var s in EdgeSeeds)
            seeds.Add((s, full ? 256 : 24));
        var pick = new Random(20250101);
        if (full)
        {
            for (int s = -150; s <= 150; s++)
                if (!EdgeSeeds.Contains(s))
                    seeds.Add((s, 64));
            while (seeds.Count < 2600)
                seeds.Add((pick.Next(int.MinValue, int.MaxValue), 64));
            foreach (var s in new[] { 42, int.MinValue, int.MaxValue, 0, -1, 987654321, -987654321, 7 })
                seeds.Add((s, 5000));
        }
        else
        {
            while (seeds.Count < 36)
                seeds.Add((pick.Next(int.MinValue, int.MaxValue), 24));
            seeds.Add((42, 1024));
        }

        using var w = new StreamWriter(file, false, new UTF8Encoding(false)) { NewLine = "\n" };
        long values = 0;
        foreach (var (seed, n) in seeds)
        {
            var sb = new StringBuilder();
            sb.Append("{\"seed\":").Append(seed);

            // Each array uses a fresh Random(seed).
            var r = new Random(seed);
            sb.Append(",\"next\":[");
            for (int i = 0; i < n; i++)
                sb.Append(i == 0 ? "" : ",").Append(r.Next());

            r = new Random(seed);
            sb.Append("],\"double_bits\":[");
            for (int i = 0; i < n; i++)
                sb.Append(i == 0 ? "" : ",").Append(BitConverter.DoubleToUInt64Bits(r.NextDouble()));

            r = new Random(seed);
            sb.Append("],\"next_max\":[");
            for (int i = 0; i < n; i++)
            {
                int max = Maxes[i % Maxes.Length];
                sb.Append(i == 0 ? "" : ",").Append('[').Append(max).Append(',').Append(r.Next(max)).Append(']');
            }

            r = new Random(seed);
            sb.Append("],\"next_range\":[");
            for (int i = 0; i < n; i++)
            {
                var (min, max) = Ranges[i % Ranges.Length];
                sb.Append(i == 0 ? "" : ",").Append('[').Append(min).Append(',').Append(max).Append(',')
                    .Append(r.Next(min, max)).Append(']');
            }

            // All four methods interleaved on one instance: [kind, a, b, value] with
            // kind 0 = Next(), 1 = NextDouble() (value = bit pattern), 2 = Next(a), 3 = Next(a, b).
            // A second, independent Random decides what to call.
            r = new Random(seed);
            var chooser = new Random(unchecked(seed * 31 + 17));
            sb.Append("],\"mixed\":[");
            for (int i = 0; i < 2 * n; i++)
            {
                sb.Append(i == 0 ? "" : ",").Append('[');
                switch (chooser.Next(4))
                {
                    case 0:
                        sb.Append("0,0,0,").Append(r.Next());
                        break;
                    case 1:
                        sb.Append("1,0,0,").Append(BitConverter.DoubleToUInt64Bits(r.NextDouble()));
                        break;
                    case 2:
                    {
                        int max = chooser.Next(3) == 0 ? chooser.Next() : Maxes[chooser.Next(Maxes.Length)];
                        sb.Append("2,").Append(max).Append(",0,").Append(r.Next(max));
                        break;
                    }
                    default:
                    {
                        var (min, max) = Ranges[chooser.Next(Ranges.Length)];
                        if (chooser.Next(3) == 0)
                        {
                            int a = chooser.Next(int.MinValue, int.MaxValue);
                            int b = chooser.Next(int.MinValue, int.MaxValue);
                            (min, max) = (Math.Min(a, b), Math.Max(a, b));
                        }
                        sb.Append("3,").Append(min).Append(',').Append(max).Append(',').Append(r.Next(min, max));
                        break;
                    }
                }
                sb.Append(']');
            }
            sb.Append("]}");
            w.WriteLine(sb.ToString());
            values += 6L * n;
        }
        Console.Error.WriteLine($"rng: {seeds.Count} seed records, {values} values -> {file}");
    }

    // ------------------------------------------------------------------ MapGenerator

    private const string CompetitionSpec = "51|6|0.0|0.5";

    // size|teleports|smoothness|openness, as in GameSettings.WorldMap "generate:<spec>".
    // (Smoothness values with smoothness * 0.99 >= 1 make Maze.AnalyzeCell loop forever.)
    private static readonly string[] OtherSpecs =
    [
        "51|11|1|1", "21|2|0.5|0.5", "21|6|0.1|0.1", "31|0|0.3|0.9", "51|25|0.99|0.0",
        "45|3|0.5|1.0", "65|6|0.2|0.5",
        // corner cases: tiny, even sizes (the engine rejects those, Map itself does not),
        // more teleports than border cells, negative teleports, openness outside [0, 1]
        // (including values whose (int) cast is out of range)
        "7|0|0.0|0.5", "9|1|0.5|0.5", "11|4|0.0|1.0", "13|5|0.7|0.3", "20|2|0.2|0.6",
        "22|7|0.0|0.5", "21|40|0.5|0.5", "21|-3|0.5|0.5", "31|4|0.5|2.5", "31|4|0.5|-1",
        "31|4|0.5|NaN", "31|4|0.5|1e300", "31|4|0.5|-1e300", "101|12|0.3|0.4",
    ];

    private static string GenerateMap(string spec, int seed)
    {
        // Same parsing as GameStateService.GenerateMap.
        var parts = spec.Split('|');
        int size = int.Parse(parts[0]);
        int teleports = int.Parse(parts[1]);
        double smoothness = double.Parse(parts[2]);
        double openness = double.Parse(parts[3]);
        return new Map(size, smoothness, openness, teleports, seed).ToString();
    }

    /// Map seeds as the engine produces them: the first Next() of Random(GameSettings.Seed).
    private static int EngineMapSeed(int gameSeed) => new Random(gameSeed).Next();

    private static List<int> MapSeeds(int count, int salt)
    {
        var seeds = new List<int> { 1, 2, 3, -1, int.MaxValue, int.MinValue, -12345, 2147483646 };
        var pick = new Random(salt);
        int gameSeed = 1;
        while (seeds.Count < count)
        {
            int s = seeds.Count % 3 == 0 ? pick.Next(int.MinValue, int.MaxValue) : EngineMapSeed(gameSeed++);
            if (s != 0 && !seeds.Contains(s))
                seeds.Add(s);
        }
        return seeds.Take(count).ToList();
    }

    private static ulong Fnv1a64(string s)
    {
        ulong h = 0xcbf29ce484222325UL;
        foreach (char c in s)
        {
            h ^= (byte)c;
            h *= 0x100000001b3UL;
        }
        return h;
    }

    private static string JsonString(string s) => "\"" + s.Replace("\\", "\\\\").Replace("\n", "\\n") + "\"";

    private static void WriteMaps(string fullFile, string hashFile, bool full)
    {
        // (spec, seeds written with the full map text, extra seeds written as hash only)
        var plan = new List<(string Spec, int FullCount, int HashCount)>
        {
            (CompetitionSpec, full ? 800 : 20, full ? 3000 : 600),
        };
        foreach (var spec in OtherSpecs)
            plan.Add((spec, full ? 150 : 2, full ? 300 : 40));

        using var wf = new StreamWriter(fullFile, false, new UTF8Encoding(false)) { NewLine = "\n" };
        using var wh = new StreamWriter(hashFile, false, new UTF8Encoding(false)) { NewLine = "\n" };
        int nFull = 0, nHash = 0, salt = 1000;
        foreach (var (spec, fullCount, hashCount) in plan)
        {
            var seeds = MapSeeds(fullCount + hashCount, salt++);
            var maps = new string[seeds.Count];
            Parallel.For(0, seeds.Count, i => maps[i] = GenerateMap(spec, seeds[i]));
            for (int i = 0; i < seeds.Count; i++)
            {
                if (maps[i].Contains('\r'))
                    throw new InvalidOperationException("unexpected CR in map");
                if (i < fullCount)
                {
                    wf.WriteLine($"{{\"seed\":{seeds[i]},\"spec\":\"{spec}\",\"map\":{JsonString(maps[i])}}}");
                    nFull++;
                }
                else
                {
                    wh.WriteLine(
                        $"{{\"seed\":{seeds[i]},\"spec\":\"{spec}\",\"len\":{maps[i].Length},\"fnv1a64\":\"{Fnv1a64(maps[i]):x16}\"}}"
                    );
                    nHash++;
                }
            }
        }
        Console.Error.WriteLine($"maps: {nFull} full -> {fullFile}, {nHash} hashed -> {hashFile}");
    }

    // ------------------------------------------------------------------ AStar

    private static void WriteAStar(string file, bool full)
    {
        var maps = BuildAStarMaps(full);
        using var w = new StreamWriter(file, false, new UTF8Encoding(false)) { NewLine = "\n" };
        long total = 0, found = 0;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        for (int m = 0; m < maps.Count; m++)
        {
            var (name, map, perMapSmall, perMapFull) = maps[m];
            var rows = map.Split('\n');
            int height = rows.Length, width = rows[0].Length;
            if (width != height)
                throw new InvalidOperationException("World swaps Width/Height; only square maps are meaningful");

            // The real World, built the way GameStateService builds it.
            var world = new World(map, 4, 10, new NoAnimals());
            var queries = BuildQueries(rows, full ? perMapFull : perMapSmall, new Random(9000 + m));
            var results = new string?[queries.Count];
            Parallel.For(
                0,
                queries.Count,
                i =>
                {
                    var (sx, sy, ex, ey) = queries[i];
                    var path = AStar.PerformAStarSearch(world, new GridCoords(sx, sy), new GridCoords(ex, ey));
                    results[i] = path == null ? null : EncodePath(path.Nodes.Select(n => (n.X, n.Y)).ToList(), queries[i]);
                }
            );

            var sb = new StringBuilder();
            sb.Append("{\"name\":\"").Append(name).Append("\",\"w\":").Append(width).Append(",\"h\":").Append(height);
            sb.Append(",\"map\":").Append(JsonString(map)).Append(",\"queries\":[");
            for (int i = 0; i < queries.Count; i++)
            {
                var (sx, sy, ex, ey) = queries[i];
                sb.Append(i == 0 ? "" : ",").Append('[').Append(sx).Append(',').Append(sy).Append(',').Append(ex)
                    .Append(',').Append(ey).Append(',');
                sb.Append(results[i] == null ? "null" : "\"" + results[i] + "\"").Append(']');
                if (results[i] != null)
                    found++;
            }
            sb.Append("]}");
            w.WriteLine(sb.ToString());
            total += queries.Count;
            Console.Error.WriteLine($"astar: [{m + 1}/{maps.Count}] {name} {queries.Count} queries ({clock.Elapsed.TotalSeconds:F1}s)");
        }
        Console.Error.WriteLine($"astar: {maps.Count} maps, {total} queries ({found} with a path) -> {file}");
    }

    /// A path as moves from the start node: L = x-1, R = x+1, U = y-1, D = y+1.
    /// "" is the one-node path (start == end). Throws if the path is not start..end in unit steps,
    /// so the encoding is lossless.
    private static string EncodePath(List<(int X, int Y)> nodes, (int Sx, int Sy, int Ex, int Ey) q)
    {
        if (nodes.Count == 0 || nodes[0] != (q.Sx, q.Sy) || nodes[^1] != (q.Ex, q.Ey))
            throw new InvalidOperationException("path does not run from start to end");
        var sb = new StringBuilder(nodes.Count);
        for (int i = 1; i < nodes.Count; i++)
        {
            int dx = nodes[i].X - nodes[i - 1].X, dy = nodes[i].Y - nodes[i - 1].Y;
            sb.Append((dx, dy) switch
            {
                (-1, 0) => 'L',
                (1, 0) => 'R',
                (0, -1) => 'U',
                (0, 1) => 'D',
                _ => throw new InvalidOperationException("path step is not a unit move"),
            });
        }
        return sb.ToString();
    }

    private static bool IsWalkableChar(char c) => c != '1' && c != '4';

    private static List<(int, int, int, int)> BuildQueries(string[] rows, int count, Random r)
    {
        int h = rows.Length, w = rows[0].Length;
        var walk = new List<(int X, int Y)>();
        var blocked = new List<(int X, int Y)>();
        (int X, int Y) keeper = (0, 0);
        for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            (IsWalkableChar(rows[y][x]) ? walk : blocked).Add((x, y));
            if (rows[y][x] == '3')
                keeper = (x, y);
        }

        (int X, int Y) Walk() => walk[r.Next(walk.Count)];
        (int X, int Y) Blocked() => blocked.Count > 0 ? blocked[r.Next(blocked.Count)] : Walk();
        (int X, int Y) Any() => (r.Next(w), r.Next(h));
        (int X, int Y) Outside() =>
            r.Next(6) switch
            {
                0 => (-1, r.Next(h)),
                1 => (w, r.Next(h)),
                2 => (r.Next(w), -1),
                3 => (r.Next(w), h),
                4 => (-1 - r.Next(4), -1 - r.Next(4)),
                _ => (w + r.Next(4), r.Next(h)),
            };

        var queries = new List<(int, int, int, int)>(count);
        for (int i = 0; i < count; i++)
        {
            int k = r.Next(100);
            (int X, int Y) s, e;
            if (k < 78)
            {
                s = Walk();
                e = Walk();
            }
            else if (k < 82)
            {
                s = e = Walk(); // start == end
            }
            else if (k < 86)
            {
                s = Walk();
                e = Blocked(); // end is a wall or an animal spawn
            }
            else if (k < 88)
            {
                s = Walk();
                e = Outside(); // end out of bounds
            }
            else if (k < 91)
            {
                s = Blocked(); // start not walkable
                e = Walk();
            }
            else if (k < 93)
            {
                s = Outside(); // start out of bounds
                e = Walk();
            }
            else if (k < 95)
            {
                s = Any();
                e = Any();
            }
            else
            {
                s = keeper; // what the engine does: from the zookeeper spawn to an animal
                e = Walk();
            }
            queries.Add((s.X, s.Y, e.X, e.Y));
        }
        return queries;
    }

    private static List<(string Name, string Map, int PerMapSmall, int PerMapFull)> BuildAStarMaps(bool full)
    {
        var maps = new List<(string, string, int, int)>();

        // Competition maps with engine-style seeds.
        int competition = full ? 30 : 22;
        for (int g = 1; g <= competition; g++)
        {
            int seed = EngineMapSeed(1000 + g);
            maps.Add(($"gen:{CompetitionSpec}:{seed}", GenerateMap(CompetitionSpec, seed), 150, 3000));
        }

        // Smaller / differently shaped generated maps.
        string[] specs =
        [
            "21|2|0.5|0.5", "21|6|0.1|0.1", "31|0|0.3|0.9", "11|4|0.0|1.0", "45|3|0.5|1.0",
            "51|11|1|1", "51|25|0.99|0.0", "65|6|0.2|0.5", "9|1|0.5|0.5", "13|5|0.7|0.3",
        ];
        // (Size 7 is not usable here: Map overwrites its own animal spawn, so World rejects it.)
        foreach (var spec in specs)
            for (int k = 0; k < (full ? 3 : 2); k++)
            {
                int seed = EngineMapSeed(2000 + maps.Count);
                maps.Add(($"gen:{spec}:{seed}", GenerateMap(spec, seed), 100, 2500));
            }

        // Hand-made, tie-heavy maps.
        var r = new Random(31337);
        foreach (int n in new[] { 9, 15, 25, 31 })
            maps.Add(($"open:{n}", Handmade(n, r, (x, y) => '2'), 110, n > 20 ? 1500 : 2500));
        foreach (int n in new[] { 15, 25 })
            maps.Add(($"bordered:{n}", Handmade(n, r, (x, y) => x == 0 || y == 0 || x == n - 1 || y == n - 1 ? '1' : '2'), 110, 2000));
        foreach (int n in new[] { 15, 21, 31 })
            maps.Add(($"pillars:{n}", Handmade(n, r, (x, y) => x % 2 == 0 && y % 2 == 0 ? '1' : '2'), 110, 2500));
        foreach (var (n, k) in new[] { (21, 3), (31, 4), (25, 2), (41, 5) })
            maps.Add(($"lattice:{n}/{k}", Handmade(n, r, (x, y) => x % k == 0 || y % k == 0 ? '0' : '1'), 110, 2500));
        // Rooms: walls every k cells with a few doorways.
        foreach (var (n, k) in new[] { (25, 6), (37, 9) })
        {
            var doors = new Random(n * 100 + k);
            maps.Add(($"rooms:{n}/{k}", Handmade(n, r, (x, y) =>
                (x % k == 0 || y % k == 0) && doors.Next(100) >= 25 ? '1' : '2'), 110, 2500));
        }
        // Random obstacles at several densities: many ties, dead ends and unreachable pockets.
        foreach (var (n, p) in new[]
                 {
                     (15, 10), (15, 25), (15, 40), (21, 15), (21, 30), (21, 45),
                     (31, 10), (31, 20), (31, 35), (51, 15), (51, 30), (51, 40),
                 })
        {
            var noise = new Random(n * 1000 + p);
            maps.Add(($"noise:{n}/{p}", Handmade(n, r, (x, y) => noise.Next(100) < p ? '1' : '2'), 130, 3000));
        }
        // Every traversable cell kind (0, 2, 3, 5, 6, 7, 8) mixed with walls.
        foreach (int n in new[] { 17, 33 })
        {
            var noise = new Random(n * 7919);
            maps.Add(($"contents:{n}", Handmade(n, r, (x, y) => "0256781112"[noise.Next(10)]), 130, 2500));
        }
        return maps;
    }

    /// An n x n map from a cell function (called row by row), with the four animal spawns and the
    /// zookeeper spawn World insists on dropped onto random cells.
    private static string Handmade(int n, Random r, Func<int, int, char> cell)
    {
        var grid = new char[n][];
        for (int y = 0; y < n; y++)
        {
            grid[y] = new char[n];
            for (int x = 0; x < n; x++)
                grid[y][x] = cell(x, y);
        }
        var used = new HashSet<(int, int)>();
        for (int i = 0; i < 5; i++)
        {
            (int X, int Y) p;
            do
            {
                p = (r.Next(n), r.Next(n));
            } while (!used.Add(p));
            grid[p.Y][p.X] = i < 4 ? '4' : '3';
        }
        return string.Join("\n", grid.Select(row => new string(row)));
    }
}
