using System.Globalization;
using Microsoft.Extensions.Configuration;
using Zooscape.Application.Config;

namespace Zsa0.Oracle;

/// <summary>Command line of <c>oracle game</c>.</summary>
internal sealed class GameOptions
{
    public int Seed { get; private set; }
    public string? Map { get; private set; }
    public int? MaxTicks { get; private set; }
    public string? SettingsPath { get; private set; }
    public Guid[]? Guids { get; private set; }
    public int TickMs { get; private set; } = 1;

    /// <summary>0 = off (the engine's own wall-clock behaviour); see <see cref="CountingRandom"/>.</summary>
    public int SearchCap { get; private set; }

    /// <summary>Diagnostic: leave the engine's own Random in place (no counting, no log).</summary>
    public bool RawRng { get; private set; }

    public const string Usage =
        "usage: oracle game --seed <int> [--map <WorldMap string>] [--max-ticks <int>]"
        + " [--settings <path to json>] [--guids g1,g2,g3,g4] [--tick-ms <int, default 1>]"
        + " [--search-cap <int>] [--raw-rng]";

    public static GameOptions Parse(string[] args)
    {
        var options = new GameOptions();
        var seedGiven = false;
        for (var i = 0; i < args.Length; i++)
        {
            var name = args[i];
            if (name == "--raw-rng")
            {
                options.RawRng = true;
                continue;
            }
            if (i + 1 >= args.Length)
                throw new OracleInputException($"game: option '{name}' needs a value\n{Usage}");
            var value = args[++i];
            switch (name)
            {
                case "--seed":
                    options.Seed = Int(name, value);
                    seedGiven = true;
                    break;
                case "--map":
                    options.Map = value;
                    break;
                case "--max-ticks":
                    options.MaxTicks = Int(name, value);
                    break;
                case "--settings":
                    options.SettingsPath = value;
                    break;
                case "--guids":
                    options.Guids = value
                        .Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                        .Select(text =>
                            Guid.TryParse(text, out var guid)
                                ? guid
                                : throw new OracleInputException($"game: '{text}' is not a GUID")
                        )
                        .ToArray();
                    if (options.Guids.Distinct().Count() != options.Guids.Length)
                        throw new OracleInputException("game: --guids must be distinct");
                    break;
                case "--tick-ms":
                    options.TickMs = Int(name, value);
                    // PeriodicTimer (used by WorkerService.GameLoop) rejects periods below 1 ms.
                    if (options.TickMs < 1)
                        throw new OracleInputException("game: --tick-ms must be >= 1");
                    break;
                case "--search-cap":
                    options.SearchCap = Int(name, value);
                    if (options.SearchCap < 0)
                        throw new OracleInputException("game: --search-cap must be >= 0");
                    break;
                default:
                    throw new OracleInputException($"game: unknown option '{name}'\n{Usage}");
            }
        }
        if (!seedGiven)
            throw new OracleInputException($"game: --seed is required\n{Usage}");
        if (options.RawRng && options.SearchCap > 0)
            throw new OracleInputException("game: --search-cap needs the counting Random; drop --raw-rng");
        return options;
    }

    private static int Int(string name, string value)
    {
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var result))
            throw new OracleInputException($"game: option '{name}' needs an integer, got '{value}'");
        return result;
    }
}

/// <summary>
/// Builds the effective <see cref="GameSettings"/> the way the engine host does: JSON
/// configuration providers layered in order, then the reflection ConfigurationBinder onto a
/// default-constructed GameSettings (what <c>services.Configure&lt;GameSettings&gt;(section)</c>
/// does). Going through the binder matters: it decides e.g. the enumeration order of
/// <c>PowerUps.Types</c> and which appsettings keys are silently ignored.
/// </summary>
internal static class EngineSettings
{
    /// <summary>Copy of EC2025/Zooscape/appsettings.json placed next to Oracle.dll by the build.</summary>
    public const string BaseSettingsFile = "engine.appsettings.json";

    private const string Section = "GameSettings";

    public static GameSettings Load(GameOptions options)
    {
        var basePath = Path.Combine(AppContext.BaseDirectory, BaseSettingsFile);
        if (!File.Exists(basePath))
            throw new FileNotFoundException(
                $"{BaseSettingsFile} is missing next to Oracle.dll; rebuild with dotnet/Oracle/build.sh",
                basePath
            );

        // 1. the engine's appsettings.json
        var builder = new ConfigurationBuilder().AddJsonFile(
            basePath,
            optional: false,
            reloadOnChange: false
        );

        // 2. optional overlay, shaped like the GameSettings section
        if (options.SettingsPath != null)
            builder.AddInMemoryCollection(ReadOverlay(options.SettingsPath));

        // 3. command line
        var overrides = new Dictionary<string, string?>
        {
            [$"{Section}:Seed"] = options.Seed.ToString(CultureInfo.InvariantCulture),
            [$"{Section}:TickDuration"] = options.TickMs.ToString(CultureInfo.InvariantCulture),
        };
        if (options.Map != null)
            overrides[$"{Section}:WorldMap"] = options.Map;
        if (options.MaxTicks != null)
            overrides[$"{Section}:MaxTicks"] = options.MaxTicks.Value.ToString(CultureInfo.InvariantCulture);
        builder.AddInMemoryCollection(overrides);

        var settings = new GameSettings();
        try
        {
            builder.Build().GetSection(Section).Bind(settings);
        }
        catch (InvalidOperationException e)
        {
            throw new OracleInputException($"game: settings cannot be bound to GameSettings: {e.Message}");
        }
        return settings;
    }

    private static IEnumerable<KeyValuePair<string, string?>> ReadOverlay(string path)
    {
        if (!File.Exists(path))
            throw new OracleInputException($"game: --settings file not found: {path}");

        IConfigurationRoot overlay;
        try
        {
            using var stream = File.OpenRead(path);
            overlay = new ConfigurationBuilder().AddJsonStream(stream).Build();
        }
        catch (Exception e) when (e is FormatException or InvalidDataException or System.Text.Json.JsonException)
        {
            throw new OracleInputException($"game: --settings file is not valid JSON configuration: {e.Message}");
        }

        // The overlay has the shape of the GameSettings section; a whole-appsettings shaped file
        // (with a top-level "GameSettings" object) is accepted too.
        var wrapped = overlay.GetSection(Section);
        IConfiguration root = wrapped.GetChildren().Any() ? wrapped : overlay;

        return root.AsEnumerable(makePathsRelative: true)
            .Where(pair => pair.Value != null)
            .Select(pair => new KeyValuePair<string, string?>($"{Section}:{pair.Key}", pair.Value))
            .ToList();
    }
}
