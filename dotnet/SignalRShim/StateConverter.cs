using System.Buffers;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace SignalRShim;

/// <summary>GameState SignalR payload -> the "state" line of docs/BOT_PROTOCOL.md.</summary>
internal static class StateConverter
{
    internal static readonly string[] CellNames =
    [
        "Empty",
        "Wall",
        "Pellet",
        "ZookeeperSpawn",
        "AnimalSpawn",
        "PowerPellet",
        "ChameleonCloak",
        "Scavenger",
        "BigMooseJuice",
    ];

    private static readonly string[] PowerUpNames =
    [
        "PowerPellet",
        "ChameleonCloak",
        "Scavenger",
        "BigMooseJuice",
    ];

    private static readonly JsonWriterOptions WriterOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        SkipValidation = true,
    };

    public static void Write(JsonElement state, IBufferWriter<byte> output)
    {
        using var w = new Utf8JsonWriter(output, WriterOptions);
        w.WriteStartObject();
        w.WriteString("type", "state");
        w.WriteNumber("tick", Wire.Int(state, "tick") ?? 0);
        WriteCells(w, state);

        w.WriteStartArray("animals");
        if (Wire.TryGet(state, "animals", out var animals) && animals.ValueKind == JsonValueKind.Array)
        {
            foreach (var a in animals.EnumerateArray())
                WriteAnimal(w, a);
        }
        w.WriteEndArray();

        w.WriteStartArray("zookeepers");
        if (
            Wire.TryGet(state, "zookeepers", out var keepers)
            && keepers.ValueKind == JsonValueKind.Array
        )
        {
            foreach (var z in keepers.EnumerateArray())
            {
                w.WriteStartObject();
                w.WriteString("id", Wire.String(z, "id"));
                w.WriteString("nickname", Wire.String(z, "nickname"));
                w.WriteNumber("x", Wire.Int(z, "x") ?? 0);
                w.WriteNumber("y", Wire.Int(z, "y") ?? 0);
                w.WriteNumber("spawn_x", Wire.Int(z, "spawnX") ?? 0);
                w.WriteNumber("spawn_y", Wire.Int(z, "spawnY") ?? 0);
                w.WriteEndObject();
            }
        }
        w.WriteEndArray();
        w.WriteEndObject();
    }

    /// <summary>
    /// The payload's flat cell list ({x, y, content}, x outer / y inner) as rows: cells[y] is a
    /// string whose character x is the CellContents digit of (x, y).
    /// </summary>
    private static void WriteCells(Utf8JsonWriter w, JsonElement state)
    {
        w.WriteStartArray("cells");
        if (Wire.TryGet(state, "cells", out var cells) && cells.ValueKind == JsonValueKind.Array)
        {
            int count = cells.GetArrayLength();
            int[] triples = ArrayPool<int>.Shared.Rent(Math.Max(1, count * 3));
            try
            {
                int n = 0;
                int maxX = -1;
                int maxY = -1;
                foreach (var cell in cells.EnumerateArray())
                {
                    int? x = Wire.Int(cell, "x");
                    int? y = Wire.Int(cell, "y");
                    if (x is not >= 0 || y is not >= 0)
                        continue;
                    int content = Wire.TryGet(cell, "content", out var c)
                        ? Wire.Enum(c, CellNames) ?? 0
                        : 0;
                    triples[n++] = x.Value;
                    triples[n++] = y.Value;
                    triples[n++] = content;
                    maxX = Math.Max(maxX, x.Value);
                    maxY = Math.Max(maxY, y.Value);
                }

                int width = maxX + 1;
                int height = maxY + 1;
                if (width > 0 && height > 0)
                {
                    byte[] grid = ArrayPool<byte>.Shared.Rent(width * height);
                    try
                    {
                        grid.AsSpan(0, width * height).Fill((byte)'0');
                        for (int k = 0; k < n; k += 3)
                        {
                            int content = triples[k + 2];
                            grid[triples[k + 1] * width + triples[k]] =
                                content is >= 0 and <= 9 ? (byte)('0' + content) : (byte)'?';
                        }
                        for (int y = 0; y < height; y++)
                            w.WriteStringValue(grid.AsSpan(y * width, width));
                    }
                    finally
                    {
                        ArrayPool<byte>.Shared.Return(grid);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(triples);
            }
        }
        w.WriteEndArray();
    }

    private static void WriteAnimal(Utf8JsonWriter w, JsonElement a)
    {
        w.WriteStartObject();
        w.WriteString("id", Wire.String(a, "id"));
        w.WriteString("nickname", Wire.String(a, "nickname"));
        w.WriteNumber("x", Wire.Int(a, "x") ?? 0);
        w.WriteNumber("y", Wire.Int(a, "y") ?? 0);
        w.WriteNumber("spawn_x", Wire.Int(a, "spawnX") ?? 0);
        w.WriteNumber("spawn_y", Wire.Int(a, "spawnY") ?? 0);
        w.WriteNumber("score", Wire.Long(a, "score") ?? 0);
        w.WriteNumber("captured", Wire.Int(a, "capturedCounter") ?? 0);
        w.WriteNumber("distance", Wire.Int(a, "distanceCovered") ?? 0);
        w.WriteBoolean("viable", Wire.Bool(a, "isViable") ?? false);

        // PowerUpType? HeldPowerUp: null or 0..3.
        int? held = Wire.TryGet(a, "heldPowerUp", out var h) ? Wire.Enum(h, PowerUpNames) : null;
        if (held is int heldType)
            w.WriteNumber("held", heldType);
        else
            w.WriteNull("held");

        // ActivePowerUp? { double Value, int TicksRemaining, PowerUpType Type }.
        if (Wire.TryGet(a, "activePowerUp", out var active) && active.ValueKind == JsonValueKind.Object)
        {
            w.WriteStartObject("active");
            w.WriteNumber(
                "type",
                Wire.TryGet(active, "type", out var t) ? Wire.Enum(t, PowerUpNames) ?? 0 : 0
            );
            w.WriteNumber("ticks", Wire.Int(active, "ticksRemaining") ?? 0);
            w.WriteNumber("value", Wire.Double(active, "value") ?? 0);
            w.WriteEndObject();
        }
        else
        {
            w.WriteNull("active");
        }
        w.WriteEndObject();
    }
}
