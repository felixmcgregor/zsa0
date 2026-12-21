using System.Globalization;
using System.Text.Json;

namespace SignalRShim;

/// <summary>One parsed stdout line of the child.</summary>
internal readonly record struct ProtocolLine(string Type, string? Name, int? Tick, int? Action, double? Ms)
{
    private static readonly string[] ActionNames = ["", "Up", "Down", "Left", "Right", "UseItem"];

    public static bool TryParse(string line, out ProtocolLine parsed)
    {
        parsed = default;
        try
        {
            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return false;
            string? type = Wire.String(root, "type");
            if (type == null)
                return false;
            parsed = new ProtocolLine(
                type,
                Wire.String(root, "name"),
                Wire.Int(root, "tick"),
                Wire.TryGet(root, "action", out var action) ? Wire.Enum(action, ActionNames) : null,
                Wire.Double(root, "ms")
            );
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }
}

/// <summary>
/// Tolerant readers for the hub's JSON: property names are matched case-insensitively (the
/// SignalR JSON protocol sends camelCase, the engine's own logs PascalCase) and enums may arrive
/// as numbers (what the engine sends) or as names.
/// </summary>
internal static class Wire
{
    public static bool TryGet(JsonElement obj, string camelName, out JsonElement value)
    {
        value = default;
        if (obj.ValueKind != JsonValueKind.Object)
            return false;
        if (obj.TryGetProperty(camelName, out value))
            return true;
        foreach (var property in obj.EnumerateObject())
        {
            if (string.Equals(property.Name, camelName, StringComparison.OrdinalIgnoreCase))
            {
                value = property.Value;
                return true;
            }
        }
        return false;
    }

    public static int? Int(JsonElement obj, string name) =>
        TryGet(obj, name, out var v) ? Enum(v, null) : null;

    public static long? Long(JsonElement obj, string name)
    {
        if (!TryGet(obj, name, out var v) || v.ValueKind != JsonValueKind.Number)
            return null;
        return v.TryGetInt64(out long l) ? l : (long)v.GetDouble();
    }

    public static double? Double(JsonElement obj, string name) =>
        TryGet(obj, name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;

    public static string? String(JsonElement obj, string name) =>
        TryGet(obj, name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    public static bool? Bool(JsonElement obj, string name)
    {
        if (!TryGet(obj, name, out var v))
            return null;
        return v.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => null,
        };
    }

    /// <summary>An integer, or an enum given by number, numeric string or name.</summary>
    public static int? Enum(JsonElement value, string[]? names)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Number:
                return value.TryGetInt32(out int i) ? i : (int)value.GetDouble();
            case JsonValueKind.String:
                string text = value.GetString()!;
                if (int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n))
                    return n;
                if (names != null)
                {
                    for (int k = 0; k < names.Length; k++)
                    {
                        if (
                            names[k].Length > 0
                            && string.Equals(names[k], text, StringComparison.OrdinalIgnoreCase)
                        )
                            return k;
                    }
                }
                return null;
            default:
                return null;
        }
    }
}
