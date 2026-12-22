using System.Buffers;
using System.Globalization;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Zsa0.Oracle;

/// <summary>Raised for bad arguments / bad protocol input: reported on stderr, exit code 2.</summary>
internal sealed class OracleInputException(string message) : Exception(message);

/// <summary>
/// The one and only writer to stdout. Protocol lines are built in memory and written + flushed as
/// a whole, so a consumer never sees a partial line and nothing else can interleave.
/// </summary>
internal static class Out
{
    private static readonly Stream Stdout = new BufferedStream(
        Console.OpenStandardOutput(),
        1 << 16
    );

    private static readonly ArrayBufferWriter<byte> Buffer = new(1 << 16);

    // Relaxed escaping keeps the lines readable ('|', '*', '+' stay literal); output is still
    // plain JSON.
    private static readonly JsonWriterOptions WriterOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        Indented = false,
    };

    public static readonly JsonSerializerOptions SerializerOptions = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false,
        // Doubles bound from configuration strings can be NaN or infinite ("NaN", "Infinity",
        // "1e400"); print them as "NaN" / "Infinity" / "-Infinity" (like WriteDouble) instead
        // of failing to write the init line.
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    /// <summary>Writes one JSON value followed by '\n' and flushes.</summary>
    public static void JsonLine(Action<Utf8JsonWriter> write)
    {
        Buffer.Clear();
        using (var writer = new Utf8JsonWriter(Buffer, WriterOptions))
        {
            write(writer);
        }
        Stdout.Write(Buffer.WrittenSpan);
        Stdout.WriteByte((byte)'\n');
        Stdout.Flush();
    }

    /// <summary>
    /// Like <see cref="JsonLine"/> for very large values: the writer targets stdout directly and the
    /// callback may Flush() it as it goes.
    /// </summary>
    public static void JsonLineStreamed(Action<Utf8JsonWriter> write)
    {
        using (var writer = new Utf8JsonWriter(Stdout, WriterOptions))
        {
            write(writer);
        }
        Stdout.WriteByte((byte)'\n');
        Stdout.Flush();
    }

    public static void RawLine(string text)
    {
        Stdout.Write(System.Text.Encoding.UTF8.GetBytes(text));
        Stdout.WriteByte((byte)'\n');
        Stdout.Flush();
    }

    public static void Flush() => Stdout.Flush();

    /// <summary>
    /// Round-trippable double that always looks like a float ("1.0", "2.1", "3.2"), so readers
    /// that distinguish JSON integers from floats see the type the engine uses.
    /// </summary>
    public static void WriteDouble(Utf8JsonWriter writer, double value)
    {
        if (!double.IsFinite(value))
        {
            // Not representable as a JSON number (settings such as StdDev "NaN" lead here).
            writer.WriteStringValue(value.ToString("R", CultureInfo.InvariantCulture));
            return;
        }
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (text.IndexOfAny(['.', 'E', 'e']) < 0)
            text += ".0";
        writer.WriteRawValue(text, skipInputValidation: true);
    }
}
