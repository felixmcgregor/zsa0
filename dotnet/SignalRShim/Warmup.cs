using System.Buffers;
using System.Text.Json;
using Microsoft.AspNetCore.SignalR;
using Microsoft.AspNetCore.SignalR.Protocol;

namespace SignalRShim;

/// <summary>
/// Runs a synthetic 51x51 GameState through everything the shim does per tick that does not need
/// the hub or the child: parsing the hub message, converting it, parsing an action line and
/// serialising a BotCommand. Without it the first states of a game pay for JIT compilation (tens
/// of milliseconds), which at short tick durations is enough to miss a tick.
/// </summary>
internal static class Warmup
{
    private sealed class Binder : IInvocationBinder
    {
        private static readonly Type[] GameStateParameters = [typeof(JsonElement)];

        public Type GetReturnType(string invocationId) => typeof(object);

        public IReadOnlyList<Type> GetParameterTypes(string methodName) => GameStateParameters;

        public Type GetStreamItemType(string streamId) => typeof(object);
    }

    public static void Run(JsonHubProtocol protocol)
    {
        try
        {
            byte[] message = SyntheticGameStateMessage();
            var binder = new Binder();
            var scratch = new ArrayBufferWriter<byte>(16384);
            for (int i = 0; i < 40; i++)
            {
                var input = new ReadOnlySequence<byte>(message);
                if (
                    !protocol.TryParseMessage(ref input, binder, out HubMessage? parsed)
                    || parsed is not InvocationMessage { Arguments: [JsonElement state] }
                )
                    return;

                Wire.Int(state, "tick");
                if (Wire.TryGet(state, "timeStamp", out var stamp))
                    stamp.TryGetDateTime(out _);
                scratch.Clear();
                StateConverter.Write(state, scratch);
                ProtocolLine.TryParse("{\"type\":\"action\",\"tick\":1,\"action\":4,\"ms\":0.5}", out _);
                protocol.GetMessageBytes(
                    new InvocationMessage("BotCommand", [new BotCommand { Action = 1 }])
                );
            }
        }
        catch (Exception e)
        {
            // Only an optimisation: never let it stop a game.
            Console.Error.WriteLine($"shim: warm-up skipped: {e.Message}");
        }
    }

    /// <summary>A GameState invocation as the engine sends it (camelCase, enums as numbers).</summary>
    private static byte[] SyntheticGameStateMessage()
    {
        const int size = 51;
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream))
        {
            w.WriteStartObject();
            w.WriteNumber("type", 1);
            w.WriteString("target", "GameState");
            w.WriteStartArray("arguments");
            w.WriteStartObject();
            w.WriteString("timeStamp", DateTime.UtcNow);
            w.WriteNumber("tick", 1);
            w.WriteStartArray("cells");
            for (int x = 0; x < size; x++)
            {
                for (int y = 0; y < size; y++)
                {
                    w.WriteStartObject();
                    w.WriteNumber("x", x);
                    w.WriteNumber("y", y);
                    w.WriteNumber("content", (x * 7 + y * 3) % 9);
                    w.WriteEndObject();
                }
            }
            w.WriteEndArray();
            w.WriteStartArray("animals");
            for (int i = 0; i < 4; i++)
            {
                w.WriteStartObject();
                w.WriteString("id", Guid.NewGuid());
                w.WriteString("nickname", "warmup");
                w.WriteNumber("x", i);
                w.WriteNumber("y", i);
                w.WriteNumber("spawnX", i);
                w.WriteNumber("spawnY", i);
                w.WriteNumber("score", 1000 * i);
                w.WriteNumber("capturedCounter", i);
                w.WriteNumber("distanceCovered", i);
                w.WriteBoolean("isViable", i % 2 == 0);
                if (i % 2 == 0)
                {
                    w.WriteNull("heldPowerUp");
                    w.WriteNull("activePowerUp");
                }
                else
                {
                    w.WriteNumber("heldPowerUp", i);
                    w.WriteStartObject("activePowerUp");
                    w.WriteNumber("value", 3);
                    w.WriteNumber("ticksRemaining", 4);
                    w.WriteNumber("type", 3);
                    w.WriteEndObject();
                }
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteStartArray("zookeepers");
            w.WriteStartObject();
            w.WriteString("id", Guid.NewGuid());
            w.WriteString("nickname", "warmup");
            w.WriteNumber("x", 25);
            w.WriteNumber("y", 25);
            w.WriteNumber("spawnX", 25);
            w.WriteNumber("spawnY", 25);
            w.WriteEndObject();
            w.WriteEndArray();
            w.WriteEndObject();
            w.WriteEndArray();
            w.WriteEndObject();
        }
        stream.WriteByte(0x1e); // the JSON protocol's record separator
        return stream.ToArray();
    }
}
