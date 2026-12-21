using System.Text.Encodings.Web;
using System.Text.Json;
using Microsoft.Extensions.Options;
using Zooscape.Application.Config;
using Zooscape.Application.Services;
using Zooscape.Domain.Algorithms.Pathfinding;
using Zooscape.Domain.Models;
using Zooscape.Domain.ValueObjects;

namespace Zsa0.Oracle;

/// <summary>
/// <c>oracle astar</c>: the engine's zookeeper pathfinder on a given map for a batch of queries.
/// </summary>
internal static class AStarMode
{
    public static int Run(string[] args)
    {
        if (args.Length != 0)
            throw new OracleInputException("usage: oracle astar   (request JSON on stdin)");

        string map;
        int[][] queries;
        using (var stdin = Console.OpenStandardInput())
        {
            JsonDocument request;
            try
            {
                request = JsonDocument.Parse(stdin);
            }
            catch (JsonException e)
            {
                throw new OracleInputException($"astar: request is not valid JSON: {e.Message}");
            }
            using (request)
            {
                (map, queries) = ParseRequest(request.RootElement);
            }
        }

        // Same constructor the engine uses (GameStateService builds its World exactly like this).
        // It insists on one zookeeper spawn and four animal spawns.
        World world;
        try
        {
            var settings = new GameSettings();
            world = new World(
                map,
                settings.NumberOfBots,
                settings.CommandQueueSize,
                new AnimalFactory(Options.Create(settings))
            );
        }
        catch (ArgumentException e)
        {
            throw new OracleInputException($"astar: the engine rejects this map: {e.Message}");
        }

        // The search is a pure static function of (cells, start, end) with search-local sets, so the
        // queries can run in parallel without changing any result.
        var results = new int[]?[queries.Length];
        Parallel.For(
            0,
            queries.Length,
            i =>
            {
                var q = queries[i];
                var path = AStar.PerformAStarSearch(
                    world,
                    new GridCoords(q[0], q[1]),
                    new GridCoords(q[2], q[3])
                );
                if (path == null)
                    return;
                var flat = new int[path.Nodes.Count * 2];
                for (var k = 0; k < path.Nodes.Count; k++)
                {
                    flat[2 * k] = path.Nodes[k].X;
                    flat[2 * k + 1] = path.Nodes[k].Y;
                }
                results[i] = flat;
            }
        );

        Out.JsonLineStreamed(w =>
        {
            w.WriteStartObject();
            w.WriteStartArray("results");
            for (var i = 0; i < results.Length; i++)
            {
                var flat = results[i];
                if (flat == null)
                {
                    w.WriteNullValue();
                }
                else
                {
                    w.WriteStartArray();
                    for (var k = 0; k < flat.Length; k += 2)
                    {
                        w.WriteStartArray();
                        w.WriteNumberValue(flat[k]);
                        w.WriteNumberValue(flat[k + 1]);
                        w.WriteEndArray();
                    }
                    w.WriteEndArray();
                }
                if (w.BytesPending > 1 << 20)
                    w.Flush();
            }
            w.WriteEndArray();
            w.WriteEndObject();
        });
        return 0;
    }

    private static (string Map, int[][] Queries) ParseRequest(JsonElement root)
    {
        if (
            root.ValueKind != JsonValueKind.Object
            || !root.TryGetProperty("map", out var mapElement)
            || mapElement.ValueKind != JsonValueKind.String
            || !root.TryGetProperty("queries", out var queriesElement)
            || queriesElement.ValueKind != JsonValueKind.Array
        )
        {
            throw new OracleInputException(
                "astar: expected {\"map\": \"<map string>\", \"queries\": [[sx, sy, ex, ey], ...]}"
            );
        }

        var queries = new int[queriesElement.GetArrayLength()][];
        var index = 0;
        foreach (var q in queriesElement.EnumerateArray())
        {
            if (q.ValueKind != JsonValueKind.Array || q.GetArrayLength() != 4)
                throw new OracleInputException($"astar: query {index} is not [sx, sy, ex, ey]");
            var values = new int[4];
            var k = 0;
            foreach (var v in q.EnumerateArray())
            {
                if (v.ValueKind != JsonValueKind.Number || !v.TryGetInt32(out values[k]))
                    throw new OracleInputException($"astar: query {index} is not [sx, sy, ex, ey]");
                k++;
            }
            queries[index++] = values;
        }
        return (mapElement.GetString()!, queries);
    }
}
