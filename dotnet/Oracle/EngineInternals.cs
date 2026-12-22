using System.Reflection;
using Zooscape.Application.Services;
using Zooscape.Domain.Interfaces;
using Zooscape.Domain.Models;
using Zooscape.Domain.Utilities;
using Zooscape.Domain.ValueObjects;

namespace Zsa0.Oracle;

/// <summary>
/// Reflection access to the engine's private state. The engine sources are not modified, so this
/// is the only way to observe (and, for the Random, to instrument) what is not public.
/// </summary>
internal static class EngineInternals
{
    private static readonly FieldInfo RandomField = Field(typeof(GlobalSeededRandomizer), "_random");

    private static readonly FieldInfo TicksUntilPowerUpField = Field(
        typeof(GameStateService),
        "_ticksUntilNextPowerUpSpawn"
    );
    private static readonly FieldInfo TicksUntilObstacleField = Field(
        typeof(GameStateService),
        "_ticksUntilNextObstacleSpawn"
    );
    private static readonly FieldInfo TicksUntilZookeeperField = Field(
        typeof(GameStateService),
        "_ticksUntilNextZookeeperSpawn"
    );
    private static readonly FieldInfo ObjectSpawnCellsField = Field(
        typeof(GameStateService),
        "_objectSpawnCells"
    );

    private static readonly FieldInfo CommandQueueField = Field(typeof(Animal), "_commandQueue");
    private static readonly FieldInfo ActionQueueField = Field(
        typeof(AnimalQueue<AnimalCommand>),
        "_actionQueue"
    );
    private static readonly FieldInfo LastCommandField = Field(
        typeof(AnimalQueue<AnimalCommand>),
        "_lastCommand"
    );

    // Helpers._timespans: the static store of Helpers.TrackExecutionTime, read at game over.
    private static readonly FieldInfo TimespansField =
        typeof(Helpers).GetField("_timespans", BindingFlags.Static | BindingFlags.NonPublic)
        ?? throw new MissingFieldException(typeof(Helpers).FullName, "_timespans");

    private static FieldInfo Field(Type type, string name) =>
        type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new MissingFieldException(type.FullName, name);

    /// <summary>
    /// Empties Helpers' static execution-time store, as in a fresh engine process. Needed after
    /// the oracle's own warm-up games: a tracked call that threw there (a spawn search on a map
    /// without spawn cells) leaves an empty list behind, and WorkerService.GameOver would then
    /// throw "Sequence contains no elements" in the real game.
    /// </summary>
    public static void ClearTrackedExecutionTimes() =>
        ((System.Collections.IDictionary)TimespansField.GetValue(null)!).Clear();

    public static Random GetRandom(GlobalSeededRandomizer randomizer) =>
        (Random)RandomField.GetValue(randomizer)!;

    public static void SetRandom(GlobalSeededRandomizer randomizer, Random random) =>
        RandomField.SetValue(randomizer, random);

    public static int TicksUntilPowerUp(GameStateService state) =>
        (int)TicksUntilPowerUpField.GetValue(state)!;

    public static int TicksUntilObstacle(GameStateService state) =>
        (int)TicksUntilObstacleField.GetValue(state)!;

    // The two setters are only ever used on the throwaway warm-up instance, never on the game.
    public static void SetTicksUntilPowerUp(GameStateService state, int ticks) =>
        TicksUntilPowerUpField.SetValue(state, ticks);

    public static void SetTicksUntilObstacle(GameStateService state, int ticks) =>
        TicksUntilObstacleField.SetValue(state, ticks);

    public static int TicksUntilZookeeper(GameStateService state) =>
        (int)TicksUntilZookeeperField.GetValue(state)!;

    public static List<GridCoords> ObjectSpawnCells(GameStateService state) =>
        (List<GridCoords>)ObjectSpawnCellsField.GetValue(state)!;

    /// <summary>The animal's private command queue wrapper (one fixed object per animal).</summary>
    public static AnimalQueue<AnimalCommand> CommandQueue(IAnimal animal) =>
        (AnimalQueue<AnimalCommand>)CommandQueueField.GetValue(animal)!;

    /// <summary>The pending commands, front first (one fixed object per queue wrapper).</summary>
    public static Queue<AnimalCommand> PendingCommands(AnimalQueue<AnimalCommand> queue) =>
        (Queue<AnimalCommand>)ActionQueueField.GetValue(queue)!;

    /// <summary>The command that is repeated while the queue is empty, if any.</summary>
    public static AnimalCommand? LastCommand(AnimalQueue<AnimalCommand> queue) =>
        (AnimalCommand?)LastCommandField.GetValue(queue);
}
