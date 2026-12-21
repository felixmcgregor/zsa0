using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Zooscape.Application.Events;
using Zooscape.Application.Services;

namespace Zsa0.Oracle;

/// <summary>Stands in for the log-state dispatchers: swallows everything.</summary>
internal sealed class NullDispatcher : IEventDispatcher
{
    public Task Dispatch<TEvent>(TEvent gameEvent)
        where TEvent : class => Task.CompletedTask;
}

/// <summary>
/// Stands in for the SignalR dispatcher. The game loop awaits it with a GameStateEvent at the end
/// of every tick that did not end the game; that is where the oracle reports the tick and blocks
/// for the next commands, exactly where the real engine would broadcast the state to the bots.
/// </summary>
internal sealed class LockstepDispatcher(Action onTickCompleted) : IEventDispatcher
{
    public Task Dispatch<TEvent>(TEvent gameEvent)
        where TEvent : class
    {
        if (gameEvent is GameStateEvent)
            onTickCompleted();
        return Task.CompletedTask;
    }
}

/// <summary>
/// Stands in for the cloud dispatcher. WorkerService.GameOver() reports the final placements
/// through it (one UpdatePlayerEvent per animal, best first), which is the engine's ranking.
/// </summary>
internal sealed class PlacementRecorder : IEventDispatcher
{
    public List<Guid> Ranking { get; } = [];

    public Task Dispatch<TEvent>(TEvent gameEvent)
        where TEvent : class
    {
        if (gameEvent is UpdatePlayerEvent { Placement: not null } update)
            Ranking.Add(update.PlayerId);
        return Task.CompletedTask;
    }
}

internal sealed class NullApplicationLifetime : IHostApplicationLifetime
{
    public CancellationToken ApplicationStarted => CancellationToken.None;
    public CancellationToken ApplicationStopping => CancellationToken.None;
    public CancellationToken ApplicationStopped => CancellationToken.None;

    public void StopApplication() { }
}

/// <summary>
/// Silent logger for GameStateService. It prints nothing; it only notices the two log statements
/// the engine issues when a spawn-cell search gave up, which is the one direct signal of that
/// branch (for obstacles nothing else distinguishes a failed search from a successful one).
/// </summary>
internal sealed class SpawnFailureProbe : ILogger<GameStateService>
{
    private const string PowerUpFailedMessage = "Spawning power up failed.";
    private const string ObstacleFailedMessage = "Spawning obstacle failed.";

    public bool PowerUpSearchFailed { get; private set; }
    public bool ObstacleSearchFailed { get; private set; }

    public void Reset()
    {
        PowerUpSearchFailed = false;
        ObstacleSearchFailed = false;
    }

    public IDisposable? BeginScope<TState>(TState state)
        where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) => logLevel == LogLevel.Information;

    public void Log<TState>(
        LogLevel logLevel,
        EventId eventId,
        TState state,
        Exception? exception,
        Func<TState, Exception?, string> formatter
    )
    {
        if (logLevel != LogLevel.Information)
            return;
        // Both statements have no arguments, so the structured state is just the message template.
        if (
            state is not IReadOnlyList<KeyValuePair<string, object?>> { Count: 1 } values
            || values[0].Value is not string message
        )
        {
            return;
        }
        if (message == PowerUpFailedMessage)
            PowerUpSearchFailed = true;
        else if (message == ObstacleFailedMessage)
            ObstacleSearchFailed = true;
    }
}
