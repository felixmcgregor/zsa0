using System.Diagnostics;
using System.Text;

namespace Zsa0.Oracle;

/// <summary>
/// Stand-in for the private <c>Random</c> of <c>GlobalSeededRandomizer</c>: every call is
/// forwarded to a plain <c>new Random(seed)</c> (the same object the engine would have created),
/// so the stream is unchanged, and each call is counted and logged run-length encoded.
/// </summary>
internal sealed class CountingRandom : Random
{
    // GlobalSeededRandomizer.GetRandomElement(source, predicate, timeout) is always called with 10.
    private const double SearchTimeoutMs = 10.0;

    private readonly Random _inner;
    private readonly int _searchCap;

    private readonly StringBuilder _log = new();
    private char _runKind; // '\0' = no open run
    private int _runMin;
    private int _runMax;
    private long _runLength;

    /// <summary>Total number of calls since construction.</summary>
    public long Calls { get; private set; }

    /// <param name="seed">Seed of the wrapped <c>System.Random</c>.</param>
    /// <param name="searchCap">
    /// 0 = off. Otherwise the n-th consecutive identical <c>Next(0, max)</c> call stalls until the
    /// engine's 10 ms spawn-search timeout has certainly expired, which makes a failing search
    /// stop after exactly n draws instead of after a wall-clock dependent number.
    /// </param>
    public CountingRandom(int seed, int searchCap = 0)
        : base(0) // base state is never used: every member is overridden
    {
        _inner = new Random(seed);
        _searchCap = searchCap;
    }

    public override int Next()
    {
        Record('n', 0, 0);
        return _inner.Next();
    }

    public override int Next(int maxValue)
    {
        Record('m', 0, maxValue);
        return _inner.Next(maxValue);
    }

    public override int Next(int minValue, int maxValue)
    {
        Record(minValue == 0 ? 'r' : 'R', minValue, maxValue);
        var value = _inner.Next(minValue, maxValue);
        if (_searchCap > 0 && _runKind == 'r' && _runLength == _searchCap)
            StallPastSearchTimeout();
        return value;
    }

    public override double NextDouble()
    {
        Record('d', 0, 0);
        return _inner.NextDouble();
    }

    // The engine never uses these; fail loudly rather than hand out uncounted numbers.
    public override long NextInt64() => throw Unexpected();

    public override long NextInt64(long maxValue) => throw Unexpected();

    public override long NextInt64(long minValue, long maxValue) => throw Unexpected();

    public override float NextSingle() => throw Unexpected();

    public override void NextBytes(byte[] buffer) => throw Unexpected();

    public override void NextBytes(Span<byte> buffer) => throw Unexpected();

    protected override double Sample() => throw Unexpected();

    private static NotSupportedException Unexpected() =>
        new("The oracle's counting Random only supports Next(), Next(int), Next(int,int), NextDouble().");

    /// <summary>Returns the log of the calls since the previous TakeLog() and starts a new one.</summary>
    public string TakeLog()
    {
        CloseRun();
        var text = _log.ToString();
        _log.Clear();
        return text;
    }

    private void Record(char kind, int min, int max)
    {
        Calls++;
        if (kind == _runKind && min == _runMin && max == _runMax)
        {
            _runLength++;
            return;
        }
        CloseRun();
        _runKind = kind;
        _runMin = min;
        _runMax = max;
        _runLength = 1;
    }

    private void CloseRun()
    {
        if (_runKind == '\0')
            return;
        if (_log.Length > 0)
            _log.Append(' ');
        switch (_runKind)
        {
            case 'n':
            case 'd':
                _log.Append(_runKind);
                break;
            case 'r':
            case 'm':
                _log.Append(_runKind).Append(_runMax);
                break;
            default: // 'R': Next(min, max) with min != 0, never issued by the engine
                _log.Append('R').Append(_runMin).Append(':').Append(_runMax);
                break;
        }
        if (_runLength > 1)
            _log.Append('*').Append(_runLength);
        _runKind = '\0';
        _runLength = 0;
    }

    private static void StallPastSearchTimeout()
    {
        // The engine's stopwatch started before this call, so once this much time has passed here
        // its "ElapsedMilliseconds < 10" check is false.
        var stopwatch = Stopwatch.StartNew();
        Thread.Sleep((int)SearchTimeoutMs);
        while (stopwatch.Elapsed.TotalMilliseconds < SearchTimeoutMs + 0.5)
            Thread.SpinWait(64);
    }
}
