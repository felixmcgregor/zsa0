using System.Globalization;

namespace SignalRShim;

internal sealed class Options
{
    public const string Usage = """
        usage: dotnet SignalRShim.dll [options] -- <child command> [args...]

          --url URL               hub url (default: http://<RUNNER_IPV4 or localhost>:<port>/bothub)
          --port N                port used when --url is not given (default 5001)
          --nickname NAME         nickname to register with (default: env BOT_NICKNAME, else "shim")
          --token GUID            registration token = the animal's id
                                  (default: env Token, env REGISTRATION_TOKEN, else a fresh GUID)
          --tick-ms N             tick duration passed to the child in "init" (default 200)
          --child-log FILE        write the child's stderr to FILE instead of passing it through
          --stats-file FILE       also write the final statistics JSON line to FILE
          --ready-timeout-ms N    how long the child may take to answer "ready" (default 30000)
          --connect-timeout-ms N  how long to keep retrying the hub connection (default 30000)
          --end-grace-ms N        how long the child gets to exit after "end" (default 1000)
          --init-after-registered send "init" only once the hub confirmed the registration.
                                  Default is to initialise the child first and register afterwards,
                                  so the game cannot start while the child is still loading; the
                                  engine uses the token as the animal's id, and the shim checks that
                                  the id it gets back from the hub is the one the child was given.
          --no-queue-guard        send every answer of the child, even while the previous command
                                  has visibly not been applied yet (see CommandGate.cs)
          --trace-file FILE       write one JSON line per forwarded state (timings and what was
                                  done with the child's answer)
          --verbose               log every tick to stderr

        exit codes: 0 the hub closed the connection after at least one game state (game over, or
                    the engine stopped: the shim cannot tell these apart); 1 child died mid-game;
                    2 usage; 3 child not ready; 4 could not connect; 5 registration not confirmed;
                    6 connection closed before the first game state; 143 stopped by a signal
        """;

    public string Url = "";
    public string Nickname = "";
    public string Token = "";
    public int TickMs = 200;
    public string? ChildLog;
    public string? StatsFile;
    public int ReadyTimeoutMs = 30000;
    public int ConnectTimeoutMs = 30000;
    public int RegisterTimeoutMs = 15000;
    public int EndGraceMs = 1000;
    public bool NoQueueGuard;
    public string? TraceFile;
    public bool InitAfterRegistered;
    public bool Verbose;
    public bool Help;
    public List<string> Child = [];

    public static Options Parse(string[] args)
    {
        var o = new Options();
        string? url = null;
        string? host = null;
        int port = 5001;
        string? nickname = null;
        string? token = null;

        int i = 0;
        for (; i < args.Length; i++)
        {
            string a = args[i];
            if (a == "--")
            {
                i++;
                break;
            }

            string Value()
            {
                if (i + 1 >= args.Length)
                    throw new ArgumentException($"{a} needs a value");
                return args[++i];
            }

            int IntValue()
            {
                string v = Value();
                if (!int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n))
                    throw new ArgumentException($"{a}: '{v}' is not an integer");
                return n;
            }

            switch (a)
            {
                case "-h":
                case "--help":
                    o.Help = true;
                    return o;
                case "--url":
                    url = Value();
                    break;
                case "--host":
                    host = Value();
                    break;
                case "--port":
                    port = IntValue();
                    break;
                case "--nickname":
                    nickname = Value();
                    break;
                case "--token":
                    token = Value();
                    break;
                case "--tick-ms":
                    o.TickMs = IntValue();
                    break;
                case "--child-log":
                    o.ChildLog = Value();
                    break;
                case "--stats-file":
                    o.StatsFile = Value();
                    break;
                case "--ready-timeout-ms":
                    o.ReadyTimeoutMs = IntValue();
                    break;
                case "--connect-timeout-ms":
                    o.ConnectTimeoutMs = IntValue();
                    break;
                case "--register-timeout-ms":
                    o.RegisterTimeoutMs = IntValue();
                    break;
                case "--end-grace-ms":
                    o.EndGraceMs = IntValue();
                    break;
                case "--no-queue-guard":
                    o.NoQueueGuard = true;
                    break;
                case "--trace-file":
                    o.TraceFile = Value();
                    break;
                case "--init-after-registered":
                    o.InitAfterRegistered = true;
                    break;
                case "--verbose":
                    o.Verbose = true;
                    break;
                default:
                    throw new ArgumentException($"unknown option '{a}'");
            }
        }

        for (; i < args.Length; i++)
            o.Child.Add(args[i]);
        if (o.Child.Count == 0)
            throw new ArgumentException("no child command given (put it after `--`)");

        if (url == null)
        {
            // Same convention as the starter bots: RUNNER_IPV4 overrides the host.
            host ??= Environment.GetEnvironmentVariable("RUNNER_IPV4");
            if (string.IsNullOrWhiteSpace(host))
                host = "localhost";
            if (!host.StartsWith("http://") && !host.StartsWith("https://"))
                host = "http://" + host;
            url = $"{host}:{port}/bothub";
        }
        o.Url = url;

        nickname ??= Environment.GetEnvironmentVariable("BOT_NICKNAME");
        o.Nickname = string.IsNullOrWhiteSpace(nickname) ? "shim" : nickname;

        token ??= Environment.GetEnvironmentVariable("Token");
        token ??= Environment.GetEnvironmentVariable("REGISTRATION_TOKEN");
        if (string.IsNullOrWhiteSpace(token))
            token = Guid.NewGuid().ToString();
        if (!Guid.TryParse(token, out Guid parsed))
            throw new ArgumentException($"token '{token}' is not a GUID (the hub only accepts GUIDs)");
        o.Token = parsed.ToString();
        return o;
    }
}
