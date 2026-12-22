// Added to a *copy* of sisterbottina's sources by zsbot_sister/oracle/build.sh (the original in
// EC2025_submit is never touched). It replaces the bot's two sources of nondeterminism with
// reproducible ones that the Rust port mirrors in its `det=1` mode:
//   * SortedSet tie-breaks `a.GetHashCode()` -> `DetTie.Key(a.path)`: FNV-1a 64 over the path's
//     (y, x) cells, compared as a signed long;
//   * `new Random()` -> `DetTie.Rng`: one System.Random seeded from ZS_DET_SEED (default 12345).
using System;
using System.Collections.Generic;

namespace NETCoreBot.Services
{
    public static class DetTie
    {
        public static readonly Random Rng = new Random(
            int.Parse(Environment.GetEnvironmentVariable("ZS_DET_SEED") ?? "12345")
        );

        public static long Key(List<(int y, int x)> path)
        {
            unchecked
            {
                ulong h = 14695981039346656037UL;
                foreach (var p in path)
                {
                    h = (h ^ (ulong)(uint)p.y) * 1099511628211UL;
                    h = (h ^ (ulong)(uint)p.x) * 1099511628211UL;
                }
                return (long)h;
            }
        }
    }
}
