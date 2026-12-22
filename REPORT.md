# Could MCTS have beaten sisterbottina?

*Report, 22 December 2026. Evidence, caveats and data paths for every number are in
[RESULTS.md](RESULTS.md).*

## The short answer

**Yes.** On the real, unmodified Zooscape engine, a Monte Carlo tree search (MCTS) bot won **13 of 16**
games against three copies of sisterbottina, the heuristic bot submitted to the Entelect Challenge
2025. It finished 136k points per game ahead of their average (95 % confidence interval +85k to
+188k). Beam search, a related method without a tree, won 14 of 16 and was 188k ahead (+108k to
+268k).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/margin-dark.png">
  <img alt="Points per game ahead of the average of three sisterbottinas, with 95% confidence intervals. Real engine, 16 games each: beam search +188k (108k to 268k), macro MCTS +136k (85k to 188k). Exact simulator, 64 games each: beam search +171k (142k to 199k), macro MCTS +84k (63k to 105k), UCT +43k (20k to 66k)." src="images/margin-light.png">
</picture>

This says the search bots beat sisterbottina. It doesn't say how they would have placed in the
competition, because the other finalists' bots weren't available to play against.

## 1. An exact simulator

Search needs to try out thousands of futures per move, so everything rests on having a fast copy of
the game that behaves exactly like the original.

- The engine was ported from C# to Rust and run side by side with the original. After every tick, the
  full internal state was compared: **2,655 games, 2.7 million ticks, no mismatches.**
- It takes about 1.3 microseconds per tick, roughly 155,000 times faster than real time.
- One thing can't be copied exactly. When placing power-ups, the original gives up after 10
  milliseconds of real time, so its behaviour depends on the computer. The simulator uses a fixed
  number of attempts instead.

sisterbottina was ported too. With its random tie-breaks fixed, the port made the same choice in all
151,523 decisions tested. In tournament games, the port and the original gave nearly the same margins.

## 2. The bots

All bots see only what the real engine sends them, and plan for at most 150 ms of the 200 ms tick.

| Bot | How it decides |
|---|---|
| **sisterbottina** | Hand-tuned Dijkstra/A* rules, the submitted bot |
| **UCT** | Classic MCTS, one move at a time |
| **Macro MCTS** | MCTS over whole plans: follow a trail, fetch a power-up, head for a rich area, use an item, flee |
| **Beam search** | Keeps the most promising move sequences, 40 ticks deep, with a model of where power-ups will appear |

[docs/BOTS.md](docs/BOTS.md) explains each one in more detail.

## 3. Results

**One bot against three sisterbottinas.** An evenly matched bot would win a quarter of its games.

| | Real engine: wins | Real engine: points ahead | Simulator: wins | Simulator: points ahead |
|---|---|---|---|---|
| Beam search | 14 of 16 | +188k [+108k, +268k] | 57 of 64 | +171k [+142k, +199k] |
| Macro MCTS | 13 of 16 | +136k [+85k, +188k] | 37 of 64 | +84k [+63k, +105k] |
| UCT (original) | not run | not run | 27 of 64 | +43k [+20k, +66k] |

**All four in the same game, on the real engine.** Two leagues of 16 games on the same maps. The
second used an improved UCT (section 5).

| | First league: wins | First: average place | Second league: wins | Second: average place | Second: points ahead of sisterbottina |
|---|---|---|---|---|---|
| Beam search | 13 | 1.31 | 8 | 1.62 | +166k [+118k, +213k] |
| UCT | 0 | 2.94 | 6 | 2.38 | +99k [+45k, +154k] |
| Macro MCTS | 1 | 2.69 | 2 | 2.38 | +89k [+38k, +141k] |
| sisterbottina | 2 | 3.06 | 0 | 3.62 | — |

In the first league only beam was clearly ahead of sisterbottina. In the second, all three were.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/race-dark.png">
  <img alt="Points ahead of sisterbottina during the game, averaged over 16 four-way games on the real engine. All bots start level. At tick 2,000 beam search is ahead by 166k, the improved UCT by 99k and macro MCTS by 89k." src="images/race-light.png">
</picture>

The simulator, over 48 four-way games with the original UCT, gives the same order: beam, macro, UCT,
sisterbottina.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/places-dark.png">
  <img alt="Number of games in each place over 48 four-way games in the exact simulator, first to fourth. Beam search 29, 11, 6, 2. Macro MCTS 12, 15, 16, 5. UCT 6, 17, 13, 12. sisterbottina 1, 5, 13, 29." src="images/places-light.png">
</picture>

## 4. Why the search bots win

**Scavengers decide games.** This rare power-up scores every pellet in a large box around the animal
for five ticks, worth 50–85k points per use. In the first real-engine league, whenever one animal was
nearest as a Scavenger appeared, it took it 61 times out of 70.

- **Beam gets more of them.** It works out where the next power-up can appear and gets close early. In
  that league it took 40 % of all Scavengers, which made up 86k of its 122k lead over sisterbottina.
- **Macro MCTS gets more out of each one.** It carries a Scavenger to a dense area first: about 84k
  points per use in the simulator, against 61k for sisterbottina.
- **The search bots are rarely caught.** Each capture costs 10 % of the score. On the real engine they
  were caught 0 to 0.25 times per game on average, sisterbottina 0.5 to 0.7 times.

## 5. What improved the MCTS bots, and what didn't

Both MCTS bots were given beam's model of where power-ups appear. UCT also got a rule for keeping its
item slot free, and a fix for moves that arrived a tick late. Old and new versions then played the
same 48 fresh simulator maps.

| | Wins, old to new | Change in average place | |
|---|---|---|---|
| UCT | 15 to 26 of 48 | −0.52 [−0.93, −0.11] | **Better** |
| Macro MCTS | 31 to 33 of 48 | −0.10 [−0.41, +0.20] | No measurable change |

UCT's changes were tested together, so it isn't known which one helped most. Copying beam's model did
not close the gap for macro, so **what keeps beam ahead of macro is still an open question.**

## 6. AlphaZero: built, not yet trained

The next step is a bot that learns by playing itself, with a neural network guiding the search. The
whole pipeline works, passed two adversarial reviews and has a GPU version. **It isn't strong yet.**
The small test network only imitates a simple greedy bot, and came last in all 20 simulator games
against three sisterbottinas. The full training run is estimated at 26–40 hours on the development
laptop. The GPU version has not yet run on a GPU.

## 7. How sure is this?

**Solid:** beam and macro MCTS beat sisterbottina. The real engine and the simulator agree, and the
confidence intervals are well clear of zero.

**Less certain:**
- Each real-engine result rests on 16 games, so the exact margins are rough.
- The improved UCT has real-engine results only from the four-way league, not against three
  sisterbottinas.
- The real-engine games ran on a shared laptop. In the two 1-against-3 batches, about 1.1 % of
  sisterbottina's moves were applied a tick late. In the games where that stayed under 1 %, the
  margins were about the same.
- The bots were developed against sisterbottina, though their models of other players are generic.

## 8. Next steps

1. Run the AlphaZero training ([docs/GPU.md](docs/GPU.md)), then add the trained bot to the league.
2. Play the improved UCT against three sisterbottinas on the real engine.
3. Find out what beam does better than macro MCTS.
