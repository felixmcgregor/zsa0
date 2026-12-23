# Could MCTS have beaten sisterbottina?

*Report, 23 December 2026. Evidence, caveats and data paths for every number are in
[RESULTS.md](RESULTS.md).*

## The short answer

**Yes.** On the real, unmodified Zooscape engine, a Monte Carlo tree search (MCTS) bot won **13 of 16**
games against three copies of sisterbottina, the heuristic bot submitted to the Entelect Challenge
2025. It finished 136k points per game ahead of their average (95 % confidence interval +85k to
+188k). Beam search, a related method without a tree, won 14 of 16 and was 188k ahead (+108k to
+268k).

**AlphaZero does it too.** After three hours of training on a laptop GPU, a bot that learned by playing itself
won **13 of 16** on the same maps and finished 131k points ahead (+76k to +187k).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/margin-dark.png">
  <img alt="Points per game ahead of the average of three sisterbottinas, with 95% confidence intervals. Real engine, 16 games each: beam search +188k (108k to 268k), AlphaZero +131k (76k to 187k), macro MCTS +136k (85k to 188k), improved UCT +60k (-5k to 126k). Exact simulator, 64 games each: beam search +171k (142k to 199k), AlphaZero +141k (115k to 167k), macro MCTS +84k (63k to 105k), UCT +43k (20k to 66k)." src="images/margin-light.png">
</picture>

This says the search bots beat sisterbottina. It doesn't say how they would have placed in the
competition, because the other finalists' bots weren't available to play against.

**Want to see how the bots think?** [docs/how-the-bots-think.html](docs/how-the-bots-think.html) is an illustrated
page about one real decision: what each bot looks at, what it thinks things are worth, and how AlphaZero's network
and search work. Download it and open it in a browser.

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

All bots see only what the real engine sends them, and the search bots plan for at most 150 ms of the 200 ms
tick.

| Bot | How it decides |
|---|---|
| **sisterbottina** | Hand-tuned Dijkstra/A* rules, the submitted bot |
| **UCT** | Classic MCTS, one move at a time |
| **Macro MCTS** | MCTS over whole plans: follow a trail, fetch a power-up, head for a rich area, use an item, flee |
| **Beam search** | Keeps the most promising move sequences, 40 ticks deep, with a model of where power-ups will appear |
| **AlphaZero** | MCTS guided by a neural network that learned by playing itself (section 6) |

[docs/BOTS.md](docs/BOTS.md) explains each one in more detail.

## 3. Results

**One bot against three sisterbottinas.** An evenly matched bot would win a quarter of its games.

| | Real engine: wins | Real engine: points ahead | Simulator: wins | Simulator: points ahead |
|---|---|---|---|---|
| Beam search | 14 of 16 | +188k [+108k, +268k] | 57 of 64 | +171k [+142k, +199k] |
| Macro MCTS | 13 of 16 | +136k [+85k, +188k] | 37 of 64 | +84k [+63k, +105k] |
| AlphaZero | 13 of 16 | +131k [+76k, +187k] | 45 of 64 | +141k [+115k, +167k] |
| UCT, improved (section 5) | 7 of 16 | +60k [−5k, +126k] | not run | not run |
| UCT, original | not run | not run | 27 of 64 | +43k [+20k, +66k] |

On the real engine every bot had the same 16 maps, but the intervals overlap widely. Those games show that
beam, macro and AlphaZero each beat sisterbottina, not which of them is best. UCT is ahead too, but not by a
significant margin. In the simulator, AlphaZero played other maps than the rest, with a fixed 300 tries per
move.

**Four bots in the same game, on the real engine.** Three leagues of 16 games on the same maps. The second
used an improved UCT (section 5), and in the third AlphaZero took macro MCTS's place. Each cell gives the wins
and the average place.

| | First league | Second league | Third league | Third: points ahead of sisterbottina |
|---|---|---|---|---|
| UCT | 0 wins, 2.94 | 6 wins, 2.38 | 7 wins, 2.06 | +97k [+44k, +150k] |
| Beam search | 13 wins, 1.31 | 8 wins, 1.62 | 5 wins, 2.19 | +86k [+38k, +135k] |
| AlphaZero | — | — | 4 wins, 2.19 | +56k [+33k, +80k] |
| Macro MCTS | 1 win, 2.69 | 2 wins, 2.38 | — | — |
| sisterbottina | 2 wins, 3.06 | 0 wins, 3.62 | 0 wins, 3.56 | — |

In the first league only beam was clearly ahead of sisterbottina. In the second and third, all three search
bots were. In the third they were too close to each other to rank.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/race-dark.png">
  <img alt="Points ahead of sisterbottina during the game, averaged over the 16 games of the third league on the real engine. At tick 2,000 the improved UCT is ahead by 97k, beam search by 86k and AlphaZero by 56k." src="images/race-light.png">
</picture>

The simulator, over 48 four-way games with the original UCT, gives the same order as the first league: beam,
macro, UCT, sisterbottina.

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
- **AlphaZero wins on everything else.** In the third league it used only 16 % of the Scavengers, against 43 %
  for UCT and 28 % for beam. But it scored the most from all other sources: 27k more per game than beam and 58k
  more than UCT.
- **The search bots are caught less.** Each capture costs 10 % of the score. In the leagues they were caught 0
  to 0.4 times per game on average, sisterbottina 0.5 to 0.7 times.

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

## 6. AlphaZero

AlphaZero learns by playing itself, with a neural network guiding the search. It started by imitating
134 games of beam search. Then it played 3,488 games against itself in three hours on the laptop, from
22:33 to 01:37, and learned from them in 17 rounds ("generations").

**It beats sisterbottina clearly.** On the real engine, against three of them, it won **13 of 16** games and
finished 131k points per game ahead (95 % interval +76k to +187k). The simulator had predicted 141k, from
64 other games.

**Self-play is what made it strong.** To see what the network itself had learned, 12 of the 18
networks each played 200 simulator games without any search, always choosing the move they like best.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/learning-dark.png">
  <img alt="Points per game ahead of three sisterbottinas for the network alone, by training generation, 200 simulator games each. Generation 0: -15k. 4: +32k. 8: +51k. 12: +69k. 16: +67k. 17: +80k, with a 95% interval of 65k to 96k." src="images/learning-light.png">
</picture>

- After imitation only, the network was 15k points **behind** sisterbottina. After self-play it was 80k
  **ahead**, an improvement of 95k (+75k to +115k), and it won 115 of the 200 games.
- It learned to use twice as many power-ups, and it gets caught about a third as often.
- The last networks were still improving on the ones from the middle of the night, so longer training would
  probably help.

**Its weak spot is the race for Scavengers.** Against three sisterbottinas it used 40 % of them. Against beam
and UCT, which head for them early, it got only 16 %.

**More search adds little.** With 300 tries per move instead of 64, the bot gained 16k points, which is
within noise (± 38k). So better training looks more promising than a faster search.

**What had to change first.** The search used to look only at the expected final place. One move in 2,000
hardly changes that, so it could barely tell good moves from bad. It now also counts the points a line of
play scores. With the same network, that was worth 93k points per game (+11k to +175k, 12 simulator games).

## 7. The GPU

The laptop has an **NVIDIA GeForce GTX 1660 Ti Mobile** with 6 GB of memory. Its architecture is
**Turing** (chip TU116): 1,536 CUDA cores, but none of the Tensor or RT cores of the RTX cards. The CPU it
is compared with is a 6-core Intel i7-9750H.

| With the campaign's network | CPU | GPU | Speedup |
|---|---|---|---|
| Training, steps per second | 13.2 | 85.5 | **6.5×** |
| Self-play, games per hour | 1,157 | 1,886 | **1.6×** |

- **Training gains most.** Larger networks gain up to 12×.
- **Self-play gains little,** because the CPU still runs the game and the search. The GPU is only a
  third busy.
- **Half precision was slower,** by 1.7 to 3.2 times in training, so everything runs in full precision.

## 8. Would it fit in 200 ms on a CPU?

**Yes, comfortably.** The GPU was only used for training. In all its matches, AlphaZero ran on one CPU core and
stopped thinking after 140 ms of the 200 ms turn. In 16 games on the real engine, 30 of its 7,799 moves (0.4 %)
missed their tick, all but two in the first 20 ticks.

| Tries per move | Time per move | Points ahead of sisterbottina |
|---|---|---|
| None, the network's favourite move | 0.4 ms | +77k (+51k to +103k) |
| 16 | 4 ms | +102k (+78k to +127k) |
| 64 | 13 ms | +125k (+96k to +153k) |
| 300 | 61 ms | +141k (+115k to +167k) |
| About 650, as in real games | 140 ms | not run on these maps |

Times are for one core of an i7-9750H. The points are from the same 64 simulator games per row.

- **One try takes about 0.2 ms.** A little over half of that is the network, the rest is playing the game forward.
- **There is plenty of room.** A computer ten times slower would still manage about 64 tries per move.
- **A GPU would make each move slower.** One look by the network takes 0.56 ms there, against 0.12 ms on the
  CPU, because each look covers only four positions.
- **A much bigger network would cost tries.** One with 44 times as many calculations would leave only about 35,
  by estimate.

## 9. How sure is this?

**Solid:** beam, macro MCTS and AlphaZero beat sisterbottina. The real engine and the simulator agree, and
the confidence intervals are well clear of zero.

**Less certain:**
- Each real-engine result rests on 16 games, so the exact margins are rough.
- The improved UCT was clearly ahead of sisterbottina in two leagues. Against three sisterbottinas its lead was
  smaller and could still be chance.
- No ranking of the search bots is safe on the real engine. Beam won the first two leagues, UCT the third.
  The third ran on another laptop, so a bot's results there can't be compared directly with the first two.
- The real-engine games of beam and macro ran on a shared laptop. In those two batches, about 1.1 % of
  sisterbottina's moves were applied a tick late. In the games where that stayed under 1 %, the
  margins were about the same. The new batches (AlphaZero, improved UCT and the third league) ran
  on a second, quiet laptop, with at most 0.11 % late.
- The bots were developed against sisterbottina, though their models of other players are generic.
  AlphaZero also met sisterbottina in training: it filled one seat in ten.
- AlphaZero comes from a single training run. Another run could end up stronger or weaker.

## 10. Next steps

1. Train AlphaZero for longer ([docs/GPU.md](docs/GPU.md)). It was still improving when the night's training
   ended.
2. Teach AlphaZero to win more Scavengers, for example by training it against beam and UCT as well.
3. Find out what beam does better than macro MCTS. This was planned for this round, but there was no time.
