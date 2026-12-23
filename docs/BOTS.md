# How each bot works

The detailed version of the [short explanations in the README](../README.md#how-each-bot-works).
Results are in [REPORT.md](../REPORT.md). To see the bots decide, open
[how-the-bots-think.html](how-the-bots-think.html) in a browser: the same real moment, seen by all five.

- [The game in one minute](#the-game-in-one-minute)
- [What the search bots share](#what-the-search-bots-share)
- [sisterbottina](#sisterbottina)
- [UCT](#uct)
- [Macro MCTS](#macro-mcts)
- [Beam search](#beam-search)
- [AlphaZero](#alphazero)
- [Side by side](#side-by-side)

## The game in one minute

Four animals run through a 51×51 maze for 2,000 ticks of 200 ms. Eating pellets without a break builds
a score multiplier. Zookeepers chase the animals, and being caught costs 10 % of the score. An animal
can hold one power-up at a time:

| Power-up | Effect |
|---|---|
| **Scavenger** | Scores every pellet in the 11×11 box around the animal, for 5 ticks. Worth 50–85k points, so it decides games |
| **Big Moose Juice** | Boosts the points from every pellet eaten, for 5 ticks |
| **Chameleon Cloak** | Hides the animal from zookeepers, for 20 ticks |
| **Power pellet** | A pellet worth 10 times as much, eaten on the spot |

## What the search bots share

sisterbottina decides with rules. The other bots **try moves out in a copy of the game** and pick what
turned out best. All of them need three things:

1. **An exact simulator** ([code](../rust/crates/zooscape)). A Rust copy of the competition engine that
   plays one tick in about 1.3 microseconds.
2. **A tracker** ([code](../rust/crates/zstracker)). The engine doesn't tell bots everything: score
   streaks, whom each zookeeper is chasing and when things will appear are all hidden. The tracker works
   these out, or estimates them, by replaying what it has seen.
3. **A guess at what the opponents will do.** Each search bot uses a simple stand-in: go for a nearby
   power-up, otherwise eat the nearest pellets. It gets the next step right about 80 % of the time, and
   gets worse the further ahead it looks.

Each bot has 150 ms per move, which leaves some of the 200 ms tick for sending the command.

## sisterbottina

**The idea:** find the cheapest path to food, where "cheap" is defined by hand-tuned rules.

Each tick it:

1. **Checks for a power-up.** If it is the closest animal to one, or nearly, it takes an A* path there.
2. **Otherwise looks for pellets.** A Dijkstra search of up to 3,000 steps looks for a path that
   collects a target number of pellets. The target is higher when there are more pellets around. When
   few pellets are left, it uses A* to a single pellet instead.
3. **Scores each path with rewards and penalties.** Pellets and power-ups make a path cheaper. Being near
   a zookeeper, turning back, entering a dead end while chased, or crowding another animal make it dearer.
4. **Uses its item by rule.** For example, it fires a Scavenger when it has a high multiplier and the
   area is almost as rich as the best it has seen.

**Strength:** fast, and good at eating pellets steadily. **Weakness:** it never plays the game forward,
so it can't compare "use the Scavenger now" with "carry it ten steps first".

The original is in C#. The Rust port made the same choice in all 151,523 decisions compared, once
the original's random tie-breaks were fixed.
Code: [`zsbot_sister`](../rust/crates/zsbot_sister/src/lib.rs).

## UCT

**The idea:** classic Monte Carlo tree search (MCTS). Try many short futures, and spend more tries on the
moves that look good.

One try goes like this:

1. **Pick a starting point.** It takes one of 8 versions of the present, which differ in what the bot
   can't see.
2. **Walk down the tree.** The tree's branches are its own moves: up, down, left, right, use item. At
   each step it balances the best move so far against moves it has rarely tried (the UCB1 formula).
3. **Add a new move, then play on quickly.** A simple greedy player finishes the try, up to 20 ticks
   ahead.
4. **Score the result and pass it back up.** The score is points gained, plus an estimate of what the
   position is worth: streak, held item, nearby pellets and power-ups, danger.

It repeats this a few thousand times, then plays the move it tried most often.

**Strength:** simple and general. **Weakness:** 20 single moves is a short view. Anything further away, such as a
distant Scavenger, is only estimated and never played out.

**The improved version** adds beam's estimate of where the next power-up will appear, keeps the item slot
free when one is due, carries a Scavenger towards a richer area, and sends nothing while an earlier
command is still waiting. Wins against three sisterbottinas in the simulator went from 15 to 26 of 48.

Code: [`zsbot_uct`](../rust/crates/zsbot_uct/src/lib.rs). The improvements are off by default:
`uct:drain=1,slot=1,terr=1,scav_decay=0.98,scav_frac=0.9` turns them on.

## Macro MCTS

**The idea:** the same kind of tree search, but over whole plans instead of single steps.

A "macro" is a small goal that takes several ticks:

- eat along a trail for 10 ticks
- fetch a power-up
- walk to one of the two richest areas
- use the held item, now or at a better spot
- run from the zookeepers

The tree is up to three macros deep. Each new plan is played out in the simulator to 80 ticks ahead, four
times as far as UCT. Because the opponents follow a fixed prediction, a plan always gives the same
result, so each branch is judged by its **best** outcome and not its average.

Before sending a move, it simulates the next 6 ticks to check that it can still escape. If it can't, it
picks a safer move.

**Strength:** it sees far enough to carry a Scavenger to a rich area, and gets about 84k points from each
one in the simulator, against 61k for sisterbottina. **Weakness:** it can only choose from the plans it
was given, and it doesn't anticipate where power-ups will appear.

Code: [`zsbot_macro`](../rust/crates/zsbot_macro/src/lib.rs).

## Beam search

**The idea:** grow many move sequences at once and keep only the most promising. There is no tree and
there are no averages, so this is not MCTS.

1. **Predict the opponents** for the ticks ahead.
2. **Extend every kept sequence** by each possible move, one tick at a time, in the exact simulator.
3. **Keep the best and drop the rest.** Typically about 110 survive each step. Sequences that end in the
   same place with the same items count as one.
4. **Repeat to 40 ticks ahead.**
5. **Double-check.** The best plans are replayed on 3 other versions of what the bot can't see. The plan
   with the best average wins, and its first move is played.

**Its special trick is knowing where power-ups can appear.** The engine only places one more than 10 cells
from every animal and away from other power-ups. For each cell, beam works out the chance of being the
closest animal to the next one, and gets into position early.

**Strength:** the strongest bot here. It looks at every single step, but still 40 ticks ahead.
**Weakness:** a sequence that starts badly is dropped, even if it would have paid off later.

Copying the power-up trick into macro MCTS did not measurably help it, so the trick alone doesn't
explain beam's lead.

Code: [`zsbot_beam`](../rust/crates/zsbot_beam/src/lib.rs), with the power-up trick in
[`territory.rs`](../rust/crates/zsbot_beam/src/territory.rs).

## AlphaZero

**The idea:** tree search again, but a neural network learns what a good move and a good position look
like, instead of a person writing the rules.

**The network** is small, about 48,000 numbers. It looks at the 11×11 cells around the animal, plus 210
numbers such as scores, distances, who is closest to where a power-up could appear, and how good a
Scavenger would be in each direction. It answers three questions:

- Which moves look promising?
- In which place will I finish?
- How many points are still to come?

**The search** (PUCT) uses those answers in place of UCT's greedy play and hand-written scoring. A line of
play is worth the points it really scores in the simulator, plus the points the network expects after it,
plus a share for the expected final place. All four animals move at once, so each gets its own tree.

**Why points, and not only the final place?** One move in 2,000 hardly changes who wins, so a search that
looks only at the final place can barely tell good moves from bad ones. The first version did that.
Played against each other with the same network, the version that also counts points finished 93k points
ahead of it (95 % interval +11k to +175k, 12 simulator games).

**The training loop:**

1. **Start by imitating** beam search, the strongest bot, from 134 recorded games. So it doesn't begin
   from random play.
2. **Play against itself** using the search. One seat in ten goes to sisterbottina, so it also meets
   another style.
3. **Learn from those games.** The network is trained towards the moves the search preferred, the places
   the animals finished in and the points they went on to score.
4. **Repeat from step 2** with the new network. Now and then a network plays 200 games against three
   sisterbottinas without any search, to follow the progress.

**What it learned:** after imitation only, the network without search was 15k points per game behind
sisterbottina. After three hours of self-play it was 80k ahead. With search it won 13 of 16 games against three
sisterbottinas on the real engine.

**Its weak spot** is the race for Scavengers: in games with beam and UCT it gets fewer of them than either.

**Other maps:** it only trained on the competition's kind of map, but with 16 tries per move it also beats
sisterbottina on smaller, larger, more open, more closed and exit-free ones ([results](../RESULTS.md#e-az-maps)).

**Speed:** within the 150 ms limit one CPU core of the laptop manages about 650 tries per move, looking about 14
moves ahead on average. The GPU is only used for training.

**What it looks at:** its moves depend mostly on the food around it, its place forecast on the scoreboard, and its
points forecast on power-ups and the clock ([how this was measured](../RESULTS.md#e-az-looks)).

**To look inside a decision,** `zs-az-explain` prints the network's inputs and answers, the search after any number
of tries, and what the other bots would do, for any tick of a replay.

The trained network is in the repository: `builtin:az:model=models/alphazero-gen17.safetensors,points=10`.

Code: [`zsbot_az`](../rust/crates/zsbot_az/src/lib.rs) for playing, [`src/zsa0/az`](../src/zsa0/az) for
training. More: [the AlphaZero plan](../README.md#the-alphazero-plan) and [GPU.md](GPU.md).

## Side by side

| | Chooses between | Looks ahead | Judges a position by | Knows where power-ups will appear |
|---|---|---|---|---|
| sisterbottina | paths | no simulation | hand-tuned costs | no |
| UCT | single moves | 20 ticks | average result + hand-written estimate | improved version only |
| Macro MCTS | whole plans | 80 ticks | best result + hand-written estimate | no |
| Beam search | move sequences | 40 ticks | points gained + hand-written estimate | yes |
| AlphaZero | single moves | about 14 moves on average | points gained + a trained neural network | knows where they can appear and who is closest |
