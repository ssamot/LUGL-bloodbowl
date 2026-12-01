# Experiments: how the value network was chosen

A record of the experiments behind the current design, mostly on the exactly solved mini games.
The comparison model throughout is a **small MLP on the input bits** (the sparse input planes ->
a hidden layer of 128 or 512 -> 32 or 64 -> 1, clipped ReLUs; called "the MLP baseline" below).
The code of the alternatives that lost is not part of this repository; the commands mentioned
below are kept as a record. Charts: `docs/experiments/`.

**The result that decided it** (BB2016, full game, 92 threads, Elo against the stock bot and
earlier checkpoints): the MLP baseline (512×64 and 512×512) levelled off at about 1,165 Elo.
Deep Sets 64 reached about 1,580, and Deep Sets 128 about 1,615 after 9 hours. Adding pair terms
(players within 2 squares) made it stronger again (about 1,640 after 17 hours), and it is the
default (`--arch dspairs`).

## Depth 2, EMA and distillation on the 2v2 mini game

### Set-up

- **Game:** the 2v2 mini game, 5×3 pitch, 2 turns, solved exactly
  (`outputs/solutions/2v2_5x3_t2.bin`).
- **Learner:** the continuous table + network learner (`src/cont.rs`, the mini-game version of
  `train-auto --fit cont`). It runs 8,000 self-play games.
- **Evaluation set:** 3,000 decision positions with about 25,000 child positions, all with exact
  values.
- **Scores:**
  - **Regret:** TD lost per decision by choosing with the network's values.
  - **Optimal:** share of decisions where it picks an optimal action.
  - **R²:** how well the network's values match the exact ones.
  - The network is also scored alone (`/net`), because positions rarely repeat in the full
    game.

Reproduce:

```
scripts/exp_mini.sh outputs/exp_mini 8000 "1 2 3 4" cont,cont-ema,cont-d2max,cont-d2,cont-d2-ema
python3 scripts/plot_exp_mini.py outputs/exp_mini
BB_DUMP=outputs/exp_distill/seed1 <the induce command of exp_mini.sh> --learners cont --seed 1
python3 scripts/distill_mini.py outputs/exp_distill/seed1 --seed 1
```

### Variants

| Name | Change |
|---|---|
| `cont` | baseline: one-ply expectimax targets |
| `cont-ema` | the actors get an exponential moving average of the learner (decay 0.995 per step) |
| `cont-d2max` | depth 2 for the best 4 actions and outcomes with p ≥ 0.05, plain max at the inner decision (what `train-auto --target-depth 2` does) |
| `cont-d2` | the same, but the inner action is chosen by estimate A and valued by B (and vice versa) |
| `cont-d2-all` | `cont-d2` with no width or probability cut-off |
| `cont-d2-ema` | `cont-d2` + EMA |

### Results: network alone, mean ± s.e. over 4 seeds

`cont-d2-all` ran on 1 seed only.

| Learner | Regret @1000 | Regret @2000 | Regret @4000 | Regret @8000 | R² @8000 | Optimal @8000 |
|---|---|---|---|---|---|---|
| cont | 0.0314 ± 0.0052 | 0.0299 ± 0.0036 | 0.0234 ± 0.0033 | 0.0143 ± 0.0008 | 0.630 ± 0.018 | 82.7% |
| cont-ema | 0.0427 ± 0.0100 | 0.0324 ± 0.0103 | 0.0217 ± 0.0027 | 0.0146 ± 0.0010 | 0.631 ± 0.017 | 82.8% |
| cont-d2max | 0.0222 ± 0.0008 | 0.0199 ± 0.0012 | 0.0160 ± 0.0006 | 0.0134 ± 0.0011 | 0.691 ± 0.013 | 82.9% |
| **cont-d2** | 0.0255 ± 0.0043 | 0.0204 ± 0.0028 | 0.0157 ± 0.0010 | **0.0126 ± 0.0005** | **0.715 ± 0.011** | **84.7%** |
| cont-d2-ema | 0.0233 ± 0.0013 | 0.0190 ± 0.0010 | 0.0158 ± 0.0008 | 0.0133 ± 0.0005 | 0.715 ± 0.012 | 84.1% |
| cont-d2-all (1 seed) | 0.0292 | 0.0262 | 0.0169 | 0.0132 | 0.627 | 84.3% |

Time for 8,000 games on one core: `cont` 116–176 s, `cont-d2` about 250 s, `cont-d2-all` 690 s.

- **Depth 2 helps per game.**
  - Regret is about a third lower at 2,000–4,000 games, and 12% lower at 8,000.
  - R² rises from 0.63 to 0.72.
- **The unbiased inner choice is slightly better than the plain max:**
  - R² 0.715 against 0.691;
  - final regret 0.0126 against 0.0134;
  - 84.7% optimal against 82.9%.
- **EMA:** no gain. Publishing only every 50 games already smooths the network.
- **No cut-off (`-all`):** not better, and 3× slower.

### Distillation from a convolutional network, mean over 3 seeds

Every model is fitted offline to the same data: the `cont` learner's training set over the whole
run, about 27,000 positions, each with its target and weight.

| Model | R² | Regret | Optimal |
|---|---|---|---|
| the learner's own online network | 0.627 ± 0.026 | 0.0138 ± 0.0009 | 83.2% |
| MLP baseline (128→32→1), fitted offline to the targets | 0.707 ± 0.020 | 0.0119 ± 0.0007 | 83.7% |
| **conv net** (32 channels, 3 residual blocks), same targets | **0.776 ± 0.018** | **0.0105 ± 0.0008** | 84.3% |
| student: MLP fitted to the conv net's predictions | 0.716 ± 0.022 | 0.0121 ± 0.0016 | 82.5% |
| student+: MLP fitted to the mean of the targets and the conv net | 0.707 ± 0.018 | 0.0147 ± 0.0023 | 79.1% |

- **The conv net is the better approximator.** On the same data it beats the MLP, with R² 0.78
  against 0.71 and 12% less regret.
- **Distilling on the training positions passes none of that on.** The student copies the conv
  net closely on those positions, with held-out MSE 0.002, but is no better than the MLP on new
  positions. Its weak point is generalising to positions it hasn't seen, not noise in the
  targets.
  - The standard remedy is to label many more positions with the teacher, beyond the training
    set. Self-play enumerates hundreds of children per decision, all usable. This is not
    tested yet.
- **The online learner is undertrained.** The same MLP shape fitted offline to the same data
  scores R² 0.71 against 0.63 online. More learner steps per sample, a larger buffer, or a
  decaying learning rate may help the full game as well.

### PPO, mean over 2 seeds

`src/ppo.rs`, learner name `ppo`.

- **Policy:** logit(a) = Q_u(a) / τ, where Q_u is the dice-weighted sum over action a's exact
  outcomes of the score difference + u(bits), and u is the same shape as the MLP baseline.
- **Training:** u learns only from the PPO objective: clip 0.2, entropy 0.01, 4 epochs of
  minibatches of 64 over each batch of 16 self-play games, and GAE(λ = 0.95) advantages from a
  separate critic network.
- **Acting:** actions are sampled from the policy.
- **Scoring:** the greedy policy (argmax Q_u) and the critic are scored like the other learners.

| Learner | Games | Regret | Optimal |
|---|---|---|---|
| ppo (greedy policy) | 8,000 | 0.0301 | 75.4% |
| ppo (greedy policy) | 16,000 | 0.0218 | 78.8% |
| ppo (greedy policy) | 32,000 | 0.0254 | 75.6% |
| ppo critic | 32,000 | 0.0218 | 77.6% |
| for comparison: cont / cont-d2 | 8,000 | 0.0143 / 0.0126 | 82.7% / 84.7% |

- PPO levels off at about twice the regret of the value learners, even with 4× the games.
- The value learners back up exact dice expectations through the known model. PPO learns from
  sampled returns of its own noisy play, so it can't use the model in the same way.
- The PPO settings (τ, learning rate, entropy, batch size) are untuned, so this is one
  reasonable PPO, not the best possible one.

### Progressive capacity, 3 seeds

The first layer of the mini-game MLP is widened without changing its values: new units get zero
weights into the second layer. `cont-grow` goes 32 → 128 units after 2,000 games and → 512 after
4,000. `cont-growfast` does the same at 1,000 and 2,000 games. Everything else is the `cont`
learner. These are networks alone, at 8,000 games.

| Learner | Regret | R² | Optimal | Worst seed (regret) |
|---|---|---|---|---|
| fixed 32 | 0.0169 ± 0.0013 | 0.575 | 80.0% | |
| fixed 128 | **0.0138 ± 0.0009** | 0.627 | **83.2%** | 0.0154 |
| fixed 512 | 0.0319 ± 0.0170 | 0.577 | 73.6% | **0.0660** (one seed fell apart: 57% optimal) |
| grow 32→128→512 | 0.0150 ± 0.0007 | 0.643 | 81.5% | 0.0164 |
| grow fast | 0.0145 ± 0.0017 | **0.649** | 81.5% | 0.0177 |

- **A big network from scratch is unreliable here too.** At 512 units, one seed in three
  collapsed and the others ended slightly worse than 128.
- **Growing to 512 reaches the same size safely.** All seeds were fine, with the best R² and
  regret level with the fixed 128 network (within the noise).
- **The extra size isn't needed in this tiny game.** 128 units already learn it well, so here
  growing only makes a big network safe; it doesn't make it better. The full game, where size
  should matter more, is the real test.

### The bigger 2v2 game (6×3 pitch), 4 seeds, 16,000 games

`W=6 scripts/exp_mini.sh outputs/exp_grow_6x3 16000 "1 2 3 4" cont-h32,cont-h128,cont-h512,cont-grow,cont-growfast`

| Learner | Regret @2,000 | Regret @4,000 | Regret @16,000 | R² @16,000 | Optimal |
|---|---|---|---|---|---|
| fixed 32 | 0.0504 | 0.0387 | 0.0259 ± 0.0039 | 0.611 ± 0.009 | 71.6% |
| fixed 128 | 0.0413 | 0.0339 | 0.0179 ± 0.0011 | 0.668 ± 0.008 | 76.6% |
| fixed 512 | 0.0632 | 0.0421 | 0.0218 ± 0.0015 | 0.677 ± 0.010 | 72.5% |
| grow 32→128→512 | 0.0504 | 0.0357 | 0.0185 ± 0.0019 | 0.681 ± 0.003 | 77.6% |
| grow fast | 0.0579 | 0.0327 | **0.0174 ± 0.0008** | **0.682 ± 0.002** | **77.9%** |

- **Growing beats 512 from scratch clearly:** 0.0174 against 0.0218 regret, about 2.5 s.e. apart.
  Starting large is slow and ends worse.
- **Against the right-sized 128, growing is level on regret, with a slightly better fit and more
  consistency.** The regret gap is within the noise. R² is 0.682 against 0.668, and growth's
  seed-to-seed spread is 4× smaller.
- **Size starts to pay for value accuracy in the bigger game:** R² goes 0.61 → 0.67 → 0.68 from
  32 to 512 units. Growing is the reliable way to get that size.
- **Early on, the starting size decides:** until the first growth, a growing network learns as
  slowly as the small net it started from. Start at a size that already learns well. In the
  full game that's 512×512, which `make train-bb2016-grow` does.

### N-tuple network, 2v2 5×3 game, 3 seeds

`src/ntuple.rs`, learner names `cont-ntlr<step>`.

- **Square codes:** every square gets one of 14 codes: empty, off the pitch, loose ball, own or
  opponent player that is strong (ST ≥ 3) or weak, standing (and for own players, still able to
  act) or down, carrier.
- **Value:** the sum of table entries for every 3×2 and 2×3 window (tables shared by the whole
  pitch), every 2×2 window (a table per position), and one weight per game bit.
- **Training:** SGD on the same targets, with the step divided by the number of entries hit.
  Step size 1 or more diverges; 0.3–0.6 is unstable.

| Learner | Games | Time | Regret | R² | Optimal |
|---|---|---|---|---|---|
| MLP 128 (`cont-h128`) | 8,000 | ~128 s | **0.0138 ± 0.0009** | **0.627** | **83.2%** |
| n-tuple, step 0.02 | 8,000 | ~28 s | 0.0193 ± 0.0009 | 0.470 | 78.2% |
| n-tuple, step 0.05 | 8,000 | ~30 s | 0.0496 ± 0.0152 | 0.417 | 62.3% |
| n-tuple, step 0.02 | 32,000 | ~115 s | 0.0174 ± 0.0005 | 0.490 | 79.3% |
| n-tuple, step 0.05 | 32,000 | ~115 s | 0.0163 ± 0.0007 | 0.448 | 81.0% |

- The n-tuple network runs about 4.5× more games per second, but it loses at equal games and
  still loses at equal time (32,000 games against 8,000).
- It levels off at about 0.017 regret and R² 0.45–0.49. The MLP is still improving at 8,000
  games.
- Fixed small windows add up local patterns but can't combine facts across the board. The MLP
  learns those combinations.
- The speed advantage would be smaller in the full game: the MLP baseline there is incremental (~1.6 µs),
  while this mini-game MLP is recomputed from scratch.
- A first version without strong/weak players was worse still (R² 0.37 at 2,000 games).

## value abstractions on exact values

**Question:** which value-function abstraction can represent the exact values well enough to pick
the optimal action, is fast, and scales to 22 players?

### Set-up

- **Game:** the 2v2 mini game, 5×3 pitch, solved exactly.
- **Data:** `BB_DUMP_DS=<dir> blood_bowl_rl induce <mini flags> --states N --seed S` exports
  decision positions with exact values.
  - **Training:** 40,000 decisions, giving 173,222 child positions. The 15,591 positions that
    also occur in the test set are removed, so this measures generalisation to new positions.
    In the full game positions almost never repeat.
  - **Test:** 3,000 decisions, with 25,963 child positions.
- **Training:** every model is trained offline on exact values (MSE on value − score
  difference), Adam, early stopping.
- **Scores:**
  - **R²:** the fit to the test children's values.
  - **Regret:** TD lost per test decision when choosing with the model's values.
  - **Optimal:** share of optimal choices.
- **Cost:** multiply-adds per position, with 4 players and projected to 22.

Script: `scripts/sets_bench.py`.

| Model | What it is |
|---|---|
| mlp | MLP baseline on the bits (128→32→1); its first layer is incremental, so the head is its cost |
| conv | residual convolutional network on the pitch planes (32 channels, 7 conv layers) |
| ds | Deep Sets: ρ(Σ φ(player), game bits). Each player is a vector of side, status, can act, stats and skills, x, y and sideline distance |
| ds+ctx | adds each player's context: tackle zones on its square, carrier, offset to the ball |
| ds+pools | own and opponent pools, sum and max |
| rel | ds+ctx plus a relation network over player pairs |
| attn | set transformer: 2 self-attention layers over the players |
| …+geo | exact geometry: one-hot x and y, one-hot ball offset, one-hot pair offsets and adjacency (rel), relative-position attention bias (attn) |
| …+q1 | adds a decision-level loss: each action's dice-weighted error, centred over the decision's actions |

### Results, all training data

| Model | Seed 0 regret / optimal | Seed 1 regret / optimal | R² | Parameters | Cost, 4 players | Cost, 22 players |
|---|---|---|---|---|---|---|
| mlp | 0.0417 / 72.1% | 0.0508 / 71.5% | 0.94 | 155k | 4k (+ incremental first layer) | 4k |
| conv | **0.0046 / 90.9%** | 0.0248 / 75.4% | 0.97 | 114k | 30.7M | 30.7M |
| ds | 0.0465 / 67.9% | | 0.85 | 19k | 38k | 155k |
| ds+ctx | 0.0462 / 69.8% | | 0.96 | 20k | 41k | 170k |
| ds+pools | 0.0555 / 72.2% | | 0.96 | 32k | 54k | 183k |
| rel | 0.0298 / 76.7% | | 0.96 | 35k | 170k | 1.55M |
| attn | 0.0580 / 72.7% | | 0.96 | 31k | 86k | 469k |
| **ds+geo** | 0.0288 / 73.9% | 0.0332 / 75.1% | 0.97 | 34k | 59k | 214k (φ cacheable) |
| rel+geo | 0.0382 / 74.7% | | 0.97 | 40k | 221k | 2.08M |
| attn+geo | 0.0308 / 75.4% | 0.0374 / 72.3% | 0.97 | 32k | 89k | 484k |
| mlp+q1 | 0.0414 / 72.1% | 0.0583 / 70.7% | 0.94 | | | |
| ds+geo+q1 | 0.0326 / 73.9% | 0.0478 / 72.5% | 0.97 | | | |

With 20,000 training positions every model sits at 0.041–0.050 regret.

### What it shows

- **Regret varies a lot between seeds,** about 0.005–0.015 for the same model. The
  convolutional network's 0.0046 at seed 0 was an outlier: it scored 0.0248 at seed 1. Single
  runs can't rank models that are within about 0.01 of each other.
- **Deep Sets with exact geometry (ds+geo) beat the MLP baseline.**
  - Regret is about 0.031 against 0.046, over 2 seeds each.
  - R² is 0.97 against 0.94.
  - It has a fifth of the parameters.
  - It costs about 214k multiply-adds per position at 22 players. φ depends only on the player
    and can be cached, like the MLP baseline's first-layer rows, so most of that is skipped.
- **Exact geometry matters.** One-hot squares and offsets halve the set models' regret, which
  shows "exactly adjacent / exactly at the end zone" is hard to learn from smooth coordinates.
- **Pair and attention models are no better than ds+geo here, and cost more.** With 4 players
  there are few interactions to learn, so 22-player data would be the real test for them.
- **The convolutional network is best on average (about 0.015), but too slow for the full game**
  at 30 million multiply-adds per position.
- **Even with near-perfect value fits (R² 0.96–0.97), no model picks the optimal action much
  more than 75% of the time on unseen positions.** Choices depend on small differences between
  sibling positions, and those are below the models' error.
- **The decision-level loss did not help** (weight 1, the 6 most likely outcomes per action).
- **Earlier mini-game results looked better than this** (83% optimal) because the self-play
  learners saw the test positions themselves. Here they are held out.

### Deep Sets through the real trainer (JAX learner, Rust inference)

`--arch dsets` for `train-auto --fit cont`. The JAX learner trains, and Rust evaluates with each
player's part (φ) cached per thread. The two decoders and networks agree to about 1e-6 on 300
real positions, in the full game and the mini game (`ds-check`, `scripts/ds_check.py`). Runs are
scored against the exact solution by `BB_SCORE_RUN=<run> blood_bowl_rl induce <mini flags>
--solution <file>`, which scores every checkpoint and writes `<run>/exact_scores.csv`.

**2v2 5×3 game, 7 minutes per run, network alone:**

| Run | Games | Regret | Optimal | R² |
|---|---|---|---|---|
| Deep Sets 64, seed 1 (2 threads) | ~165k | **0.0063** | **87.4%** | **0.867** |
| MLP baseline 128→32, seed 1 (2 threads) | ~225k | 0.0122 | 82.8% | 0.765 |
| Deep Sets 64, seed 2 (1 thread each, side by side) | ~55k | **0.0116** | **85.9%** | **0.851** |
| MLP baseline 128→32, seed 2 | ~85k | 0.0138 | 82.2% | 0.694 |

- Deep Sets is ahead at every checkpoint of both seeds.
- At equal games the gap is larger. At about 110k games in seed 1, regret is 0.0081 against
  0.0177.
- Unlike the held-out benchmark above, self-play visits the test positions too, so these
  scores include memorisation for both models.

**Full-game self-play speed** (BB2016, one thread, untrained networks):

| Network | Games/s | Decisions/s |
|---|---|---|
| Deep Sets 64 | 1.20 | 328 |
| MLP baseline 512×512 | 0.72 | 191 |
| MLP baseline 512×64 | 1.84 | 477 |

The bigger game: `W=6 MIN=60 SEEDS="1 2" scripts/ds_mini.sh outputs/ds_6x3`, then
`python3 scripts/plot_ds_mini.py outputs/ds_6x3` (table + `ds_mini.pdf`).
The full game: `make train-bb2016-cont ARGS="--arch dsets --threads 92 ..."`.

## the speed of relating players to each other

Command: `blood_bowl_rl rel-bench --ruleset bb2016 --sym --decisions 120`.
- **Weights:** random, since this measures speed only.
- **Positions:** BB2016, every dice outcome of every action at 120 decisions from random play,
  evaluated in order like self-play. That's 93,894 child positions with 21 players each on
  average.
- **Threads:** one.

| Model | µs per child | Cache hits | What it adds |
|---|---|---|---|
| building the input bits (all models) | 6.3 | | |
| decoding players (all models) | 3.5 | | |
| Deep Sets, the trained evaluator (`src/dsets.rs`) | **11.8** | 97% of players | |
| Deep Sets, this benchmark's version | 14.1 | 97% | baseline |
| + local pair terms (pairs within 2 squares) | 23.5 | 97% players, 95% pairs | who is next to whom |
| attention, small (32 wide, 1 layer, 2 heads) | 37.9 | 97% (layer-1 Q/K/V cached) | every player looks at every other |
| attention, large (64 wide, 2 layers, 4 heads, feed-forward) | 236.0 | 97% | |

The benchmark's own Deep Sets is about 20% slower than the trained evaluator, because it allocates
more. Read the other rows relative to it:

| Model | Cost relative to Deep Sets |
|---|---|
| pairs | 1.7× |
| small attention | 2.7× |
| large attention | 17× |

**Estimated self-play speed per thread.** The measured speeds are 1.84 games/s for MLP baseline 512×64
and 1.2 for Deep Sets. That implies about 22 µs of engine work per child besides building the
input bits and evaluating. From that:

| Model | Games/s |
|---|---|
| Deep Sets | 1.2 |
| pairs | ~1.0 |
| small attention | ~0.8 (about the 512×512 MLP baseline, 0.72) |
| large attention | ~0.2 |

- **Pair terms stay cheap** because, like φ, they can be cached. A pair's output depends only on
  the two players and their offset, and 95% of pairs repeat between positions.
- **Attention can't be cached past the first layer.** Each player's output depends on all the
  others, so the mixing is recomputed for every position. Only each player's own layer-1
  projections are cached.
- **Every model spends 6.3 + 3.5 µs building and decoding the input.** Building player vectors
  directly from the game state, or updating them incrementally, would speed up all of them.

### Deep Sets width

`DS_WIDTHS=64,128,256,512 blood_bowl_rl rel-bench --ruleset bb2016 --sym --decisions 60`.
The trained evaluator, µs per child position (47,251 positions):

| Width | µs per child |
|---|---|
| 64 | 16.2 |
| 128 | 24.6 |
| 256 | 77.7 |
| 512 | 301.0 |

ρ runs for every position and can't be cached. Its first layer is (4·w + 67) × w, which grows
with the square of the width. Estimated self-play speed per thread, with about 29 µs of engine
work and input building per child:

| Width | Games/s |
|---|---|
| 64 | 1.2 |
| 128 | ~1.0 |
| 256 | ~0.5 |
| 512 | ~0.16 |

## Deep Sets + pair terms

### The model

`--arch dspairs` (`train-auto --fit cont`) adds a second route to Deep Sets.
- **Pairs:** every ordered pair of players (i, j) within 2 squares (Chebyshev distance).
- **ψ:** a pair goes through ψ(φ_i, φ_j, one-hot dx, one-hot dy, adjacent), 32 wide.
- **Pooling:** pairs are summed and maxed by the side of player i, which gives 128 more inputs
  to ρ.
- **Rust:** caches ψ per (player i, player j, offset), next to the φ cache.
- **Check:** Rust and JAX agree to 1e-5 on 300 real positions, full game and mini game
  (`DS_ARCH=dspairs scripts/ds_check.py`).

### 2v2 5×3 game, 7 minutes per run, 2 seeds

The run uses the real trainer: the JAX learner on CPU, sharing 2 cores with self-play. The
network alone is scored against the exact solution.

Command: `W=5 MIN=7 SEEDS="1 2" ARCHS="dsets dspairs" scripts/ds_mini.sh outputs/dp_5x3`.

| Run | Games | Regret | Optimal | R² |
|---|---|---|---|---|
| Deep Sets, seed 1 | 141,888 | 0.0089 | 88.1% | 0.869 |
| Deep Sets, seed 2 | 146,112 | 0.0098 | 86.1% | 0.868 |
| + pairs, seed 1 | 92,544 | 0.0083 | 85.6% | 0.859 |
| + pairs, seed 2 | 88,672 | 0.0099 | 85.9% | 0.840 |
| **Deep Sets, mean** | | 0.0093 ± 0.0005 | 87.1% | 0.868 |
| **+ pairs, mean** | | 0.0091 ± 0.0008 | 85.8% | 0.850 |

- **At equal time it's a tie.** Regret is the same within the noise; Deep Sets is slightly
  better on R² and optimal share.
- **Per game, pairs learn faster.**

  | Games (about) | Deep Sets regret | + pairs regret |
  |---|---|---|
  | 90k | 0.0099 / 0.0113 | 0.0083 / 0.0099 |

  That's about 15% less, but they play only about 63% as many games in the same time.
- **Part of that slowdown is this set-up.** The JAX learner's pair terms (all 4 × 4 pairs per
  position) run on the same 2 CPU cores as self-play. With a GPU learner, self-play keeps its
  cores, and the measured Rust cost is about 15% of self-play speed (the section on the speed of relating players).
- **The mini game has only 4 players,** so there are few relations to learn. The full game has
  about 21 players and about 100 pairs per position. There, the per-game gain could matter
  more than the speed cost, but only a full-game run can show that.

### Every pair against pairs within 2 squares

`--pair-radius 99` relates every two players. The pair input now also carries dx, dy and the
Chebyshev distance as plain numbers, so pairs further than 3 apart know their distance. Because
the input changed, radius 2 was rerun as well. Same set-up as above: 5×3, 7 minutes per run,
2 seeds.

| Model | Regret | Optimal | R² | Games in 7 min |
|---|---|---|---|---|
| Deep Sets | 0.0093 ± 0.0005 | 87.1% | 0.868 | ~144k |
| + pairs within 2 squares | 0.0098 ± 0.0002 | 86.7% | 0.847 | ~88k |
| + every pair | 0.0085 ± 0.0019 (0.0104 / 0.0067) | 86.8% | 0.851 | ~85k |

- **All three are within the noise.** One every-pair seed was the best run so far (0.0067); the
  other was average.
- **On a 5×3 pitch the two pair versions barely differ.** No two players can be more than 4
  apart, and most pairs are within 2 squares anyway.
- **Full-game evaluator cost, µs per position** (`DS_WIDTHS=64 DS_RADII=-1,2,99 rel-bench`):

  | Model | µs per position | Estimated games/s per thread |
  |---|---|---|
  | Deep Sets | 11.1 | 1.2 |
  | radius 2 | 23.6 | ~0.9 |
  | every pair | 98.9 | ~0.4 |

### Full game with every pair: slow, and the caches were too big

- **Speed.** `--pair-radius 99` costs about 94–110 µs per position against about 12 for Deep
  Sets, so self-play is roughly 3× slower.
- **Progress readout.** Self-play reports progress per chunk of games (1,472 on 92 threads), and
  a chunk waits for its slowest game. So the games/s readout drops to 0 between chunks. A
  2-thread local run was slow but not stuck: under gdb, both threads were evaluating positions
  and enumerating outcomes.
- **Memory.** The per-thread caches were allowed 1M player and 2M pair entries, up to about
  650 MB per thread, or about 60 GB on 92 threads. That's enough to push a machine into swap.
- **The fix.** The defaults are now 65,536 player and 262,144 pair entries per thread, about
  6 GB on 92 threads (`BB_DS_CACHE`, `BB_DS_PCACHE` to change). On the benchmark that costs 5–15%
  of evaluation speed: Deep Sets 12.3 → 13.4 µs, radius 2 21.3 → 25.1 µs, every pair
  93.5 → 109.6 µs.

### Attention vs pairs, same positions

`BB_DS_CACHE=1048576 BB_DS_PCACHE=2097152 DS_WIDTHS=64 DS_RADII=-1,2,99 REL_KINDS=ds,attn-s,attn-l rel-bench --decisions 120 --seed 3`.
117,707 child positions, about 21 players each.

| Model | µs per child (measured) | Production-equivalent* | Estimated games/s per thread |
|---|---|---|---|
| Deep Sets (trained evaluator) | 12.6 | 12.6 | 1.2 |
| + pairs within 2 squares | 26.9 | 26.9 | ~0.9 |
| + every pair | 111.8 | 111.8 | ~0.35 |
| attention, small: 32 wide, 1 layer, 2 heads, relative-position bias, every player sees every player | 41.2 | ~29 | ~0.85 |
| attention, large: 64 wide, 2 layers, 4 heads, feed-forward | 246.7 | ~175 | ~0.2 |

\* The attention rows come from the benchmark's own, less optimised code. Its Deep Sets row is
17.7 against the trained evaluator's 12.6, so the attention timings are scaled by 0.71 to
estimate a production version.

- **Small attention relates every player to every other for about the cost of pairs within 2
  squares,** and about 4× less than every pair.
- **Why:** for each pair, attention does only a 16-number dot product and a weighted average.
  Every-pair ψ runs a full small network (146 → 32 → 32) for every pair it hasn't cached.

## Speed of Deep Sets + pairs

`make rel-bench` (BB2016, 60 decisions, 74,123 child positions, one thread; µs per child, all
input building included):

| Model | Before (bits + decode + network) | After (straight from the state) |
|---|---|---|
| Deep Sets 64 | ~20 | ~7 |
| + pairs within 2 squares | ~33 | ~13 |
| + every pair | ~119 | ~45 |

Self-play (`make bench-selfplay`, random Deep Sets + pairs network): 1.8 → 4.1 games/s per
thread, with the same table keys (the targets differ by float rounding, ~1e-6).

What did it: players read from the game state as exact compact keys (no input bits, no 103-float
vectors unless φ is not cached), ψ's first layer split per player / per offset, direct-mapped
caches instead of hash maps, no allocations per position.

What did not: per position there are 21.6 players and 66.8 ordered pairs within 2 squares, but
only 13% of a child's players are unchanged from the decision position (the ball offset is part
of every player, and 60% of children change the side to move), so reusing the parent's rows,
as an incremental first layer does, saved nothing measurable. Batching ρ over a decision's children
saved nothing either. Incremental sum pools would need the same unchanged players, so they were
not tried.

## Archive opponents and search at play time

**Archive opponents** (`train-auto --archive-frac 0.3 --archive-every-s 30 --archive-keep 8`): in
30% of self-play games one side's moves are chosen by an earlier network (a snapshot every 30 s,
8 kept); the positions are learned from as usual. Mini game 5×3, Deep Sets + pairs, 6 minutes per
run on 2 shared cores, regret against the exact solution (mean of the last 3 checkpoints):

| Seed | Self-play only | With archive |
|---|---|---|
| 1 | 0.0212 | 0.0175 |
| 2 | 0.0191 | 0.0198 |
| 3 | 0.0183 | 0.0174 |
| mean | 0.0195 | 0.0182 |

No difference beyond the noise between seeds, with 10–15% fewer games for the archive runs.
The mini game is a weak test of this (two players a side, little to forget).

**Search at play time** (`agent:F.net,depth=2[,width=4][,minp=0.05][,opp]`): each of the best 4
actions is re-valued with every outcome of probability ≥ 5% worth its best next action. `opp`:
only when the next decision is the opponent's. BB2016 full game, checkpoint ck_013 (13 h, width
128 with pairs):

| Match | Games | W/D/L | Touchdowns | Score |
|---|---|---|---|---|
| depth 2 vs depth 1 (our engine) | 200 | 92 / 63 / 45 | 228–151 | 0.62 |
| depth 2 `opp` vs depth 1 | 200 | 62 / 80 / 58 | 185–170 | 0.51 |
| depth 2 vs Drefsante 0.8 (botbowl) | 40 | 20 / 12 / 8 | 54–37 | 0.65 |
| depth 1 vs Drefsante 0.8 (same seeds) | 40 | 14 / 13 / 13 | 47–44 | 0.51 |
| depth 2 / depth 1 / `opp` vs our stock bot | 100 each | 98/2/0, 97/3/0, 96/4/0 | | ~0.98 |

Depth 2 costs about 6–8× the time per decision (about 17 s per botbowl game instead of 10).
