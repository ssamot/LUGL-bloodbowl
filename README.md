# blood_bowl_rl

A Blood Bowl engine in Rust and a bot that teaches itself to play by self-play: exact-dice
expectimax over tables of double estimates (a modification of **LUGL**, Local Updates, Global
Learning), with a **Deep Sets value network with pair terms** trained continuously on a GPU.
Two rulesets: **BB2016** exactly as [botbowl](https://github.com/njustesen/botbowl) (the Bot Bowl
competition engine) plays it, with a bridge so our bot plays inside botbowl, and **BB2025** (real
Blood Bowl, all 31 teams).

**Headline (BB2016, inside botbowl, 200 games per point):** after 17 hours of self-play on one
machine, the network beats botbowl's scripted bot 0.84, and with one extra decision of search at
play time it beats **Drefsante, the winner of Bot Bowl IV and V, 0.55** (0.44 without search).

[![The final network against Drefsante inside botbowl: click to play the full game](docs/readme/bb2016_vs_drefsante.png)](docs/readme/bb2016_vs_drefsante.gif)

*The final network (17 hours, no search; dark blue) against Drefsante (red) inside botbowl.
**Click the picture to play the full game** (an animated GIF, 6 MB). Letters are positions (Blitzer,
Thrower, Catcher, Lineman); a grey ring means the player has acted this turn; flattened players
are down (an X: stunned).*

## Quick start

Needs Rust 1.85+ (https://rustup.rs) and Python 3 with [uv](https://docs.astral.sh/uv/).

    make setup                  # botbowl into ext/botbowl, .venv with its dependencies, JAX (CUDA on Linux), the build
    make test                   # run the tests
    make train-bb2016           # BB2016: train from scratch until stopped -> outputs/bb2016
    make train-bb2025           # BB2025: all 31 teams -> outputs/bb2025

Both use the defaults that worked best: Deep Sets + pair terms (`--arch dspairs`, width 64),
exploration per game from `0.2,0.1,0.05,0.001,0`, mirror symmetry, the JAX learner on the GPU and
self-play on every other core. Change anything with `ARGS`, e.g.
`make train-bb2016 WIDTH=128 ARGS="--threads 92"`; continue from a network with
`ARGS="--init-model outputs/bb2016/latest.net --out outputs/bb2016_b"`. A run directory is never
overwritten without `--overwrite`. The learner's replay buffer (`--learn-buffer`, 2 million
positions) takes about 4 GB in BB2016 and 8 GB in BB2025; on a small machine use e.g.
`--learn-buffer 200000`. A learner that dies is restarted from the current network (`✖ LEARNER`).

While training runs:
- `outputs/<run>/latest.net` is the current network (also copied to `models/<run>.net`);
  `make tournament`, `make watch` and the `bb-*` targets play it (`MODEL=F.net` for another).
- Every 500 games: score against our stock and random bots (`◆ EVAL`, `progress.csv`).
- Every hour: a checkpoint `checkpoints/ck_NNN.net` (`✦ CKPT`). A background tournament on
  `--ckpt-threads 4` cores plays it against stock, random, the 6 previous checkpoints and up to
  4 older ones, 40 games each; all ratings are refitted to every game so far (Bradley-Terry,
  stock = 1000, ± s.e.) and `checkpoints/elo_progress.pdf` is redrawn (`♛ ELO`;
  `make plot-elo RUN=outputs/<run>` redraws it from the CSVs).
- BB2016: every new checkpoint plays 100 games against **botbowl's scripted bot** (the strongest
  bot that comes with botbowl) inside botbowl, in 4 background processes, and one full game is
  recorded as a GIF (`bridge/watch.py`; `bbbot/results.csv`, `bbbot/bbbot.pdf`,
  `bbbot/latest.gif`). Needs `make botbowl`; `--bbbot-games 0` turns it off.
- BB2025: every 12 hours of training, the network's strength over all 31 teams
  (`teams/elo_all_teams.pdf`) and a team ranking (`elo_teams.pdf`, and GIFs of two of its games: the top two teams, and the biggest
  upset; below).
- All of this runs in the background at low priority: self-play never stops for it.
- `make readme` copies the latest charts and GIFs of `outputs/bb2016` and `outputs/bb2025` into
  `docs/readme/`, which the results below show.

## Results

Two runs on a 92-thread machine with one GPU, both Deep Sets 128 wide with pair terms
(`WIDTH=128`), the defaults otherwise.

### BB2016 inside botbowl

Every hourly checkpoint played 200 games inside botbowl against botbowl's scripted bot (the
strongest bot that comes with botbowl) and against Drefsante 0.8 (Bot Bowl IV and V winner),
with and without search at play time:

![Score of each checkpoint inside botbowl against scripted and Drefsante, with and without search](docs/readme/bb2016_vs_scripted.png)

| From hour 6 on (all checkpoints pooled) | vs scripted | vs Drefsante 0.8 |
|---|---|---|
| Network | 0.84 (+1.07) | 0.44 (−0.26) |
| Network with search (`agent:F.net,depth=2`) | 0.88 (+1.29) | **0.55 (+0.12)** |
| for comparison: scripted vs Drefsante | | 0.065 (−1.9) |

Score = (wins + draws / 2) / games, so 0.5 is level; in brackets, the touchdown margin per game
(our touchdowns minus theirs, averaged over the games). A few points have slightly fewer than
200 games: Drefsante occasionally crashes inside botbowl (a bug of its own), and those games are
not counted.

Both plain lines are flat from about hour 6: more training of this setup stopped adding
strength against outside bots. Search adds about +0.11 against Drefsante at every checkpoint, so
the network does not learn by itself what the extra look-ahead sees (`docs/experiments.md`).
Search looks one decision deeper for the best 4 actions; it costs 6–8× the time per decision and
is off by default.

![Elo of the hourly checkpoints against stock, random and each other](docs/readme/bb2016_elo.png)

The same run against our own bots: about 1,640 Elo after 17 hours, stock = 1000.

### BB2025: all 31 teams, one network (experimental)

The same method on Blood Bowl 2025, every self-play game between two random teams of the 31.
It learns more slowly than BB2016 (it passes our stock bot after about 3 hours instead of 1) and
levels off at about 1,550 Elo Human against Human:

![Elo of the hourly checkpoints, Human vs Human](docs/readme/bb2025_elo.png)

After 12 hours, over every pair of teams with the two bots swapping teams, the network scores
**0.92 against our stock bot** (809 wins, 94 draws, 27 losses in 930 games; touchdowns
1,650–139, a margin of +1.6 per game). With the network playing both sides, the teams rank:

![Team ranking after 12 hours](docs/readme/bb2025_teams.png)

Skaven, Amazon and Norse come out on top, Halfling, Gnome and Goblin at the bottom (4,650 games,
± 70 Elo per team). This ranks the teams under the network's play, not under expert play. Two
games of that round robin, the top two teams (Amazon 0–2 Skaven) and the biggest upset (Amazon
0–1 Gnome):

[![Amazon against Skaven: click to play](docs/readme/bb2025_top_match.png)](docs/readme/bb2025_top_match.gif) [![Amazon against Gnome: click to play](docs/readme/bb2025_upset.png)](docs/readme/bb2025_upset.gif)

*Click a picture to play the game (animated GIFs, about 1.3 MB each).*

There is no strong outside opponent for BB2025 (botbowl and Drefsante play BB2016 only), so its
strength is measured against our stock bot and against its own earlier networks.

### How the network was chosen

The value network decides the strength. BB2016, Elo against the stock bot and earlier checkpoints:

| Value network | Elo reached |
|---|---|
| small MLP on the input bits, 512×64 / 512×512 (for comparison) | levels off at ~1,165 |
| Deep Sets 64 wide | ~1,580 |
| Deep Sets 128 wide | ~1,615 after 9 h |
| Deep Sets 128 wide + pair terms (the run above) | ~1,640 after 17 h |

The small MLP scored 0.51 against botbowl's scripted bot inside botbowl. Every experiment:
`docs/experiments.md`.

## How it learns

### LUGL

LUGL is introduced in *Local Updates, Global Learning (LUGL): Playing Games with non-incremental
Learners*, D. Milec, S. Samothrakis, M. Fairbank and D. J. N. J. Soemers, IEEE Transactions on
Games, 2026 ([paper](https://repository.essex.ac.uk/43784/1/LUGL.pdf)). It separates collecting
experience from fitting a model:

1. **Local updates.** Self-play games update a finite table of values with ordinary tabular
   rules. During play a position's value is its table entry if it has one, otherwise the model's
   prediction.
2. **Global learning.** The table becomes a supervised data set (position → table value) and a
   model is fitted to it, which generalises to positions the table has never seen.
3. The table is then discarded and rebuilt, with the new model as the fallback.

### Our version for Blood Bowl

Blood Bowl has dice everywhere, long games, and almost every position is new. So:

- **Exact-dice expectimax backups.** The side to move scores each candidate action as
  Q(a) = Σ P(o) · V(child after outcome o), with every distinct dice outcome of the action and its
  exact probability (branches under 1% are folded into their most likely continuation). Values
  are from the side to move, negated across a turn change (zero-sum).
- **Macro actions.** An action is a whole player activation (move along the safest path, block,
  blitz, pass, hand-off), so a turn is a handful of decisions instead of hundreds of steps.
- **Double estimates.** Each table entry keeps two estimates; one picks the best action and the
  other scores it (double Q-learning), which removes the overestimation of a max over noisy values.
- **Gaussian table entries.** An entry starts from the network's value with variance τ² (the
  network's error, estimated online); each backup target carries its own variance. One visit is
  enough to use an entry.
- **A continuous learner.** A JAX process (`gpu/learner.py`) trains the network all the time on a
  replay buffer that self-play streams new and older table entries into, and publishes weights
  every 20 s; the players swap them in. Tables still rotate (every 2,000 games) and older ones are
  kept, each sample weighted by 1/(variance + d² + e²): d² how stale the table is, e² the network's
  own error. So the local/global split of LUGL remains.
- **Mirror symmetry** (`--sym`). A position and its mirror image (top–bottom) share one table
  entry, and the network is trained on every position and its mirror image, so it plays the
  same in either frame (the botbowl bridge and the round robins play without `--sym`).
- **Exploration per game.** Game g uses ε-greedy with ε from `--explore-list`, so a share of games
  is played greedily from start to end.
- **Parallel self-play** on all cores; each game's table increments are merged exactly.

### The reward

There is one reward: the **final touchdown difference**, given when the game ends. No reward for
blocks, injuries, ball possession or field position, and no discounting.

For a position s with side p to move, the value is the expected final score difference from p's
view, which the network splits into what is already on the scoreboard and what is still to come:

    V(s) = (touchdowns of p − touchdowns of p's opponent, now) + f(s)
    f(s) = the network's estimate of the touchdown difference still to come (0 before training)

Backups use the same quantity everywhere, zero-sum:

    Q(a) = Σ_o P(o) · v(s_o)
    v(s_o) =  final difference                     if the game is over after outcome o
              table estimate (double estimate)     if s_o is in the table
              current difference + f(s_o)          otherwise
    negated when the side to move in s_o is the opponent

The learner fits f to the backed-up targets minus the current difference. In the mini games the
reward is the same; since the first touchdown ends the game, it is +1, 0 or −1.

So the agent maximises its **expected touchdown margin**, not its chance of winning: it will take
a risk that adds a little to its expected margin even if it slightly lowers its chance of winning.
Scores reported in this README are wins and draws (score = (W + D/2) / games); the touchdown
margin per game is shown next to them.

### The value network: Deep Sets with exact geometry and pair terms

A Blood Bowl position is a set of players plus a few game facts, so the network is built on the
players:

    V = ρ( Σ φ(own players), Σ φ(opponents), max φ(own), max φ(opponents),
           Σ ψ(pairs by own player), Σ ψ(pairs by opponent), max ψ(...), max ψ(...),  game bits )

- **φ (each player, 103 inputs in BB2016):** own or opponent; standing / prone / stunned; can
  still act; stat thresholds and skills; tackle zones on its square; carrier; **exact geometry**:
  one-hot x and y, distance to the sideline, the offset to the ball as numbers and one-hot
  (clipped to ±3). φ is 103 → 64 → 64, ReLU.
- **ψ (each ordered pair within 2 squares):** φ of both players, one-hot dx and dy, adjacent, and
  the offset as numbers → 32 → 32. This is what tells the network who marks whom, who is
  assisting a block, and how tight a cage is. (`--pair-radius 99` relates every pair: slower,
  no better on the mini game.)
- **ρ:** the pooled sums and maxima (own and opponent separately) plus 67 game inputs (turn,
  half, score difference, re-rolls, used once-per-turn actions, weather, the loose ball) →
  64 → 64 → 1. The output is the expected final touchdown difference minus the current one.

![The input for a real BB2016 position](docs/bitplanes.png)

*The bits the player vectors are decoded from, for one real position (`make bitplanes`). The
network never sees which team or race a player belongs to, only stats, skills and where things
are, so one network plays every BB2025 team.*

**Speed.** Each decision values every dice outcome of every action, about 300–1,200 child
positions. Rust evaluates the network itself (`src/dsets.rs`):
- the players are read straight from the game state as compact exact keys; the input bits are
  built only for the positions that go to the learner;
- a player's φ depends only on that player, and a pair's ψ only on the two players and their
  offset, so both are cached per thread (97% and 95% of them repeat between positions);
- ψ's first layer is split into a part per player (stored with φ), a part per offset (a table)
  and the bias, so a new pair costs 32 additions plus ψ's second layer.

On one thread a child position costs about 7 µs with Deep Sets and about 13 µs with pairs within
2 squares (before these changes: 20 and 33 µs); self-play with a Deep Sets + pairs network went
from 1.8 to 4.1 games/s per thread (`make bench-selfplay`, `make rel-bench`). Rust and JAX agree
to ~1e-5 on real positions (`make ds-check`). Cache sizes per thread: `BB_DS_CACHE` (65,536
players) and `BB_DS_PCACHE` (262,144 pairs).

## Playing and evaluating

**In our engine** (fast; both sides alternate; score = (W + D/2) / games):

    make tournament                                    # random vs stock vs MODEL, Elo
    target/release/blood_bowl_rl play --ruleset bb2016 --sym --home-bot agent:outputs/bb2016/latest.net --away-bot stock --games 200
    make watch                                         # one game as text

**In botbowl** (the real test against outside bots; ~8 s per game):

    make bb-scripted ARGS="--games 40"                 # MODEL vs botbowl's scripted bot
    make gif GIF_HOME=rust:agent:outputs/bb2016/latest.net GIF_AWAY=scripted

`bridge/match.py --bot` is ours (`stock`, `agent:FILE`); `--opp` is `scripted`, `random`,
`drefsante` (below) or `rust:SPEC` (any of our bots, also through the bridge).

**Drefsante**, Frederic Bair's rule-based bot that won Bot Bowl IV and V, is the strongest known
BB2016 bot. It is a Java program and is not redistributed here, and it cannot be downloaded
automatically: `make setup` ends by saying what to do (`make drefsante-help`):
1. download its latest release (v0.8, April 2025) from https://drefsante.blogspot.com/2025/ and
   unzip it into `ext/drefsante/` (`bloodbowl-0.8.jar`, `drefsante_bot.py`, `drefsante_bot.cfg`);
2. install Java 20 or newer (`brew install openjdk@21` on macOS, `apt install openjdk-21-jdk` on
   Linux, or https://adoptium.net), or unpack a JDK as `ext/jdk/current`, which is used first.
Then `make drefsante` (installs pyjnius, through which the bot calls Java, and checks everything)
and `make bb-drefsante`. Inside botbowl Drefsante plays a little weaker than in its own program,
by its author's note. Once it is there, new BB2016 runs evaluate every checkpoint against both
scripted and Drefsante (`--bbbot-opps`), on one chart. For a run that is already going:

    make bbbot RUN=outputs/bb2016 OPP=drefsante ALL=1     # every checkpoint so far, then each new one

It writes its own results file (`bbbot/results_drefsante.csv`), so it runs next to the run's own
watcher without stopping anything; the chart `bbbot/bbbot.pdf` shows both opponents.

**Final evaluation**, after training has stopped (Ctrl-C): the run's newest network
(`latest.net`, newer than the last hourly checkpoint) against both bots, 200 games each, using
the whole machine:

    make final-eval RUN=outputs/bb2016 GAMES=200      # -> outputs/bb2016/final/summary.txt, results.csv, a GIF per opponent

## Rulesets

Each edition has its own rules code and data folder (races, teams, formations, league rules).
Without `--mini` or `--ruleset bb2025` the game is BB2016.

| Ruleset | Data | What |
|---|---|---|
| `--ruleset bb2016` (default) | `data/bb2016/` | BB2016 exactly as botbowl plays it, botbowl's Human team; checked against botbowl |
| `--ruleset bb2025` | `data/bb2025/` | Blood Bowl 2025 core rules, all 31 teams and all 94 skills and traits (`docs/bb2025.md`, `docs/bb2025_skills.md`) |
| `--mini` | `data/mini/` | small games solved exactly (below) |

**BB2016 as botbowl plays it:** 26×15 pitch, 8 turns per half, weather, FAME, the kick-off table,
botbowl's formations, the BB2016 pass range table with interceptions, chain pushes, crowd pushes
and throw-ins as botbowl does them, one team re-roll per turn and skill re-rolls. Not simulated
(the bridge ends those turns at once): the Blitz and Quick Snap kick-off results, Perfect Defence
re-organisation; our bots never foul (opponents can).

**BB2025 trains on all 31 teams.** `data/bb2025/teams/` holds a typical 1,000k starting build
for every race (`scripts/make_bb2025_teams.py`). Each self-play game draws a random pair of them
(`--team-pool DIR`, or `none`), and the table key includes both teams. Every 12 hours of training
(`--team-elo-every-h`), in a background process on `--team-threads` threads while training goes
on, the current network is measured over all 31 teams (about 6,500 games):
- **All-teams strength** (`elo_all_teams.pdf`): the network against the stock bot and against
  the network of the previous round, 2 games for every pair of teams (`--versus-games`) with the
  two bots swapping teams, so team strength cancels. This is the curve that says whether play
  with every team improves: Elo with stock = 1000, each round = the round before + the gain
  measured head to head.
- **Team ranking** (`elo_teams.pdf`): a round robin with the network on both sides, 10 games per
  pair (`--team-games`; 300 games per team, about ± 20 Elo). It ranks the teams under the
  network's play; it does not measure improvement. Two of its games are replayed and drawn as
  GIFs: the top two teams against each other, and the biggest upset (the decisive game whose
  loser did best overall relative to its winner).
The hourly checkpoint Elo (`checkpoints/elo_progress.pdf`) is Human against Human.

    outputs/bb2025/teams/  net_12h.net  12h/matches.csv  12h/versus.csv  12h/top_match.gif  12h/upset.gif
                           elo_all_teams.pdf  elo_teams.pdf (+ .png, .csv)

Any game in our engine, any ruleset, can be drawn the same way:
`blood_bowl_rl film --ruleset bb2025 --home F --away F --home-bot B --away-bot B --out g.json`
then `python3 bridge/gif.py --film g.json --out g.gif`.

`elo_teams.pdf` page 1 is the latest ranking (Elo, average team = 1000, ± 1 s.e.; icons from
`assets.zip`, generic CC BY 3.0 icons from game-icons.net; credits in its
`bb2025/icons/ATTRIBUTION.md`), page 2 how each team's rating
moves between round robins. Any network can be ranked the same way:
`make team-elo TEAM_MODEL=F.net`. The new actions are all simulated (fouls, Stab, Projectile
Vomit, Breathe Fire, Hypnotic Gaze, Chainsaw, Throw / Kick Team-mate, bombs, Ball & Chain, punts,
Hail Mary passes). Choices our own coach makes during an activation are declared with the action,
so the agent learns them; the opponents' choices during our turn follow fixed rules.
`make test-bb2025` runs at least one rule test per skill, comparing exact outcome probabilities
with the dice arithmetic of the rule.

## The botbowl bridge

`bridge/` plays our bots inside botbowl. The Rust process (`blood_bowl_rl serve`) receives the
position at the start of each of our activations and returns one macro action;
`bridge/bbbridge.py` plays it out as botbowl actions and answers botbowl's other prompts
(re-rolls, block dice, push square, follow-up, set-up, kick placement, touchback, high kick,
interceptor) with the same rules our engine uses.

**Check mode** (`make bb-check`) compares, after each of our activations, what botbowl did with
every outcome our engine predicts for that action: turnover and touchdown rates per kind of
action (z-scores), a calibration table of P(turnover), and any position our engine never
predicts. It found two differences, both fixed (a block re-roll when the defender chose the die,
and botbowl's throw-in rule); over 11,000 activations every kind of action now agrees within
chance.

## Mini games solved exactly

The method was developed, and the value network chosen, on small games that can be solved
exactly, so learners can be scored against optimal play. `--mini` uses the same engine with a
`--w × --h` pitch (default 7×4), one half of `--turns` turns per team (default 2), no armour or
injuries, no kick-off (teams start in lines, ball loose in the centre), and the first touchdown
wins. Rosters are in `data/mini/teams/`.

- **Solving.** `make solve-mini` (1v1, 7×4, ~20 s) and `make solve-2v2` (Human Blitzer + Catcher
  vs Orc Blitzer + Goblin, 6×3, 2 turns, pruned actions, ~3–5 × 10⁷ positions, 10–25 minutes,
  12 bytes per position on disk; `ARGS="--w 5"` for the 17-million-position 5×3 game). The solver
  is a memoised expectimax with every dice outcome enumerated exactly. `make count-2v2` measures
  the state space; `RESERVE=N` pre-allocates N million positions.
- **Scoring.** Regret: touchdowns lost per decision by choosing with a model's values, on 3,000
  fixed decision positions; also the share of optimal choices and R² of the exact child values.
  `BB_SCORE_RUN=<train-auto run> blood_bowl_rl induce <mini flags> --solution F --states 3000`
  scores every checkpoint of a real training run (`exact_scores.csv`).
- **The value network on the mini game:** `make ds-mini` trains Deep Sets and Deep Sets + pairs
  through the real trainer for equal time (`DS_MIN=60` minutes each, 2 seeds) and scores them.
  On the 5×3 game, 7 minutes per run: Deep Sets regret 0.009, the small MLP 0.013; pairs
  tie with Deep Sets at equal time and learn more per game. The full set of experiments (depth-2
  targets, EMA, distillation from a conv net, PPO, growing networks, n-tuple networks, attention,
  every-pair relations) is in `docs/experiments.md`.
- **Feature induction** (`make induce-1v1`, `make induce-2v2`): which small set of hand features
  gives a table that plays as well as one keyed by the exact position? Beam search over
  (feature, cap) pairs, scored by the regret of the cell averages (`search.csv`), then validated
  by real table learning (`learning.csv`). Features are in `raw_features` in `src/induce.rs`.
- **Value fits on the input bits** (`make planes-1v1`, `planes-2v2`): linear and MLP fits to the
  exact values, on held-out positions. 2v2 5×3: linear R² 0.58, regret 0.045; MLP 256 units R²
  0.81, regret 0.0065.
- **Learners against the solution** (`make rl-1v1`, `rl-2v2`): table, table + MLP (the LUGL
  method), MLP alone by Q-learning, distributional and bootstrapped MLPs, and the continuous
  table + MLP. 2v2 5×3 after 4,000 games: table 0.069, table + MLP 0.016, MLP alone 0.019 (6×
  slower).
- **Mirror symmetry** (`make symcheck-2v2`): the rules are symmetric under y → h−1−y, but the
  engine's tie-breaks are not. `--sym` makes every decision in the canonical frame, which fixes
  the convention and lets mirror images share one key (1.62× fewer positions; 2v2 5×3:
  16,981,707 → 10,493,288).

## Speed

`make bench` on the 2-core development machine:

| Step | Rate |
|---|---|
| Full game, stock vs stock | 45 games/s |
| Exact solve, 1v1 mini (complete, 1.0M positions) | 48,700 positions/s |
| Exact solve, 2v2 mini (first 3M positions) | 59,000 positions/s |
| Self-play, full game, one thread, random Deep Sets + pairs network | 4.1 games/s |

`make bench-selfplay` times self-play alone (BB2016, `--sym`, one thread, a random Deep Sets +
pairs network) and prints a checksum of everything the games produce (table keys, inputs,
targets), so engine or speed changes can be checked for unchanged results. Reference:
`d0f2b84c875e7fa78c52d1d6d20af03a ca9f8165b56eb702 24.561358`. `make rel-bench` times the network
evaluator alone. Binaries are built with `-C target-cpu=native` (`.cargo/config.toml`; remove it
to copy binaries between machines).

## Layout

```
src/        engine (game.rs, bb16.rs, bb25/ for BB2025, actions.rs), bots (agents.rs, learn.rs),
            training (train_auto.rs, learner.rs), value network (net.rs, dsets.rs, planes.rs),
            Elo (ckpt.rs: checkpoints; teams.rs: BB2025 round robin), exact solver and research
            tools (solver.rs, induce.rs, rl.rs, cont.rs, mlp.rs), bridge server (serve.rs)
gpu/        the continuous JAX learner (learner.py)
bridge/     botbowl bridge (bbbridge.py), matches (match.py), game GIFs (gif.py)
data/       bb2016/, bb2025/ (31 races and teams), mini/; each with races/, teams/, rules.toml
assets.zip  files the charts use, read in place: the BB2025 team icons (bb2025/icons/)
docs/       readme/ (the charts and GIFs above, make readme), bitplanes, bb2025.md, bb2025_skills.md, experiments.md (+ experiments/)
scripts/    plot.py, plot_elo.py (charts), ds_check.py, ds_mini.sh, plot_ds_mini.py, bitplanes.py,
            make_bb2025_teams.py, make_team_icons.py
test/       integration tests (make test)
models/     each run copies its latest network here
outputs/    run outputs
```

All commands and options: `target/release/blood_bowl_rl help`; all targets: `make help`.
Charts are PDFs drawn by matplotlib (`scripts/plot.py`, from the `.json` next to each PDF).
