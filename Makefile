# Blood Bowl self-play learner (Deep Sets + pair terms value network, exact-dice expectimax).
# Requires Rust >= 1.85 (https://rustup.rs) and, for training, `make jax` (or `make botbowl jax`).
# Extra options for any target:   make train-bb2016 ARGS="--threads 16"
BIN     := target/release/blood_bowl_rl
ARGS    ?=
# Millions of positions to pre-reserve when solving (0 = grow as needed; see README)
RESERVE ?= 0
MINI2V2 := --mini --w 6 --h 3 --turns 2 --pruned --eps 0.01 --home data/mini/teams/home2.toml --away data/mini/teams/away2.toml
SOL2V2  := outputs/solutions/2v2_6x3_t2.bin
SOL2V2S := outputs/solutions/2v2_6x3_t2_sym.bin

BOTBOWL_DIR ?= ext/botbowl
VENV ?= .venv
PY := $(VENV)/bin/python
# the network every bot target plays with: the latest BB2016 network by default
MODEL ?= outputs/bb2016/latest.net
BBAGENT ?= agent:$(MODEL)
# value network width (--width) for the training targets
WIDTH ?= 64
# pair network width (--pair-width)
PWIDTH ?= 32

.PHONY: setup drefsante drefsante-help help build test bench sniff validate clean zip clean-macos botbowl jax ds-check \
        train-bb2016 train-bb2025 test-bb2025 team-elo plot-elo bbbot final-eval readme bb2025-teams bitplanes play-bb2025 \
        tournament watch bb-scripted bb-random bb-baseline bb-check bb-watch gif drefsante-check bb-drefsante \
        bench-selfplay rel-bench solve-mini count-2v2 solve-2v2 induce-1v1 induce-2v2 planes-1v1 planes-2v2 \
        rl-1v1 rl-2v2 rl-2v2-sym symcheck-2v2 solve-2v2-sym planes-2v2-sym count-2v2-sym ds-mini

help:
	@echo "make build        compile (release)"
	@echo "make test         unit/integration tests (~30 s)"
	@echo "make sniff        quick end-to-end check, including one minute of training (~3 min)"
	@echo "make bench        speed benchmark; compare the rates between machines"
	@echo "--- training (BB2016 is botbowl's ruleset, BB2025 real Blood Bowl) ---"
	@echo "make setup          everything from scratch: botbowl, JAX, matplotlib, the build (needs uv); then how to add Drefsante"
	@echo "make botbowl jax    clone botbowl into ext/botbowl, create .venv with uv, install botbowl and JAX"
	@echo "make train-bb2016   train on BB2016 (Deep Sets + pairs, continuous JAX learner) -> outputs/bb2016"
	@echo "make train-bb2025   train on BB2025 with all 31 teams -> outputs/bb2025"
	@echo "                    (WIDTH=128 / PWIDTH=64 for wider networks; ARGS=\"--threads N\" etc.)"
	@echo "make plot-elo RUN=DIR    redraw a run's Elo charts from its CSV files"
	@echo "make bbbot RUN=DIR [OPP=scripted,drefsante] [ALL=1] [SEARCH=depth=2] [STRIDE=N]   a BB2016 run's checkpoints inside botbowl, next to a running run"
	@echo "make final-eval RUN=DIR [GAMES=200]   after training: latest.net vs scripted and Drefsante -> DIR/final/"
	@echo "make readme              copy the latest charts and GIFs of outputs/bb2016 and outputs/bb2025 into docs/readme/"
	@echo "make team-elo TEAM_MODEL=F   every BB2025 team against every other with one network (outputs/team_elo)"
	@echo "--- playing (MODEL=F.net, default outputs/bb2016/latest.net) ---"
	@echo "make tournament   BB2016 Elo: random vs stock vs MODEL"
	@echo "make watch        watch MODEL play the stock bot (BB2016, text)"
	@echo "make bb-scripted  MODEL vs botbowl's scripted bot, inside botbowl (20 games)"
	@echo "make bb-random    MODEL vs botbowl's random bot, inside botbowl"
	@echo "make bb-baseline  our hand-written stock bot vs botbowl's scripted bot (reference)"
	@echo "make bb-check     compare botbowl's results with our engine's predictions"
	@echo "make gif          one botbowl game as outputs/game.gif (GIF_HOME, GIF_AWAY, GIF_SEED: any bots)"
	@echo "make drefsante    set up Drefsante (Bot Bowl IV, V winner): what to download by hand, then a check"
	@echo "make drefsante-check / bb-drefsante   check it / MODEL against it inside botbowl"
	@echo "make play-bb2025  stock vs stock under BB2025"
	@echo "--- mini games, solved exactly (--mini; data in data/mini) ---"
	@echo "make solve-mini   exact solution of the 1v1 mini game (7x4, 2 turns, ~20 s)"
	@echo "make solve-2v2    exact solution of the 2v2 mini game (6x3, 2 turns) -> $(SOL2V2)   [long, big RAM]"
	@echo "make ds-mini      Deep Sets vs Deep Sets + pairs through train-auto, scored against the solution"
	@echo "make induce-1v1 / induce-2v2   feature induction against the exact solution"
	@echo "make planes-1v1 / planes-2v2   linear and MLP value fits on the input bits vs the exact solution"
	@echo "make rl-1v1 / rl-2v2 / rl-2v2-sym   table, table+mlp, mlp, mlp-dist, mlp-boot learning vs the solution"
	@echo "make symcheck-2v2 is the 2v2 game mirror-symmetric (y -> h-1-y)?"
	@echo "make count-2v2-sym / solve-2v2-sym / planes-2v2-sym   the same with mirror images sharing one key"
	@echo "--- tools ---"
	@echo "make ds-check     Rust and JAX give the same network values (needs make jax)"
	@echo "make bench-selfplay   single-thread self-play speed and a result checksum (BB2016)"
	@echo "make rel-bench    speed of the Deep Sets evaluator"
	@echo "make test-bb2025  the BB2025 rule tests (every skill, exact probabilities)"
	@echo "make bitplanes    figure of the network input for a real position (docs/bitplanes.pdf/.png)"
	@echo "make bb2025-teams rewrite data/bb2025/teams from scripts/make_bb2025_teams.py"
	@echo "make validate     check every roster"
	@echo "make zip          package the project (no build outputs)"
	@echo "make clean-macos  delete macOS ._* and .DS_Store files (they break loading data/)"

# remove macOS metadata files (._name, .DS_Store) left by copying from a Mac; they break loading data/
clean-macos:
	find . -type f \( -name '._*' -o -name '.DS_Store' \) -not -path './.git/*' -print -delete

build:
	cargo build --release

test:
	cargo test --release

bench: build
	@echo "== play: BB2016, stock vs stock" && $(BIN) play --ruleset bb2016 --home-bot stock --away-bot stock --games 40 $(ARGS)
	@echo "== solve: 1v1 mini game, complete" && $(BIN) solve --mini $(ARGS)
	@echo "== solve: 2v2 mini game, first 3M positions" && $(BIN) solve $(MINI2V2) --limit-m 3 $(ARGS)
	@echo "== induce: 1v1 (dataset, key search, table learning)" && $(BIN) induce --mini --pruned --states 800 --max-feats 3 --games 600 --every 300 --out outputs/bench_induce $(ARGS)
	@echo "== self-play: BB2016, one thread, random Deep Sets network" && $(BIN) bench-selfplay --ruleset bb2016 --sym --games 4 $(ARGS)
	@echo "== Deep Sets evaluator" && $(BIN) rel-bench --decisions 100 $(ARGS)

sniff: build test
	$(BIN) play --games 20 $(ARGS)
	$(BIN) induce --mini --pruned --states 800 --max-feats 5 --games 1500 --every 300 --out outputs/sniff_induce_1v1 $(ARGS)
	$(BIN) train-auto --ruleset bb2016 --sym --max-minutes 1 --eval-every 50 --eval-games 4 --ckpt-every-min 0.5 --ckpt-games 4 --ckpt-threads 1 --python $(PY) --out outputs/sniff_full --overwrite $(ARGS)

solve-mini: build
	$(BIN) solve --mini --save outputs/solutions/1v1_7x4_t2.bin $(ARGS)

count-2v2: build
	$(BIN) count $(MINI2V2) $(ARGS)

solve-2v2: build
	$(BIN) solve $(MINI2V2) --reserve-m $(RESERVE) --save $(SOL2V2) $(ARGS)

# Deep Sets vs Deep Sets + pairs through the real trainer, equal time, against the 2v2 solution
DS_MIN ?= 60
ds-mini: build
	W=6 MIN=$(DS_MIN) PY=$(PY) scripts/ds_mini.sh outputs/ds_6x3
	$(PY) scripts/plot_ds_mini.py outputs/ds_6x3

induce-1v1: build
	$(BIN) induce --mini --pruned --states 3000 --max-feats 8 --games 4000 --out outputs/induce_1v1 $(ARGS)

planes-1v1: build
	$(BIN) induce --mini --pruned --states 3000 --planes --out outputs/planes_1v1 $(ARGS)

planes-2v2: build
	$(BIN) induce $(MINI2V2) --solution $(SOL2V2) --states 3000 --planes --out outputs/planes_2v2 $(ARGS)

rl-1v1: build
	$(BIN) induce --mini --pruned --states 3000 --rl --games 4000 --every 250 --out outputs/rl_1v1 $(ARGS)

rl-2v2: build
	$(BIN) induce $(MINI2V2) --solution $(SOL2V2) --states 3000 --rl --games 4000 --every 250 --out outputs/rl_2v2 $(ARGS)

rl-2v2-sym: build
	$(BIN) induce $(MINI2V2) --sym --solution $(SOL2V2S) --states 3000 --rl --games 4000 --every 250 --out outputs/rl_2v2_sym $(ARGS)

symcheck-2v2: build
	$(BIN) symcheck $(MINI2V2) --positions 3000 $(ARGS)

count-2v2-sym: build
	$(BIN) count $(MINI2V2) --sym $(ARGS)

solve-2v2-sym: build
	$(BIN) solve $(MINI2V2) --sym --save $(SOL2V2S) $(ARGS)

planes-2v2-sym: build
	$(BIN) induce $(MINI2V2) --sym --solution $(SOL2V2S) --states 3000 --planes --out outputs/planes_2v2_sym $(ARGS)

induce-2v2: build
	$(BIN) induce $(MINI2V2) --solution $(SOL2V2) --states 3000 --max-feats 12 --beam 4 --games 4000 --every 500 --out outputs/induce_2v2 $(ARGS)

tournament: build
	$(BIN) tournament --ruleset bb2016 --sym --bots random,stock,agent:$(MODEL) --games 100 $(ARGS)

watch: build
	$(BIN) watch --ruleset bb2016 --sym --home-bot agent:$(MODEL) --away-bot stock $(ARGS)

validate: build
	$(BIN) validate data/bb2016/teams/*.toml
	$(BIN) validate data/mini/teams/*.toml --mini
	$(BIN) validate data/bb2025/teams/*.toml --ruleset bb2025

clean:
	cargo clean
	find outputs -mindepth 1 ! -name README.md -exec rm -rf {} +
	find models -name '*.net' -delete

zip:
	rm -f ../blood_bowl_rl.zip && zip -qr ../blood_bowl_rl.zip . -x 'target/*' 'outputs/*/*' 'outputs/*.log' 'models/*.net' 'ext/*' '.venv/*' '*/__pycache__/*' 'outputs/bridge_*.err'
	@echo "wrote ../blood_bowl_rl.zip"

# ---------------------------------------------------------------- Bot Bowl (BB2016)
# everything training and evaluation need, from scratch (needs uv: https://docs.astral.sh/uv/)
setup: botbowl jax build
	-$(MAKE) drefsante

# Drefsante and Java cannot be fetched automatically: install pyjnius, then check, or say what to do
drefsante: $(PY)
	@uv pip install -q --python $(PY) pyjnius
	@if ls ext/drefsante/*.jar > /dev/null 2>&1 && [ -f ext/drefsante/drefsante_bot.py ]; then \
	  BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/drefsante.py || true; \
	else $(MAKE) -s drefsante-help; fi

drefsante-help:
	@echo ""
	@echo "=== Drefsante (Bot Bowl IV and V winner): two manual steps =============================="
	@echo "1. Download its latest release (v0.8, April 2025) from the author's blog:"
	@echo "     https://drefsante.blogspot.com/2025/   (Google Drive link in the post)"
	@echo "   and unzip it into ext/drefsante/  (bloodbowl-0.8.jar, drefsante_bot.py, drefsante_bot.cfg)"
	@echo "2. Install Java 20 or newer:"
	@echo "     macOS:  brew install openjdk@21   (or the installer from https://adoptium.net)"
	@echo "     Linux:  sudo apt install openjdk-21-jdk   (or https://adoptium.net)"
	@echo "   or unpack a JDK into ext/jdk/ and link it as ext/jdk/current (used before any other Java)"
	@echo "Then:  make drefsante-check"
	@echo "   and every new checkpoint of a BB2016 run also plays Drefsante in the background;"
	@echo "   for a run already going:  make bbbot RUN=outputs/bb2016 OPP=drefsante ALL=1"
	@echo "========================================================================================="

botbowl:
	@command -v uv > /dev/null || { echo "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh  (or pip install uv)"; exit 1; }
	mkdir -p ext
	[ -d $(BOTBOWL_DIR) ] || git clone --depth 1 https://github.com/njustesen/botbowl.git $(BOTBOWL_DIR)
	[ -d $(VENV) ] || uv venv $(VENV)
	uv pip install --python $(PY) -r bridge/requirements.txt

UNAME := $(shell uname -s)
JAXPKG := $(if $(filter Darwin,$(UNAME)),jax,jax[cuda12])

jax:
	@command -v uv > /dev/null || { echo "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh  (or pip install uv)"; exit 1; }
	[ -d $(VENV) ] || uv venv $(VENV)
	uv pip install --python $(PY) "$(JAXPKG)" optax numpy
	$(PY) -c "import jax; print('JAX devices:', jax.devices())"

# Rust and JAX must give the same values for the same network (both architectures)
ds-check: build
	for r in "--ruleset bb2016" "--ruleset bb2025 --home data/bb2025/teams/orc.toml --away data/bb2025/teams/skaven.toml"; do for a in dsets dspairs; do \
	  $(BIN) ds-check $$r --out outputs/ds_check && \
	  DS_ARCH=$$a $(PY) scripts/ds_check.py outputs/ds_check && \
	  $(BIN) ds-check $$r --out outputs/ds_check --model outputs/ds_check/model.net || exit 1; \
	done; done

# Deep Sets + pair terms, continuous JAX learner, from scratch; runs until stopped
train-bb2016: build $(PY)
	$(BIN) train-auto --ruleset bb2016 --sym --explore-list 0.2,0.1,0.05,0.001,0 --width $(WIDTH) --pair-width $(PWIDTH) --python $(PY) --out outputs/bb2016 $(ARGS)

# BB2025 (real Blood Bowl), all 31 teams; Elo against stock and its own checkpoints, team round robins
train-bb2025: build $(PY)
	$(BIN) train-auto --ruleset bb2025 --sym --explore-list 0.2,0.1,0.05,0.001,0 --width $(WIDTH) --python $(PY) --out outputs/bb2025 $(ARGS)

bb-scripted: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/match.py --bot $(BBAGENT) --opp scripted --games 20 $(ARGS)

bb-random: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/match.py --bot $(BBAGENT) --opp random --games 20 $(ARGS)

bb-baseline: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/match.py --bot stock --opp scripted --games 20 $(ARGS)

# compare what botbowl does after each of our activations with our engine's predicted outcomes
bb-check: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/match.py --bot $(BBAGENT) --opp rust:stock --games 20 --check --quiet $(ARGS)

bb-watch: build
	$(BIN) watch --ruleset bb2016 --home-bot $(BBAGENT) --away-bot stock $(ARGS)

# one full botbowl game as an animated GIF (outputs/game.gif); any bots: scripted, random, rust:SPEC
GIF_HOME ?= scripted
GIF_AWAY ?= rust:stock
GIF_SEED ?= 1
gif: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/gif.py --home $(GIF_HOME) --away $(GIF_AWAY) --seed $(GIF_SEED) --out outputs/game.gif $(ARGS)

# Drefsante (Bot Bowl IV and V winner): put its release in ext/drefsante, see bridge/drefsante.py
drefsante-check:
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/drefsante.py

bb-drefsante: build
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/match.py --bot $(BBAGENT) --opp drefsante --games 20 $(ARGS)

# the network's input for one real position: docs/bitplanes.pdf (+ .png for the README)
bitplanes: build
	$(BIN) planes-figure --ruleset bb2016 --seed 3 --moves 60 --out docs/bitplanes.json
	$(PY) scripts/bitplanes.py docs/bitplanes.json
	$(BIN) planes-figure --ruleset bb2025 --home data/bb2025/teams/orc.toml --away data/bb2025/teams/skaven.toml --seed 3 --moves 60 --out docs/bitplanes_bb2025.json
	$(PY) scripts/bitplanes.py docs/bitplanes_bb2025.json

test-bb2025:
	cargo test --release --lib bb25
	cargo test --release --test bb2025

TEAM_MODEL ?= outputs/bb2025/latest.net
team-elo: build
	$(BIN) team-elo --ruleset bb2025 --model $(TEAM_MODEL) --games 10 --out outputs/team_elo $(ARGS)

RUN ?= outputs/bb2016
plot-elo:
	$(PY) scripts/plot_elo.py $(RUN)

bb2025-teams:
	$(PY) scripts/make_bb2025_teams.py

# BB2016 checkpoints of RUN inside botbowl against OPP (scripted, drefsante or both: scripted,drefsante);
# ALL=1: every checkpoint, not only the newest. Safe next to a running run; it keeps following
# new checkpoints until the run finishes. train-auto starts this itself for new runs.
BBBOT_GAMES ?= 100
OPP ?= scripted
ALL ?=
# SEARCH=depth=2: the agent looks one decision deeper (own chart lines); STRIDE=N: every Nth checkpoint
SEARCH ?=
STRIDE ?= 1
bbbot:
	BOTBOWL_DIR=$(BOTBOWL_DIR) nice -n 10 $(PY) bridge/watch.py $(RUN) --opp $(OPP) --games $(BBBOT_GAMES) $(if $(ALL),--all) $(if $(SEARCH),--search $(SEARCH)) --stride $(STRIDE) $(ARGS)

# after training: one network (RUN/latest.net, or MODEL_FINAL=F.net) against scripted and Drefsante,
# GAMES games each, on the whole machine -> RUN/final/summary.txt
GAMES ?= 200
FINAL_OPP ?= scripted,drefsante
final-eval:
	BOTBOWL_DIR=$(BOTBOWL_DIR) $(PY) bridge/final_eval.py $(RUN) --games $(GAMES) --opp $(FINAL_OPP) $(if $(MODEL_FINAL),--model $(MODEL_FINAL)) $(ARGS)

# the README's results: charts and GIFs of the two default runs, copied into docs/readme/
RUN16 ?= outputs/bb2016
RUN25 ?= outputs/bb2025
readme:
	$(PY) scripts/readme_assets.py $(RUN16) $(RUN25)

play-bb2025: build
	$(BIN) play --ruleset bb2025 --home-bot stock --away-bot stock --games 200 $(ARGS)

# single-threaded self-play speed (and a checksum to check that engine changes alter nothing)
bench-selfplay:
	cargo run --release -- bench-selfplay --ruleset bb2016 --sym --games 10 $(ARGS)

rel-bench: build
	$(BIN) rel-bench $(ARGS)
