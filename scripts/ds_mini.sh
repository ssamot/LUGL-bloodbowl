#!/bin/sh
# Deep Sets (--arch dsets) vs Deep Sets + pair terms (--arch dspairs) through the real trainer
# (train-auto + JAX learner) on a 2v2 mini game, equal wall-clock time per run, scored against
# the exact solution.
#   W=6 MIN=60 SEEDS="1 2" scripts/ds_mini.sh outputs/ds_6x3
#   python3 scripts/plot_ds_mini.py outputs/ds_6x3          # table + outputs/ds_6x3/ds_mini.pdf
# W pitch width (5 or 6), SOL solution file, MIN minutes per run, SEEDS, THREADS, PY (python),
# ARCHS (default "dsets dspairs"), EXTRA (more train-auto flags, e.g. "--width 128"),
# TAG (appended to the run names, e.g. TAG=_all with EXTRA="--pair-radius 99").
OUT=${1:-outputs/ds_mini}
W=${W:-6}; SOL=${SOL:-outputs/solutions/2v2_${W}x3_t2.bin}; MIN=${MIN:-60}; SEEDS=${SEEDS:-"1 2"}
ARCHS=${ARCHS:-"dsets dspairs"}
[ -f "$SOL" ] || { echo "no solution $SOL (make solve-2v2 for W=6)"; exit 1; }
cargo build --release -q || exit 1
B=./target/release/blood_bowl_rl
M="--mini --w $W --h 3 --turns 2 --home data/mini/teams/home2.toml --away data/mini/teams/away2.toml"
PYF=""; [ -n "$PY" ] && PYF="--python $PY"
THF=""; [ -n "$THREADS" ] && THF="--threads $THREADS"
CK=$(python3 -c "print(max(0.5, $MIN / 8))")
mkdir -p "$OUT"
for s in $SEEDS; do
  for arch in $ARCHS; do
    R=$OUT/${arch}${TAG}_seed$s
    rm -rf "$R"
    echo "== $R ($MIN min)"
    $B train-auto $M $PYF $THF --arch $arch --seed $s --games 1000000000 --eval-every 1000000000 --max-minutes $MIN \
      --ckpt-every-min $CK --ckpt-games 4 --ckpt-threads 1 --out "$R" $EXTRA > "$R.log" 2>&1
    if ! ls "$R"/checkpoints/ck_001.net > /dev/null 2>&1; then
      echo "$R: training stopped without checkpoints; the end of $R.log:"; tail -c 1500 "$R.log"; exit 1
    fi
    BB_SCORE_RUN=$R $B induce $M --pruned --eps 0.01 --solution "$SOL" --states 3000 2>&1 | grep -A20 "^  model"
  done
done
