Run outputs (not in git):
* `outputs/<run>/`  a training run: `progress.csv`, `latest.net`, `checkpoints/` (hourly networks,
  Elo), `bbbot/` (games inside botbowl), `teams/` (BB2025 round robins), `final/` (make final-eval)
* `outputs/induce_*/`, `outputs/rl_*/`, `outputs/planes_*/`  mini-game research (`induce`)
* `outputs/solutions/*.bin`  saved exact solutions of the mini games (`solve --save`)
