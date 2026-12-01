"""Rust <-> JAX check of the Deep Sets model (Deep Sets and Deep Sets + pairs; DS_ARCH dsets|dspairs, DS_PAIR_RADIUS, DS_WIDTH).

  blood_bowl_rl ds-check --out DIR [--mini ...]          # Rust: positions from random play
  python3 scripts/ds_check.py DIR                         # JAX: random weights, values, model file
  blood_bowl_rl ds-check --out DIR --model DIR/model.net [--mini ...]   # Rust: compare
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu"))
import learner as L  # noqa: E402


def main(d, width=32):
    width = int(os.environ.get("DS_WIDTH", width))
    import jax.numpy as jnp
    b = json.load(open(f"{d}/bits.json"))
    L.GEO, L.NMAX = tuple(b["geo"]), b["nmax"]
    L.PAIR_R = int(os.environ.get("DS_PAIR_RADIUS", L.PAIR_R))
    L.DP = int(os.environ.get("DS_PWIDTH", L.DP))
    nin = b["nin"]
    rng = np.random.default_rng(0)
    arch = os.environ.get("DS_ARCH", "dsets")
    p = L.init_params(rng, arch, width)
    for k in p:  # make every part matter (biases and the output layer start at zero / small)
        p[k] = p[k] + rng.normal(0, 0.1, p[k].shape).astype(np.float32)
    kmax = max(len(x) for x in b["bits"])
    ix = np.full((len(b["bits"]), kmax), nin, np.int32)
    for i, x in enumerate(b["bits"]):
        ix[i, :len(x)] = x
    fwd = L.make_forward(jnp, arch, nin)
    pred = np.asarray(fwd({k: jnp.asarray(v) for k, v in p.items()}, ix))
    L.save_model(f"{d}/model.net", arch, p, nin, width)
    json.dump([float(v) for v in pred], open(f"{d}/pred.json", "w"))
    print(f"{len(pred)} positions, values {pred.min():.3f} .. {pred.max():.3f} (std {pred.std():.3f}) -> {d}/model.net, pred.json")


if __name__ == "__main__":
    main(sys.argv[1])
