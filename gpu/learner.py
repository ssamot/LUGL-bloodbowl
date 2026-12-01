#!/usr/bin/env python3
"""The continuous learner of `train-auto`: one long-running JAX process.

The Rust trainer streams (bit planes, target, weight) samples from its tables on stdin; this
process keeps them in a replay buffer, trains the value network continuously (AdamW), and
publishes its weights every --publish-secs seconds to <out-dir>/latest.net together with
<out-dir>/status.json. Runs on whatever JAX finds: CUDA GPU, or the CPU (e.g. a Mac).

The network: Deep Sets with exact geometry (--arch dsets), optionally with pair terms between
players within --pair-radius squares (--arch dspairs). It mirrors src/dsets.rs exactly (the
decoder from bits to players, the network, array order and layouts); `blood_bowl_rl ds-check` with
scripts/ds_check.py checks that Rust and JAX agree.

stdin messages: b"BBPAUSE\\0" / b"BBRESUM\\0" (stop / restart training), b"BBBAT02\\0", n (u64), total
bits (u64), offsets (u64, n+1), bits (u32), targets (f32, n), weights (f32, n); b"BBEND01\\0" to finish.
"""
import argparse
import json
import os
import struct
import sys
import threading
import time

import numpy as np

NSQ, GLOB = 390, 56          # squares per plane (26 x 15), game-level bits
MAGIC = b"BBDEEP1\0"

# GEO = (pitch w, pitch h, planes per side, tackle-zone plane, first condition plane, planes) and
# NMAX (most players on the pitch) come from the trainer (--geo, --nmax).
DS_NAMES = ["phi1_w", "phi1_b", "phi2_w", "phi2_b", "rho1_w", "rho1_b", "rho2_w", "rho2_b", "rho3_w", "rho3_b"]
PAIR_NAMES = ["psi1_w", "psi1_b", "psi2_w", "psi2_b"]
PAIR_R, PAIR_EXTRA, DP = 2, 18, 32  # pair terms (--arch dspairs): radius (--pair-radius), extra inputs, width
DS_NG = 64 + 3
GEO = None
NMAX = 22


# ----------------------------------------------------------------- the network
def ds_din(geo):
    w, h, side, o_tz, o_fl, np_ = geo
    return 1 + 3 + (o_tz - 3) + (side - o_fl) + 6 + 1 + 3 + 4 + w + h + 14


def ds_decode(jnp, x, geo, nmax):
    """Dense bits (B, nin) -> players (B, nmax, din), sides (B, nmax), mask (B, nmax), game (B, 67).
    Exactly src/dsets.rs decode (players are the occupied squares; order does not matter)."""
    import jax
    w, h, side, o_tz, o_fl, npl = geo
    b = x.shape[0]
    S = w * h
    P = x[:, :npl * NSQ].reshape(b, npl, 15, 26)[:, :, :h, :w].reshape(b, npl, S)
    G = jnp.concatenate([x[:, npl * NSQ:npl * NSQ + GLOB], jnp.zeros((b, 64 - GLOB))], 1)
    occ0 = P[:, 0:3].sum(1)
    occ1 = P[:, side:side + 3].sum(1)
    occ = occ0 + occ1
    _, idx = jax.lax.top_k(occ * 1e3 - jnp.arange(S)[None, :] * 1e-3, nmax)
    take = lambda a: jnp.take_along_axis(a, idx, axis=1)                      # (B, S) -> (B, nmax)
    gat = lambda pl: jnp.take_along_axis(P[:, jnp.array(pl), :], idx[:, None, :], axis=2).transpose(0, 2, 1)
    M = (take(occ) > 0).astype(jnp.float32)
    rel = take(occ1)
    r = rel[..., None]
    attr = list(range(3, o_tz)) + list(range(o_fl, side))
    stat = jnp.where(r > 0, gat([side, side + 1, side + 2]), gat([0, 1, 2]))
    at = jnp.where(r > 0, gat([side + k for k in attr]), gat(attr))
    tz = gat([o_tz, o_tz + 1, o_tz + 2, side + o_tz, side + o_tz + 1, side + o_tz + 2])
    car = gat([2 * side + 1])
    xs, ys = (idx % w).astype(jnp.float32), (idx // w).astype(jnp.float32)
    loose, held = P[:, 2 * side], P[:, 2 * side + 1]
    lany, hany = loose.sum(1) > 0, held.sum(1) > 0
    bpos = jnp.where(lany, jnp.argmax(loose, 1), jnp.argmax(held, 1))
    known = (lany | hany).astype(jnp.float32)[:, None]
    bx, by = (bpos % w).astype(jnp.float32)[:, None], (bpos // w).astype(jnp.float32)[:, None]
    wm, hm = float(max(w - 1, 1)), float(max(h - 1, 1))
    dx, dy = bx - xs, by - ys
    off = jnp.stack([dx / wm, dy / hm, jnp.maximum(jnp.abs(dx), jnp.abs(dy)) / wm, jnp.ones_like(dx)], -1) * known[..., None]
    onex = jax.nn.one_hot(idx % w, w)
    oney = jax.nn.one_hot(idx // w, h)
    odx = jax.nn.one_hot((jnp.clip(dx, -3, 3) + 3).astype(jnp.int32), 7) * known[..., None]
    ody = jax.nn.one_hot((jnp.clip(dy, -3, 3) + 3).astype(jnp.int32), 7) * known[..., None]
    sidel = jnp.minimum(ys, h - 1 - ys) / max((h - 1) / 2.0, 1.0)
    X = jnp.concatenate([r, stat, at, tz, car, (xs / wm)[..., None], (ys / hm)[..., None], sidel[..., None], off, onex, oney, odx, ody], -1)
    bl = lany.astype(jnp.float32)[:, None]
    game = jnp.concatenate([G, bl, bl * bx / wm, bl * by / hm], 1)
    return X, rel, M, game, (idx % w), (idx // w)


def make_forward_dsets(jnp, nin, geo, nmax, pairs=False):
    import jax
    relu = jax.nn.relu

    def fwd(p, ix):
        b = ix.shape[0]
        x = jnp.zeros((b, nin + 1), jnp.float32).at[jnp.arange(b)[:, None], ix].set(1.0)[:, :nin]
        X, rel, M, game, px, py = ds_decode(jnp, x, geo, nmax)
        hh = relu(relu(X @ p["phi1_w"].T + p["phi1_b"]) @ p["phi2_w"].T + p["phi2_b"]) * M[..., None]
        own, opp = (M * (rel == 0))[..., None], (M * (rel > 0))[..., None]
        parts = [(hh * own).sum(1), (hh * opp).sum(1), (hh * own).max(1), (hh * opp).max(1)]
        if pairs:
            # every ordered pair (i, j), i != j, within PAIR_R squares: psi(phi_i, phi_j, offset)
            n = hh.shape[1]
            dx = px[:, None, :] - px[:, :, None]  # [b, i, j] = x_j - x_i
            dy = py[:, None, :] - py[:, :, None]
            cheb = jnp.maximum(jnp.abs(dx), jnp.abs(dy))
            pm = M[:, :, None] * M[:, None, :] * (1 - jnp.eye(n))[None] * (cheb <= PAIR_R)
            hi = jnp.broadcast_to(hh[:, :, None, :], (b, n, n, hh.shape[2]))
            hj = jnp.broadcast_to(hh[:, None, :, :], (b, n, n, hh.shape[2]))
            wm, hm = float(max(geo[0] - 1, 1)), float(max(geo[1] - 1, 1))
            inp = jnp.concatenate([hi, hj, jax.nn.one_hot(jnp.clip(dx, -3, 3) + 3, 7), jax.nn.one_hot(jnp.clip(dy, -3, 3) + 3, 7),
                                   (cheb == 1).astype(jnp.float32)[..., None],
                                   (dx / wm)[..., None], (dy / hm)[..., None], (cheb / wm)[..., None]], -1)
            pv = relu(relu(inp @ p["psi1_w"].T + p["psi1_b"]) @ p["psi2_w"].T + p["psi2_b"]) * pm[..., None]
            ri = rel[:, :, None, None]
            po, pp = pv * (ri == 0), pv * (ri > 0)
            parts += [po.sum((1, 2)), pp.sum((1, 2)), po.max((1, 2)), pp.max((1, 2))]
        z = jnp.concatenate(parts + [game], 1)
        a = relu(z @ p["rho1_w"].T + p["rho1_b"])
        a = relu(a @ p["rho2_w"].T + p["rho2_b"])
        return a @ p["rho3_w"] + p["rho3_b"][0]
    return fwd


def array_order(arch):
    return list(DS_NAMES) + (list(PAIR_NAMES) if arch == "dspairs" else [])


def init_params(rng, arch, width):
    n = lambda shape, fan: rng.normal(0, (2.0 / fan) ** 0.5, shape).astype(np.float32)
    z = lambda *shape: np.zeros(shape, np.float32)
    dp = DP if arch == "dspairs" else 0
    d, din, nr = width, ds_din(GEO), 4 * width + 4 * dp + DS_NG
    p = {}
    p["phi1_w"], p["phi1_b"] = n((d, din), din), z(d)
    p["phi2_w"], p["phi2_b"] = n((d, d), d), z(d)
    p["rho1_w"], p["rho1_b"] = n((d, nr), nr), z(d)
    p["rho2_w"], p["rho2_b"] = n((d, d), d), z(d)
    p["rho3_w"], p["rho3_b"] = 0.1 * n((d,), d), z(1)
    if dp:
        npi = 2 * d + PAIR_EXTRA
        p["psi1_w"], p["psi1_b"] = n((dp, npi), npi), z(dp)
        p["psi2_w"], p["psi2_b"] = n((dp, dp), dp), z(dp)
    return p


def make_forward(jnp, arch, nin):
    return make_forward_dsets(jnp, nin, GEO, NMAX, pairs=arch == "dspairs")


def save_model(path, arch, p, nin, width):
    arrays = [(k, np.asarray(p[k], dtype="<f4").reshape(-1)) for k in array_order(arch)]
    extra = {"geo": list(GEO), "nmax": NMAX}
    if arch == "dspairs":
        extra["dp"], extra["pr"] = DP, PAIR_R
    head = json.dumps({"arch": arch, "nin": nin, "planes": (nin - GLOB) // NSQ, "width": width, **extra,
                       "arrays": [[k, int(a.size)] for k, a in arrays]}).encode()
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(head)))
        f.write(head)
        for _, a in arrays:
            f.write(a.tobytes())
    os.replace(tmp, path)


def load_model(path):
    """(params, arch, nin, width); also sets GEO, NMAX and PAIR_R from the file."""
    global GEO, NMAX, PAIR_R, DP
    with open(path, "rb") as f:
        b = f.read()
    assert b[:8] == MAGIC, f"{path}: not a Deep Sets model "
    (hl,) = struct.unpack_from("<I", b, 8)
    head = json.loads(b[12:12 + hl])
    nin, width, arch = head["nin"], head["width"], head["arch"]
    GEO, NMAX = tuple(head["geo"]), head["nmax"]
    PAIR_R = head.get("pr", PAIR_R)
    DP = head.get("dp", DP) or DP
    shapes = init_params(np.random.default_rng(0), arch, width)
    o = 12 + hl
    p = {}
    for k, n in head["arrays"]:
        a = np.frombuffer(b, dtype="<f4", count=n, offset=o).copy()
        o += 4 * n
        p[k] = a.reshape(shapes[k].shape)
    return p, arch, nin, width


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, path)


# ----------------------------------------------------------------- replay buffer
class Buffer:
    def __init__(self, cap, kmax, pad):
        self.dt = np.uint16 if pad < 65535 else np.uint32   # BB2025 has ~104k input bits
        self.idx = np.full((cap, kmax), pad, self.dt)
        self.tgt = np.zeros(cap, np.float32)
        self.wt = np.zeros(cap, np.float32)
        self.cap, self.kmax, self.pad = cap, kmax, pad
        self.n = 0
        self.next = 0
        self.received = 0
        self.lock = threading.Lock()
        self.done = False
        self.paused = False   # BBPAUSE / BBRESUM from the trainer

    def add(self, off, bits, tgt, wt):
        n = len(tgt)
        lens = np.minimum(off[1:] - off[:-1], self.kmax)
        rows = np.full((n, self.kmax), self.pad, self.dt)
        for i in range(n):
            rows[i, :lens[i]] = bits[off[i]:off[i] + lens[i]]
        with self.lock:
            for s in range(0, n, self.cap):
                part = slice(s, min(n, s + self.cap))
                k = part.stop - part.start
                pos = (self.next + np.arange(k)) % self.cap
                self.idx[pos] = rows[part]
                self.tgt[pos] = tgt[part]
                self.wt[pos] = wt[part]
                self.next = (self.next + k) % self.cap
                self.n = min(self.cap, self.n + k)
            self.received += n

    def sample(self, rng, b):
        with self.lock:
            j = rng.integers(0, self.n, b)
            return self.idx[j].astype(np.int32), self.tgt[j], self.wt[j]


def reader(buf, stream):
    while True:
        head = stream.read(8)
        if len(head) < 8 or head == b"BBEND01\0":
            break
        if head in (b"BBPAUSE\0", b"BBRESUM\0"):
            buf.paused = head == b"BBPAUSE\0"
            continue
        assert head in (b"BBBAT01\0", b"BBBAT02\0"), head
        w = 2 if head == b"BBBAT01\0" else 4
        n, nb = struct.unpack("<2Q", stream.read(16))
        off = np.frombuffer(stream.read(8 * (n + 1)), "<u8").astype(np.int64)
        bits = np.frombuffer(stream.read(w * nb), "<u2" if w == 2 else "<u4")
        tgt = np.frombuffer(stream.read(4 * n), "<f4")
        wt = np.frombuffer(stream.read(4 * n), "<f4")
        buf.add(off, bits, tgt, wt)
    buf.done = True


# ----------------------------------------------------------------- main loop
def main():
    global GEO, NMAX, PAIR_R, DP
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="continue from this model (else random)")
    ap.add_argument("--nin", type=int, required=True, help="input bits")
    ap.add_argument("--arch", default="dspairs", choices=["dsets", "dspairs"])
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--geo", required=True, help="w,h,side,o_tz,o_fl,planes (from the trainer)")
    ap.add_argument("--nmax", type=int, default=22, help="most players on the pitch")
    ap.add_argument("--pair-radius", type=int, default=2, help="dspairs: pairs within this many squares (99 = every pair)")
    ap.add_argument("--pair-width", type=int, default=32, help="dspairs: width of the pair network psi")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--buffer", type=int, default=2_000_000)
    ap.add_argument("--min-buffer", type=int, default=20_000)
    ap.add_argument("--kmax", type=int, default=512)
    ap.add_argument("--publish-secs", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax

    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    GEO, NMAX, PAIR_R, DP = tuple(int(v) for v in a.geo.split(",")), a.nmax, a.pair_radius, a.pair_width
    nin, arch, width = a.nin, a.arch, a.width
    if a.init:
        p0, arch0, nin0, width = load_model(a.init)
        assert arch0 == arch and nin0 == nin, f"--init is a {arch0} with {nin0} inputs, not a {arch} with {nin}"
        NMAX = max(NMAX, a.nmax)  # not a property of the weights: the trainer knows the teams
    else:
        p0 = init_params(rng, arch, width)
    params = {k: jnp.asarray(v) for k, v in p0.items()}
    forward = make_forward(jnp, arch, nin)

    def loss(p, ix, t, w):
        e = forward(p, ix) - t
        return (w * e * e).sum() / jnp.maximum(w.sum(), 1e-9)

    # weight decay on the weight matrices, not on the biases
    opt = optax.adamw(a.lr, weight_decay=a.wd, mask={k: k.endswith("_w") for k in params})
    state = opt.init(params)

    @jax.jit
    def step(p, s, ix, t, w):
        l, g = jax.value_and_grad(loss)(p, ix, t, w)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    buf = Buffer(a.buffer, a.kmax, nin)
    threading.Thread(target=reader, args=(buf, sys.stdin.buffer), daemon=True).start()
    device = str(jax.devices()[0])
    print(json.dumps({"learner": "started", "device": device, "nin": nin, "arch": arch, "width": width, "pair_radius": PAIR_R}), flush=True)

    steps = publishes = 0
    e2 = None
    last_pub = time.time()
    t0 = time.time()

    def publish(final=False):
        nonlocal publishes, last_pub
        publishes += 1
        last_pub = time.time()
        save_model(os.path.join(a.out_dir, "latest.net"), arch, {k: np.asarray(v) for k, v in params.items()}, nin, width)
        write_json(os.path.join(a.out_dir, "status.json"), {
            "publish": publishes, "steps": steps, "received": buf.received, "buffer": buf.n,
            "e2": e2 if e2 is not None else -1.0, "resets": 0, "device": device,
            "steps_per_sec": steps / max(1e-9, time.time() - t0), "final": final})

    while True:
        if buf.done and buf.n == 0:
            break
        if buf.n < min(a.min_buffer, a.buffer):
            if buf.done:
                break
            time.sleep(0.05)
            continue
        if buf.done:
            break
        if buf.paused:
            time.sleep(0.2)
            continue
        ix, t, w = buf.sample(rng, a.batch)
        params, state, l = step(params, state, ix, t, w)
        steps += 1
        l = float(l)
        e2 = l if e2 is None else 0.98 * e2 + 0.02 * l
        if time.time() - last_pub >= a.publish_secs:
            publish()
    publish(final=True)
    print(json.dumps({"learner": "finished", "steps": steps, "received": buf.received}), flush=True)


if __name__ == "__main__":
    main()
