"""read_lab_x2: recover MISSING strokes while leaving clean input alone. Builds on read_lab_x1 helpers.
Ideas taken from the literature:
- gappy PCA / gappy POD (Everson & Sirovich): fit coefficients on trusted pixels only, iterate with the completed image
- data-guided inpainting with clamped observed pixels: keep what you see, only change the damaged region
- A-Hop (adaptive similarity): a dark pixel can mean 'background' or 'erased', so do not trust it blindly
New here: dilated distrust mask, pooled missing-ink evidence gate (fill only where a whole neighbourhood
looks erased), two-pass fill, optional shift-augmented memory, and a missing-ink recall metric."""
from __future__ import annotations
import argparse, itertools, time
from functools import partial
import torch, torch.nn.functional as F
import benchmarks.read_lab_x1 as x1
from benchmarks.read_lab_x1 import (H, load, corrupt, TEST, VALS, key, train_clf, train_dae, Lab, run, tune,
                                    gate_fn, nanmean, fmt)

GQ = [.9, .97, .995]
NAN = float("nan")
INK = ["drop0.4", "patches3", "occl10"]
NOISE = ["gauss0.3", "gauss0.4", "sp0.15"]


def pool(x, k):
    return F.avg_pool2d(x.reshape(-1, 1, H, H), k, 1, k // 2, count_include_pad=False).flatten(1)


def grr(L, q, lam, sp, sn, dil, qsel=None, T=3):
    """Gappy robust read: weighted local ridge, trust shrinks where the fit disagrees, distrust is dilated."""
    out = L.fit(q, L.knn(q if qsel is None else qsel, L.K), lam, None)
    for _ in range(T):
        c = x1.trust_w(q - out, sp, sn)
        if dil:
            c = -F.max_pool2d(-c.reshape(-1, 1, H, H), 2 * dil + 1, 1, dil).flatten(1)
        out = L.fit(q, L.knn(out, L.K), lam, c)
    return out


def fill(q, r, fb, sp, pk):
    """Keep q. Add ink only where the neighbourhood shows missing ink (pooled evidence), remove isolated speckle."""
    up = F.relu(r - q); dn = F.relu(q - r)
    wf = torch.sigmoid((pool(up, pk) - fb) / (.35 * fb))
    wr = (dn / sp) ** 2; wr = wr / (1 + wr)
    return (q + wf * up - wr * dn).clamp(0, 1)


def tune_post(post, grid, VAL, RV):
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals))
        errs = [((post(o.flatten(1), RV[k], **p) - x.flatten(1)) ** 2).mean().item() for k, (o, x) in VAL.items()]
        ob = sum(errs[1:]) / (len(errs) - 1) + x1.CW * errs[0]
        if best is None or ob < best[0]:
            best = (ob, p)
    print(f"    tuned {best[1]}  (val obj {best[0]:.5f})", flush=True)
    return best[1]


def one_seed(a, seed, xtr, xte, yte, clf, dae):
    n = len(xtr) - 5000
    s0 = (seed * a.mem) % max(1, n - a.mem)
    Mi = xtr[s0:s0 + a.mem]
    if a.shift:
        Mi = torch.cat([Mi] + [torch.roll(Mi, s, d) for d in (2, 3) for s in (-1, 1)])
    M = Mi.flatten(1)
    xv = xtr[-5000:][:a.nval]; g = torch.Generator().manual_seed(123 + seed)
    vk = None if a.val_kinds == "all" else a.val_kinds.split(",")
    VAL = {key(k, l): (corrupt(xv, k, l, g), xv) for k, l in VALS if k == "clean" or vk is None or k in vk}
    print(f"seed {seed}: memory {len(M)} exemplars, val sets {list(VAL)}", flush=True)
    off = (seed * a.ntest) % max(1, len(xte) - a.ntest + 1)
    xt, yt = xte[off:off + a.ntest], yte[off:off + a.ntest]; g = torch.Generator().manual_seed(777 + seed); tests = {}
    for k, l in TEST:
        o = corrupt(xt, k, l, g); d = (o - xt).abs()
        tests[key(k, l)] = (o, xt, (xt > .5) & (d < .1), yt)
    L = Lab(M, a.K, dae); P = {}; METHODS = []
    add = lambda nm, f: METHODS.append((nm, f))
    xc = VAL["clean0"][0]
    add("identity (corrupted input)", lambda q: q)
    P["plain"] = tune(L.plain, dict(beta=[5., 20., 50.]), VAL); add("mentor plain read", partial(L.plain, **P["plain"]))
    P["rr"] = tune(L.rr, dict(lam=[.03, .3], sp=[.25, .5], sn=[.15, .3]), VAL); rr_f = partial(L.rr, **P["rr"])
    add("A+ robust read (x1)", rr_f)
    g0 = gate_fn(rr_f, xc, GQ); P["g0"] = tune(g0, dict(gq=GQ), VAL); add("A+ raw -> GATE (x1)", partial(g0, **P["g0"]))
    gr = lambda q, lam, sp, sn, dil: grr(L, q, lam, sp, sn, dil)
    P["grr"] = tune(gr, dict(lam=[.03, .3], sp=[.25, .5], sn=[.05, .15, .3], dil=[0, 2]), VAL)
    grr_f = partial(gr, **P["grr"]); add("X2 gappy read", grr_f)
    RV = {k: run(grr_f, o).flatten(1) for k, (o, x) in VAL.items()}
    P["fill"] = tune_post(fill, dict(fb=[.03, .06, .12, .25], sp=[.15, .3, .6], pk=[3, 5]), VAL, RV)
    fill_f = lambda q: fill(q, grr_f(q), **P["fill"]); add("X2 gappy -> evidence fill", fill_f)

    def two_f(q):
        return fill(q, grr(L, q, qsel=fill_f(q), **P["grr"]), **P["fill"])
    add("X2 two-pass fill", two_f)
    g1 = gate_fn(fill_f, xc, GQ); P["g1"] = tune(g1, dict(gq=GQ), VAL); add("X2 fill -> GATE", partial(g1, **P["g1"]))
    g2 = gate_fn(two_f, xc, GQ); P["g2"] = tune(g2, dict(gq=GQ), VAL); add("X2 two-pass -> GATE", partial(g2, **P["g2"]))
    add("DAE (no memory)", L.dae_out)
    bl = lambda q: .5 * L.dae_out(q) + .5 * rr_f(q)
    g3 = gate_fn(bl, xc, GQ); P["g3"] = tune(g3, dict(gq=GQ), VAL); add("BLEND DAE+A+ -> GATE (x1 combo)", partial(g3, **P["g3"]))
    bf = lambda q: .5 * L.dae_out(q) + .5 * two_f(q)
    g4 = gate_fn(bf, xc, GQ); P["g4"] = tune(g4, dict(gq=GQ), VAL); add("BLEND DAE+X2 two-pass -> GATE", partial(g4, **P["g4"]))
    print("evaluating...", flush=True)
    RES = {}
    with torch.no_grad():
        for name, fn in METHODS:
            t0 = time.time(); r = {}
            for k, (o, x, vis, y) in tests.items():
                out = run(fn, o); e = (out - x) ** 2
                miss = (x > .5) & ((o - x).abs() >= .5); bg = (x < .05) & (o < .05)
                r[k] = dict(mse=e.mean().item(), acc=(clf(out).argmax(1) == y).float().mean().item(),
                            vis=(out - x).abs()[vis].mean().item() if vis.any() else NAN,
                            fill=(out[miss] > .5).float().mean().item() if miss.any() else NAN,
                            leak=out[bg].mean().item() if bg.any() else NAN)
            r["ms"] = (time.time() - t0) / (len(tests) * len(xt)) * 1000
            RES[name] = r; print(f"  done {name}", flush=True)
    return RES


def summ(r):
    g = lambda ks, m: nanmean([r[k][m] for k in ks])
    return dict(clean_mse=r["clean0"]["mse"], ink_mse=g(INK, "mse"), ink_acc=g(INK, "acc"), ink_fill=g(INK, "fill"),
                noise_mse=g(NOISE, "mse"), noise_acc=g(NOISE, "acc"), vis=g(INK + NOISE, "vis"),
                leak=g(INK + NOISE, "leak"), ms=r["ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--mem", type=int, default=6000)
    ap.add_argument("--nval", type=int, default=500); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--K", type=int, default=48); ap.add_argument("--seeds", default="0")
    ap.add_argument("--dae-epochs", type=int, default=8); ap.add_argument("--dae-kinds", default="gauss,sp")
    ap.add_argument("--val-kinds", default="all"); ap.add_argument("--cw", type=float, default=2.0)
    ap.add_argument("--shift", action="store_true"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.mem, a.nval, a.ntest, a.dae_epochs, a.K = 1000, 100, 200, 1, 24
    x1.CW = a.cw
    (xtr, ytr), (xte, yte) = load(a.root)
    ntr = 5000 if a.quick else 55000
    print(f"mem={a.mem} shift={a.shift} nval={a.nval} ntest={a.ntest} K={a.K} dae={a.dae_kinds} val={a.val_kinds} cw={a.cw}", flush=True)
    clf = train_clf(xtr[:ntr], ytr[:ntr], 1 if a.quick else 3)
    dae = train_dae(xtr[:ntr], a.dae_kinds.split(","), a.dae_epochs)
    ALL = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        for nm, r in one_seed(a, seed, xtr, xte, yte, clf, dae).items():
            ALL.setdefault(nm, []).append(r)
    keys = [key(k, l) for k, l in TEST]; w = max(len(n) for n in ALL)
    for metric, title in [("acc", "ACCURACY (higher better)"), ("mse", "MSE vs CLEAN image (lower better)"),
                          ("vis", "VISIBLE-STROKE error (lower better)"),
                          ("fill", "MISSING-INK RECALL: erased stroke pixels brought back above 0.5 (higher better)")]:
        print(f"\n{title}\n{'':<{w}}  " + "".join(f"{k:>9}" for k in keys))
        for nm, rs in ALL.items():
            print(f"{nm:<{w}}  " + "".join(f"{fmt(nanmean([r[k][metric] for r in rs])):>9}" for k in keys))
    cols = ["clean_mse", "ink_mse", "ink_acc", "ink_fill", "noise_mse", "noise_acc", "vis", "leak", "ms"]
    print(f"\nSUMMARY (ink = drop0.4, patches3, occl10 ; noise = gauss0.3, gauss0.4, sp0.15 ; mean over seeds {a.seeds})")
    print(f"{'':<{w}}  " + "".join(f"{c:>10}" for c in cols))
    for nm, rs in ALL.items():
        S = [summ(r) for r in rs]
        print(f"{nm:<{w}}  " + "".join(f"{nanmean([s[c] for s in S]):10.4f}" for c in cols))
    if len(a.seeds.split(",")) > 1:
        print("\nSTD over seeds (ink_mse, ink_acc, ink_fill, noise_mse, noise_acc)")
        for nm, rs in ALL.items():
            S = [summ(r) for r in rs]
            print(f"{nm:<{w}}  " + "".join(f"{torch.tensor([s[c] for s in S]).std().item():10.4f}" for c in ["ink_mse", "ink_acc", "ink_fill", "noise_mse", "noise_acc"]))


if __name__ == "__main__":
    main()
