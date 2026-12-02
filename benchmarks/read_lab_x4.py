"""read_lab_x4: blind EM damage detector + trusted-pixel fill vs HONEST oracle (geometric damage mask)."""
import argparse, itertools
from functools import partial
import torch, torch.nn.functional as F
import benchmarks.read_lab_x1 as x1
import benchmarks.read_lab_x3 as x3

H = x1.H
INK = ("drop", "patches", "occl")
nan = float("nan")


def corrupt_m(x, kind, level, g):
    if kind == "drop":
        m = torch.rand(x.shape, generator=g) < level
    elif kind == "occl":
        m = x1.boxes(len(x), int(level), 1, g)
    elif kind == "patches":
        m = x1.boxes(len(x), H // 5, int(level), g)
    else:
        return x1.corrupt(x, kind, level, g), None
    return x.masked_fill(m, 0.), m


def pool(e, k):
    return F.avg_pool2d(e.view(-1, 1, H, H), k, 1, k // 2, count_include_pad=False).flatten(1)


def dil(m, d):
    return m if d == 0 else F.max_pool2d(m.view(-1, 1, H, H), 2 * d + 1, 1, d).flatten(1)


def em(L, q, lam, fb, pk, dl, sp, lo=None, hi=None, T=3):
    out = L.fit(q, L.knn(q, L.K), lam, None)
    for _ in range(T):
        p = torch.sigmoid((pool(F.relu(out - q), pk) - fb) / (.35 * fb))
        c = (1 - dil(p, dl)).clamp_min(.02)
        out = L.fit(q, x3.msim(L, q, c).topk(L.K, -1).indices, lam, c)
    up = F.relu(out - q); dn = F.relu(q - out)
    p = torch.sigmoid((pool(up, pk) - fb) / (.35 * fb))
    wr = (dn / sp) ** 2; wr = wr / (1 + wr)
    res = (q + p * up - wr * dn).clamp(0, 1)
    if lo is not None:
        res = torch.where(p > .5, ((res - lo) / (hi - lo)).clamp(0, 1), res)
    return res


def obj(fn, VAL, cw):
    errs = [((x1.run(fn, o) - x) ** 2).mean().item() for o, x in VAL]
    return sum(errs[1:]) / (len(errs) - 1) + cw * errs[0]


def tune(make, grid, VAL, cw, name):
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals)); ob = obj(make(**p), VAL, cw)
        if best is None or ob < best[0]:
            best = (ob, p)
    print(f"  tuned {name}: {best[1]}  (val obj {best[0]:.5f})", flush=True)
    return best[1]


def stats(out, x, o, y, clf):
    er = (x - o) >= .5; bg = (x < .05) & (o < .05); vis = (x > .5) & ((o - x).abs() < .1)
    f = lambda t: t.mean().item() if t.numel() else nan
    return dict(mse=((out - x) ** 2).mean().item(), acc=(clf(out).argmax(1) == y).float().mean().item(),
                r5=f((out[er] > .5).float()), r3=f((out[er] > .3).float()), leak=f(out[bg]), vis=f((out - x).abs()[vis]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--mem", type=int, default=6000)
    ap.add_argument("--nval", type=int, default=500); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--K", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cw", type=float, default=1.0); ap.add_argument("--val-kinds", default="all")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.mem, a.nval, a.ntest, a.K = 1000, 100, 200, 24
    torch.manual_seed(a.seed)
    (xtr, ytr), (xte, yte) = x1.load(a.root)
    ntr = 5000 if a.quick else 55000
    clf = x1.train_clf(xtr[:ntr], ytr[:ntr], 1 if a.quick else 3)
    s0 = (a.seed * a.mem) % (55000 - a.mem)
    L = x1.Lab(xtr[s0:s0 + a.mem].flatten(1), a.K)
    vk = None if a.val_kinds == "all" else set(a.val_kinds.split(",")) | {"clean"}
    xv = xtr[-5000:][:a.nval]; g = torch.Generator().manual_seed(123); VAL, VALm = [], []
    for k, l in x1.VALS:
        o, m = corrupt_m(xv, k, l, g)
        if vk is None or k in vk:
            VAL.append((o, xv))
        if m is not None:
            VALm.append((o, xv, (1 - m.float()).flatten(1)))
    xt, yt = xte[:a.ntest], yte[:a.ntest]; g = torch.Generator().manual_seed(777 + a.seed); T = {}
    for k, l in x1.TEST:
        T[x1.key(k, l)] = corrupt_m(xt, k, l, g)
    print(f"mem={a.mem} K={a.K} ntest={a.ntest} cw={a.cw} val-kinds={a.val_kinds}\ntuning...", flush=True)
    best = None
    for K, lam in itertools.product([16, a.K, 128] if not a.quick else [16, a.K], [.01, .1, 1.]):
        f = partial(x3.ridge_o, L, K=K, lam=lam)
        ob = sum(((x3.apply(f, o, c, True) - x) ** 2).mean().item() for o, x, c in VALm)
        if best is None or ob < best[0]:
            best = (ob, K, lam)
    print(f"  tuned oracle ridge: K={best[1]} lam={best[2]}", flush=True)
    P = tune(lambda **p: partial(em, L, **p), dict(lam=[.03], fb=[.05, .1, .2], pk=[5, 7], dl=[0, 1], sp=[.3, .6]), VAL, a.cw, "EM fill")
    S = tune(lambda lo, hi: partial(em, L, **P, lo=lo, hi=hi), dict(lo=[.1, .2], hi=[.5, .7]), VAL, a.cw, "sharpen")
    METH = [("identity", "b", lambda q: q),
            ("A+ robust (x2 params)", "b", lambda q: L.rr(q, lam=.03, sp=.5, sn=.3)),
            ("mentor plain read (beta 20)", "b", partial(L.plain, beta=20.)),
            ("ORACLE geometric-mask ridge", "o", partial(x3.ridge_o, L, K=best[1], lam=best[2])),
            ("EM detector + fill", "b", partial(em, L, **P)),
            ("EM detector + fill + sharpen", "b", partial(em, L, **P, **S))]
    RES = {}
    with torch.no_grad():
        for name, mode, fn in METH:
            RES[name] = {}
            for kk, (o, m) in T.items():
                if mode == "o":
                    if m is None:
                        continue
                    out = x3.apply(fn, o, (1 - m.float()).flatten(1), True)
                else:
                    out = x1.run(fn, o)
                RES[name][kk] = stats(out, xt, o, yt, clf)
            print(f"  done {name}", flush=True)
    keys = list(T); w = max(len(n) for n in RES)
    for metric, title in [("mse", "MSE vs CLEAN"), ("acc", "ACCURACY"), ("r5", "RECALL of erased stroke pixels >0.5"),
                          ("r3", "RECALL >0.3"), ("leak", "LEAK on background"), ("vis", "VISIBLE-STROKE error")]:
        print(f"\n{title}\n{'':<{w}}  " + "".join(f"{k:>9}" for k in keys))
        for n, r in RES.items():
            print(f"{n:<{w}}  " + "".join(f"{x1.fmt(r[k][metric]) if k in r else '      -':>9}" for k in keys))
    ink = [k for k in keys if k.startswith(INK)]; noi = [k for k in keys if k.startswith(("gauss", "sp"))]
    mean = lambda r, ks, mt: x1.nanmean([r[k][mt] for k in ks if k in r]) if any(k in r for k in ks) else nan
    print(f"\nSUMMARY (ink = {ink}; noise = {noi})\n{'':<{w}}  clean_mse  ink_mse  ink_acc  rec@.5  rec@.3    leak noise_mse")
    for n, r in RES.items():
        c = r.get("clean0", {}).get("mse", nan)
        print(f"{n:<{w}}  {x1.fmt(c)} {x1.fmt(mean(r, ink, 'mse'))} {x1.fmt(mean(r, ink, 'acc'))} {x1.fmt(mean(r, ink, 'r5'))} "
              f"{x1.fmt(mean(r, ink, 'r3'))} {x1.fmt(mean(r, ink, 'leak'))} {x1.fmt(mean(r, noi, 'mse'))}")


if __name__ == "__main__":
    main()
