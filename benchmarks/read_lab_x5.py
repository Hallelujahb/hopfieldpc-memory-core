"""read_lab_x5: LEARNED damage detector (conv net on [q, fit, fit-q]) + trusted-pixel refit, vs honest oracle.
Detector trains on images disjoint from the memory: clean + gauss + sp (empty mask), dropout, patches, boxes.
Held-out erasure shapes (bar, disc) test generalization."""
import argparse, time
from functools import partial
import torch, torch.nn as nn, torch.nn.functional as F
import benchmarks.read_lab_x1 as x1
import benchmarks.read_lab_x3 as x3
import benchmarks.read_lab_x4 as x4

H = x1.H
nan = float("nan")
SEEN = ("drop", "patches", "occl")
HELD = ("bar", "disc")


def shape_m(n, kind, g=None):
    ar = torch.arange(H)
    if kind == "bar":
        r = torch.randint(0, H - 3 + 1, (n, 1, 1), generator=g); c = torch.randint(0, H - 12 + 1, (n, 1, 1), generator=g)
        m = (ar.view(1, H, 1) >= r) & (ar.view(1, H, 1) < r + 3) & (ar.view(1, 1, H) >= c) & (ar.view(1, 1, H) < c + 12)
    else:
        cy = torch.randint(4, H - 4, (n, 1, 1), generator=g); cx = torch.randint(4, H - 4, (n, 1, 1), generator=g)
        m = ((ar.view(1, H, 1) - cy) ** 2 + (ar.view(1, 1, H) - cx) ** 2) <= 25
    return m.unsqueeze(1)


def corrupt5(x, kind, level, g):
    if kind in HELD:
        m = shape_m(len(x), kind, g)
        return x.masked_fill(m, 0.), m
    return x4.corrupt_m(x, kind, level, g)


class Det(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(3, 32, 5, 1, 2), nn.ReLU(), nn.Conv2d(32, 32, 5, 1, 4, dilation=2), nn.ReLU(),
                            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 1, 1))

    def forward(s, q, f):
        return s.n(torch.stack([q, f, f - q], 1).view(-1, 3, H, H)).flatten(1)


def train_corrupt(x):
    specs = [("clean", 0.), ("gauss", .1 + .4 * torch.rand(1).item()), ("sp", .05 + .2 * torch.rand(1).item()),
             ("drop", .1 + .5 * torch.rand(1).item()), ("patches", float(torch.randint(1, 5, (1,)))),
             ("occl", float(torch.randint(5, 13, (1,))))]
    os, ms = [], []
    for p, (k, l) in zip(x.chunk(6), specs):
        o, m = x4.corrupt_m(p, k, l, None)
        os.append(o); ms.append(torch.zeros(p.shape, dtype=torch.bool) if m is None else m)
    return torch.cat(os), torch.cat(ms)


def train_det(L, xpool, epochs, lam, bs=128):
    torch.manual_seed(0); net = Det(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(xpool)); tot = n = 0
        for i in range(0, len(xpool) - bs + 1, bs):
            o, m = train_corrupt(xpool[perm[i:i + bs]]); q = o.flatten(1)
            with torch.no_grad():
                f = L.fit(q, L.knn(q, L.K), lam, None)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(q, f), m.flatten(1).float()); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        print(f"  detector epoch {ep + 1}/{epochs} bce {tot / n:.5f}", flush=True)
    return net.eval()


def dread(L, net, q, lam, kfit, s, t, mixrr):
    f0 = L.fit(q, L.knn(q, L.K), lam, None)
    with torch.no_grad():
        p = torch.sigmoid(s * (net(q, f0) - t))
    c = (1 - p).clamp_min(.02)
    f1 = L.fit(q, x3.msim(L, q, c).topk(kfit, -1).indices, lam, c)
    base = L.rr(q, lam=.03, sp=.5, sn=.3) if mixrr else q
    return ((1 - p) * base + p * f1).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--mem", type=int, default=6000)
    ap.add_argument("--nval", type=int, default=500); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--K", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cw", type=float, default=1.0); ap.add_argument("--det-epochs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.mem, a.nval, a.ntest, a.K, a.det_epochs = 1000, 100, 200, 24, 1
    torch.manual_seed(a.seed)
    (xtr, ytr), (xte, yte) = x1.load(a.root)
    ntr = 5000 if a.quick else 55000
    clf = x1.train_clf(xtr[:ntr], ytr[:ntr], 1 if a.quick else 3)
    s0 = (a.seed * a.mem) % (55000 - a.mem)
    L = x1.Lab(xtr[s0:s0 + a.mem].flatten(1), a.K)
    lo, hi = (1000, 5000) if a.quick else (20000, 50000)
    if not (s0 + a.mem <= lo or s0 >= hi):
        print("WARNING: memory overlaps detector training pool", flush=True)
    kfit = a.K if a.quick else 128
    t0 = time.time(); print(f"training detector on {hi - lo} images...", flush=True)
    net = train_det(L, xtr[lo:hi], a.det_epochs, .03)
    print(f"detector trained in {time.time() - t0:.0f}s", flush=True)
    xv = xtr[-5000:][:a.nval]; g = torch.Generator().manual_seed(123)
    VAL = [(x4.corrupt_m(xv, k, l, g)[0], xv) for k, l in x1.VALS]
    xt, yt = xte[:a.ntest], yte[:a.ntest]; g = torch.Generator().manual_seed(777 + a.seed); T = {}
    for k, l in x1.TEST + [("bar", 0), ("disc", 0)]:
        T[x1.key(k, l)] = corrupt5(xt, k, l, g)
    print("tuning...", flush=True)
    mk = lambda mixrr: (lambda s, t: partial(dread, L, net, lam=.03, kfit=kfit, s=s, t=t, mixrr=mixrr))
    G = dict(s=[1., 2.], t=[0., 1., 2.])
    P1 = x4.tune(mk(False), G, VAL, a.cw, "DET fill only"); P2 = x4.tune(mk(True), G, VAL, a.cw, "DET fill + A+ outside")
    METH = [("identity", "b", lambda q: q),
            ("A+ robust (x2 params)", "b", lambda q: L.rr(q, lam=.03, sp=.5, sn=.3)),
            ("mentor plain read (beta 20)", "b", partial(L.plain, beta=20.)),
            ("mentor nudge literal: q + read", "b", lambda q: (q + L.plain(q, 20.)).clamp(0, 1)),
            ("mentor nudge blend 0.5", "b", lambda q: .5 * q + .5 * L.plain(q, 20.)),
            ("x4 EM detector + fill", "b", partial(x4.em, L, lam=.03, fb=.1, pk=7, dl=0, sp=.6)),
            ("ORACLE geometric-mask ridge", "o", partial(x3.ridge_o, L, K=kfit, lam=.1)),
            ("DET fill only", "b", mk(False)(**P1)),
            ("DET fill + A+ outside", "b", mk(True)(**P2))]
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
                RES[name][kk] = x4.stats(out, xt, o, yt, clf)
            print(f"  done {name}", flush=True)
    keys = list(T); w = max(len(n) for n in RES)
    for metric, title in [("mse", "MSE vs CLEAN"), ("acc", "ACCURACY"), ("r5", "RECALL of erased stroke pixels >0.5"),
                          ("r3", "RECALL >0.3"), ("leak", "LEAK on background"), ("vis", "VISIBLE-STROKE error")]:
        print(f"\n{title}\n{'':<{w}}  " + "".join(f"{k:>9}" for k in keys))
        for n, r in RES.items():
            print(f"{n:<{w}}  " + "".join(f"{x1.fmt(r[k][metric]) if k in r else '      -':>9}" for k in keys))
    sel = lambda pre: [k for k in keys if k.startswith(pre)]
    mean = lambda r, ks, mt: x1.nanmean([r[k][mt] for k in ks if k in r]) if any(k in r for k in ks) else nan
    seen, held, noi = sel(SEEN), sel(HELD), sel(("gauss", "sp"))
    print(f"\nSUMMARY  seen={seen} held-out={held} noise={noi}")
    print(f"{'':<{w}}  clean | seen: mse    acc   rec5   leak | held: mse    acc   rec5   leak | noise_mse")
    for n, r in RES.items():
        c = r.get("clean0", {}).get("mse", nan)
        print(f"{n:<{w}}  {x1.fmt(c)} | " + " ".join(x1.fmt(mean(r, seen, m)) for m in ("mse", "acc", "r5", "leak")) + " | "
              + " ".join(x1.fmt(mean(r, held, m)) for m in ("mse", "acc", "r5", "leak")) + f" | {x1.fmt(mean(r, noi, 'mse'))}")


if __name__ == "__main__":
    main()
