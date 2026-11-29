"""read_lab_x1: pixel-space read rules WITHOUT autoencoders in the read path.
Memory = real unlabeled exemplars. Methods: local ridge read, robust IRLS read,
asymmetric trust-restore, median->read, routed, novelty-gated, and DAE combinations."""
from __future__ import annotations
import argparse, itertools, time
from functools import partial
import torch, torch.nn as nn, torch.nn.functional as F

H = 28
D = H * H
CW = 2.0


def load(root):
    from torchvision import datasets
    out = []
    for train in (True, False):
        d = datasets.MNIST(root, train=train, download=True)
        out.append((d.data.float().div(255).unsqueeze(1), d.targets.clone()))
    return out


def boxes(n, side, k, g):
    ar = torch.arange(H); m = torch.zeros(n, 1, H, H, dtype=torch.bool)
    for _ in range(k):
        r = torch.randint(0, H - side + 1, (n, 1, 1), generator=g)
        c = torch.randint(0, H - side + 1, (n, 1, 1), generator=g)
        m |= ((ar.view(1, H, 1) >= r) & (ar.view(1, H, 1) < r + side) &
              (ar.view(1, 1, H) >= c) & (ar.view(1, 1, H) < c + side)).unsqueeze(1)
    return m


def corrupt(x, kind, level, g):
    if kind == "clean":
        return x.clone()
    if kind == "gauss":
        return (x + level * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == "sp":
        u = torch.rand(x.shape, generator=g); o = x.clone()
        o[u < level / 2] = 0.; o[u > 1 - level / 2] = 1.
        return o
    if kind == "drop":
        return x.masked_fill(torch.rand(x.shape, generator=g) < level, 0.)
    if kind == "occl":
        return x.masked_fill(boxes(len(x), int(level), 1, g), 0.)
    if kind == "patches":
        return x.masked_fill(boxes(len(x), H // 5, int(level), g), 0.)
    raise ValueError(kind)


TEST = [("clean", 0), ("drop", .4), ("patches", 3), ("occl", 10), ("gauss", .3), ("gauss", .4), ("sp", .15)]
VALS = [("clean", 0), ("drop", .3), ("patches", 2), ("occl", 8), ("gauss", .2), ("sp", .1)]
key = lambda k, l: f"{k}{l:g}"


def train_clf(x, y, epochs):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Flatten(), nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            b = perm[i:i + 256]; opt.zero_grad()
            F.cross_entropy(m(x[b]), y[b]).backward(); opt.step()
    return m.eval()


class DAE(nn.Module):
    def __init__(s, z=64):
        super().__init__()
        s.e = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                            nn.Flatten(), nn.Linear(32 * 49, z))
        s.d = nn.Sequential(nn.Linear(z, 32 * 49), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
                            nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(),
                            nn.ConvTranspose2d(16, 1, 3, 2, 1, output_padding=1), nn.Sigmoid())

    def forward(s, x):
        return s.d(s.e(x))


def noisy_batch(x, kinds):
    outs = []
    for p, k in zip(x.chunk(len(kinds)), kinds):
        lv = {"gauss": .1 + .4 * torch.rand(1).item(), "sp": .05 + .2 * torch.rand(1).item(),
              "drop": .1 + .5 * torch.rand(1).item(), "patches": 3, "occl": 10}[k]
        outs.append(corrupt(p, k, lv, None))
    return torch.cat(outs)


def train_dae(xtr, kinds, epochs):
    torch.manual_seed(0); m = DAE(); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(xtr)); tot = n = 0
        for i in range(0, len(xtr), 128):
            x = xtr[perm[i:i + 128]]; opt.zero_grad()
            l = F.mse_loss(m(noisy_batch(x, kinds)), x); l.backward(); opt.step()
            tot += l.item(); n += 1
        print(f"  DAE epoch {ep + 1}/{epochs} loss {tot / n:.5f}", flush=True)
    return m.eval()


def median3(x):
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    u = p.unfold(2, 3, 1).unfold(3, 3, 1)
    return u.reshape(*u.shape[:4], 9).median(-1).values


def trust_w(d, sp, sn):
    s = sn + (sp - sn) * (d > 0).float()
    return 1.0 / (1.0 + (d / s) ** 2)


class Lab:
    def __init__(s, M, K, dae=None):
        s.M = M; s.mu = M.mean(0); s.Mn = F.normalize(M - s.mu, dim=-1)
        s.K = min(K, len(M) // 2); s.dae = dae
        _, _, Vh = torch.linalg.svd(M - s.mu, full_matrices=False); s.V = Vh[:40]

    def sim(s, x):
        return F.normalize(x - s.mu, dim=-1) @ s.Mn.T

    def knn(s, x, K):
        return s.sim(x).topk(K, dim=-1).indices

    def med(s, q):
        return median3(q.view(-1, 1, H, H)).flatten(1)

    def pca(s, q):
        return s.mu + (q - s.mu) @ s.V.T @ s.V

    def dae_out(s, q):
        return s.dae(q.view(-1, 1, H, H)).flatten(1)

    def speck(s, q):
        return (q - s.med(q)).abs().mean(-1)

    def plain(s, q, beta):
        return torch.softmax(beta * s.sim(q), -1) @ s.M

    def nudge(s, q, beta, mix):
        return ((1 - mix) * q + mix * s.plain(q, beta)).clamp(0, 1)

    def fit(s, q, idx, lam, c):
        Mk = s.M[idx]; m0 = Mk.mean(1); A = Mk - m0.unsqueeze(1); y = q - m0
        Ac = A if c is None else A * c.unsqueeze(1)
        G = Ac @ A.transpose(1, 2); b = (Ac * y.unsqueeze(1)).sum(-1)
        K = A.shape[1]
        diag = G.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).clamp_min(1e-6)
        G = G + (lam * diag).unsqueeze(-1) * torch.eye(K)
        w = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)
        return (m0 + (w.unsqueeze(-1) * A).sum(1)).clamp(0, 1)

    def ridge(s, q, K, lam):
        return s.fit(q, s.knn(q, K), lam, None)

    def rr(s, q, lam, sp, sn, qsel=None, T=3):
        out = s.fit(q, s.knn(q if qsel is None else qsel, s.K), lam, None)
        for _ in range(T):
            out = s.fit(q, s.knn(out, s.K), lam, trust_w(q - out, sp, sn))
        return out

    def restore(s, q, r, rl, rsp, rsn):
        c = trust_w(q - r, rsp, rsn)
        return ((rl * c * q + r) / (rl * c + 1)).clamp(0, 1)

    def trust(s, q, beta, rl, rsp, rsn, T=2):
        x = q
        for _ in range(T):
            x = s.restore(q, s.plain(x, beta), rl, rsp, rsn)
        return x


@torch.no_grad()
def run(fn, o, bs=250):
    return torch.cat([fn(o[i:i + bs].flatten(1)).clamp(0, 1).view(-1, 1, H, H) for i in range(0, len(o), bs)])


def val_obj(fn, VAL):
    errs = [((run(fn, o) - x) ** 2).mean().item() for o, x in VAL.values()]
    return sum(errs[1:]) / (len(errs) - 1) + CW * errs[0]


def tune(fn, grid, VAL):
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals)); ob = val_obj(partial(fn, **p), VAL)
        if best is None or ob < best[0]:
            best = (ob, p)
    print(f"    tuned {best[1]}  (val obj {best[0]:.5f})", flush=True)
    return best[1]


def gate_fn(inner, xc_img, gqs):
    out = run(inner, xc_img).flatten(1); e = (out - xc_img.flatten(1)).abs().mean(-1)
    TAU = {g: torch.quantile(e, g).item() for g in gqs}

    def fn(q, gq):
        o = inner(q); e = (o - q).abs().mean(-1, keepdim=True); t = TAU[gq]
        return q + torch.sigmoid((e - t) / (.2 * t + 1e-4)) * (o - q)
    return fn


def nanmean(v):
    v = [t for t in v if t == t]
    return sum(v) / len(v) if v else float("nan")


def fmt(v):
    return "      -" if v != v else f"{v:8.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--mem", type=int, default=6000)
    ap.add_argument("--nval", type=int, default=500); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--K", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dae", action="store_true"); ap.add_argument("--dae-epochs", type=int, default=8)
    ap.add_argument("--dae-kinds", default="gauss,sp,drop,patches"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--cw", type=float, default=2.0); ap.add_argument("--val-kinds", default="all")
    a = ap.parse_args()
    global CW
    CW = a.cw
    if a.quick:
        a.mem, a.nval, a.ntest, a.dae_epochs, a.K = 1000, 100, 200, 1, 24
    torch.manual_seed(a.seed)
    (xtr, ytr), (xte, yte) = load(a.root)
    ntr = 5000 if a.quick else 55000
    print(f"mem={a.mem} nval={a.nval} ntest={a.ntest} K={a.K} dae={a.dae} kinds={a.dae_kinds}", flush=True)
    clf = train_clf(xtr[:ntr], ytr[:ntr], 1 if a.quick else 3)
    dae = train_dae(xtr[:ntr], a.dae_kinds.split(","), a.dae_epochs) if a.dae else None
    M = xtr[:a.mem].flatten(1)
    xv = xtr[-5000:][:a.nval]; g = torch.Generator().manual_seed(123)
    vk = None if a.val_kinds == "all" else a.val_kinds.split(",")
    VAL = {key(k, l): (corrupt(xv, k, l, g), xv) for k, l in VALS if k == "clean" or vk is None or k in vk}
    print("val sets:", list(VAL), flush=True)
    xt, yt = xte[:a.ntest], yte[:a.ntest]; g = torch.Generator().manual_seed(777); tests = {}
    for k, l in TEST:
        o = corrupt(xt, k, l, g); d = (o - xt).abs()
        tests[key(k, l)] = (o, xt, (xt > .5) & (d < .1), d >= .1, yt)
    L = Lab(M, a.K, dae); P = {}; METHODS = []
    RG = dict(rl=[.5, 2., 8., 32.], rsp=[.1, .3, .6], rsn=[.1, .2, .4])
    add = lambda n, f: METHODS.append((n, f))
    add("identity (corrupted input)", lambda q: q)
    add("median 3x3 (no memory)", L.med)
    add("PCA-40 projection (no memory)", L.pca)
    print("tuning...", flush=True)
    P["plain"] = tune(L.plain, dict(beta=[5., 20., 50.]), VAL); add("mentor plain read", partial(L.plain, **P["plain"]))
    P["nudge"] = tune(L.nudge, dict(beta=[20., 50.], mix=[.3, .5, .7]), VAL); add("nudge blend", partial(L.nudge, **P["nudge"]))
    P["ridge"] = tune(L.ridge, dict(K=[16, L.K], lam=[.01, .1, 1.]), VAL); add("A  local ridge read", partial(L.ridge, **P["ridge"]))
    P["rr"] = tune(L.rr, dict(lam=[.03, .3], sp=[.25, .5], sn=[.15, .3]), VAL); add("A+ robust IRLS read", partial(L.rr, **P["rr"]))
    rrr = lambda q, rl, rsp, rsn: L.restore(q, L.rr(q, **P["rr"]), rl, rsp, rsn)
    P["rrr"] = tune(rrr, RG, VAL); rrr_f = partial(rrr, **P["rrr"]); add("A+ -> restore", rrr_f)
    P["trust"] = tune(L.trust, dict(beta=[20., 50., 100.], **RG), VAL); add("trust-fill (plain read)", partial(L.trust, **P["trust"]))
    mrrr = lambda q, rl, rsp, rsn: L.restore(q, L.rr(L.med(q), **P["rr"]), rl, rsp, rsn)
    P["mrrr"] = tune(mrrr, RG, VAL); mrrr_f = partial(mrrr, **P["mrrr"]); add("median -> A+ -> restore", mrrr_f)
    tau_r = torch.quantile(L.speck(VAL["clean0"][0].flatten(1)), .99).item()
    routed = lambda q: torch.where((L.speck(q) > tau_r).unsqueeze(-1), mrrr_f(q), rrr_f(q))
    add("ROUTED (speckle->median path)", routed)
    gq = [.9, .97, .995]
    gf = gate_fn(rrr_f, VAL["clean0"][0], gq); P["g1"] = tune(gf, dict(gq=gq), VAL); add("A+ -> restore -> GATE", partial(gf, **P["g1"]))
    gf2 = gate_fn(routed, VAL["clean0"][0], gq); P["g2"] = tune(gf2, dict(gq=gq), VAL); add("ROUTED -> GATE", partial(gf2, **P["g2"]))
    rr_f = partial(L.rr, **P["rr"])
    gf3 = gate_fn(rr_f, VAL["clean0"][0], gq); P["g3"] = tune(gf3, dict(gq=gq), VAL); add("A+ raw -> GATE", partial(gf3, **P["g3"]))
    mrr_f = lambda q: L.rr(L.med(q), **P["rr"])
    gf4 = gate_fn(mrr_f, VAL["clean0"][0], gq); P["g4"] = tune(gf4, dict(gq=gq), VAL); add("median -> A+ raw -> GATE", partial(gf4, **P["g4"]))
    if dae is not None:
        add("DAE (no memory)", L.dae_out)
        dr = lambda q, rl, rsp, rsn: L.restore(q, L.dae_out(q), rl, rsp, rsn)
        P["dr"] = tune(dr, RG, VAL); add("DAE -> restore", partial(dr, **P["dr"]))
        dm = lambda q, rl, rsp, rsn: L.restore(q, L.rr(q, **P["rr"], qsel=L.dae_out(q)), rl, rsp, rsn)
        P["dm"] = tune(dm, RG, VAL); add("DAE-guided A+ -> restore", partial(dm, **P["dm"]))
    if dae is not None:
        mixf = lambda q, w: w * L.dae_out(q) + (1 - w) * L.rr(q, **P["rr"])
        P["mix"] = tune(mixf, dict(w=[.3, .5, .7, .85]), VAL); mix_f = partial(mixf, **P["mix"]); add("COMBO blend DAE+A+ (w tuned)", mix_f)
        add("COMBO blend 50/50 (untuned)", partial(mixf, w=.5))
        def self(q, m):
            d = L.dae_out(q); r = L.rr(q, **P["rr"])
            ld = F.relu(q - d).mean(-1, keepdim=True); lr = F.relu(q - r).mean(-1, keepdim=True)
            u = (ld > lr + m).float(); return u * r + (1 - u) * d
        P["sel"] = tune(self, dict(m=[0., .002, .005, .01]), VAL); add("COMBO select by ink loss", partial(self, **P["sel"]))
        gfm = gate_fn(mix_f, VAL["clean0"][0], gq); P["gm"] = tune(gfm, dict(gq=gq), VAL); add("COMBO blend -> GATE", partial(gfm, **P["gm"]))
    print("evaluating...", flush=True)
    RES = []
    with torch.no_grad():
        for name, fn in METHODS:
            t0 = time.time(); r = {}
            for k, (o, x, vis, dmg, y) in tests.items():
                out = run(fn, o); e = (out - x) ** 2
                r[k] = dict(mse=e.mean().item(), acc=(clf(out).argmax(1) == y).float().mean().item(),
                            vis=(out - x).abs()[vis].mean().item() if vis.any() else float("nan"),
                            rec=e[dmg].mean().item() if dmg.any() else float("nan"))
            r["ms"] = (time.time() - t0) / (len(tests) * len(xt)) * 1000
            RES.append((name, r)); print(f"  done {name}", flush=True)
    keys = list(tests); w = max(len(n) for n, _ in RES)
    for metric, title in [("acc", "ACCURACY (higher better)"), ("mse", "MSE vs CLEAN image (lower better)"),
                          ("vis", "VISIBLE-STROKE error (lower = visible parts preserved)"),
                          ("rec", "RECOVERY error on damaged pixels (lower better)")]:
        print(f"\n{title}\n{'':<{w}}  " + "".join(f"{k:>9}" for k in keys))
        for n, r in RES:
            print(f"{n:<{w}}  " + "".join(f"{fmt(r[k][metric]):>9}" for k in keys))
    nk = [k for k in keys if k != "clean0"]
    print(f"\nSUMMARY\n{'':<{w}}  clean_mse noisy_mse clean_acc noisy_acc      vis      rec   ms/img")
    for n, r in RES:
        print(f"{n:<{w}}  {r['clean0']['mse']:9.4f} {nanmean([r[k]['mse'] for k in nk]):9.4f} {r['clean0']['acc']:9.3f} "
              f"{nanmean([r[k]['acc'] for k in nk]):9.3f} {nanmean([r[k]['vis'] for k in nk]):8.4f} "
              f"{nanmean([r[k]['rec'] for k in nk]):8.4f} {r['ms']:8.2f}")


if __name__ == "__main__":
    main()
