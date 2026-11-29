"""Read rules that work on clean AND noisy input, tested on an autoencoder (MNIST / CIFAR-10).

Pipeline: x -> [read rule] -> image.  Latent rules run enc -> read -> dec; pixel rules read in pixel space.
Metrics per corruption: acc (clean-trained CNN on the output), mse (output vs CLEAN image),
vis (|output - clean| on pixels that were bright AND untouched: "are visible strokes preserved?"),
and for clean input: drift = mse(output, input) (how much the read damages clean data).

    python -m benchmarks.read_rules_ae --data mnist
    python -m benchmarks.read_rules_ae --data cifar10      # latent rules only (pixel prototypes make no sense on CIFAR)
"""
import argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def get_data(name, root, n_train, n_test):
    try: import torchvision as tv
    except ImportError: raise SystemExit("pip install torchvision  (needed only to download MNIST/CIFAR-10)")
    cls = tv.datasets.MNIST if name == "mnist" else tv.datasets.CIFAR10
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    def prep(ds, n):
        x = torch.as_tensor(np.asarray(ds.data)).float() / 255
        x = x.unsqueeze(1) if name == "mnist" else x.permute(0, 3, 1, 2)
        return x[:n].contiguous(), torch.as_tensor(np.asarray(ds.targets))[:n]
    return prep(tr, n_train), prep(te, n_test)


class AE(nn.Module):
    def __init__(s, c, hw, zd):
        super().__init__(); f = hw // 4
        s.e = nn.Sequential(nn.Conv2d(c, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                            nn.Flatten(), nn.Linear(64 * f * f, zd))
        s.d = nn.Sequential(nn.Linear(zd, 64 * f * f), nn.ReLU(), nn.Unflatten(1, (64, f, f)),
                            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, c, 4, 2, 1), nn.Sigmoid())


def clf_net(c):
    return nn.Sequential(nn.Conv2d(c, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, 10))


def fit(model, loss_fn, x, y, epochs, lr=2e-3, bs=128):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(bs):
            opt.zero_grad(); loss_fn(model, x[i], y[i]).backward(); opt.step()


def kmeans(x, k, iters=20, seed=0):
    g = torch.Generator().manual_seed(seed); c = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            if (a == j).any(): c[j] = x[a == j].mean(0)
    return c


def protos(feat, y, k): return torch.cat([kmeans(feat[y == c], k) for c in range(10)])
def unit(a): return F.normalize(a, dim=-1, eps=1e-8)


def read(q, M, beta, center=None):
    qq, mm = (q, M) if center is None else (q - center, M - center)
    return torch.softmax(beta * unit(qq) @ unit(mm).T, -1) @ M


def corrupt(x, kind, lvl, seed):
    g = torch.Generator().manual_seed(seed); B, C, H, W = x.shape
    if kind == "clean": return x
    if kind == "drop": return x.masked_fill(torch.rand(B, 1, H, W, generator=g) < lvl, 0.)
    if kind == "gauss": return (x + lvl * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == "sp":
        u = torch.rand(B, 1, H, W, generator=g)
        return torch.where(u > 1 - lvl / 2, torch.ones_like(x), torch.where(u < lvl / 2, torch.zeros_like(x), x))
    out = x.clone()
    side, n = (int(lvl), 1) if kind == "occl" else (H // 5, int(lvl))   # patches: n small erased blocks
    for _ in range(n):
        r, c = torch.randint(0, H - side + 1, (B,), generator=g), torch.randint(0, W - side + 1, (B,), generator=g)
        for b in range(B): out[b, :, r[b]:r[b] + side, c[b]:c[b] + side] = 0
    return out


EVAL = [("clean", 0), ("drop", .4), ("patches", 3), ("occl", 10), ("gauss", .3), ("gauss", .4), ("sp", .15)]
SEL = [("clean", 0), ("drop", .5), ("patches", 2), ("occl", 8), ("gauss", .3), ("sp", .1)]   # tuning levels differ from reported


def noisy_batch(a):
    """Training-time corruption (denoising AE): a quarter each of gaussian / salt-pepper / pixel dropout / erased patches."""
    n, H = len(a), a.shape[-1]; q = n // 4; o = a.clone(); ar = torch.arange(H)
    o[:q] = (a[:q] + torch.rand(q, 1, 1, 1) * .4 * torch.randn_like(a[:q])).clamp(0, 1)
    u = torch.rand(q, 1, H, H); pr = torch.rand(q, 1, 1, 1) * .2; b = a[q:2 * q]
    o[q:2 * q] = torch.where(u > 1 - pr / 2, torch.ones_like(b), torch.where(u < pr / 2, torch.zeros_like(b), b))
    o[2 * q:3 * q] = a[2 * q:3 * q].masked_fill(torch.rand(q, 1, H, H) < torch.rand(q, 1, 1, 1) * .6, 0.)
    m = n - 3 * q; side = H // 5; box = torch.zeros(m, 1, H, H, dtype=torch.bool)
    for _ in range(3):
        r, c = torch.randint(0, H - side + 1, (m, 1, 1)), torch.randint(0, H - side + 1, (m, 1, 1))
        box |= ((ar.view(1, H, 1) >= r) & (ar.view(1, H, 1) < r + side) & (ar.view(1, 1, H) >= c) & (ar.view(1, 1, H) < c + side)).unsqueeze(1)
    o[3 * q:] = a[3 * q:].masked_fill(box, 0.)
    return o


class Ctx:
    pass


def build(args):
    torch.manual_seed(args.seed)
    (xtr, ytr), (xte, yte) = get_data(args.data, args.root, args.n_train, args.n_test)
    C, H = xtr.shape[1], xtr.shape[2]
    ae = AE(C, H, args.zdim); clf = clf_net(C); clf(xtr[:2])
    t = time.time()
    nz = noisy_batch if args.noise_train else (lambda a: a)
    fit(ae, lambda m, a, b: F.mse_loss(m.d(m.e(nz(a))), a), xtr, ytr, args.epochs)
    fit(clf, lambda m, a, b: F.cross_entropy(m(a), b), xtr, ytr, 2)
    ae.eval(); clf.eval(); print(f"trained AE+clf in {time.time()-t:.0f}s")
    X = Ctx(); X.ae, X.clf, X.shape, X.args = ae, clf, (C, H, H), args
    X.enc = lambda x: ae.e(x); X.dec = lambda z: ae.d(z)
    with torch.no_grad():
        Ztr = torch.cat([ae.e(b) for b in xtr.split(2000)]); X.Mz = protos(Ztr, ytr, args.k); X.muz = Ztr.mean(0)
        r = read(Ztr, X.Mz, args.beta_lat, X.muz); e = (Ztr - r).norm(dim=-1)
        X.e_med = e.median(); X.e_spr = (torch.quantile(e, .9) - e.median()).clamp_min(1e-6)      # latent novelty calib (clean train)
        if args.data == "mnist":
            X.xtrf = xtr.flatten(1); X.Mp = protos(X.xtrf, ytr, args.k); calib_pix(X)
    return X, (xtr, ytr), (xte, yte)


def calib_pix(X):    # coverage calibration from CLEAN train only (redo if beta_pix changes)
    c = cov(X.xtrf, pix_read(X, X.xtrf))
    X.c_med = c.median(); X.c_spr = (c.median() - torch.quantile(c, .1)).clamp_min(1e-6)


def pix_read(X, xf, beta=None): return read(xf, X.Mp, beta or X.args.beta_pix)      # uncentered: dark pixels carry no evidence
def cov(xf, r): return (xf * r).sum(-1) / (r * r).sum(-1).clamp_min(1e-6)            # fraction of prototype ink present in the query


def rules(X, a):
    sg = torch.sigmoid
    def lat(x, mode):
        z = X.enc(x); r = read(z, X.Mz, a.beta_lat, X.muz)
        if mode == "plain": o = r
        elif mode == "nudge": o = .5 * (z + r)
        else:
            e = (z - r).norm(dim=-1, keepdim=True); g = sg((e - (X.e_med + a.q_lat * X.e_spr)) / (X.e_spr / a.sharp))
            o = z + g * (r - z)
        return X.dec(o)
    R = {"identity (corrupted input)": lambda x: x,
         "AE only": lambda x: X.dec(X.enc(x)),
         "latent read (CURRENT)": lambda x: lat(x, "plain"),
         "latent nudge .5(z+r)": lambda x: lat(x, "nudge"),
         "latent novelty gate": lambda x: lat(x, "gate")}
    if a.data == "mnist":
        shp = lambda f: f.view(-1, *X.shape)
        def fill(x, beta=None):               # preserve-and-complete: keep bright input pixels, fill dark ones from the prototype
            xf = x.flatten(1); r = pix_read(X, xf, beta); return xf, r, sg((a.tau - xf) / a.T)
        def pix_fill(x): xf, r, gt = fill(x); return shp(xf + gt * (r - xf))
        def pix_clamp(x):                      # iterate with the visible part clamped (classic pattern completion), beta grows
            xf = x.flatten(1); s = xf; gt = sg((a.tau - xf) / a.T)
            for t in range(3): s = xf + gt * (pix_read(X, s, a.beta_pix * (1 + t)) - xf)
            return shp(s)
        def pix_cov(x, q=None):                # fill only when the query is MISSING prototype ink (calibrated on clean train)
            xf, r, gt = fill(x); c = cov(xf, r)
            g = sg(((X.c_med - (a.q_pix if q is None else q) * X.c_spr) - c) / (X.c_spr / a.sharp))[:, None]
            return shp(xf + g * gt * (r - xf))
        R.update({"pixel read (plain)": lambda x: shp(pix_read(X, x.flatten(1))),
                  "pixel fill (keep bright)": pix_fill,
                  "pixel fill + clamp x3": pix_clamp,
                  "pixel coverage-gated fill": pix_cov,
                  "coverage-gated fill -> AE": lambda x: X.dec(X.enc(pix_cov(x)))})
    return R


@torch.no_grad()
def evaluate(X, R, x, y, evals=EVAL, seed=11, bs=1000):
    res = {}; cache = {}
    for name, fn in R.items():
        res[name] = {}
        for kind, lvl in evals:
            acc = mse = vis = drift = 0.; n = 0; nv = 0
            if (kind, lvl) not in cache: cache[(kind, lvl)] = corrupt(x, kind, lvl, seed)
            xin_all = cache[(kind, lvl)]
            for i in range(0, len(x), bs):
                xc, xi, yy = x[i:i + bs], xin_all[i:i + bs], y[i:i + bs]
                o = fn(xi); acc += (X.clf(o).argmax(1) == yy).sum().item(); mse += F.mse_loss(o, xc, reduction="sum").item() / xc[0].numel()
                drift += F.mse_loss(o, xi, reduction="sum").item() / xc[0].numel()
                m = (xc > .5) & (xi == xc)
                if m.any(): vis += (o - xc).abs()[m].sum().item(); nv += m.sum().item()
                n += len(xc)
            res[name][(kind, lvl)] = dict(acc=acc / n, mse=mse / n, vis=vis / max(nv, 1), drift=drift / n)
    return res


def show(res):
    kinds = ["clean" if k == "clean" else f"{k}{l:g}" for k, l in EVAL]; w = 30
    for title, key, fmt in [("ACCURACY of output (higher better)", "acc", "{:.3f}"), ("MSE vs CLEAN image (lower better)", "mse", "{:.4f}"),
                            ("VISIBLE-STROKE error (lower = visible parts preserved)", "vis", "{:.3f}")]:
        print(f"\n{title}\n{'':{w}}" + "".join(f"{k:>9}" for k in kinds))
        for n, r in res.items(): print(f"{n:{w}}" + "".join(f"{fmt.format(r[e][key]):>9}" for e in EVAL))
    print(f"\nSUMMARY (clean_drift = how much the read changes a CLEAN input; want ~0)\n{'':{w}}{'clean_drift':>12}{'noisy_acc':>11}{'noisy_mse':>11}{'clean_acc':>11}")
    for n, r in res.items():
        nz = [e for e in EVAL if e[0] != "clean"]
        print(f"{n:{w}}{r[('clean',0)]['drift']:>12.4f}{np.mean([r[e]['acc'] for e in nz]):>11.3f}{np.mean([r[e]['mse'] for e in nz]):>11.4f}{r[('clean',0)]['acc']:>11.3f}")


def tune(X, a, x, y):
    print("\ntuning pixel coverage-gated fill on SEL levels (train subset, different levels/seed):")
    xs, ys = x[:2000], y[:2000]; best = None
    for bp in (10, 20, 50):
        for q in (0., 1., 2.):
            a.beta_pix, a.q_pix = bp, q; calib_pix(X)
            r = evaluate(X, {"c": rules(X, a)["pixel coverage-gated fill"]}, xs, ys, SEL, seed=7)["c"]
            s = np.mean([v["mse"] for v in r.values()]) + 0.5 * r[("clean", 0)]["drift"]   # penalize touching clean data
            print(f"  beta_pix={bp:<3} q={q}: score={s:.5f}")
            if best is None or s < best[0]: best = (s, bp, q)
    a.beta_pix, a.q_pix = best[1], best[2]; calib_pix(X); print(f"  -> using beta_pix={best[1]} q_pix={best[2]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="mnist", choices=["mnist", "cifar10"]); p.add_argument("--root", default="data")
    p.add_argument("--epochs", type=int, default=5); p.add_argument("--zdim", type=int, default=64); p.add_argument("--k", type=int, default=8)
    p.add_argument("--n-train", type=int, default=60000); p.add_argument("--n-test", type=int, default=10000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta-lat", type=float, default=20); p.add_argument("--beta-pix", type=float, default=20)
    p.add_argument("--tau", type=float, default=.5); p.add_argument("--T", type=float, default=.2)
    p.add_argument("--q-lat", type=float, default=1.); p.add_argument("--q-pix", type=float, default=1.); p.add_argument("--sharp", type=float, default=2.)
    p.add_argument("--noise-train", action="store_true"); p.add_argument("--tune", action="store_true"); p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick: a.n_train, a.n_test, a.epochs = 6000, 1000, 2
    X, (xtr, ytr), (xte, yte) = build(a)
    if a.tune and a.data == "mnist": tune(X, a, xtr, ytr)
    show(evaluate(X, rules(X, a), xte, yte))
