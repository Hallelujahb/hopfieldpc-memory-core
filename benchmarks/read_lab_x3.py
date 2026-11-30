"""read_lab_x3: ORACLE diagnostic for missing strokes. The true erased-stroke mask is given to each fit.
Fits use trusted pixels only, only damaged pixels are filled. Reuses x1 helpers."""
import argparse, itertools
from functools import partial
import torch, torch.nn.functional as F
import benchmarks.read_lab_x1 as x1

H = x1.H
INK = ("drop", "patches", "occl")


def erased(o, x):
    return (x - o) >= .5


def trust(er, d):
    e = er.float()
    if d:
        e = F.max_pool2d(e, 2 * d + 1, 1, d)
    return (1 - e).flatten(1)


def msim(L, q, c):
    qc = (q - L.mu) * c; Mc = L.M - L.mu
    dq = qc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dm = (c @ (Mc ** 2).T).sqrt().clamp_min(1e-6)
    return (qc @ Mc.T) / (dq * dm)


def ridge_o(L, q, c, K, lam):
    return L.fit(q, msim(L, q, c).topk(min(K, len(L.M) // 2), -1).indices, lam, c)


def plain_o(L, q, c, beta):
    return torch.softmax(beta * msim(L, q, c), -1) @ L.M


def pca_o(L, q, c, lam):
    V = L.V; G = (V.unsqueeze(0) * c.unsqueeze(1)) @ V.T
    b = ((q - L.mu) * c) @ V.T
    G = G + lam * G.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).clamp_min(1e-6).unsqueeze(-1) * torch.eye(V.shape[0])
    w = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)
    return L.mu + w @ V


@torch.no_grad()
def apply(fn, o, c, fillonly, bs=250):
    outs = []
    for i in range(0, len(o), bs):
        q = o[i:i + bs].flatten(1); cc = c[i:i + bs]
        out = fn(q, cc).clamp(0, 1)
        outs.append((torch.where(cc == 0, out, q) if fillonly else out).view(-1, 1, H, H))
    return torch.cat(outs)


def metrics(out, x, o, y, clf, er):
    bg = (x < .05) & (o < .05)
    return dict(mse=((out - x) ** 2).mean().item(), acc=(clf(out).argmax(1) == y).float().mean().item(),
                r5=(out[er] > .5).float().mean().item(), r3=(out[er] > .3).float().mean().item(),
                fm=out[er].mean().item(), leak=out[bg].mean().item())


def tune(name, fn, grid, VAL):
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid.keys(), vals)); f = partial(fn, **p); tot = 0.
        for o, x, c in VAL:
            tot += ((apply(f, o, c, True) - x) ** 2).mean().item()
        if best is None or tot < best[0]:
            best = (tot, p)
    print(f"  tuned {name}: {best[1]}  (val {best[0] / len(VAL):.5f})", flush=True)
    return partial(fn, **best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--mem", type=int, default=6000)
    ap.add_argument("--nval", type=int, default=500); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--K", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.mem, a.nval, a.ntest, a.K = 1000, 100, 200, 24
    torch.manual_seed(a.seed)
    (xtr, ytr), (xte, yte) = x1.load(a.root)
    ntr = 5000 if a.quick else 55000
    clf = x1.train_clf(xtr[:ntr], ytr[:ntr], 1 if a.quick else 3)
    M = xtr[:a.mem].flatten(1); L = x1.Lab(M, a.K, None)
    xv = xtr[-5000:][:a.nval]; g = torch.Generator().manual_seed(123); VAL = []
    for k, l in x1.VALS:
        if k in INK:
            o = x1.corrupt(xv, k, l, g); VAL.append((o, xv, trust(erased(o, xv), 0)))
    xt, yt = xte[:a.ntest], yte[:a.ntest]; g = torch.Generator().manual_seed(777); T = {}
    for k, l in x1.TEST:
        if k in INK:
            o = x1.corrupt(xt, k, l, g); T[x1.key(k, l)] = (o, erased(o, xt))
    print(f"mem={a.mem} K={a.K} ntest={a.ntest}  tuning on val ink kinds...", flush=True)
    Ks = [16, a.K, 128] if not a.quick else [16, a.K]
    METH = [("identity", lambda q, c: q, False),
            ("BLIND A+ robust (x2 params)", lambda q, c: L.rr(q, lam=.03, sp=.5, sn=.3), False),
            ("ORACLE local ridge", tune("ridge", partial(ridge_o, L), dict(K=Ks, lam=[.01, .1, 1.]), VAL), True),
            ("ORACLE PCA-40 gappy", tune("pca", partial(pca_o, L), dict(lam=[.01, .1, 1.]), VAL), True),
            ("ORACLE masked plain read", tune("plain", partial(plain_o, L), dict(beta=[20., 50., 100.]), VAL), True)]
    for d in (0, 2):
        print(f"\n##### mask dilation {d} px (0 = exact erased stroke pixels)")
        for kk, (o, er) in T.items():
            c = trust(er, d)
            print(f"\n{kk}  (erased stroke pixels: {er.sum().item()})")
            print(f"{'':<30}{'mse':>8}{'acc':>7}{'rec@.5':>8}{'rec@.3':>8}{'fillmean':>9}{'leak':>8}")
            for name, fn, fo in METH:
                m = metrics(apply(fn, o, c, fo), xt, o, yt, clf, er)
                print(f"{name:<30}{m['mse']:8.4f}{m['acc']:7.3f}{m['r5']:8.3f}{m['r3']:8.3f}{m['fm']:9.3f}{m['leak']:8.4f}", flush=True)


if __name__ == "__main__":
    main()
