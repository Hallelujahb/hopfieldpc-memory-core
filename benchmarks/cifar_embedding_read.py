"""CIFAR-10, mentor's protocol: CNN backbone -> z -> [read rule] -> linear head, accuracy under noise.

The read sits on the EMBEDDING (a trained CNN's z is class-clustered; pixel space is not), memory = k-means
prototypes of train embeddings, scores centered by the train mean (Ramsauer-style), beta/q picked on a held-out
validation split with noise levels that differ from the reported ones.

    python -m benchmarks.cifar_embedding_read --quick
    python -m benchmarks.cifar_embedding_read --epochs 20 --k 20
"""
import argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from benchmarks.read_rules_ae import get_data, corrupt, protos, read

EVAL = [("clean", 0), ("gauss", .1), ("gauss", .2), ("gauss", .3), ("sp", .05), ("sp", .15), ("occl", 8), ("occl", 12), ("drop", .3)]
SEL = [("clean", 0), ("gauss", .15), ("sp", .08), ("occl", 10), ("drop", .2)]      # validation levels differ from reported


class Net(nn.Module):
    def __init__(s, zd):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.enc = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), nn.Flatten(), nn.Linear(128 * 16, zd))
        s.head = nn.Linear(zd, 10)


@torch.no_grad()
def embed(net, x, dev, bs=1000): return torch.cat([net.enc(b.to(dev)).cpu() for b in x.split(bs)])


def noisy(a):
    """Corrupt each third of the batch with a different noise type (gauss / salt-pepper / cutout)."""
    n = len(a); t = n // 3; o = a.clone(); d = a.device
    o[:t] = (a[:t] + torch.rand(t, 1, 1, 1, device=d) * .3 * torch.randn_like(a[:t])).clamp(0, 1)
    m = n - 2 * t; u = torch.rand(m, 1, 32, 32, device=d); pr = torch.rand(m, 1, 1, 1, device=d) * .15; b = a[t:t + m]
    o[t:t + m] = torch.where(u > 1 - pr / 2, torch.ones_like(b), torch.where(u < pr / 2, torch.zeros_like(b), b))
    r, c = torch.randint(0, 25, (t, 1, 1), device=d), torch.randint(0, 25, (t, 1, 1), device=d); ar = torch.arange(32, device=d)
    box = ((ar.view(1, 32, 1) >= r) & (ar.view(1, 32, 1) < r + 8) & (ar.view(1, 1, 32) >= c) & (ar.view(1, 1, 32) < c + 8)).unsqueeze(1)
    o[n - t:] = a[n - t:].masked_fill(box, 0.)
    return o


def train(net, x, y, epochs, dev, bs=128, noise_aug=False):
    opt = torch.optim.Adam(net.parameters(), 2e-3); net.train()
    for ep in range(epochs):
        for i in torch.randperm(len(x)).split(bs):
            a, b = x[i].to(dev), y[i].to(dev)
            a = torch.where(torch.rand(len(a), 1, 1, 1, device=dev) < .5, a.flip(3), a)
            if noise_aug: a = noisy(a)
            opt.zero_grad(); F.cross_entropy(net.head(net.enc(a)), b).backward(); opt.step()
    net.eval()


def make_rules(M, mu, med, spr, a, net):
    sg = torch.sigmoid; lab = torch.arange(10).repeat_interleave(a.k)
    def fusion(z, beta, lam):      # late fusion: head log-probs + lam * log(prototype class mass); input is never replaced
        pc = torch.softmax(beta * F.normalize(z - mu, dim=-1) @ F.normalize(M - mu, dim=-1).T, -1) @ F.one_hot(lab, 10).float()
        return F.log_softmax(net.head(z), -1) + lam * torch.log(pc + 1e-6)
    def plain(z, beta, q=None, sharp=2.): return read(z, M, beta, mu)
    def nudge(z, beta, q=None, sharp=2.): return .5 * (z + read(z, M, beta, mu))
    def gate(z, beta, q=1., sharp=2.):
        r = read(z, M, beta, mu); e = (z - r).norm(dim=-1, keepdim=True)
        return z + sg((e - (med + q * spr)) / (spr / sharp)) * (r - z)
    emb = {"baseline (no read)": lambda z, **k: z, "plain read (mentor)": plain, "nudge .5(z+r)": nudge, "novelty gate": gate}
    out = {n: (lambda f: lambda z, **kw: net.head(f(z, **kw)))(f) for n, f in emb.items()}
    out["logit fusion (new)"] = fusion
    return out


@torch.no_grad()
def acc(net, rule, x, y, evals, dev, seed, kw, cache):
    out = {}
    for kind, lvl in evals:
        if (kind, lvl, seed) not in cache: cache[(kind, lvl, seed)] = embed(net, corrupt(x, kind, lvl, seed), dev)
        z = cache[(kind, lvl, seed)]
        out[(kind, lvl)] = (rule(z, **kw).argmax(1) == y).float().mean().item()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data"); p.add_argument("--epochs", type=int, default=15); p.add_argument("--zdim", type=int, default=128)
    p.add_argument("--k", type=int, default=20); p.add_argument("--seed", type=int, default=0); p.add_argument("--quick", action="store_true"); p.add_argument("--noise-aug", action="store_true")
    a = p.parse_args(); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device", dev)
    (xa, ya), (xte, yte) = get_data("cifar10", a.root, 50000, 10000)
    if a.quick: xa, ya, xte, yte, a.epochs = xa[:8000], ya[:8000], xte[:1000], yte[:1000], 3
    nv = len(xa) // 10; xtr, ytr, xva, yva = xa[:-nv], ya[:-nv], xa[-nv:], ya[-nv:]
    net = Net(a.zdim).to(dev); t = time.time(); train(net, xtr, ytr, a.epochs, dev, noise_aug=a.noise_aug); print(f"backbone trained in {time.time()-t:.0f}s")
    Z = embed(net, xtr, dev); mu = Z.mean(0); M = protos(Z, ytr, a.k).to("cpu"); net.cpu()
    r = read(Z, M, 20., mu); e = (Z - r).norm(dim=-1); med = e.median(); spr = (torch.quantile(e, .9) - med).clamp_min(1e-6)
    R = make_rules(M, mu, med, spr, a, net); dev = "cpu"; cache = {}
    best = {}
    for name, rule in R.items():                      # tune beta (and q for the gate) on validation, different noise levels
        if name.startswith("baseline"): best[name] = {}; continue
        if name.startswith("logit"): grid = [dict(beta=b, lam=l) for b in (5., 20., 50., 100.) for l in (.25, .5, 1., 2.)]
        else: grid = [dict(beta=b, q=q) for b in (1., 5., 20., 50., 100.) for q in ((0., 1., 2.) if name == "novelty gate" else (None,))]
        sc = [np.mean(list(acc(net, rule, xva, yva, SEL, dev, 7, kw, cache).values())) for kw in grid]
        best[name] = grid[int(np.argmax(sc))]; print(f"tuned {name}: {best[name]} (val acc {max(sc):.3f})")
    print("\nTEST accuracy" + " " * 8 + "".join(f"{k}{l:g}".rjust(9) for k, l in EVAL))
    summ = []
    for name, rule in R.items():
        r_ = acc(net, rule, xte, yte, EVAL, dev, 11, best[name], cache)
        print(f"{name:21}" + "".join(f"{r_[e]:9.3f}" for e in EVAL))
        summ.append((name, r_[("clean", 0)], np.mean([v for k, v in r_.items() if k[0] != "clean"])))
    print("\nSUMMARY            clean_acc  noisy_acc_avg")
    for n, c, nz in summ: print(f"{n:21}{c:9.3f}{nz:14.3f}")
