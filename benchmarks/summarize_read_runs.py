"""Summarize read_lab_x5 logs over seeds: mean +- std tables and % change vs the plain softmax read (markdown)."""
import argparse, math, statistics as st

COLS = ["clean", "seen_mse", "seen_acc", "seen_rec", "seen_leak", "held_mse", "held_acc", "held_rec", "held_leak", "noise_mse"]


def parse(path):
    rows, on = {}, False
    for ln in open(path, errors="ignore"):
        if ln.startswith("SUMMARY"):
            on = True; continue
        if on and ln.count("|") == 3 and "seen:" not in ln:
            a, b, c, d = ln.split("|"); t = a.split()
            f = lambda s: [math.nan if x == "-" else float(x) for x in s.split()]
            rows[" ".join(t[:-1])] = f(t[-1]) + f(b) + f(c) + f(d)
    return rows


def ms(v):
    v = [x for x in v if x == x]
    if not v: return math.nan, math.nan
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0.0)


def cell(m, s, nd=4):
    return "-" if m != m else f"{m:.{nd}f} ± {s:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("logs", nargs="+"); ap.add_argument("-o")
    ap.add_argument("--base", default="mentor plain read (beta 20)")
    a = ap.parse_args(); runs = [parse(p) for p in a.logs]
    names = [n for n in runs[0] if all(n in r for r in runs)]
    agg = {n: [ms([r[n][i] for r in runs]) for i in range(len(COLS))] for n in names}
    out = [f"Mean ± std over {len(runs)} seeds (each seed: different memory sample, test images, noise, detector).",
           "Lower is better for MSE and leak; higher is better for acc and recall. 'seen' = erasures the detector trained on "
           "(dropout 0.4, 3 patches, 10x10 block); 'held' = bar and disc erasures it never saw; 'noise' = mean MSE over gauss0.3, gauss0.4, sp0.15.\n"]
    for title, idx in [("Clean input and erasure damage (seen kinds)", [0, 1, 2, 3, 4]),
                       ("Erasure shapes never seen by the detector", [5, 6, 7, 8]), ("Noise (no ink erased)", [9])]:
        out.append(f"### {title}\n\n| method | " + " | ".join(COLS[i] for i in idx) + " |\n|---|" + "---|" * len(idx))
        for n in names:
            out.append(f"| {n} | " + " | ".join(cell(*agg[n][i], 3 if 'acc' in COLS[i] or 'rec' in COLS[i] else 4) for i in idx) + " |")
        out.append("")
    if a.base in agg:
        out.append(f"### Change versus `{a.base}` (negative MSE/leak change = better; accuracy and recall in absolute points)\n")
        out.append("| method | clean MSE | erasure MSE | held-out shape MSE | noise MSE | erasure acc (pts) | erasure recall (pts) | leak |\n|---|---|---|---|---|---|---|---|")
        b = agg[a.base]; pct = lambda n, i: (agg[n][i][0] / b[i][0] - 1) * 100 if b[i][0] == b[i][0] and agg[n][i][0] == agg[n][i][0] else math.nan
        pts = lambda n, i: (agg[n][i][0] - b[i][0]) * 100
        f = lambda v, p="%": "-" if v != v else f"{v:+.0f}{p}"
        for n in names:
            if n == a.base: continue
            out.append(f"| {n} | {f(pct(n, 0))} | {f(pct(n, 1))} | {f(pct(n, 5))} | {f(pct(n, 9))} | {f(pts(n, 2), ' pts')} | {f(pts(n, 3), ' pts')} | {f(pct(n, 4))} |")
    txt = "\n".join(out)
    print(txt)
    if a.o: open(a.o, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
