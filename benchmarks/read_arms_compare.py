"""Memory update rules x read rules on clean and corrupted MNIST (pixel MSE and probe accuracy).

Wraps the Experiment 5 paired benchmark (every arm sees the same detached decoder logits) and adds
Kalman, Hybrid Kalman-Momentum and Momentum arms next to Direct, EMA, Dynamic and GASS. After each seed,
every arm is read three ways (normal, nudge = read + input, nudge = 50/50 blend; both in logit space) on
clean, Gaussian, salt-and-pepper and occlusion inputs.

Run from the repository root:
    python -u -m benchmarks.read_arms_compare --quick --epochs 2 --seeds 0
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "experiment-id 5"), str(ROOT / "src"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gass_mnist_benchmark as gb  # noqa: E402
from gass_comparison_cli import comparison_args  # noqa: E402
from mnist_reconstruction.model import AutoencoderVariant, build_sample_corruption  # noqa: E402
from hopfieldpc.kalman import hybrid_kalman_momentum_step, kalman_step  # noqa: E402
from hopfieldpc.momentum import momentum_step  # noqa: E402

CONDITIONS = [("clean", None, 0), ("gaussian", "gaussian", 0.3),
              ("salt_pepper", "salt_pepper", 0.15), ("occlusion", "occlusion", 10)]
LABELS = {"clean": "Clean", "gaussian": "Gaussian 0.3", "salt_pepper": "Salt-pepper 0.15",
          "occlusion": "Occlusion 10x10"}
READS = {"normal": lambda z, r: r,
         "nudge (read + input)": lambda z, r: z + r,
         "nudge (50/50 blend)": lambda z, r: 0.5 * (z + r)}
METRICS = ("pixel_mse", "probe_accuracy", "helped_fraction", "harmed_fraction")
CAPTURE, RESULTS, SEEDS, COUNT = {}, [], [], [0]


class RuleVariant(AutoencoderVariant):
    """Fixed-capacity bank with EMA-style nearest-prototype writes but a different step rule."""

    STEPS = {"Kalman": kalman_step, "Hybrid": hybrid_kalman_momentum_step, "Momentum": momentum_step}

    def __init__(self, name, cfg, seed, device):
        super().__init__("EMA", cfg, seed, device)  # same bank type and start as the EMA arm
        self.name = name
        self.velocity = None
        self.uncertainty = None

    @torch.no_grad()
    def rule_write(self, z, quality):
        bank = self.bank
        slots = bank.mask.nonzero().flatten()
        closest = torch.cdist(z, bank.values[slots]).argmin(1)
        counts = torch.bincount(closest, minlength=len(slots))
        sums = z.new_zeros((len(slots), bank.dim))
        sums.index_add_(0, closest, z)
        hit = counts > 0
        used = slots[hit]
        means = sums[hit] / counts[hit, None]
        if self.velocity is None:
            self.velocity = torch.zeros_like(bank.values)
            self.uncertainty = torch.full((bank.values.shape[0],), 1.0, device=z.device, dtype=z.dtype)
        kwargs = dict(accuracy=float(quality), process_noise=0.01)
        if self.name != "Kalman":
            kwargs["gamma"] = 0.9
        out = self.STEPS[self.name](bank.values[used], means, self.velocity[used],
                                    self.uncertainty[used], **kwargs)
        bank.values[used] = out.new_value
        self.velocity[used] = out.velocity
        self.uncertainty[used] = out.uncertainty
        bank.version += 1


_original_variants = gb._variants
_original_write = gb._write
_original_run_seed = gb._run_seed


def _variants(args, cfg, seed, device):
    direct, arms, candidates = _original_variants(args, cfg, seed, device)
    extra = {}
    for name in ("Kalman", "Hybrid", "Momentum"):
        arm = RuleVariant(name, cfg, seed, device)
        arm.net, arm.optimizer = direct.net, direct.optimizer
        extra[name] = arm
    merged = {}
    for name in ("Direct", "EMA", "Kalman", "Hybrid", "Momentum", "Dynamic"):
        merged[name] = arms[name] if name in arms else extra[name]
    for name, arm in arms.items():
        merged.setdefault(name, arm)
    CAPTURE["direct"], CAPTURE["arms"] = direct, merged
    return direct, merged, candidates


def _write(arm, z, task_score, retrieval_reference=None):
    if isinstance(arm, RuleVariant):
        if arm.bank is not None and arm.bank.ready:
            arm.rule_write(z, task_score)
        return
    _original_write(arm, z, task_score, retrieval_reference)


@torch.no_grad()
def evaluate(args, data, cfg, seed, device):
    train, labels, official, official_labels = data
    direct, arms = CAPTURE["direct"], CAPTURE["arms"]
    count = min(len(official), 512 if args.quick else len(official))
    images, test_labels = official[:count], official_labels[:count]
    bs = cfg.eval_batch_size
    ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:2048]
    probe = gb._encode(direct, train[ids], bs, device)
    probe_labels = labels[ids].to(device)
    centers = torch.stack([probe[probe_labels == i].mean(0) for i in range(10)])
    clean_z = gb._encode(direct, images, bs, device)
    out = {}
    for cname, kind, level in CONDITIONS:
        z = clean_z if kind is None else gb._encode(
            direct, build_sample_corruption(images, kind, level, seed + 22000), bs, device)
        for name, arm in arms.items():
            for rname, mix in READS.items():
                if name == "Direct" and rname != "normal":
                    continue
                read = torch.cat([arm.retrieve_logits(b) for b in z.split(bs)])
                m = gb._metrics(arm, z, clean_z, images, test_labels, centers, bs, outputs=mix(z, read))
                out.setdefault(name, {}).setdefault("none" if name == "Direct" else rname, {})[cname] = {
                    k: m[k] for k in METRICS}
    return out


def _run_seed(args, data, cfg, seed, device):
    run = _original_run_seed(args, data, cfg, seed, device)
    RESULTS.append(evaluate(args, data, cfg, seed, device))
    SEEDS.append(seed)
    COUNT[0] = min(len(data[2]), 512 if args.quick else len(data[2]))
    print(f"read-arms evaluation done for seed {seed}", flush=True)
    return run


gb._variants, gb._write, gb._run_seed = _variants, _write, _run_seed


def aggregate(per_seed):
    agg = {}
    for arm in per_seed[0]:
        for read in per_seed[0][arm]:
            for cond in per_seed[0][arm][read]:
                for metric in METRICS:
                    vals = torch.tensor([s[arm][read][cond][metric] for s in per_seed])
                    spread = float(vals.std()) if len(vals) > 1 else 0.0
                    agg.setdefault(arm, {}).setdefault(read, {}).setdefault(cond, {})[metric] = (
                        float(vals.mean()), spread)
    return agg


def table(agg, metric, title, fmt):
    conds = [c[0] for c in CONDITIONS]
    lines = [f"### {title}", "",
             "| Method | Read | " + " | ".join(LABELS[c] for c in conds) + " | Mean of noisy |",
             "|---|---|" + "---|" * (len(conds) + 1)]
    for arm, reads in agg.items():
        for read, cells in reads.items():
            noisy = sum(cells[c][metric][0] for c in conds[1:]) / 3
            lines.append(f"| {arm} | {read} | " + " | ".join(fmt(cells[c][metric]) for c in conds)
                         + f" | {fmt((noisy, 0.0))} |")
    return "\n".join(lines)


def report(agg, args, seeds, count):
    def mse(t):
        return f"{t[0]:.4f}" + (f" ± {t[1]:.4f}" if t[1] else "")

    def pct(t):
        return f"{100 * t[0]:.1f}%" + (f" ± {100 * t[1]:.1f}" if t[1] else "")

    head = (f"Seeds {seeds}, {args.epochs} epochs, {count} official test images per condition. Pixel MSE is "
            "measured against the clean image (lower is better). Probe accuracy is a nearest-centroid probe on "
            "the decoder logits, fitted on clean training logits (higher is better). 'Nudge (read + input)' "
            "adds the retrieved logits to the input logits; 'nudge (50/50 blend)' averages them. Both nudge "
            "forms are interpretations of the mentor's description.\n")
    return "\n\n".join([head, table(agg, "pixel_mse", "Pixel MSE", mse),
                        table(agg, "probe_accuracy", "Probe accuracy", pct),
                        table(agg, "helped_fraction", "Images improved vs the unrefined decoder output", pct),
                        table(agg, "harmed_fraction", "Images made worse vs the unrefined decoder output", pct)])


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--report", type=Path, default=Path("docs/read_rules/arms_compare.md"))
    own_args, rest = own.parse_known_args()
    args = comparison_args(rest, safeguarded=True, description=__doc__)
    try:
        gb.run_benchmark(args)
    except Exception:
        traceback.print_exc()
        print("run_benchmark raised (see above); using the seeds that finished", flush=True)
    if not RESULTS:
        sys.exit("no seed finished, nothing to report")
    text = report(aggregate(RESULTS), args, SEEDS, COUNT[0])
    own_args.report.parent.mkdir(parents=True, exist_ok=True)
    own_args.report.write_text(text + "\n", encoding="utf-8")
    own_args.report.with_suffix(".json").write_text(
        json.dumps({"seeds": SEEDS, "epochs": args.epochs, "per_seed": RESULTS}, indent=2), encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
