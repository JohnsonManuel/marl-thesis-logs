#!/usr/bin/env python
"""Plot win-rate curves from EPyMARL stdout logs.

The runs were started with use_tensorboard: False, so there are no event files;
the evaluation points are recovered from the logs instead. Usage:

    python plot_progress.py <log-dir> <out.png> [title]
"""
import re, sys, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_RE = re.compile(r"t_env:\s+(\d+)\s*/\s*(\d+)")
W_RE = re.compile(r"test_battle_won_mean:\s+([0-9.]+)")

ARM_STYLE = {
    "baseline":   ("#444444", "-",  "baseline"),
    "allfeat":    ("#1f77b4", "-",  "all features"),
    "chosenfeat": ("#d62728", "--", "chosen features"),
}

def curve(path):
    step, out = None, []
    for line in path.read_text(errors="replace").splitlines():
        m = T_RE.search(line)
        if m:
            step, total = int(m.group(1)), int(m.group(2))
        w = W_RE.search(line)
        if w and step is not None:
            out.append((step, float(w.group(1))))
    return out

def main():
    logdir = pathlib.Path(sys.argv[1])
    outpng = sys.argv[2]
    title  = sys.argv[3] if len(sys.argv) > 3 else logdir.name

    runs = {}
    for f in sorted(logdir.glob("*_s1.log")):
        name = f.stem[:-3]                       # drop _s1
        for arm in ARM_STYLE:
            if name.endswith("_" + arm):
                runs.setdefault(name[: -len(arm) - 1], {})[arm] = curve(f)
                break

    maps = sorted(runs)
    if not maps:
        sys.exit("no runs found in %s" % logdir)

    fig, axes = plt.subplots(1, len(maps), figsize=(5.2 * len(maps), 4.0), squeeze=False)
    for ax, mp in zip(axes[0], maps):
        for arm, (colour, ls, label) in ARM_STYLE.items():
            pts = runs[mp].get(arm)
            if not pts:
                continue
            xs = [p[0] / 1e6 for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=colour, linestyle=ls, linewidth=1.4, label=label)
        ax.set_title(mp, fontsize=11)
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=8, loc="upper left")
    axes[0][0].set_ylabel("test win rate")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(outpng, dpi=140)
    print("wrote", outpng)
    for mp in maps:
        for arm in ARM_STYLE:
            pts = runs[mp].get(arm)
            if pts:
                last10 = sum(p[1] for p in pts[-10:]) / len(pts[-10:])
                print("  %-12s %-12s n=%-4d step=%-9d last10=%.4f" %
                      (mp, arm, len(pts), pts[-1][0], last10))

main()
