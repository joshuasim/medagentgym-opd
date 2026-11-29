"""Training curves from VeRL logs: reward, KL to the SFT model, response length per step. Read-only.

Each series is one or more run folders joined in order (an extension continues its parent), e.g.
  python scripts/plot_train_curves.py --out figs/grpo_lr3e5_seeds \
      "s0=grpo_multi_lr3e5_s0+grpo_multi_lr3e5_s0_long" "s1=grpo_multi_lr3e5_s1" "s2=grpo_multi_lr3e5_s2"
Writes <out>.csv (all parsed values) and, if matplotlib is available, <out>.png and <out>.pdf (3 panels).
Resumed jobs log some steps twice; the last value logged for a step wins.
"""
import argparse, csv, glob, os, re

KEYS = {"reward": "critic/score/mean", "kl": "actor/kl_loss", "resp_len": "response_length/mean"}
# Reference categorical palette, fixed order (slots 1-4: blue, orange, aqua, violet). Never cycled.
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_run(run):
    d = os.path.join(os.environ["SCRATCH"], "capstone", "runs", run)
    logs = sorted(glob.glob(os.path.join(d, "train_*.log")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    out = {}
    for p in logs:
        for line in open(p, errors="replace"):
            m = re.search(r"step:(\d+) ", line)
            if not m:
                continue
            vals = {}
            for name, key in KEYS.items():
                v = re.search(re.escape(key) + r":([-\d.eE+]+)", line)
                if v:
                    vals[name] = float(v.group(1))
            if vals:
                out[int(m.group(1))] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="+", help='"label=run1+run2"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    data = {}
    for s in a.series:
        label, runs = s.split("=", 1)
        merged = {}
        for r in runs.split("+"):
            merged.update(parse_run(r))
        data[label] = dict(sorted(merged.items()))
        print(f"{label}: {len(merged)} steps" + (f" ({min(merged)}-{max(merged)})" if merged else " - no logs found"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "step", *KEYS])
        for label, steps in data.items():
            for st, v in steps.items():
                w.writerow([label, st, *[v.get(k, "") for k in KEYS]])
    print("wrote", a.out + ".csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: CSV only"); return
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    panels = [("reward", "Training reward (mean)", "linear"), ("kl", "KL to SFT model (log)", "log"),
              ("resp_len", "Response length (tokens)", "linear")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (key, ylabel, scale) in zip(axes, panels):
        for i, (label, steps) in enumerate(data.items()):
            xs = [s for s, v in steps.items() if key in v and (scale != "log" or v[key] > 0)]
            ys = [steps[s][key] for s in xs]
            if not xs:
                continue
            ax.plot(xs, ys, color=COLORS[i % len(COLORS)], lw=1.6, label=label)
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(3, 0), textcoords="offset points", fontsize=7, color=TEXT, va="center")
        ax.set_yscale(scale)
        ax.set_xlabel("Training step")
        ax.set_title(ylabel, fontsize=9, color=TEXT, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        ax.axvline(26, color=TEXT2, lw=0.8, ls=":")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    if a.title:
        fig.suptitle(a.title, fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print("wrote", a.out + ".png", a.out + ".pdf", "(dotted line = step 26, the pre-registered evaluation point)")


if __name__ == "__main__":
    main()
