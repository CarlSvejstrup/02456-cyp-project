# Makes the 4 figures for the report.
# python3 make_figures.py [outdir]

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

outdir = sys.argv[1] if len(sys.argv) > 1 else "results/figures"
os.makedirs(outdir, exist_ok=True)

trials = pd.read_csv("results/bo_trials.csv")
epochs = pd.read_csv("results/all_epochs.csv")
seeds = pd.read_csv("results/seed_repeat.csv")

tasks = ["regression", "classification"]
titles = {"regression": "Regre. (low=better)", "classification": "Class. (high=better)"}
ylabels = {"regression": "macro ST-RAE", "classification": "macro MCC"}
variants = ["v1", "v2", "v3", "v4"]
names = {"v1": "frozen", "v2": "full FT", "v3": "unfreeze@1", "v4": "unfreeze@3"}
params = ["readout_lr", "num_layers", "hidden_dim", "dropout", "weight_decay"]
logx = ["readout_lr", "weight_decay"]

plt.rcParams.update({"font.size": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 400,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


# figure 1: freezing
fig, axes = plt.subplots(1, 2, figsize=(3.39, 1.9))
for ax, task in zip(axes, tasks):
    d = seeds[seeds.task == task]
    means = [d[d.variant == v].value.mean() for v in variants]
    sds = [d[d.variant == v].value.std() for v in variants]
    # same colour per variant as the curves in figure 2
    ax.bar(range(4), means, yerr=sds, capsize=2, alpha=0.9,
           color=["C0", "C1", "C2", "C3"], error_kw={"lw": 0.8})
    for i, v in enumerate(variants):
        y = d[d.variant == v].value.values
        ax.plot(i + np.random.default_rng(0).uniform(-.14, .14, len(y)), y,
                ".", ms=1.8, color="k", alpha=0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([names[v] for v in variants], rotation=38, ha="right")
    ax.set_title(titles[task])
    ax.set_ylabel(ylabels[task])
    pad = 0.18 * (d.value.max() - d.value.min())
    ax.set_ylim(d.value.min() - pad, d.value.max() + pad)
fig.tight_layout(pad=0.3)
fig.savefig(outdir + "/fig_freeze.png")
plt.close()


# figure 2: training curves
fig, axes = plt.subplots(1, 2, figsize=(3.39, 1.9))
for ax, task in zip(axes, tasks):
    d = epochs[(epochs.task == task) & (epochs.experiment == "seed")]
    for v in variants:
        g = d[d.variant == v].groupby("epoch").value
        mean, sd = g.mean(), g.std().fillna(0)
        ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.15, lw=0)
        ax.plot(mean.index, mean.values, lw=1.1, label=names[v])
    ax.set_xlabel("Epoch")
    ax.set_title(titles[task])
    ax.set_ylabel(ylabels[task])
axes[1].legend(frameon=False, fontsize=5.5, loc="lower right", handlelength=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(outdir + "/fig_training_curves.png")
plt.close()


# figure 3: BO progress
fig, axes = plt.subplots(1, 2, figsize=(3.39, 1.9))
for ax, task in zip(axes, tasks):
    d = trials[trials.task == task]
    for model, label in [("atom_jepa", "Atom-JEPA"), ("molformer", "MolFormer")]:
        g = d[d.model == model].sort_values("trial")
        accumulate = np.minimum if task == "regression" else np.maximum
        line, = ax.plot(g.trial + 1, accumulate.accumulate(g.value.values),
                        lw=1.1, label=label + " (%d)" % len(g))
        # +1 so trial 0 fits on a log axis
        ax.plot(g.trial + 1, g.value, ".", ms=0.8, alpha=0.18, color=line.get_color())
    ax.set_xscale("log")
    ax.set_xlabel("Trial (log)")
    ax.set_title(titles[task])
    ax.set_ylabel(ylabels[task])
    if task == "regression":
        ax.axhline(0.983, ls="--", lw=0.7, color="gray")
        ax.legend(frameon=False, fontsize=5.5, loc="upper right", handlelength=1.2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.22 * (hi - lo))
    else:
        ax.legend(frameon=False, fontsize=5.5, loc="lower right", handlelength=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(outdir + "/fig_bo_progress.png")
plt.close()


# figure 4: hyperparameters
# TPE samples where it thinks the optimum is, so a flat median can also just
# mean we never tried anything else.
fig, axes = plt.subplots(2, 5, figsize=(7.0, 2.6), sharey="row")
for row, task in enumerate(tasks):
    d = trials[(trials.task == task) & (trials.model == "molformer")]
    for col, p in enumerate(params):
        ax = axes[row, col]
        xy = d[[p, "value"]].dropna()
        if p in logx:
            xy = xy[xy[p] > 0]
            ax.set_xscale("log")
        ax.plot(xy[p], xy.value, ".", ms=0.8, alpha=0.22)
        # median in 10 bins with equal counts
        xy = xy.assign(bin=pd.qcut(xy[p], 10, duplicates="drop"))
        med = xy.groupby("bin", observed=True).median()
        ax.plot(med[p], med.value, lw=1.1, color="k")
        ax.set_xlabel(p.replace("_", " "))
        ax.tick_params(labelsize=6)
        if col == 0:
            ax.set_ylabel(ylabels[task])
fig.tight_layout(pad=0.3)
fig.savefig(outdir + "/fig_bo_params.png")
plt.close()


# print the numbers used in the report so we can check them
print("best validation score")
for task in tasks:
    for model in ["atom_jepa", "molformer"]:
        d = trials[(trials.task == task) & (trials.model == model)]
        best = d.value.min() if task == "regression" else d.value.max()
        print(" ", task, model, round(best, 4), "(%d trials)" % len(d))

print("\nfreezing, 10 seeds, vs full FT")
for task in tasks:
    d = seeds[seeds.task == task]
    ref = d[d.variant == "v2"].set_index("seed").value
    for v in variants:
        cur = d[d.variant == v].set_index("seed").value
        diff = (cur - ref).dropna().values
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        t = diff.mean() / se if se > 0 else float("nan")
        print(" ", task, names[v], "mean", round(cur.mean(), 4),
              "sd", round(cur.std(), 4), "diff", round(diff.mean(), 4),
              "t", round(t, 1))

print("\nrank correlation with objective (molformer)")
for task in tasks:
    d = trials[(trials.task == task) & (trials.model == "molformer")]
    out = []
    for p in params:
        xy = d[[p, "value"]].dropna()
        out.append("%s=%+.2f" % (p, xy[p].rank().corr(xy.value.rank())))
    print(" ", task, " ".join(out))

print("\ndropout vs ST-RAE, regression")
d = trials[(trials.task == "regression") & (trials.model == "molformer")]
print("  dropout < 0.1 :", round(d[d.dropout < 0.1].value.median(), 4))
print("  dropout > 0.45:", round(d[d.dropout > 0.45].value.median(), 4))

print("\nwrote 4 figures to", outdir)
