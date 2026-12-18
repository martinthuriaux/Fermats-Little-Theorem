"""The figures of the reproduction notebook. Each function takes the tables the notebook builds and draws one figure;
pass path= to also save it as a PNG."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .analysis import load_metrics
from .clock import GROUPS
from .timing import group_curves, plateau

BLUE, ORANGE, GREEN, PINK, GREY, LIGHT = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#d3d3d3"
GROUP_COLOURS = {"needs nothing": GREY, "needs the last digit": BLUE, "needs the last 2 digits": GREEN,
                 "needs the last 3 digits": PINK, "needs the last 4 digits": "#E69F00",
                 "needs k mod 3 (all four digits)": ORANGE}


def _plt():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 110})
    return plt


def _finish(fig, path):
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def _jitter(n: int, width: float = 0.18) -> np.ndarray:
    return np.linspace(-width, width, n) if n > 1 else np.zeros(1)


def _percent(ax, lo: float = 0, hi: float = 1.04):
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")


def training_curves(runs, out_dir, path=None):
    """Accuracy on unseen problems during training, one panel per condition, one line per seed."""
    plt = _plt()
    conditions = list(dict.fromkeys(r.condition for r in runs))
    cols = min(4, len(conditions))
    rows_ = int(np.ceil(len(conditions) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(2.4 * cols, 2.0 * rows_ + 0.3), squeeze=False)
    for ax, cond in zip(axes.flat, conditions):
        for r in [r for r in runs if r.condition == cond]:
            metrics_file = Path(out_dir) / r.name / "metrics.jsonl"
            if not metrics_file.exists():
                continue
            rows = load_metrics(metrics_file.parent)
            ax.plot([x["step"] for x in rows], [x["test_acc"] for x in rows], lw=1, label=f"seed {r.seed}")
        ax.set_title(cond, loc="left")
        ax.set_xlabel("training step")
        _percent(ax)
    for ax in list(axes.flat)[len(conditions):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("accuracy, unseen problems")
    axes[0, 0].legend(frameon=False, loc="lower right")
    return _finish(fig, path)


def keep_only(table, path=None):
    """Accuracy when each test problem keeps only its values along the small clocks' directions (and everything
    else comes from a problem with another base), against as many random directions."""
    plt = _plt()
    primes = sorted(table["p"].unique())
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for x, p in enumerate(primes):
        g = table[table["p"] == p].sort_values("seed")
        dx = _jitter(len(g), 0.1)
        ax.scatter(x - 0.15 + dx, g["kept_mean"], color=BLUE, s=22, zorder=3, label="DAS directions" if x == 0 else None)
        ax.scatter(x - 0.15 + dx, g["kept_lowest"], facecolor="white", edgecolor=BLUE, s=22, zorder=3,
                   label="DAS directions, lowest base" if x == 0 else None)
        ax.scatter(x + 0.15 + dx, g["random_mean"], color=GREY, s=22, zorder=3,
                   label="random directions" if x == 0 else None)
    ax.set_xticks(range(len(primes)), [f"p = {int(p)}" for p in primes])
    ax.set_xlim(-0.6, len(primes) - 0.4)
    ax.set_ylabel("test problem's answer kept")
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Keep only the small clocks (one dot per seed)", loc="left")
    return _finish(fig, path)


def probes(table, path=None):
    """Probe accuracy for k mod 2, 3, 6 and 7 in a^k mod 7 and in the control a*k mod 7."""
    plt = _plt()
    mods = [2, 3, 6, 7]
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for off, (cond, g), col in zip((-0.18, 0.18), table.groupby("condition", sort=False), (BLUE, ORANGE)):
        for x, m in enumerate(mods):
            v = g[f"k mod {m}"].to_numpy(dtype=float)
            ax.bar(x + off, v.mean(), 0.34, color=col, alpha=0.3, label=cond if x == 0 else None)
            ax.scatter(np.full(len(v), x + off), v, s=12, color=col, zorder=3)
    for x, m in enumerate(mods):
        ax.plot([x - 0.4, x + 0.4], [1 / m] * 2, color="black", ls="--", lw=1, label="chance" if x == 0 else None)
    ax.set_xticks(range(len(mods)), [f"k mod {m}" for m in mods])
    ax.set_ylabel("probe accuracy, unseen exponents")
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Linear probes on the neurons (dots: seeds)", loc="left")
    return _finish(fig, path)


def _categories(table) -> List[tuple]:
    return sorted({(int(p), int(m)) for p, m in zip(table["p"], table["m"])})


def _separators(ax, cats):
    for x in range(1, len(cats)):
        if cats[x][0] != cats[x - 1][0]:
            ax.axvline(x - 0.5, color=LIGHT, lw=0.8)


def _cat_axis(ax, cats):
    ax.set_xticks(range(len(cats)), [f"p = {p}\nc mod {m}" for p, m in cats])
    ax.set_xlim(-0.6, len(cats) - 0.4)
    _separators(ax, cats)


def swaps(same, cross, path=None):
    """(a) Same-base swaps of each small clock, against random directions. (b) The same directions on pairs with
    different bases, scored under the clock rule and the exponent rule."""
    plt = _plt()
    cats = _categories(same)
    fig, (a, b) = plt.subplots(2, 1, figsize=(max(5.0, 0.62 * len(cats) + 2.2), 5.4), sharex=True)
    for x, (p, m) in enumerate(cats):
        g = same[(same["p"] == p) & (same["m"] == m)].sort_values("seed")
        dx = _jitter(len(g), 0.08)
        a.scatter(x - 0.12 + dx, g["swap"], color=BLUE, s=18, zorder=3, label="DAS directions" if x == 0 else None)
        a.scatter(x + 0.12 + dx, g["random"], color=GREY, s=18, zorder=3, label="random directions" if x == 0 else None)
        h = cross[(cross["p"] == p) & (cross["m"] == m)].sort_values("seed")
        dx = _jitter(len(h), 0.08)
        b.scatter(x - 0.12 + dx, h["clock"], color=BLUE, s=18, zorder=3, label="clock rule" if x == 0 else None)
        b.scatter(x + 0.12 + dx, h["exponent"], color=ORANGE, s=18, zorder=3, label="exponent rule" if x == 0 else None)
        b.hlines(h["exponent_if_clock"].mean(), x + 0.02, x + 0.24, color="black", lw=1.2,
                 label="exponent rule, if the model\nfollowed the clock exactly" if x == 0 else None)
    a.set_title("a  Same base: swap one small clock (dots: seeds)", loc="left")
    b.set_title("b  Different bases: the same directions, scored under each rule", loc="left")
    for ax in (a, b):
        ax.set_ylabel("predicted answer given")
        _percent(ax)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _separators(a, cats)
    _cat_axis(b, cats)
    return _finish(fig, path)


def erase(table, path=None):
    """Accuracy after erasing one small clock: bases that need it, bases that ignore it, and chance."""
    plt = _plt()
    cats = _categories(table)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.62 * len(cats) + 2.2), 2.9))
    for x, (p, m) in enumerate(cats):
        g = table[(table["p"] == p) & (table["m"] == m)].sort_values("seed")
        dx = _jitter(len(g), 0.08)
        ax.scatter(x - 0.12 + dx, g["need"], color=ORANGE, s=18, zorder=3, label="bases that need it" if x == 0 else None)
        ax.scatter(x + 0.12 + dx, g["ignore"], color=BLUE, s=18, zorder=3,
                   label="bases that ignore it" if x == 0 else None)
        ax.hlines(g["chance"].mean(), x - 0.3, x + 0.06, color="black", lw=1.2, label="chance" if x == 0 else None)
    _cat_axis(ax, cats)
    ax.set_ylabel("accuracy, unseen problems")
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Erase one small clock (dots: seeds)", loc="left")
    return _finish(fig, path)


def plateau_curve(run_dir, p: int, title: str, path=None):
    """Share of each group's bases at 99% during training, with the overall accuracy and the plateau."""
    plt = _plt()
    steps, shares, acc = group_curves(run_dir, p)
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for group, share in shares.items():
        if group == "needs nothing":
            continue
        ax.step(steps, share, where="post", color=GROUP_COLOURS.get(group, GREY), lw=1.6,
                label=group.replace("needs ", "bases that need ") + f" ({len(_bases(p, group))})")
    ax.plot(steps, acc, color="black", lw=1, label="overall accuracy, unseen problems")
    pl = plateau(run_dir, p)
    if pl is not None:
        end = pl["end"] if pl["end"] is not None else steps[-1]
        ax.axvspan(pl["start"], end, color=LIGHT, alpha=0.5, lw=0)
        ax.axhline(pl["expected"], color="black", ls=":", lw=1,
                   label=f"expected without k mod 3 ({pl['expected']:.2f})")
    ax.set_xlabel("training step")
    ax.set_ylabel("share of bases at 99%")
    done = [i for i in range(len(steps)) if all(share[i] >= 1 for share in shares.values())]
    ax.set_xlim(0, min(steps[-1], max(3 * steps[done[0]], 100)) if done else steps[-1])  # zoom on the learning
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(title, loc="left")
    return _finish(fig, path)


def _bases(p: int, group: str):
    from .clock import groups_of

    return groups_of(p).get(group, [])


def first_steps(table, path=None):
    """Median first step at 99% of each group of bases, one panel per prime, one dot per seed (log scale)."""
    plt = _plt()
    primes = sorted(table["p"].unique())
    fig, axes = plt.subplots(1, len(primes), figsize=(2.4 * len(primes) + 1.6, 2.6), squeeze=False)
    seeds = sorted(table["seed"].unique())
    colours = [BLUE, ORANGE, GREEN, PINK]
    for ax, p in zip(axes[0], primes):
        g = table[(table["p"] == p) & (table["group"] != "needs nothing")]
        groups = [x for x in GROUPS if x in set(g["group"])]
        for _, row in g.iterrows():
            if row["median_step"] is None or np.isnan(row["median_step"]):
                continue
            y = groups.index(row["group"]) + (seeds.index(row["seed"]) - (len(seeds) - 1) / 2) * 0.15
            hollow = row["reached"] < row["bases"]
            col = colours[seeds.index(row["seed"]) % 4]
            ax.scatter(row["median_step"], y, s=20, zorder=3, edgecolor=col, facecolor="white" if hollow else col)
        ax.set_yticks(range(len(groups)), [x.replace("needs ", "").replace(" (all four digits)", "") for x in groups])
        ax.set_ylim(-0.6, len(groups) - 0.4)
        ax.set_xscale("log")
        xs = [v for v in g["median_step"] if v is not None and not np.isnan(v)]
        if xs:  # plain step numbers as ticks, with room around the dots
            lo, hi = min(xs) / 1.8, max(xs) * 1.8
            ax.set_xlim(lo, hi)
            ticks = [t for t in (10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000) if lo <= t <= hi]
            ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
            ax.xaxis.set_minor_formatter(lambda v, _: "")
        ax.set_xlabel("first step at 99%")
        ax.set_title(f"p = {int(p)}", loc="left")
    for s in seeds:
        axes[0, -1].scatter([], [], color=colours[seeds.index(s) % 4], s=20, label=f"seed {s}")
    axes[0, -1].scatter([], [], facecolor="white", edgecolor="black", s=20, label="not every base got there")
    axes[0, -1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("When each group of bases reaches 99% (median over the group's bases)", x=0.01, ha="left",
                 fontsize=9)
    return _finish(fig, path)


def two_sites(table, path=None):
    """Swap score of each small clock at the MLP input and at the neurons, pairs with different bases, clock rule."""
    plt = _plt()
    cats = _categories(table)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.62 * len(cats) + 2.2), 2.9))
    for x, (p, m) in enumerate(cats):
        g = table[(table["p"] == p) & (table["m"] == m)].sort_values("seed")
        dx = _jitter(len(g), 0.08)
        ax.scatter(x - 0.12 + dx, g["input"], color=BLUE, s=18, zorder=3, label="at the MLP input" if x == 0 else None)
        ax.scatter(x + 0.12 + dx, g["neurons"], color=ORANGE, s=18, zorder=3, label="at the neurons" if x == 0 else None)
    ax.axhline(0.95, color="black", ls=":", lw=1, label="works (95%)")
    _cat_axis(ax, cats)
    ax.set_ylabel("clock rule's answer given")
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Swap each small clock at two sites (dots: seeds)", loc="left")
    return _finish(fig, path)


def mixing(table, path=None):
    """Share of the neurons' variation that mixes small clocks: our models against random curves."""
    plt = _plt()
    conds = list(dict.fromkeys(table["condition"]))
    labels = [c.replace("a^k mod ", "p = ") if c.startswith("a^k") else c.replace(" (one token)", "\n(one token)")
              for c in conds]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for x, cond in enumerate(conds):
        g = table[table["condition"] == cond]
        ax.bar(x - 0.15, g["chance"].mean(), 0.3, color=LIGHT, label="random curves" if x == 0 else None)
        ax.scatter(np.full(len(g), x + 0.15), g["share"], color=BLUE, s=18, zorder=3,
                   label="trained models (seeds)" if x == 0 else None)
    ax.set_xticks(range(len(conds)), labels)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylabel("variation that mixes\nsmall clocks")
    _percent(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Do neurons mix small clocks?", loc="left")
    return _finish(fig, path)


def votes(own, fit, path=None):
    """(a) Share of each small clock's effect on the scores explained by the answers' residues (lowest small clock
    per seed), against chance. (b) Accuracy of the votes alone, against the same fit with shuffled positions."""
    plt = _plt()
    primes = sorted(fit["p"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for x, p in enumerate(primes):
        g = own[own["p"] == p]
        lowest = g.groupby("seed")["share"].min()
        a.bar(x - 0.15, g["chance"].max(), 0.3, color=LIGHT, label="no link to the residue" if x == 0 else None)
        a.scatter(np.full(len(lowest), x + 0.15), lowest, color=BLUE, s=18, zorder=3,
                  label="trained models (seeds)" if x == 0 else None)
        h = fit[fit["p"] == p]
        b.bar(x - 0.15, h["shuffled_accuracy"].mean(), 0.3, color=LIGHT, label="positions shuffled" if x == 0 else None)
        b.scatter(np.full(len(h), x + 0.15), h["accuracy"], color=BLUE, s=18, zorder=3,
                  label="trained models (seeds)" if x == 0 else None)
    for ax, title, ylabel in ((a, "a  Votes follow the residue", "change explained by\nthe answers' residues"),
                              (b, "b  Votes alone answer", "right answer from\nthe votes alone")):
        ax.set_xticks(range(len(primes)), [str(int(p)) for p in primes])
        ax.set_xlim(-0.6, len(primes) - 0.4)
        ax.set_xlabel("prime p")
        ax.set_ylabel(ylabel)
        _percent(ax)
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
    return _finish(fig, path)


def vote_tables(tables: dict, title: str, path=None):
    """The fitted vote tables of one run: rows are the problem's c mod m, columns the answer's position mod m."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(tables), figsize=(1.9 * len(tables) + 0.6, 2.2), squeeze=False)
    for ax, (m, V) in zip(axes[0], tables.items()):
        lim = max(np.abs(V).max(), 1e-9)
        ax.imshow(V, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(m))
        ax.set_yticks(range(m))
        ax.set_title(f"mod {m}", loc="left")
        ax.set_xlabel("answer's position mod m")
        if ax is axes[0, 0]:
            ax.set_ylabel("problem's c mod m")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9)
    return _finish(fig, path)
