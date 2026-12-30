"""Tables and plots for a results folder.

    python scripts/analyze.py --results_dir results/medium_critic4

Writes <results_dir>/analysis/: summary.md (start here), runs.csv,
success.png and diagnostics.png. Unfinished runs are left out unless you add
--include_unfinished.
"""
import argparse
import json
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["calql", "cql", "rlpd", "online"]
LABEL = {"calql": "Cal-QL", "cql": "CQL", "rlpd": "RLPD", "online": "Online only"}
COLOR = {"calql": "#257de0", "cql": "#f47230", "rlpd": "#00b894", "online": "#f2a600"}
MARKER = {"calql": "o", "cql": "s", "rlpd": "^", "online": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(results_dir, include_unfinished):
    runs = []
    for name in sorted(os.listdir(results_dir)):
        d = os.path.join(results_dir, name)
        if not os.path.exists(os.path.join(d, "eval.csv")):
            continue
        done = os.path.exists(os.path.join(d, "final.json"))
        if not done and not include_unfinished:
            print(f"skipping unfinished run {name}")
            continue
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
        ev = pd.read_csv(os.path.join(d, "eval.csv"))
        losses = pd.read_csv(os.path.join(d, "losses.csv"))
        runs.append({"name": name, "method": cfg["method"], "seed": cfg["seed"], "cfg": cfg, "done": done,
                     "eval": ev, "losses": losses})
    return runs


def summarise(run):
    ev = run["eval"]
    on = ev[ev.phase == "online"].sort_values("step")
    row = {"run": run["name"], "method": run["method"], "seed": run["seed"], "finished": run["done"],
           "success_before": np.nan, "success_final": np.nan, "worst": np.nan, "regret": np.nan,
           "steps_per_episode": np.nan}
    if len(on):
        scores = on.success_rate.to_numpy()
        row["success_before"] = scores[0]
    if len(on) > 1:
        row.update(success_final=scores[-3:].mean(), regret=1 - scores[1:].mean(),
                   steps_per_episode=on.episode_length.iloc[-3:].mean())
        if run["method"] in ("calql", "cql"):    # the others start from nothing, so they have no drop
            row["worst"] = scores[1:].min()
    return row


def fmt(x, digits=0, percent=False):
    x = x.dropna()
    if not len(x):
        return "-"
    scale, unit = (100, "%") if percent else (1, "")
    text = f"{x.mean() * scale:.{digits}f}{unit}"
    return text + (f" ± {x.std(ddof=1) * scale:.{digits}f}" if len(x) > 1 else "")


def write_summary(path, table, runs):
    cfg = runs[0]["cfg"]
    lines = [
        f"# PointMaze {cfg['maze']}, {cfg['goal']} goal" + (
            f", data from an agent that wanders ({cfg['wander']:g})" if cfg.get("wander") is not None else ""), "",
        "Mean ± standard deviation over seeds.", "",
        "| Method | Seeds | Success before online | Success at the end | Lowest online | Regret | Steps per episode at the end |",
        "|---|---|---|---|---|---|---|"]
    for m in ORDER:
        t = table[table.method == m]
        if len(t):
            lines.append(f"| {LABEL[m]} | {len(t)} | {fmt(t.success_before, percent=True)} | "
                         f"{fmt(t.success_final, percent=True)} | {fmt(t.worst, percent=True)} | "
                         f"{fmt(t.regret, digits=2)} | {fmt(t.steps_per_episode)} |")
    lines += [
        "", "* **Success before online:** right after offline training for Cal-QL and CQL, an untrained agent for the others.",
        "* **Success at the end:** mean of the last three evaluations.",
        "* **Lowest online:** worst evaluation during online training. A value far below the first column is the "
        "drop that Cal-QL is meant to prevent. Only for the two methods that train offline first.",
        "* **Regret:** 1 minus the mean success rate over online training. Lower is better, 0 is perfect.",
        "* **Steps per episode:** still separates methods once they all succeed. A failed episode counts as the time limit.",
        f"* Each evaluation is {cfg['eval_episodes']} episodes, so one success rate moves in steps of "
        f"{100 / cfg['eval_episodes']:.0f} points.",
        "", "![Success rate](success.png)", "", "![Diagnostics](diagnostics.png)", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def curve(runs, method, frame, column, offline_updates):
    """Mean, min and max over seeds on one x axis: offline updates below 0, online steps above."""
    parts = []
    for r in runs:
        if r["method"] != method or column not in r[frame]:
            continue
        df = r[frame][["phase", "step", column]].dropna()
        x = np.where(df.phase == "offline", df.step - offline_updates, df.step)
        parts.append(pd.Series(df[column].to_numpy(), index=x))
    if not parts:
        return None
    df = pd.concat(parts, axis=1)
    if len(df) == 0:
        return None
    full = df.dropna()      # only points that every seed reached
    df = full if len(full) else df
    return df.index.to_numpy() / 1000, df.mean(axis=1), df.min(axis=1), df.max(axis=1)


def style(ax, title, ylabel, has_offline, limits):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlabel("thousand offline updates (below 0), online steps (above 0)" if has_offline
                  else "thousand online steps", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlim(*limits)
    if has_offline:
        ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))


def draw(ax, runs, frame, column, methods, offline_updates, markers=True):
    for m in methods:
        c = curve(runs, m, frame, column, offline_updates)
        if c is None:
            continue
        x, mean, lo, hi = c
        ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.13, linewidth=0)
        ax.plot(x, mean, color=COLOR[m], linewidth=2, label=LABEL[m], marker=MARKER[m] if markers else None,
                markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, clip_on=False, zorder=3)


def plot(runs, out):
    cfg = runs[0]["cfg"]
    methods = [m for m in ORDER if any(r["method"] == m for r in runs)]
    cons = [m for m in methods if m in ("calql", "cql")]
    offline_updates = max(r["cfg"]["offline_updates"] for r in runs)
    limits = (-offline_updates / 1000, max(r["cfg"]["online_steps"] for r in runs) / 1000)
    n_seeds = len({r["seed"] for r in runs})
    note = f"line: mean of {n_seeds} seeds, band: lowest to highest seed" if n_seeds > 1 else "1 seed"

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="white")
    draw(ax, runs, "eval", "success_rate", methods, offline_updates)
    style(ax, f"Success rate on PointMaze {cfg['maze']} ({note})", "success rate", bool(cons), limits)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(methods), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, "success.png"), dpi=170)
    plt.close(fig)

    panels = [("eval", "episode_length", methods, "Steps per evaluation episode", "steps"),
              ("losses", "q_data", methods, "Q-value of the training batch", "Q-value"),
              ("losses", "below_floor", cons, "Policy actions whose Q is below the return floor", "share of actions"),
              ("losses", "gap", cons, "Conservative gap (target 0.8)", "Q-value")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), facecolor="white")
    for ax, (frame, column, ms, title, ylabel) in zip(axes.flat, panels):
        draw(ax, runs, frame, column, ms, offline_updates, markers=False)
        style(ax, title, ylabel, bool(cons), limits)
        if not ms:
            ax.text(0.5, 0.5, "Cal-QL and CQL only", transform=ax.transAxes, ha="center", color=MUTED)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(0, 1)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(methods), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.5)
    fig.savefig(os.path.join(out, "diagnostics.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results/medium_critic4")
    p.add_argument("--include_unfinished", action="store_true")
    args = p.parse_args()
    runs = load(args.results_dir, args.include_unfinished)
    if not runs:
        raise SystemExit("No finished runs here yet. Add --include_unfinished to see partial ones.")
    out = os.path.join(args.results_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    table = pd.DataFrame([summarise(r) for r in runs])
    table.to_csv(os.path.join(out, "runs.csv"), index=False)
    write_summary(os.path.join(out, "summary.md"), table, runs)
    plot(runs, out)
    with open(os.path.join(out, "summary.md"), encoding="utf-8") as f:
        print(f.read())
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
