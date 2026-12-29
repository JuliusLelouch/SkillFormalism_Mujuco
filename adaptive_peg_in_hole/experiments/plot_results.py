"""Plot multi-seed JSONL best-so-far records with pointwise 90% t intervals.

Each line must contain seed, optimizer, trial_id (nonnegative integer), and
best_so_far (finite number). Records can be unordered. A seed is carried
forward over gaps in its observed trial range, but never beyond its last
record. Intervals require at least two seeds; a single seed has no CI band.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_records(paths):
    """Read and validate records from a sequence of JSONL paths."""
    records = []
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("record must be an object")
                    seed, optimizer = record["seed"], record["optimizer"]
                    trial, best = record["trial_id"], record["best_so_far"]
                    if not isinstance(seed, (str, int)) or isinstance(seed, bool):
                        raise ValueError("seed must be a string or integer")
                    if not isinstance(optimizer, str) or not optimizer:
                        raise ValueError("optimizer must be a nonempty string")
                    if not isinstance(trial, int) or isinstance(trial, bool) or trial < 0:
                        raise ValueError("trial_id must be a nonnegative integer")
                    if isinstance(best, bool) or not isinstance(best, (int, float)) or not math.isfinite(best):
                        raise ValueError("best_so_far must be a finite number")
                    key = (optimizer, seed, trial)
                    if key in seen:
                        raise ValueError("duplicate optimizer/seed/trial_id")
                    seen.add(key)
                    records.append({"seed": seed, "optimizer": optimizer,
                                    "trial_id": trial, "best_so_far": float(best)})
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError("no JSONL records found")
    return records


def aggregate_records(records):
    """Return {optimizer: (trial_ids, mean, lower, upper, seed_counts)}.

    The pointwise two-sided 90% confidence interval uses Student's t and the
    sample standard error across seeds, not across trials.
    """
    try:
        from scipy.stats import t
    except ImportError as exc:
        raise ImportError("Plot confidence intervals require scipy; install with: pip install scipy") from exc
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        groups[record["optimizer"]][record["seed"]].append(
            (record["trial_id"], record["best_so_far"]))
    result = {}
    for optimizer, seeds in sorted(groups.items()):
        series = [sorted(points) for points in seeds.values()]
        trials = np.array(sorted({trial for points in series for trial, _ in points}), dtype=int)
        values = np.full((len(series), len(trials)), np.nan)
        for i, points in enumerate(series):
            xp = np.array([point[0] for point in points])
            yp = np.array([point[1] for point in points])
            if np.any(np.diff(yp) > 1e-12):
                raise ValueError(f"best_so_far must be nonincreasing for optimizer {optimizer!r}")
            indices = np.searchsorted(xp, trials, side="right") - 1
            valid = (indices >= 0) & (trials <= xp[-1])
            values[i, valid] = yp[indices[valid]]
        counts = np.sum(np.isfinite(values), axis=0)
        means = np.nanmean(values, axis=0)
        lower = np.full(len(trials), np.nan)
        upper = np.full(len(trials), np.nan)
        for j, count in enumerate(counts):
            if count >= 2:
                sample = values[np.isfinite(values[:, j]), j]
                half_width = t.ppf(0.95, count - 1) * np.std(sample, ddof=1) / np.sqrt(count)
                lower[j], upper[j] = means[j] - half_width, means[j] + half_width
        result[optimizer] = (trials, means, lower, upper, counts)
    return result


def plot_results(records, output, title="Optimizer comparison", show=False):
    """Save a plot and optionally show it; return the matplotlib figure."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Plotting requires matplotlib; install with: pip install matplotlib") from exc
    summary = aggregate_records(records)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for optimizer, (trials, mean, lower, upper, _) in summary.items():
        line, = ax.plot(trials, mean, label=optimizer)
        ax.fill_between(trials, lower, upper, color=line.get_color(), alpha=0.2)
    ax.set(xlabel="Trial", ylabel="Best cost so far", title=title)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Optimizer")
    fig.savefig(output, dpi=180)
    if show:
        plt.show()
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSONL files to combine")
    parser.add_argument("-o", "--output", required=True, help="output figure path (e.g. results.png)")
    parser.add_argument("--title", default="Optimizer comparison")
    parser.add_argument("--show", action="store_true", help="also show the figure interactively")
    args = parser.parse_args(argv)
    try:
        plot_results(load_records(args.inputs), args.output, args.title, args.show)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()