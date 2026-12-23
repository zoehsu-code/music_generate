"""Stream per-clip results into movie-weighted estimates and bootstrap intervals."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from metrics import HZ, KERNELS, LAGS, WIDTHS
from run import movie, read_json


def bootstrap(values, seed, draws=2000):
    """Resample films, never individual timestamps, windows or control draws."""
    if len(values) < 2:
        return [None] * 4
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(0, draws, 100):
        idx = rng.integers(len(values), size=(100, len(values)))
        means.append(values[idx].mean(axis=1))
    return np.percentile(np.vstack(means), [2.5, 97.5], axis=0).T.ravel().tolist()


def summarize(out):
    cfg = read_json(out / "config.json")
    pooled = defaultdict(dict)
    status = Counter()
    total_cuts = 0
    with (out / "clips.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["clip", "status", "cuts_s", "within_donor", "cross_donor"])
        for clip in cfg["selected"]:
            film = movie(clip)
            with gzip.open(out / "clips" / film / f"{clip}.json.gz", "rt") as stream:
                row = json.load(stream)
            status[row["status"]] += 1
            donors = row.get("donors", {})
            total_cuts += len(row.get("cuts", []))
            writer.writerow([clip, row["status"], json.dumps(row.get("cuts")),
                             donors.get("within"), donors.get("cross")])
            if row["status"] != "ok":
                continue
            for key, (val, mag, _) in row["scores"].items():
                acc = pooled[key].setdefault(film, [0., 0., 0])
                acc[0] += val
                acc[1] += mag
                acc[2] += 1

    quality = dict(status=status, cuts=total_cuts, excluded_before_sampling=len(cfg["excluded"]))
    print(quality)
    (out / "coverage.json").write_text(json.dumps(quality, indent=2))
    if "window/1/31/cut" not in pooled:
        raise RuntimeError("No eligible cut windows. Check inputs and coverage.json.")
    results = {}
    with (out / "summary.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["metric", "films", "clips", "mean", "low", "high",
                         "absolute_mean", "absolute_low", "absolute_high"])
        for key, films in sorted(pooled.items()):
            totals = np.array(list(films.values()))
            values = totals[:, :2] / totals[:, 2:]
            lo, hi, alo, ahi = bootstrap(values, cfg["seed"])
            mean, absolute = values.mean(axis=0)
            results[key] = (mean, lo, hi)
            writer.writerow([key, len(films), int(totals[:, 2].sum()), mean, lo, hi,
                             absolute, alo, ahi])
    return results


def plot(out, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(ax, kind, lags, conditions, ylabel):
        for condition in conditions:
            rows = [results.get(f"{kind}/{k}/{condition}", (np.nan,)*3) for k in lags]
            mean, lo, hi = np.array(rows, dtype=float).T
            x = np.array(lags) / HZ
            ax.plot(x, mean, label=condition)
            ax.fill_between(x, lo, hi, alpha=0.16)
        ax.axvline(0, color="grey", ls=":")
        ax.set(xlabel="Music lag (s)", ylabel=ylabel)
        ax.legend(frameon=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    series(axes[0, 0], "lag", LAGS, ["cut", "noncut", "random"], "Mean Pearson r")
    series(axes[0, 1], "eta", range(-50, 51), ["cut", "random"], "Music event strength (z)")
    for ax, name in zip(axes[1], ["cut", "cut_minus_random"]):
        z = [[results.get(f"window/{w}/{k}/{name}", (np.nan,))[0]
              for w in WIDTHS] for k in KERNELS]
        bound = max(0.001, np.nanmax(np.abs(z)))
        im = ax.imshow(z, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        ax.set_xticks(range(len(WIDTHS)), WIDTHS)
        ax.set_yticks(range(len(KERNELS)), KERNELS)
        ax.set(title=name.replace("_", " "), xlabel="Window (s)", ylabel="Hann length (samples)")
        fig.colorbar(im, ax=ax, label="Mean r" if name == "cut" else "Difference in r")
    fig.savefig(out / "overview.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    estimates = summarize(directory)
    plot(directory, estimates)
    print("Complete:", directory / "summary.csv")
