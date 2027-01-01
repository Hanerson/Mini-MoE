"""Role B: routing and load-balance analysis from validation counts.

Reads ``runs/E*/seed*/metrics.csv`` written by C and D and writes into
``--out`` (default ``figures``):

  routing_heatmap.png  -- per-layer expert share f_i at the last validation step
  routing_cv.png       -- routing CV (mean over the four layers) vs. step
  routing_summary.csv  -- final CV, busiest expert/layer and all shares

Only validation rows with routing counts are used. Dense rows (E0, blank
``count_l*_e*`` fields) are skipped. Per DESIGN.md section 5 the CV of a layer
is population std / mean over its four experts; layer CVs are averaged, never
pooled across layers.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

LAYERS = 4
EXPERTS = 4
COUNT_COLS = [f"count_l{l}_e{e}" for l in range(LAYERS) for e in range(EXPERTS)]
VALIDATION_SPLITS = {"validation", "valid", "val"}
EXPERIMENT_COLORS = {"E1": "#1f77b4", "E2": "#d62728", "E3": "#2ca02c"}


def _as_layers(counts):
    """Accept one layer [E] or many layers [[E], ...] and return [[E], ...]."""
    if counts and not isinstance(counts[0], (list, tuple)):
        return [counts]
    return counts


def cv_per_layer(counts):
    """Population std / mean over experts for each layer.

    counts is [layers][experts] (or a single [experts] row). Returns a list with
    one CV per layer. A layer with no routed tokens raises ValueError.
    """
    result = []
    for layer_counts in _as_layers(counts):
        total = sum(layer_counts)
        if total <= 0:
            raise ValueError("a layer has no routed tokens")
        mean = total / len(layer_counts)
        variance = sum((c - mean) ** 2 for c in layer_counts) / len(layer_counts)
        result.append(math.sqrt(variance) / mean)
    return result


def routing_cv(counts):
    """Mean of the per-layer population CVs."""
    layer_cvs = cv_per_layer(counts)
    return sum(layer_cvs) / len(layer_cvs)


def expert_shares(counts):
    """[layers][experts] counts -> f_i = count / layer total for each layer."""
    shares = []
    for layer_counts in _as_layers(counts):
        total = sum(layer_counts)
        if total <= 0:
            raise ValueError("a layer has no routed tokens")
        shares.append([c / total for c in layer_counts])
    return shares


def busiest_expert(counts):
    """Return (layer, expert, share) of the largest single-expert share."""
    best = None
    for layer, layer_shares in enumerate(expert_shares(counts)):
        for expert, share in enumerate(layer_shares):
            if best is None or share > best[2]:
                best = (layer, expert, share)
    return best


def _parse_step(text):
    value = float(text)
    return int(value) if value.is_integer() else value


def _parse_counts(row):
    raw = [(row.get(col) or "").strip() for col in COUNT_COLS]
    if all(v == "" for v in raw):
        return None  # Dense baseline (E0): routing metrics are blank
    if any(v == "" for v in raw):
        raise ValueError("incomplete count_l*_e* fields")
    values = []
    for text in raw:
        number = float(text)
        if number < 0 or not number.is_integer():
            raise ValueError(f"invalid expert count: {text!r}")
        values.append(int(number))
    return [values[i * EXPERTS:(i + 1) * EXPERTS] for i in range(LAYERS)]


def load_validation_rows(csv_path):
    """Validation rows that carry routing counts, sorted by step."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            split = (row.get("split") or "").strip().lower()
            if split not in VALIDATION_SPLITS:
                continue
            counts = _parse_counts(row)
            if counts is None:
                continue  # E0 Dense has no routing metrics
            rows.append({"step": _parse_step(row["step"]), "counts": counts})
    rows.sort(key=lambda item: item["step"])
    return rows


def find_runs(runs_dir):
    """Locate (experiment, seed, metrics.csv) triples under runs/E*/seed*/."""
    runs_dir = Path(runs_dir)
    found = []
    for path in sorted(runs_dir.glob("E*/*/metrics.csv")):
        found.append((path.parents[1].name, path.parent.name, path))
    for path in sorted(runs_dir.glob("E*/metrics.csv")):
        found.append((path.parent.name, "default", path))
    return found


def collect(runs_dir):
    """Read all runs and return (summary rows, heatmap shares, CV curves)."""
    summary = []
    heatmaps = {}  # (experiment, seed) -> shares [layers][experts], last validation step
    curves = {}    # (experiment, seed) -> ([steps], [mean CV])
    for experiment, seed, path in find_runs(runs_dir):
        rows = load_validation_rows(path)
        if not rows:
            continue
        key = (experiment, seed)
        curves[key] = ([r["step"] for r in rows], [routing_cv(r["counts"]) for r in rows])

        final = rows[-1]
        counts = final["counts"]
        shares = expert_shares(counts)
        layer_cvs = cv_per_layer(counts)
        layer, expert, share = busiest_expert(counts)
        heatmaps[key] = shares

        entry = {
            "experiment": experiment,
            "seed": seed,
            "step": final["step"],
            "cv_mean": routing_cv(counts),
            "busiest_layer": layer,
            "busiest_expert": expert,
            "busiest_share": share,
        }
        for l in range(LAYERS):
            entry[f"cv_l{l}"] = layer_cvs[l]
            for e in range(EXPERTS):
                entry[f"share_l{l}_e{e}"] = shares[l][e]
        summary.append(entry)
    return summary, heatmaps, curves


SUMMARY_FIELDS = (
    ["experiment", "seed", "step", "cv_mean", "busiest_layer", "busiest_expert", "busiest_share"]
    + [f"cv_l{l}" for l in range(LAYERS)]
    + [f"share_l{l}_e{e}" for l in range(LAYERS) for e in range(EXPERTS)]
)


def write_summary(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for entry in summary:
            writer.writerow({
                key: (f"{entry[key]:.6f}" if isinstance(entry[key], float) else entry[key])
                for key in SUMMARY_FIELDS
            })


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit("matplotlib is required for routing figures: pip install matplotlib") from exc
    return plt


def plot_heatmap(heatmaps, path):
    """Per-run 4x4 heatmap: rows are layers, columns are experts, cells are f_i."""
    plt = _pyplot()
    from matplotlib.patches import Rectangle

    keys = sorted(heatmaps)
    if not keys:
        raise ValueError("no routing data to plot")
    experiments = sorted({k[0] for k in keys})
    seeds = sorted({k[1] for k in keys})
    peak = max(max(max(row) for row in shares) for shares in heatmaps.values())
    vmax = next((step for step in (0.5, 0.75, 1.0) if peak <= step), 1.0)

    fig, axes = plt.subplots(len(seeds), len(experiments),
                             figsize=(3.8 * len(experiments), 3.5 * len(seeds) + 0.4),
                             squeeze=False, constrained_layout=True)
    image = None
    for row_idx, seed in enumerate(seeds):
        for col_idx, experiment in enumerate(experiments):
            ax = axes[row_idx][col_idx]
            shares = heatmaps.get((experiment, seed))
            if shares is None:
                ax.axis("off")
                continue
            image = ax.imshow(shares, cmap="Blues", vmin=0.0, vmax=vmax, aspect="auto")
            for l in range(LAYERS):
                for e in range(EXPERTS):
                    value = shares[l][e]
                    ax.text(e, l, f"{value * 100:.1f}%", ha="center", va="center",
                            fontsize=8, color="white" if value > vmax * 0.6 else "black")
            layer, expert, share = busiest_expert(shares)
            ax.add_patch(Rectangle((expert - 0.5, layer - 0.5), 1, 1,
                                   fill=False, edgecolor="#d62728", linewidth=2))
            ax.set_title(f"{experiment} · {seed}\nCV={routing_cv(shares):.3f} · "
                         f"busiest L{layer} E{expert} {share * 100:.1f}%", fontsize=9)
            ax.set_xticks(range(EXPERTS), [f"E{e}" for e in range(EXPERTS)])
            ax.set_yticks(range(LAYERS), [f"L{l}" for l in range(LAYERS)])
            ax.set_xlabel("Expert")
            if col_idx == 0:
                ax.set_ylabel("Layer")

    if image is not None:
        bar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        bar.set_label("Expert share f_i (last validation step)")
        ticks = [vmax * i / 4 for i in range(5)]
        bar.set_ticks(ticks)
        bar.set_ticklabels([f"{tick * 100:g}%" for tick in ticks])
    fig.suptitle("Per-layer expert share (red box: busiest expert)", fontsize=10)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cv(curves, path):
    """Routing CV (mean over four layers) vs. training step, one line per run."""
    plt = _pyplot()

    keys = sorted(curves)
    if not keys:
        raise ValueError("no routing data to plot")
    seeds = sorted({k[1] for k in keys})
    linestyles = ["-", "--", ":", "-."]
    seed_styles = {seed: linestyles[i % len(linestyles)] for i, seed in enumerate(seeds)}

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for experiment, seed in keys:
        steps, cvs = curves[(experiment, seed)]
        ax.plot(steps, cvs, linestyle=seed_styles[seed], marker="o", markersize=3.5,
                linewidth=1.8, color=EXPERIMENT_COLORS.get(experiment),
                label=f"{experiment} · {seed} (final CV={cvs[-1]:.3f})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Routing CV (mean over 4 layers)")
    ax.set_title("Validation routing CV vs. step")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(runs_dir="runs", out_dir="figures"):
    """Read runs and write routing_summary.csv, routing_heatmap.png, routing_cv.png."""
    out_dir = Path(out_dir)
    summary, heatmaps, curves = collect(runs_dir)
    if not summary:
        raise SystemExit(f"No validation routing counts found under {runs_dir}/E*/seed*/metrics.csv")
    write_summary(summary, out_dir / "routing_summary.csv")
    plot_heatmap(heatmaps, out_dir / "routing_heatmap.png")
    plot_cv(curves, out_dir / "routing_cv.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Role B routing analysis for Mini-MoE runs")
    parser.add_argument("--runs", default="runs", help="directory with E*/seed*/metrics.csv")
    parser.add_argument("--out", default="figures", help="directory for figures and summary")
    args = parser.parse_args()
    rows = analyze(args.runs, args.out)
    for item in rows:
        print(f"{item['experiment']} {item['seed']} step={item['step']} "
              f"CV={item['cv_mean']:.4f} busiest=L{item['busiest_layer']} "
              f"E{item['busiest_expert']} {item['busiest_share'] * 100:.1f}%")
    print(f"Wrote routing_summary.csv, routing_heatmap.png, routing_cv.png to {args.out}")
