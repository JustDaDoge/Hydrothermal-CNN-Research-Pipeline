"""
analyze_landsat_dataset.py

Comprehensive statistical, visual, and quality analysis for the Landsat
Sabin's-ratio dataset produced by process_landsat_sabins.py.

Expects two folders, each full of individual *.npy files, one file per
sample, each of shape (3, H, W) with H and W varying slightly sample to
sample (since getLandsat()/diagnostic_landsat() crop by a fixed km span,
not a fixed pixel count). Channels, per process_landsat_sabins.py's
stacking order, are:

    0 = B4 / B2   (iron oxide / hydroxide ratio)
    1 = B6 / B7   (clay-mineral ratio)
    2 = B6 / B5   (ferrous-mineral ratio)

NOTE: layers.py / dataset.py contain comments/print-labels calling these
channels "Band 6 / Band 7 / Clay Index" or "SWIR1 / SWIR2 / ratio" -- that
is a leftover/stale label from an earlier version of the pipeline and does
not match what process_landsat_sabins.py actually stacks. This script
labels channels by their real Sabin's-ratio identity. Worth reconciling
those comments/labels in your codebase so they don't mislead future-you.

Masked-out pixels are stored as NaN (see process_landsat_sabins.py,
which converts an internal -9999 sentinel to NaN before saving).

USAGE
-----
    python analyze_landsat_dataset.py \
        --positive-dir /path/to/landsat_value_processed_sc \
        --negative-dir /path/to/landsat_negative_processed_sc \
        --output-dir ./landsat_analysis_output

All figures are saved as PNGs in --output-dir, and a text summary report
plus a per-sample CSV of features are written there too. Nothing is shown
interactively (matplotlib Agg backend) so this runs fine headless/on a
remote box -- just open the PNGs afterward.

Optional deps: scikit-learn (for the logistic-regression separability
baseline) and Pillow (for resizing samples to a common size for the
spatial-average and false-color-composite figures). Both are wrapped in
try/except; the script degrades gracefully (skipping only those specific
figures/sections) if either is missing.
"""

import argparse
import hashlib
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slice warnings etc.

CHANNEL_NAMES = [
    "B4/B2 (iron oxides)",
    "B6/B7 (clay minerals)",
    "B6/B5 (ferrous minerals)",
]

# Ratios are unbounded above (denominator can be small); clip range used
# purely for display/robust stats, not for altering the saved data.
DISPLAY_CLIP = (0.0, 4.0)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_folder(folder):
    """
    Load every *.npy file in `folder`.

    Returns:
        samples: list of np.ndarray, each (3, H, W), float32
        filenames: list of str (matching order)
        load_errors: list of (filename, error string) for files that
                     failed to load or had an unexpected shape
    """
    folder = Path(folder)
    files = sorted(folder.glob("*.npy"))

    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder}")

    samples = []
    filenames = []
    load_errors = []

    for f in files:
        try:
            arr = np.load(f)
        except Exception as e:
            load_errors.append((f.name, f"failed to load: {e}"))
            continue

        if arr.ndim != 3 or arr.shape[0] != 3:
            load_errors.append(
                (f.name, f"unexpected shape {arr.shape}, expected (3, H, W)")
            )
            continue

        samples.append(arr.astype(np.float32, copy=False))
        filenames.append(f.name)

    return samples, filenames, load_errors


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------
def shape_report(samples, name):
    heights = [s.shape[1] for s in samples]
    widths = [s.shape[2] for s in samples]

    print(f"\n[{name}] Shape summary ({len(samples)} samples)")
    print(f"  Height: min={min(heights)} max={max(heights)} "
          f"mean={np.mean(heights):.1f} std={np.std(heights):.2f}")
    print(f"  Width:  min={min(widths)} max={max(widths)} "
          f"mean={np.mean(widths):.1f} std={np.std(widths):.2f}")

    shape_counts = Counter(zip(heights, widths))
    most_common = shape_counts.most_common(5)
    print(f"  Unique (H, W) combos: {len(shape_counts)}")
    print(f"  Most common shapes: {most_common}")

    non_square = sum(1 for h, w in zip(heights, widths) if h != w)
    print(f"  Non-square samples: {non_square} ({100 * non_square / len(samples):.1f}%)")

    return heights, widths


def duplicate_report(samples, filenames, name):
    """
    Hash-based exact-duplicate detection. NaNs are canonicalized to a
    sentinel first so identical NaN patterns hash identically.
    """
    hashes = []
    for arr in samples:
        canon = np.nan_to_num(arr, nan=-99999.0)
        hashes.append(hashlib.md5(canon.tobytes()).hexdigest())

    counts = Counter(hashes)
    n_dupe_copies = sum(c - 1 for c in counts.values() if c > 1)

    print(f"\n[{name}] Duplicate check")
    print(f"  {len(samples)} samples, {len(counts)} unique, "
          f"{n_dupe_copies} duplicate copies "
          f"({100 * n_dupe_copies / len(samples):.2f}%)")

    return hashes


def cross_duplicate_report(pos_hashes, neg_hashes):
    cross = set(pos_hashes) & set(neg_hashes)
    print(f"\nCross-class exact duplicate hashes: {len(cross)}")
    return cross


def per_sample_quality(samples, filenames):
    """
    Per-sample stats used both for the quality report and as ML features
    later. Computed directly on the raw (un-resized) arrays so no
    interpolation error is introduced.
    """
    rows = []
    for fname, arr in zip(filenames, samples):
        row = {"filename": fname, "height": arr.shape[1], "width": arr.shape[2]}

        finite_mask = np.isfinite(arr)
        row["valid_fraction"] = finite_mask.mean()

        for c in range(3):
            chan = arr[c]
            finite = chan[np.isfinite(chan)]
            if finite.size == 0:
                row[f"ch{c}_mean"] = np.nan
                row[f"ch{c}_std"] = np.nan
                row[f"ch{c}_min"] = np.nan
                row[f"ch{c}_max"] = np.nan
                row[f"ch{c}_valid_frac"] = 0.0
                row[f"ch{c}_neg_count"] = 0
                row[f"ch{c}_extreme_count"] = 0
                continue

            row[f"ch{c}_mean"] = float(np.mean(finite))
            row[f"ch{c}_std"] = float(np.std(finite))
            row[f"ch{c}_min"] = float(np.min(finite))
            row[f"ch{c}_max"] = float(np.max(finite))
            row[f"ch{c}_valid_frac"] = float(np.isfinite(chan).mean())
            # Sabin's ratios should be strictly positive; a negative value
            # means something upstream (masking, nodata) leaked through.
            row[f"ch{c}_neg_count"] = int((finite < 0).sum())
            # "Extreme" = ratio blew up because a denominator band was
            # near the 0.01 floor used in process_landsat_sabins.py.
            row[f"ch{c}_extreme_count"] = int((finite > 10).sum())

        rows.append(row)

    return pd.DataFrame(rows)


def constant_sample_report(samples, filenames, name):
    flagged = []
    for fname, arr in zip(filenames, samples):
        for c in range(3):
            chan = arr[c]
            finite = chan[np.isfinite(chan)]
            if finite.size > 0 and np.std(finite) < 1e-8:
                flagged.append((fname, c))

    print(f"\n[{name}] Near-constant channel occurrences: {len(flagged)}")
    if flagged[:10]:
        print(f"  Examples: {flagged[:10]}")

    return flagged


# ---------------------------------------------------------------------------
# Resizing helper (for figures that need a common shape)
# ---------------------------------------------------------------------------
def _resize_channel(chan, size):
    """
    Resize a single (H, W) float32 channel to `size` = (out_h, out_w).
    NaNs are filled with the channel's own median before resizing (for
    display/averaging purposes only -- raw stats elsewhere never go
    through this function).
    """
    try:
        from PIL import Image
    except ImportError:
        return None

    finite = chan[np.isfinite(chan)]
    fill_value = float(np.median(finite)) if finite.size else 0.0
    filled = np.where(np.isfinite(chan), chan, fill_value).astype(np.float32)

    img = Image.fromarray(filled, mode="F")
    resized = img.resize((size[1], size[0]), resample=Image.BILINEAR)
    return np.array(resized, dtype=np.float32)


def resize_sample(arr, size):
    out = np.stack([_resize_channel(arr[c], size) for c in range(3)], axis=0)
    if any(o is None for o in out):
        return None
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_sample_grid(pos_samples, neg_samples, output_dir, n_samples=6, seed=42):
    rng = np.random.default_rng(seed)
    pos_idx = rng.choice(len(pos_samples), min(n_samples, len(pos_samples)), replace=False)
    neg_idx = rng.choice(len(neg_samples), min(n_samples, len(neg_samples)), replace=False)

    cmaps = ["YlOrBr", "YlGn", "PuBu"]

    fig, axes = plt.subplots(6, n_samples, figsize=(3 * n_samples, 18))

    def plot_row(row_axes, samples, idx_list, channel, tag):
        for col, idx in enumerate(idx_list):
            ax = row_axes[col]
            chan = samples[idx][channel]
            im = ax.imshow(chan, cmap=cmaps[channel],
                            vmin=DISPLAY_CLIP[0], vmax=DISPLAY_CLIP[1])
            title = f"{tag} #{idx} ({samples[idx].shape[1]}x{samples[idx].shape[2]})\n{CHANNEL_NAMES[channel]}" \
                if channel == 0 else CHANNEL_NAMES[channel]
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        plt.colorbar(im, ax=row_axes[-1], fraction=0.046)

    for c in range(3):
        plot_row(axes[c], pos_samples, pos_idx, c, "VALUE")
    for c in range(3):
        plot_row(axes[c + 3], neg_samples, neg_idx, c, "NEG")

    plt.suptitle(
        f"Sample comparison (fixed color scale {DISPLAY_CLIP[0]}-{DISPLAY_CLIP[1]}): "
        "VALUE (top 3 rows) vs NEGATIVE (bottom 3 rows)",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = Path(output_dir) / "sample_grid.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_false_color_composite(pos_samples, neg_samples, output_dir, n_samples=6, seed=7):
    """
    RGB composite: R=iron oxides, G=clay minerals, B=ferrous minerals.
    Per the project notes, hydrothermal alteration/clay tends to show up
    as yellow-green in a properly composited multispectral image; this
    is a rough analogue using the ratio channels rather than raw bands,
    so treat it as an exploratory visualization, not ground truth.
    """
    rng = np.random.default_rng(seed)
    pos_idx = rng.choice(len(pos_samples), min(n_samples, len(pos_samples)), replace=False)
    neg_idx = rng.choice(len(neg_samples), min(n_samples, len(neg_samples)), replace=False)

    def to_rgb(arr):
        rgb = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.float32)
        for c in range(3):
            chan = arr[c]
            finite = chan[np.isfinite(chan)]
            if finite.size == 0:
                continue
            lo, hi = np.percentile(finite, [2, 98])
            hi = max(hi, lo + 1e-6)
            stretched = np.clip((chan - lo) / (hi - lo), 0, 1)
            stretched = np.nan_to_num(stretched, nan=0.0)
            rgb[:, :, c] = stretched
        return rgb

    fig, axes = plt.subplots(2, n_samples, figsize=(3 * n_samples, 6.5))
    for col, idx in enumerate(pos_idx):
        axes[0, col].imshow(to_rgb(pos_samples[idx]))
        axes[0, col].set_title(f"VALUE #{idx}", fontsize=9)
        axes[0, col].axis("off")
    for col, idx in enumerate(neg_idx):
        axes[1, col].imshow(to_rgb(neg_samples[idx]))
        axes[1, col].set_title(f"NEG #{idx}", fontsize=9)
        axes[1, col].axis("off")

    plt.suptitle(
        "False-color composite (R=iron oxide ratio, G=clay ratio, B=ferrous ratio), "
        "per-image 2-98 pct stretch",
        fontsize=12,
    )
    plt.tight_layout()
    out_path = Path(output_dir) / "false_color_composite.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_channel_histograms(pos_samples, neg_samples, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for c in range(3):
        pos_vals = np.concatenate([
            s[c][np.isfinite(s[c])].ravel() for s in pos_samples
        ])
        neg_vals = np.concatenate([
            s[c][np.isfinite(s[c])].ravel() for s in neg_samples
        ])
        rng = DISPLAY_CLIP
        axes[c].hist(pos_vals, bins=120, range=rng, alpha=0.5, density=True,
                     label="VALUE", color="tab:orange")
        axes[c].hist(neg_vals, bins=120, range=rng, alpha=0.5, density=True,
                     label="NEGATIVE", color="tab:blue")
        axes[c].set_title(CHANNEL_NAMES[c])
        axes[c].set_yscale("log")
        axes[c].legend()

    plt.tight_layout()
    out_path = Path(output_dir) / "channel_histograms.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_per_sample_scatter(feat_pos, feat_neg, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    axes[0].scatter(feat_neg["ch1_mean"], feat_neg["ch0_mean"], s=6, alpha=0.35,
                     label="NEGATIVE", color="tab:blue")
    axes[0].scatter(feat_pos["ch1_mean"], feat_pos["ch0_mean"], s=6, alpha=0.35,
                     label="VALUE", color="tab:orange")
    axes[0].set_xlabel("Mean clay ratio (B6/B7)")
    axes[0].set_ylabel("Mean iron oxide ratio (B4/B2)")
    axes[0].set_title("Clay vs iron-oxide ratio (per sample)")
    axes[0].legend()

    axes[1].scatter(feat_neg["valid_fraction"], feat_neg["ch2_mean"], s=6, alpha=0.35,
                     label="NEGATIVE", color="tab:blue")
    axes[1].scatter(feat_pos["valid_fraction"], feat_pos["ch2_mean"], s=6, alpha=0.35,
                     label="VALUE", color="tab:orange")
    axes[1].set_xlabel("Valid pixel fraction")
    axes[1].set_ylabel("Mean ferrous ratio (B6/B5)")
    axes[1].set_title("Data quality vs ferrous ratio")
    axes[1].legend()

    axes[2].hist(feat_pos["valid_fraction"], bins=40, alpha=0.5, density=True,
                 label="VALUE", color="tab:orange")
    axes[2].hist(feat_neg["valid_fraction"], bins=40, alpha=0.5, density=True,
                 label="NEGATIVE", color="tab:blue")
    axes[2].set_xlabel("Valid pixel fraction per sample")
    axes[2].set_title("Distribution of valid-pixel fraction")
    axes[2].legend()

    plt.tight_layout()
    out_path = Path(output_dir) / "per_sample_scatter.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved {out_path}")


def fig_spatial_average_and_border(pos_samples, neg_samples, output_dir, size=(120, 120)):
    """
    Resizes every sample to a common size, then averages, to check for:
      - systematic spatial bias (vignetting, sensor edge effects)
      - a 1px-style border artifact like the one found in the InSAR
        phase-gradient channel
    Requires Pillow; skipped with a message if unavailable.
    """
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("\n[spatial average] Pillow not installed -- skipping this figure "
              "(pip install Pillow to enable it).")
        return

    def stack_resized(samples, cap=1500):
        # cap for speed on very large datasets; random subsample if needed
        if len(samples) > cap:
            rng = np.random.default_rng(0)
            samples = [samples[i] for i in rng.choice(len(samples), cap, replace=False)]
        out = []
        for s in samples:
            r = resize_sample(s, size)
            if r is not None:
                out.append(r)
        return np.stack(out, axis=0)

    pos_stack = stack_resized(pos_samples)
    neg_stack = stack_resized(neg_samples)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for i, (name, stack) in enumerate([("VALUE", pos_stack), ("NEGATIVE", neg_stack)]):
        for c in range(3):
            avg_map = np.nanmean(stack[:, c, :, :], axis=0)
            ax = axes[i, c]
            im = ax.imshow(avg_map, cmap="viridis")
            ax.set_title(f"{name} - Avg {CHANNEL_NAMES[c]}")
            plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    out_path = Path(output_dir) / "spatial_average_maps.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved {out_path}")

    # Border-vs-interior numeric check (on the resized stacks)
    print("\nBorder-vs-interior check (resized to a common size, so this is "
          "approximate but catches gross edge artifacts):")
    for name, stack in [("VALUE", pos_stack), ("NEGATIVE", neg_stack)]:
        for c in range(3):
            avg_map = np.nanmean(stack[:, c, :, :], axis=0)
            border = np.mean([
                avg_map[0, :].mean(), avg_map[-1, :].mean(),
                avg_map[:, 0].mean(), avg_map[:, -1].mean(),
            ])
            interior = avg_map[5:-5, 5:-5].mean()
            ratio = border / interior if interior != 0 else float("nan")
            print(f"  {name} {CHANNEL_NAMES[c]}: border={border:.4f}, "
                  f"interior={interior:.4f}, ratio={ratio:.2f}x")


def fig_column_striping_check(pos_samples, neg_samples, output_dir):
    """
    Memory flags a known suspicion: a column-striping artifact in the
    clay-minerals channel (ratio amplifying per-column calibration
    differences). This checks for it directly by looking at the
    column-wise variance of the clay channel relative to its row-wise
    variance -- true striping shows up as unusually high column-to-column
    variance at fixed rows.
    """
    def column_vs_row_variance(samples, channel=1, cap=500):
        if len(samples) > cap:
            rng = np.random.default_rng(1)
            samples = [samples[i] for i in rng.choice(len(samples), cap, replace=False)]
        col_vars, row_vars = [], []
        for s in samples:
            chan = s[channel]
            if not np.isfinite(chan).any():
                continue
            col_means = np.nanmean(chan, axis=0)  # mean per column
            row_means = np.nanmean(chan, axis=1)  # mean per row
            col_vars.append(np.nanvar(col_means))
            row_vars.append(np.nanvar(row_means))
        return np.array(col_vars), np.array(row_vars)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, samples, ax in [("VALUE", pos_samples, axes[0]), ("NEGATIVE", neg_samples, axes[1])]:
        col_vars, row_vars = column_vs_row_variance(samples)
        ax.scatter(row_vars, col_vars, s=8, alpha=0.4)
        lims = [0, max(row_vars.max(), col_vars.max()) * 1.05] if len(row_vars) else [0, 1]
        ax.plot(lims, lims, "k--", linewidth=1, label="col var = row var")
        ax.set_xlabel("Row-mean variance (clay channel)")
        ax.set_ylabel("Column-mean variance (clay channel)")
        ax.set_title(f"{name}: column-striping check\n"
                      f"(points above the line = more column structure than row structure)")
        ax.legend()

    plt.tight_layout()
    out_path = Path(output_dir) / "column_striping_check.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved {out_path}")


def separability_baseline(feat_pos, feat_neg):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("\n[separability baseline] scikit-learn not installed -- skipping "
              "(pip install scikit-learn to enable this).")
        return

    feature_cols = [
        "ch0_mean", "ch0_std", "ch1_mean", "ch1_std",
        "ch2_mean", "ch2_std", "valid_fraction",
    ]

    X = pd.concat([feat_pos[feature_cols], feat_neg[feature_cols]], axis=0).to_numpy()
    y = np.concatenate([np.ones(len(feat_pos)), np.zeros(len(feat_neg))])

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs = StandardScaler().fit_transform(X)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, Xs, y, cv=cv, scoring="roc_auc")

    print("\n[Separability baseline] Logistic regression on per-sample summary stats")
    print(f"  5-fold AUC: {np.round(scores, 4)}  mean={scores.mean():.4f}")

    clf.fit(Xs, y)
    print("  Feature coefficients (sorted by |weight|), + means VALUE-like:")
    for name, coef in sorted(zip(feature_cols, clf.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"    {name}: {coef:+.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-dir", required=True, help="Folder of value/positive .npy samples")
    parser.add_argument("--negative-dir", required=True, help="Folder of negative .npy samples")
    parser.add_argument("--output-dir", default="./landsat_analysis_output",
                         help="Where to write figures/CSVs/report")
    parser.add_argument("--n-display", type=int, default=6,
                         help="Number of example samples per class to show in grid figures")
    parser.add_argument("--resize-dim", type=int, default=128,
                         help="Square size used for the spatial-average figure")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_lines = []

    def log(msg=""):
        print(msg)
        report_lines.append(str(msg))

    log("=" * 70)
    log("LANDSAT / MULTISPECTRAL DATASET ANALYSIS")
    log("=" * 70)

    # ---- Load ----
    log(f"\nLoading VALUE samples from: {args.positive_dir}")
    pos_samples, pos_files, pos_errors = load_folder(args.positive_dir)
    log(f"Loading NEGATIVE samples from: {args.negative_dir}")
    neg_samples, neg_files, neg_errors = load_folder(args.negative_dir)

    log(f"\nLoaded {len(pos_samples)} VALUE samples, {len(pos_errors)} load errors")
    log(f"Loaded {len(neg_samples)} NEGATIVE samples, {len(neg_errors)} load errors")

    if pos_errors:
        log(f"  VALUE load errors (first 10): {pos_errors[:10]}")
    if neg_errors:
        log(f"  NEGATIVE load errors (first 10): {neg_errors[:10]}")

    if not pos_samples or not neg_samples:
        log("\nERROR: one or both classes has zero valid samples. Stopping.")
        sys.exit(1)

    # ---- Shape / quality ----
    shape_report(pos_samples, "VALUE")
    shape_report(neg_samples, "NEGATIVE")

    pos_hashes = duplicate_report(pos_samples, pos_files, "VALUE")
    neg_hashes = duplicate_report(neg_samples, neg_files, "NEGATIVE")
    cross_duplicate_report(pos_hashes, neg_hashes)

    constant_sample_report(pos_samples, pos_files, "VALUE")
    constant_sample_report(neg_samples, neg_files, "NEGATIVE")

    # ---- Per-sample feature/quality table ----
    log("\nComputing per-sample statistics (this reads every sample once)...")
    feat_pos = per_sample_quality(pos_samples, pos_files)
    feat_neg = per_sample_quality(neg_samples, neg_files)

    feat_pos.to_csv(output_dir / "value_per_sample_features.csv", index=False)
    feat_neg.to_csv(output_dir / "negative_per_sample_features.csv", index=False)
    log(f"Saved per-sample feature CSVs to {output_dir}")

    # ---- Channel-level summary stats ----
    log("\n" + "-" * 70)
    log("CHANNEL-LEVEL SUMMARY STATISTICS")
    log("-" * 70)
    for name, feat in [("VALUE", feat_pos), ("NEGATIVE", feat_neg)]:
        log(f"\n[{name}]")
        for c in range(3):
            log(f"  {CHANNEL_NAMES[c]}: "
                f"mean(of per-sample means)={feat[f'ch{c}_mean'].mean():.4f}, "
                f"std(of per-sample means)={feat[f'ch{c}_mean'].std():.4f}, "
                f"mean(of per-sample stds)={feat[f'ch{c}_std'].mean():.4f}")
            log(f"    negative-value pixel occurrences: {feat[f'ch{c}_neg_count'].sum()} "
                f"(should be ~0 -- ratios should be positive)")
            log(f"    extreme (>10) pixel occurrences: {feat[f'ch{c}_extreme_count'].sum()} "
                f"(denominator-near-zero blowups)")
        log(f"  Mean valid-pixel fraction: {feat['valid_fraction'].mean():.4f} "
            f"(min={feat['valid_fraction'].min():.4f})")
        low_quality = (feat["valid_fraction"] < 0.5).sum()
        log(f"  Samples with <50% valid pixels: {low_quality} "
            f"({100 * low_quality / len(feat):.1f}%)")

    # ---- Figures ----
    log("\n" + "-" * 70)
    log("GENERATING FIGURES")
    log("-" * 70)
    fig_sample_grid(pos_samples, neg_samples, output_dir, n_samples=args.n_display)
    fig_false_color_composite(pos_samples, neg_samples, output_dir, n_samples=args.n_display)
    fig_channel_histograms(pos_samples, neg_samples, output_dir)
    fig_per_sample_scatter(feat_pos, feat_neg, output_dir)
    fig_spatial_average_and_border(
        pos_samples, neg_samples, output_dir,
        size=(args.resize_dim, args.resize_dim),
    )
    fig_column_striping_check(pos_samples, neg_samples, output_dir)

    # ---- Separability baseline ----
    log("\n" + "-" * 70)
    log("SEPARABILITY BASELINE")
    log("-" * 70)
    separability_baseline(feat_pos, feat_neg)

    # ---- Save report ----
    report_path = output_dir / "analysis_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\nFull text report saved to: {report_path}")
    print(f"All figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
