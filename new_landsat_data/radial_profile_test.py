"""
radial_profile_test.py

Formal statistical version of the "does VALUE have a real central
hot-spot" question -- rather than eyeballing an averaged PNG. For every
sample, resizes to a common size, measures each pixel's distance from
center, and computes a per-sample "center value minus periphery value"
statistic for each channel. Then compares that per-sample statistic
between VALUE and NEGATIVE with a Mann-Whitney U test.

If VALUE's center-minus-periphery statistic is significantly different
from NEGATIVE's (and from zero), that's real evidence of a spatially
compact signal tied to the crop center -- consistent with crops being
built around actual deposit coordinates. If not, the averaged-image
"blob" was most likely resize-interpolation noise.

USAGE
-----
    python radial_profile_test.py \
        --value-dir value_landsat_ndvi_strict \
        --negative-dir negative_landsat_adjusted \
        --resize-dim 128 \
        --center-radius-frac 0.15 \
        --output-csv radial_profile_results.csv

--center-radius-frac defines the "center" region as the innermost X
fraction of the resize dimension's half-width (0.15 of a 128px image's
64px half-width = innermost ~19px radius). Periphery is everything
outside 2x that radius, so there's a buffer zone excluded from both
groups (avoids the comparison being sensitive to exactly where the
boundary falls).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon


def resize_channel(chan, size):
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("Pillow is required: pip install Pillow")

    finite = chan[np.isfinite(chan)]
    fill_value = float(np.median(finite)) if finite.size else 0.0
    filled = np.where(np.isfinite(chan), chan, fill_value).astype(np.float32)

    img = Image.fromarray(filled, mode="F")
    resized = img.resize((size, size), resample=Image.BILINEAR)
    return np.array(resized, dtype=np.float32)


def load_and_resize(folder, size, cap=None, seed=0):
    folder = Path(folder)
    files = sorted(folder.glob("*.npy"))
    if cap is not None and len(files) > cap:
        rng = np.random.default_rng(seed)
        files = [files[i] for i in rng.choice(len(files), cap, replace=False)]

    samples = []
    for f in files:
        arr = np.load(f)
        if arr.ndim != 3 or arr.shape[0] != 3:
            continue
        resized = np.stack([resize_channel(arr[c], size) for c in range(3)], axis=0)
        samples.append(resized)

    return np.stack(samples, axis=0) if samples else np.zeros((0, 3, size, size))


def build_masks(size, center_radius_frac):
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2
    r = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    half_width = size / 2

    center_radius = center_radius_frac * half_width
    periphery_radius = 2 * center_radius  # buffer zone between them

    center_mask = r <= center_radius
    periphery_mask = r >= periphery_radius

    return center_mask, periphery_mask


def per_sample_center_vs_periphery(stack, center_mask, periphery_mask):
    """
    stack: (N, 3, H, W)
    Returns per-sample, per-channel (center_mean - periphery_mean).
    """
    n, c, h, w = stack.shape
    result = np.zeros((n, c))
    for ci in range(c):
        chan = stack[:, ci, :, :]
        center_vals = chan[:, center_mask].mean(axis=1)
        periphery_vals = chan[:, periphery_mask].mean(axis=1)
        result[:, ci] = center_vals - periphery_vals
    return result


CHANNEL_NAMES = ["B4/B2 (iron oxides)", "B6/B7 (clay minerals)", "B6/B5 (ferrous minerals)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-dir", required=True)
    parser.add_argument("--negative-dir", required=True)
    parser.add_argument("--resize-dim", type=int, default=128)
    parser.add_argument("--center-radius-frac", type=float, default=0.15)
    parser.add_argument("--cap", type=int, default=2000,
                         help="Max samples per class to load (for speed on large datasets).")
    parser.add_argument("--output-csv", default="radial_profile_results.csv")
    args = parser.parse_args()

    print(f"Loading and resizing VALUE samples from {args.value_dir} ...")
    val_stack = load_and_resize(args.value_dir, args.resize_dim, cap=args.cap)
    print(f"Loading and resizing NEGATIVE samples from {args.negative_dir} ...")
    neg_stack = load_and_resize(args.negative_dir, args.resize_dim, cap=args.cap)

    print(f"VALUE: {val_stack.shape[0]} samples, NEGATIVE: {neg_stack.shape[0]} samples "
          f"(resized to {args.resize_dim}x{args.resize_dim})")

    if val_stack.shape[0] < 20 or neg_stack.shape[0] < 20:
        print("WARNING: very small sample count -- results below are illustrative only, "
              "not statistically reliable. Run on your full dataset for a real answer.")

    center_mask, periphery_mask = build_masks(args.resize_dim, args.center_radius_frac)
    print(f"Center region: {center_mask.sum()} px, Periphery region: {periphery_mask.sum()} px "
          f"(out of {args.resize_dim**2} total)")

    val_diff = per_sample_center_vs_periphery(val_stack, center_mask, periphery_mask)
    neg_diff = per_sample_center_vs_periphery(neg_stack, center_mask, periphery_mask)

    print("\n" + "=" * 70)
    print("CENTER-MINUS-PERIPHERY TEST (per sample, per channel)")
    print("=" * 70)

    rows = []
    for ci, name in enumerate(CHANNEL_NAMES):
        v = val_diff[:, ci]
        n = neg_diff[:, ci]

        # Is VALUE's center-vs-periphery difference itself non-zero?
        v_nonzero_stat, v_nonzero_p = wilcoxon(v) if len(v) > 0 else (np.nan, np.nan)
        n_nonzero_stat, n_nonzero_p = wilcoxon(n) if len(n) > 0 else (np.nan, np.nan)

        # Is VALUE's effect different from NEGATIVE's?
        u, p = mannwhitneyu(v, n)
        rbc = 1 - (2 * u) / (len(v) * len(n))

        print(f"\n{name}:")
        print(f"  VALUE:    mean(center-periphery) = {v.mean():+.5f}  "
              f"(different from 0? p={v_nonzero_p:.2e})")
        print(f"  NEGATIVE: mean(center-periphery) = {n.mean():+.5f}  "
              f"(different from 0? p={n_nonzero_p:.2e})")
        print(f"  VALUE vs NEGATIVE difference: p={p:.2e}  effect={rbc:+.4f}")

        if p < 0.01 and v_nonzero_p < 0.01 and n_nonzero_p >= 0.01:
            verdict = "VALUE has a real center effect that NEGATIVE does not -- consistent with a genuine deposit-centered signal."
        elif p < 0.01:
            verdict = "VALUE and NEGATIVE differ, but check both individual p-values above before concluding it's deposit-specific."
        else:
            verdict = "No significant difference between VALUE and NEGATIVE -- the averaged-image 'hot spot' was likely resize/noise, not a real signal."
        print(f"  -> {verdict}")

        rows.append({
            "channel": name,
            "value_mean_center_minus_periphery": v.mean(),
            "value_nonzero_p": v_nonzero_p,
            "negative_mean_center_minus_periphery": n.mean(),
            "negative_nonzero_p": n_nonzero_p,
            "value_vs_negative_p": p,
            "value_vs_negative_effect": rbc,
        })

    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"\nWritten to: {args.output_csv}")


if __name__ == "__main__":
    main()
