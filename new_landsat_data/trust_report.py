"""
dataset_trust_report.py

Consolidates every statistical/quality check we've been running ad hoc
across analysis rounds into one reusable script. Run this on ANY future
dataset version's per-sample-feature CSVs (the ones analyze_landsat_dataset.py
produces) to get an immediate trustworthiness read without needing a
back-and-forth analysis session.

Covers:
  1. Channel-level Mann-Whitney U tests + effect sizes (VALUE vs NEGATIVE)
  2. Logistic-regression separability AUC, both full-feature and
     iron-oxide-only (to see how much separability owes to a single channel)
  3. Likely-duplicate detection (stat-identical row proxy, both within
     and across classes)
  4. Data-quality flags: valid-fraction distribution, negative-ratio-pixel
     occurrences, extreme-ratio-pixel occurrences
  5. A plain-language verdict section summarizing what's trustworthy vs.
     still suspect

USAGE
-----
    python dataset_trust_report.py \
        --value-features value_per_sample_features.csv \
        --negative-features negative_per_sample_features.csv \
        --output-report trust_report.txt
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

CHANNEL_NAMES = {
    "ch0_mean": "B4/B2 (iron oxides)",
    "ch1_mean": "B6/B7 (clay minerals)",
    "ch2_mean": "B6/B5 (ferrous minerals)",
}

STAT_COLS = ['height', 'width', 'valid_fraction', 'ch0_mean', 'ch0_std', 'ch0_min', 'ch0_max',
             'ch1_mean', 'ch1_std', 'ch1_min', 'ch1_max', 'ch2_mean', 'ch2_std', 'ch2_min', 'ch2_max']


def section(title, lines):
    lines.append("\n" + "=" * 70)
    lines.append(title)
    lines.append("=" * 70)


def duplicate_check(val, neg, lines):
    section("DUPLICATE CHECK (stat-identical row proxy)", lines)
    for name, df in [("VALUE", val), ("NEGATIVE", neg)]:
        cols = [c for c in STAT_COLS if c in df.columns]
        dupe_mask = df.duplicated(subset=cols, keep=False)
        n_dupe = dupe_mask.sum()
        lines.append(f"  [{name}] {n_dupe}/{len(df)} rows have a stat-identical twin "
                      f"({100 * n_dupe / len(df):.2f}%)")

    cols = [c for c in STAT_COLS if c in val.columns and c in neg.columns]
    both = pd.concat([val[cols].assign(cls="VALUE"), neg[cols].assign(cls="NEGATIVE")])
    cross_dupe = both.duplicated(subset=cols, keep=False)
    cross_groups = both[cross_dupe].groupby(cols)["cls"].nunique()
    n_cross = (cross_groups > 1).sum()
    lines.append(f"  Cross-class stat-identical groups: {n_cross} "
                 f"(non-zero would suggest a data-sourcing bug)")
    return n_cross


def quality_check(val, neg, lines):
    section("DATA QUALITY", lines)
    for name, df in [("VALUE", val), ("NEGATIVE", neg)]:
        lines.append(f"\n  [{name}] n={len(df)}")
        lines.append(f"    Valid fraction: mean={df['valid_fraction'].mean():.4f}, "
                      f"min={df['valid_fraction'].min():.4f}")
        low_qual = (df['valid_fraction'] < 0.5).sum()
        lines.append(f"    Samples <50% valid: {low_qual} ({100 * low_qual / len(df):.2f}%)")

        for c in range(3):
            if f'ch{c}_neg_count' in df.columns:
                n_affected = (df[f'ch{c}_neg_count'] > 0).sum()
                total_neg_px = df[f'ch{c}_neg_count'].sum()
                lines.append(f"    ch{c} negative-value pixels: {total_neg_px} total, "
                              f"in {n_affected} samples ({100 * n_affected / len(df):.2f}%) "
                              f"-- should be 0, ratios must be positive")
            if f'ch{c}_extreme_count' in df.columns:
                n_affected = (df[f'ch{c}_extreme_count'] > 0).sum()
                lines.append(f"    ch{c} extreme (>10) pixels: in {n_affected} samples "
                              f"({100 * n_affected / len(df):.2f}%)")


def channel_tests(val, neg, lines):
    section("CHANNEL-LEVEL STATISTICAL TESTS (VALUE vs NEGATIVE)", lines)
    test_cols = ['valid_fraction'] + [f'ch{c}_mean' for c in range(3)] + [f'ch{c}_std' for c in range(3)]
    results = {}
    for col in test_cols:
        v, n = val[col].dropna(), neg[col].dropna()
        u, p = mannwhitneyu(v, n)
        rbc = 1 - (2 * u) / (len(v) * len(n))
        label = CHANNEL_NAMES.get(col, col)
        lines.append(f"  {label:28s}: VALUE median={v.median():.4f}  NEG median={n.median():.4f}  "
                      f"p={p:.2e}  effect={rbc:+.4f}")
        results[col] = {"p": p, "effect": rbc}
    return results


def separability_check(val, neg, lines):
    section("SEPARABILITY BASELINE (logistic regression on summary stats)", lines)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        lines.append("  scikit-learn not installed -- skipping (pip install scikit-learn)")
        return None

    feature_cols = ['valid_fraction', 'ch0_mean', 'ch0_std', 'ch1_mean', 'ch1_std', 'ch2_mean', 'ch2_std']
    X = pd.concat([val[feature_cols], neg[feature_cols]], axis=0).to_numpy()
    y = np.concatenate([np.ones(len(val)), np.zeros(len(neg))])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs = StandardScaler().fit_transform(X)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, Xs, y, cv=cv, scoring="roc_auc")
    lines.append(f"  Full-feature 5-fold AUC: {scores.mean():.4f} (folds: {np.round(scores, 4)})")

    clf.fit(Xs, y)
    lines.append("  Feature coefficients (sorted by |weight|):")
    for name, coef in sorted(zip(feature_cols, clf.coef_[0]), key=lambda x: -abs(x[1])):
        lines.append(f"    {name}: {coef:+.3f}")

    # single-channel AUCs, to see how much separability each channel alone explains
    lines.append("\n  Single-feature AUCs (isolates each channel's contribution):")
    single_aucs = {}
    for col in feature_cols:
        Xc = np.nan_to_num(pd.concat([val[[col]], neg[[col]]], axis=0).to_numpy(), nan=0.0)
        Xsc = StandardScaler().fit_transform(Xc)
        sc = cross_val_score(clf, Xsc, y, cv=cv, scoring="roc_auc").mean()
        single_aucs[col] = sc
        lines.append(f"    {col}: {sc:.4f}")

    return {"full_auc": scores.mean(), "single_aucs": single_aucs}


def verdict(channel_results, separability_results, n_cross_dupes, lines):
    section("VERDICT", lines)

    if n_cross_dupes > 0:
        lines.append("  [FAIL] Cross-class duplicate content detected -- investigate before "
                      "trusting anything else in this report.")

    strong_effects = {
        CHANNEL_NAMES.get(k, k): v["effect"]
        for k, v in channel_results.items()
        if k in CHANNEL_NAMES and v["p"] < 0.01 and abs(v["effect"]) > 0.1
    }

    if strong_effects:
        lines.append("  Channels with a statistically significant, non-trivial gap "
                      "(pooled, |effect|>0.1, p<0.01):")
        for name, eff in sorted(strong_effects.items(), key=lambda x: -abs(x[1])):
            lines.append(f"    - {name}: effect={eff:+.3f}")
        lines.append("\n  IMPORTANT: a pooled effect near zero does NOT mean a channel is")
        lines.append("  clean -- run lithology_channel_breakdown.py to check for Simpson's")
        lines.append("  paradox (large opposite-signed effects within lithology bins that")
        lines.append("  cancel out in the pooled average). This has happened before in this")
        lines.append("  dataset (clay channel).")
    else:
        lines.append("  No channel shows a strong pooled gap. Still verify with")
        lines.append("  lithology_channel_breakdown.py before trusting this -- pooled")
        lines.append("  statistics can mask within-bin confounds.")

    if separability_results:
        full_auc = separability_results["full_auc"]
        best_single = max(separability_results["single_aucs"].items(), key=lambda x: x[1])
        lines.append(f"\n  Overall separability AUC: {full_auc:.3f} "
                      f"(0.5 = no signal, 1.0 = perfectly separable)")
        lines.append(f"  Single strongest channel: {best_single[0]} alone reaches AUC={best_single[1]:.3f}")
        if best_single[1] > 0.65:
            lines.append(f"  -> A single summary statistic explains most of the separability.")
            lines.append(f"     Before trusting this dataset, confirm (via")
            lines.append(f"     lithology_channel_breakdown.py and geographic_confound_check.py)")
            lines.append(f"     that this isn't a lithology or geography artifact rather than")
            lines.append(f"     real hydrothermal signal.")

    lines.append("\n  RECOMMENDED NEXT SCRIPTS (in order):")
    lines.append("    1. lithology_channel_breakdown.py -- check within-bin effects, not just pooled")
    lines.append("    2. geographic_confound_check.py -- check for climate/latitude mismatch within bins")
    lines.append("    3. radial_profile_test.py -- if investigating a spatial/centering hypothesis")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value-features", required=True)
    parser.add_argument("--negative-features", required=True)
    parser.add_argument("--output-report", default="trust_report.txt")
    args = parser.parse_args()

    val = pd.read_csv(args.value_features)
    neg = pd.read_csv(args.negative_features)

    lines = []
    lines.append("=" * 70)
    lines.append("DATASET TRUST REPORT")
    lines.append("=" * 70)
    lines.append(f"VALUE: {len(val)} samples")
    lines.append(f"NEGATIVE: {len(neg)} samples")

    n_cross_dupes = duplicate_check(val, neg, lines)
    quality_check(val, neg, lines)
    channel_results = channel_tests(val, neg, lines)
    separability_results = separability_check(val, neg, lines)
    verdict(channel_results, separability_results, n_cross_dupes, lines)

    report_text = "\n".join(lines)
    print(report_text)

    with open(args.output_report, "w") as f:
        f.write(report_text)
    print(f"\n\nFull report written to: {args.output_report}")


if __name__ == "__main__":
    main()
