import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

pos_path = Path("landsat_value_processed_sc")
neg_path = Path("landsat_negative_processed_sc")

pos_files = [f for f in pos_path.iterdir() if f.is_file()]
neg_files = [f for f in neg_path.iterdir() if f.is_file()]

def stats(files):
    b6_means, b7_means, clay_means, clay_stds = [], [], [], []
    for f in files:
        arr = np.load(f)
        b6, b7, clay = arr[0], arr[1], arr[2]
        b6_means.append(np.nanmean(b6))
        b7_means.append(np.nanmean(b7))
        clay_means.append(np.nanmean(clay))
        clay_stds.append(np.nanstd(clay))
    return map(np.array, (b6_means, b7_means, clay_means, clay_stds))

pos_b6, pos_b7, pos_clay_mean, pos_clay_std = stats(pos_files)
neg_b6, neg_b7, neg_clay_mean, neg_clay_std = stats(neg_files)

print("POSITIVES (n=%d)" % len(pos_files))
print(f"  band_6 mean: {pos_b6.mean():.4f} +/- {pos_b6.std():.4f}")
print(f"  band_7 mean: {pos_b7.mean():.4f} +/- {pos_b7.std():.4f}")
print(f"  clay_minerals mean: {pos_clay_mean.mean():.4f} +/- {pos_clay_mean.std():.4f}")
print(f"  clay_minerals within-sample std (texture): {pos_clay_std.mean():.4f}")

print("\nNEGATIVES (n=%d)" % len(neg_files))
print(f"  band_6 mean: {neg_b6.mean():.4f} +/- {neg_b6.std():.4f}")
print(f"  band_7 mean: {neg_b7.mean():.4f} +/- {neg_b7.std():.4f}")
print(f"  clay_minerals mean: {neg_clay_mean.mean():.4f} +/- {neg_clay_mean.std():.4f}")
print(f"  clay_minerals within-sample std (texture): {neg_clay_std.mean():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(pos_b6, pos_b7, label='positive (value)', c='crimson', s=60)
axes[0].scatter(neg_b6, neg_b7, label='negative', c='steelblue', s=60)
axes[0].set_xlabel('band_6 mean'); axes[0].set_ylabel('band_7 mean')
axes[0].set_title('Mean SWIR1 vs SWIR2 per sample')
axes[0].legend()

axes[1].hist(pos_clay_mean, bins=8, alpha=0.6, label='positive', color='crimson')
axes[1].hist(neg_clay_mean, bins=8, alpha=0.6, label='negative', color='steelblue')
axes[1].set_xlabel('clay_minerals sample mean')
axes[1].set_title('Distribution of per-sample clay index mean')
axes[1].legend()

axes[2].scatter([0]*len(pos_clay_std), pos_clay_std, c='crimson', label='positive')
axes[2].scatter([1]*len(neg_clay_std), neg_clay_std, c='steelblue', label='negative')
axes[2].set_xticks([0,1])
axes[2].set_xticklabels(['positive','negative'])
axes[2].set_ylabel('within-sample clay_minerals std (texture)')
axes[2].set_title('Spatial texture/heterogeneity')

plt.tight_layout()
plt.savefig('visuals/pos_vs_neg_comparison.png', dpi=110)
print("\nsaved comparison plot")
