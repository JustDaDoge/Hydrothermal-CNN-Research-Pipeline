import numpy as np

def normalize(arr, train_min=None, train_max=None, nan_fill=None):

    arr = np.asarray(arr, dtype=np.float32)

    if nan_fill is None:
        nan_fill = np.nanmedian(arr)

        if np.isnan(nan_fill):
            nan_fill = 0.0

    arr = np.nan_to_num(arr, nan=nan_fill)

    if train_min is None:
        train_min = arr.min()

    if train_max is None:
        train_max = arr.max()

    if train_max == train_min:
        return np.zeros_like(arr)

    arr = (arr - train_min) / (train_max - train_min)

    return arr

def global_z_score(arr, train_mean, train_std, nan_fill=0.0):

    if train_std == 0:
       return np.zeros_like(arr)

    arr = np.asarray(arr, dtype=np.float32)

    arr = np.nan_to_num(arr, nan=nan_fill)

    arr = (arr - train_mean) / train_std

    return arr

#Note: q25 and q75 should be from the TRAINING dataset, not global
def robust_z_score(arr, median, q25, q75):

    iqr = q75 - q25

    if iqr == 0:
        return np.zeros_like(arr)

    arr = np.nan_to_num(arr, nan=median)

    arr = arr.astype(np.float32)

    arr = (arr - median) / iqr

    return arr

#Note: p1 and p99 should be from the TRAINING dataset, not global
def percentile_clip_standardization(arr, p1, p99, nan_fill=None):

    arr = np.asarray(arr, dtype=np.float32)

    if p99 == p1:
        return np.zeros_like(arr)

    if nan_fill is None:
        nan_fill = 0.0

    arr = np.nan_to_num(arr, nan=nan_fill)

    arr = np.clip(arr, p1, p99)

    arr = (arr - p1) / (p99 - p1)

    return arr
