from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

REQUIRED_PAIR_COLUMNS = {"sample_id", "split", "insar_split_index", "landsat_split_index", "label"}

def _load_saved_split(split_dir, dataset_name, split):
    split_dir = Path(split_dir)
    xp, yp = split_dir / f"{dataset_name}_{split}_x.npy", split_dir / f"{dataset_name}_{split}_y.npy"
    if not xp.exists() or not yp.exists(): raise FileNotFoundError(f"Missing {dataset_name} {split} split in {split_dir}")
    x, y = np.load(xp).astype(np.float32), np.load(yp).astype(np.float32)
    if len(x) != len(y): raise ValueError(f"{dataset_name} {split}: X/Y length mismatch")
    return x, y

def validate_pairing_csv(path):
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(f"Pairing CSV not found: {p}")
    df = pd.read_csv(p)
    missing = REQUIRED_PAIR_COLUMNS - set(df.columns)
    if missing: raise ValueError(f"Pairing CSV missing columns: {sorted(missing)}")
    if df.sample_id.duplicated().any(): raise ValueError("Pairing CSV contains duplicate sample_id values")
    if not df.split.isin(["train", "val", "test"]).all(): raise ValueError("split must be train/val/test")
    if not df.label.isin([0, 1]).all(): raise ValueError("label must be 0/1")
    return df

class PairedEmbeddingDataset(Dataset):
    def __init__(self, insar_x, landsat_x, labels, sample_ids=None):
        if len(insar_x) != len(landsat_x) or len(labels) != len(insar_x): raise ValueError("Paired lengths differ")
        self.insar, self.landsat, self.labels, self.sample_ids = map(lambda x: np.asarray(x, dtype=np.float32), (insar_x, landsat_x, labels)) if sample_ids is None else (np.asarray(insar_x,np.float32), np.asarray(landsat_x,np.float32), np.asarray(labels,np.float32), sample_ids)
        if self.insar.ndim != 4 or self.insar.shape[1:] != (3,50,50): raise ValueError(f"Expected InSAR (N,3,50,50), got {self.insar.shape}")
        if self.landsat.ndim != 4 or self.landsat.shape[1:] != (3,128,128): raise ValueError(f"Expected Landsat (N,3,128,128), got {self.landsat.shape}")
        if not np.isfinite(self.insar).all() or not np.isfinite(self.landsat).all(): raise ValueError("Paired data contains NaN/Inf")
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        item = (torch.from_numpy(self.insar[i]), torch.from_numpy(self.landsat[i]), torch.tensor(self.labels[i], dtype=torch.float32))
        return item if self.sample_ids is None else item + (self.sample_ids[i],)

def build_ensemble_datasets(split_dir, pairing_csv):
    pairs = validate_pairing_csv(pairing_csv)
    insar = {s:_load_saved_split(split_dir,"inSAR",s) for s in ("train","val","test")}
    landsat = {s:_load_saved_split(split_dir,"landsat",s) for s in ("train","val","test")}
    result = {}
    for split in ("train","val","test"):
        p = pairs[pairs.split == split].copy()
        if p.empty: raise ValueError(f"No paired samples for {split}")
        ii, li = p.insar_split_index.to_numpy(np.int64), p.landsat_split_index.to_numpy(np.int64)
        ix, iy = insar[split]; lx, ly = landsat[split]
        if ii.min()<0 or ii.max()>=len(ix) or li.min()<0 or li.max()>=len(lx): raise IndexError(f"Pair index out of range in {split}")
        y = p.label.to_numpy(np.float32)
        if not np.array_equal(iy[ii], y): raise ValueError(f"InSAR labels disagree in {split}")
        if not np.array_equal(ly[li], y): raise ValueError(f"Landsat labels disagree in {split}")
        result[split] = PairedEmbeddingDataset(ix[ii], lx[li], y, p.sample_id.tolist())
        print(f"Ensemble {split}: {len(y)} paired | positives={int(y.sum())} | negatives={len(y)-int(y.sum())}")
    return result["train"], result["val"], result["test"]

def build_ensemble_dataloaders(split_dir, pairing_csv, batch_size=32):
    train, val, test = build_ensemble_datasets(split_dir, pairing_csv)
    g = torch.Generator(); g.manual_seed(42)
    return (DataLoader(train,batch_size=batch_size,shuffle=True,generator=g), DataLoader(val,batch_size=batch_size), DataLoader(test,batch_size=batch_size))
