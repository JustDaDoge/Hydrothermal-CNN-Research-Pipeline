import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class PairedEmbeddingDataset(Dataset):
    """
    Dataset for ensemble training/evaluation.

    Every index must refer to the SAME geographic sample in both modalities.

    Parameters
    ----------
    insar_embeddings : numpy array
        Shape: (N, 3, 50, 50)

    landsat_embeddings : numpy array
        Shape: (N, 3, 128, 128)

    labels : numpy array
        Shape: (N,), containing 0/1 labels.

    sample_ids : optional
        Geographic/sample identifier for debugging alignment.
    """

    def __init__(
        self,
        insar_embeddings,
        landsat_embeddings,
        labels,
        sample_ids=None,
    ):
        if len(insar_embeddings) != len(landsat_embeddings):
            raise ValueError(
                "InSAR and Landsat must contain the same number of samples."
            )

        if len(labels) != len(insar_embeddings):
            raise ValueError(
                "Labels must have exactly one label per paired sample."
            )

        if sample_ids is not None and len(sample_ids) != len(labels):
            raise ValueError(
                "sample_ids must have exactly one ID per paired sample."
            )

        self.insar = np.asarray(insar_embeddings, dtype=np.float32)
        self.landsat = np.asarray(landsat_embeddings, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        insar = torch.from_numpy(self.insar[idx])
        landsat = torch.from_numpy(self.landsat[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        if self.sample_ids is None:
            return insar, landsat, label

        return insar, landsat, label, self.sample_ids[idx]


def check_paired_dataset(insar, landsat, labels):
    """
    Basic validation before training an ensemble.
    """
    insar = np.asarray(insar)
    landsat = np.asarray(landsat)
    labels = np.asarray(labels)

    print("\nENSEMBLE DATA CHECK")
    print("InSAR shape:", insar.shape)
    print("Landsat shape:", landsat.shape)
    print("Labels shape:", labels.shape)

    if len(insar) != len(landsat) or len(insar) != len(labels):
        raise ValueError("InSAR, Landsat, and labels must have equal length.")

    if insar.ndim != 4 or insar.shape[1:] != (3, 50, 50):
        raise ValueError(
            f"Expected InSAR shape (N, 3, 50, 50), got {insar.shape}"
        )

    if landsat.ndim != 4 or landsat.shape[1:] != (3, 128, 128):
        raise ValueError(
            f"Expected Landsat shape (N, 3, 128, 128), got {landsat.shape}"
        )

    if not np.isfinite(insar).all():
        raise ValueError("InSAR contains NaN or infinite values.")

    if not np.isfinite(landsat).all():
        raise ValueError("Landsat contains NaN or infinite values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    print("All samples are paired.")
    print("Positive samples:", int(labels.sum()))
    print("Negative samples:", int(len(labels) - labels.sum()))


def build_paired_dataloader(
    insar_embeddings,
    landsat_embeddings,
    labels,
    batch_size=32,
    shuffle=False,
    sample_ids=None,
):
    dataset = PairedEmbeddingDataset(
        insar_embeddings,
        landsat_embeddings,
        labels,
        sample_ids=sample_ids,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )
