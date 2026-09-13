import torch
import torch.nn as nn
from pathlib import Path
from tqdm.auto import tqdm


class EnsembleTrainer:
    """
    Trains the late-fusion weight while keeping the two pretrained classifiers
    frozen by default.

    This is intentionally small: the individual InSAR and Landsat models
    already learned the spatial features. The ensemble first learns how much
    to trust each modality.
    """

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        device,
        metric,
        scheduler=None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.metric = metric
        self.scheduler = scheduler

        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []

    def _move_batch(self, batch):
        # Supports datasets with or without sample_ids.
        insar_x, landsat_x, y = batch[:3]

        return (
            insar_x.to(self.device),
            landsat_x.to(self.device),
            y.float().unsqueeze(1).to(self.device),
        )

    def train_one_epoch(self):
        self.model.train()

        # The pretrained branches remain frozen, but BatchNorm layers must
        # also stay in eval mode so their stored statistics are not changed.
        self.model.insar_model.eval()
        self.model.landsat_model.eval()

        total_loss = 0.0
        total = 0

        for batch in tqdm(self.train_loader, desc="Ensemble training"):
            insar_x, landsat_x, y = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=self.device.type,
                enabled=self.device.type == "cuda",
            ):
                logits = self.model(insar_x, landsat_x)
                loss = self.criterion(logits, y)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * y.size(0)
            total += y.size(0)

        return total_loss / total

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        all_predictions = []
        all_labels = []
        total_loss = 0.0
        total = 0

        for batch in tqdm(self.val_loader, desc="Ensemble validation"):
            insar_x, landsat_x, y = self._move_batch(batch)

            with torch.autocast(
                device_type=self.device.type,
                enabled=self.device.type == "cuda",
            ):
                logits = self.model(insar_x, landsat_x)
                loss = self.criterion(logits, y)

            probabilities = torch.sigmoid(logits)

            all_predictions.append(probabilities)
            all_labels.append(y)

            total_loss += loss.item() * y.size(0)
            total += y.size(0)

        predictions = torch.cat(all_predictions)
        labels = torch.cat(all_labels)

        auc = self.metric(predictions, labels)

        return total_loss / total, auc

    def fit(self, epochs=30):
        best_auc = -float("inf")
        best_state = None

        for epoch in range(epochs):
            train_loss = self.train_one_epoch()
            val_loss, val_auc = self.validate()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_aucs.append(val_auc)

            if self.scheduler is not None:
                self.scheduler.step(val_auc)

            if val_auc > best_auc:
                best_auc = val_auc
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }

            weight = self.model.get_insar_weight().item()

            print(
                f"Epoch {epoch + 1:03d} | "
                f"train loss={train_loss:.4f} | "
                f"val loss={val_loss:.4f} | "
                f"val AUC={val_auc:.4f} | "
                f"InSAR weight={weight:.3f} | "
                f"Landsat weight={1.0 - weight:.3f}"
            )

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return best_auc

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state": self.model.state_dict(),
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "val_aucs": self.val_aucs,
                "insar_weight": self.model.get_insar_weight().item(),
            },
            path,
        )
