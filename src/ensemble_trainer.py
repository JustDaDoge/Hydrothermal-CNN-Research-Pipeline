from pathlib import Path
import torch
from tqdm.auto import tqdm
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
    BinaryAUROC,
)


class EnsembleTrainer:
    def __init__(
        self,
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        device,
        scheduler=None,
        threshold=0.5,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.scheduler = scheduler
        self.threshold = threshold

        # Initialize TorchMetrics for binary evaluation
        self.acc_metric = BinaryAccuracy(threshold=threshold).to(device)
        self.prec_metric = BinaryPrecision(threshold=threshold).to(device)
        self.rec_metric = BinaryRecall(threshold=threshold).to(device)
        self.f1_metric = BinaryF1Score(threshold=threshold).to(device)
        self.auc_metric = BinaryAUROC().to(device)

        # Training history records
        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []
        self.insar_weights = []
        self.landsat_weights = []
        self.learning_rates = []

    def _move(self, b):
        x1, x2, y = b[:3]
        return (
            x1.to(self.device),
            x2.to(self.device),
            y.float().view(-1, 1).to(self.device),
        )

    def train_one_epoch(self):
        self.model.train()
        total_loss = total = 0

        for b in tqdm(self.train_loader, desc="Ensemble training"):
            x1, x2, y = self._move(b)
            self.optimizer.zero_grad(set_to_none=True)

            p = self.model(x1, x2)
            loss = self.criterion(p, y)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * y.size(0)
            total += y.size(0)

        return total_loss / total

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        ps, ys = [], []
        total_loss = total = 0

        for b in tqdm(self.val_loader, desc="Ensemble validation"):
            x1, x2, y = self._move(b)
            p = self.model(x1, x2)
            loss = self.criterion(p, y)

            ps.append(p)
            ys.append(y)
            total_loss += loss.item() * y.size(0)
            total += y.size(0)

        p_all = torch.cat(ps)
        y_all = torch.cat(ys)

        auc = float(self.auc_metric(p_all, y_all).detach().cpu())
        return total_loss / total, auc

    def fit(self, epochs=30):
        best_auc = -float("inf")
        best_state = None

        for e in range(epochs):
            tl = self.train_one_epoch()
            vl, va = self.validate()

            w_insar = self.model.get_insar_weight().item()
            w_landsat = 1.0 - w_insar
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.train_losses.append(tl)
            self.val_losses.append(vl)
            self.val_aucs.append(va)
            self.insar_weights.append(w_insar)
            self.landsat_weights.append(w_landsat)
            self.learning_rates.append(current_lr)

            if self.scheduler is not None:
                self.scheduler.step()

            if va > best_auc:
                best_auc = va
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()
                }

            print(
                f"Epoch {e+1:03d} | train loss={tl:.4f} | val loss={vl:.4f} | "
                f"val AUC={va:.4f} | InSAR={w_insar:.4f} | Landsat={w_landsat:.4f} | lr={current_lr:.1e}"
            )

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return best_auc

    @torch.no_grad()
    def test(self, test_loader):
        """
        Evaluates test set performance across AUC, Accuracy, Precision, Recall, and F1 Score.
        Returns a metrics dictionary alongside prediction probabilities and ground truth targets.
        """
        self.model.eval()
        ps, ys = [], []

        for b in tqdm(test_loader, desc="Ensemble test"):
            x1, x2, y = self._move(b)
            ps.append(self.model(x1, x2))
            ys.append(y)

        p = torch.cat(ps)
        y = torch.cat(ys)

        metrics = {
            "auc": float(self.auc_metric(p, y).detach().cpu()),
            "accuracy": float(self.acc_metric(p, y).detach().cpu()),
            "precision": float(self.prec_metric(p, y).detach().cpu()),
            "recall": float(self.rec_metric(p, y).detach().cpu()),
            "f1": float(self.f1_metric(p, y).detach().cpu()),
        }

        return metrics, p.cpu(), y.cpu()

    def get_history(self):
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_aucs": self.val_aucs,
            "insar_weights": self.insar_weights,
            "landsat_weights": self.landsat_weights,
            "learning_rates": self.learning_rates,
            "best_val_auc": max(self.val_aucs) if self.val_aucs else None,
            "final_insar_weight": self.model.get_insar_weight().item(),
            "final_landsat_weight": 1.0 - self.model.get_insar_weight().item(),
        }

    def save(self, checkpoint_path, history_path=None):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        history = self.get_history()

        torch.save(
            {
                "model_state": self.model.state_dict(),
                "insar_weight": history["final_insar_weight"],
                "landsat_weight": history["final_landsat_weight"],
                "history": history,
            },
            checkpoint_path,
        )
        print(f"Saved model checkpoint to: {checkpoint_path}")

        if history_path is not None:
            history_path = Path(history_path)
            history_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(history, history_path)
            print(f"Saved training history to: {history_path}")
