import torch
from tqdm.auto import tqdm
from pathlib import Path
from torchvision.transforms import v2


ROOT = Path(__file__).resolve().parent.parent


class Trainer:
    def __init__(self, model, optimizer, criterion, train_loader, val_loader, device, scheduler, model_type, metric, gradscalar):
        self.model = model.to(device)

        self.optimizer = optimizer
        self.criterion = criterion

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device
        self.scheduler = scheduler

        self.model_type = model_type
        self.metric = metric

        self.grad_scalar = gradscalar

        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []


        # Training augmentations
        self.augmentations = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5)
        ])

    def save_checkpoint(self, auc, loss, accuracy, epoch, path):

        Path(path).parent.mkdir(
            exist_ok=True,
            parents=True
        )

        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "checkpoint_auc": auc,
                "checkpoint_loss": loss,
                "checkpoint_accuracy": accuracy,
                "checkpoint_epoch": epoch
            },
            path
        )

    def load_checkpoint(self, load_optimizer=False):

        all_data = torch.load(
            ROOT / "model" / self.model_type / "best.pt",
            map_location=self.device
        )

        self.model.load_state_dict(
            all_data["model_state"]
        )

        if load_optimizer:
            self.optimizer.load_state_dict(
                all_data["optimizer_state"]
            )

            self.scheduler.load_state_dict(
                all_data["scheduler_state"]
            )

        return (
            all_data["checkpoint_auc"],
            all_data["checkpoint_loss"],
            all_data["checkpoint_accuracy"],
            all_data["checkpoint_epoch"]
        )

    def train_one_epoch(self):

        self.model.train()

        total_loss = 0.0
        total = 0
        correct = 0

        pbar = tqdm(
            self.train_loader,
            desc="Training"
        )

        for x, y in pbar:

            x = x.to(self.device)

            y = (
                y.float()
                .unsqueeze(1)
                .to(self.device)
            )

            # Apply augmentation only to training data.
            x = self.augmentations(x)

            self.optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=self.device.type,
                enabled=self.device.type == "cuda"
            ):

                raw_outputs = self.model(x)

                loss = self.criterion(
                    raw_outputs,
                    y
                )

            predictions = torch.sigmoid(
                raw_outputs
            )

            predictions = (
                predictions > 0.5
            ).float()

            self.grad_scalar.scale(
                loss
            ).backward()

            self.grad_scalar.unscale_(
                self.optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                1.0
            )

            self.grad_scalar.step(
                self.optimizer
            )

            self.grad_scalar.update()

            total_loss += (
                loss.item() * y.size(0)
            )

            correct += (
                (predictions == y)
                .sum()
                .item()
            )

            total += y.size(0)

            pbar.set_postfix(
                loss=f"{loss.item():.3f}",
                acc=f"{correct / total:.3f}"
            )

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def validate(self):

        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        all_pred = []
        all_labels = []

        pbar = tqdm(
            self.val_loader,
            desc="Validate"
        )

        with torch.no_grad():

            for x, y in pbar:

                x = x.to(self.device)

                y = (
                    y.float()
                    .unsqueeze(1)
                    .to(self.device)
                )

                with torch.autocast(
                    device_type=self.device.type,
                    enabled=self.device.type == "cuda"
                ):

                    raw_outputs = self.model(x)

                    loss = self.criterion(
                        raw_outputs,
                        y
                    )

                predictions = torch.sigmoid(
                    raw_outputs
                )

                all_pred.append(
                    predictions.detach()
                )

                binary_predictions = (
                    predictions > 0.5
                ).float()

                all_labels.append(
                    y.detach()
                )

                total_loss += (
                    loss.item() * y.size(0)
                )

                correct += (
                    (binary_predictions == y)
                    .sum()
                    .item()
                )

                total += y.size(0)

                pbar.set_postfix(
                    loss=f"{loss.item():.3f}",
                    acc=f"{correct / total:.3f}"
                )

        avg_loss = total_loss / total
        accuracy = correct / total

        auc = self.metric(
            torch.cat(all_pred),
            torch.cat(all_labels)
        )

        return avg_loss, accuracy, auc

    def fit(self, max_epochs, patience, loaded_loss=float("inf"), loaded_acc=0.0, loaded_epoch=0, loaded_auc=0):
        best_auc = loaded_auc
        best_loss = loaded_loss
        best_acc = loaded_acc

        drop_counter = 0

        epoch_bar = tqdm(
            range(max_epochs),
            desc="Epochs"
        )

        epoch_total = loaded_epoch

        for epoch in epoch_bar:

            epoch_total += 1

            train_loss, train_acc = (
                self.train_one_epoch()
            )

            val_loss, val_acc, auc_score = (
                self.validate()
            )

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_aucs.append(auc_score)

            self.scheduler.step(-auc_score)

            if auc_score > best_auc + 1e-3:

                best_loss = val_loss
                best_acc = val_acc
                best_auc = auc_score

                self.save_checkpoint(
                    best_auc,
                    best_loss,
                    best_acc,
                    epoch_total,
                    ROOT / "model"
                    / self.model_type
                    / "best.pt"
                )

                epoch_bar.write(
                    f"Best AUC found: "
                    f"{best_loss:.3f}, "
                    f"acc: {best_acc:.3f}, "
                    f"AUC: {best_auc:.3f}"
                )

                drop_counter = 0

            else:

                drop_counter += 1

                epoch_bar.write(
                    f"No auc improvement for "
                    f"epoch {epoch_total}, "
                    f"current auc: {auc_score:.3f},"
                    f"best auc: {best_auc:.3f},"
                    f"current loss: {val_loss:.3f}, "
                    f"best loss: {best_loss:.3f}"
                )

            epoch_bar.set_postfix(
                train_loss=f"{train_loss:.3f}",
                train_acc=f"{train_acc:.3f}",
                val_loss=f"{val_loss:.3f}",
                val_acc=f"{val_acc:.3f}",
                best_loss=f"{best_loss:.3f}",
                best_acc=f"{best_acc:.3f}",
                best_auc=f"{best_auc:.3f}",
                auc_score=f"{auc_score:.3f}"
            )

            if drop_counter >= patience:
                break

        self.save_checkpoint(
            best_auc,
            best_loss,
            best_acc,
            epoch_total,
            ROOT / "model"
            / self.model_type
            / "final.pt"
        )

        torch.save(
            {
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "val_aucs": self.val_aucs
            },
            ROOT / "model"
            / self.model_type
            / "training_history.pt"
        )
