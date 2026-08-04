import torch
from tqdm.auto import tqdm
from pathlib import Path
from torchvision.transforms import v2
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parent.parent

class Trainer:
    def __init__(self, model, optimizer, criterion, train_loader, val_loader, device, scheduler, model_type, metric, gradscalar):
        self.model = model.to(device)

        self.optimizer = optimizer

        self.criterion = criterion

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device

        self.model_type = model_type

        self.scheduler = scheduler

        self.metric = metric

        self.grad_scalar = gradscalar

        #create augmentations. Note: Validate should not have any augmentations, just training.
        self.augmentations = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomAffine(
                degrees=10,
                translate=(0.05,0.05)
            )
        ])

    def save_checkpoint(self, loss, accuracy, epoch, path):
        #making directory incase it isn't already there
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        torch.save(
            {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "checkpoint_loss": loss,
            "checkpoint_accuracy": accuracy,
            "checkpoint_epoch": epoch
            },
            path
        )

    def load_checkpoint(self, load_optimizer=False):
        all_data = torch.load(ROOT / "model" / self.model_type / "best.pt", map_location=self.device)

        #Loading the state_dict information
        self.model.load_state_dict(all_data["model_state"])

        if load_optimizer:
            self.optimizer.load_state_dict(all_data["optimizer_state"])
            self.scheduler.load_state_dict(all_data["scheduler_state"])

        #return epoch and best accuracy data
        return all_data["checkpoint_loss"], all_data["checkpoint_accuracy"], all_data["checkpoint_epoch"]

    def train_one_epoch(self):
        total_loss = 0.0

        total = 0

        correct = 0

        self.model.train()

        pbar = tqdm(self.train_loader, desc="Training")

        for x, y in pbar:

            x = x.to(self.device)
            #did not do this in dataset.py so have to do here
            y = y.float().unsqueeze(1).to(self.device)

            #apply augmentations
            x = self.augmentations(x)

            self.optimizer.zero_grad(set_to_none=True)

            #autocast for optimization
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                raw_outputs = self.model(x)
                loss = self.criterion(raw_outputs, y)

            predictions = torch.sigmoid(raw_outputs)

            predictions = (predictions > 0.5).float()

            self.grad_scalar.scale(loss).backward()

            self.grad_scalar.unscale_(self.optimizer)

            #in-case of exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                1.0
            )

            self.grad_scalar.step(self.optimizer)

            self.grad_scalar.update()

            total_loss += loss.item() * y.size(0)

            correct += (predictions==y).sum().item()

            total += y.size(0)

            pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(correct/total):.3f}")

        accuracy = correct/total
        avg_loss = total_loss/total

        return avg_loss, accuracy

    def validate(self):
        total_loss = 0.0

        correct = 0

        total = 0

        self.model.eval()

        pbar = tqdm(self.val_loader, desc="Validate")

        #store all predictions and labels to calculate ROC AUC later
        all_pred = []
        all_labels = []

        with torch.no_grad():
            for x, y in pbar:
                x = x.to(self.device)
                y = y.float().unsqueeze(1).to(self.device)

                with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                    raw_outputs = self.model(x)
                    loss = self.criterion(raw_outputs, y)

                predictions = torch.sigmoid(raw_outputs)

                all_pred.append(predictions.detach())

                predictions = (predictions > 0.5).float()

                all_labels.append(y.detach())

                total_loss += loss.item() * y.size(0)

                correct += (predictions==y).sum().item()

                total += y.size(0)

                pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(correct/total):.3f}")

        avg_loss = total_loss/total
        accuracy = correct/total
        auc = self.metric(
            torch.cat(all_pred),
            torch.cat(all_labels)
        )
        return avg_loss, accuracy, auc

    def fit_head(self, max_epochs, patience, loaded_loss=float('inf'), loaded_acc=0.0, loaded_epoch=0):
        #measuring the amount of epochs in which accuracy drops
        best_acc = loaded_acc
        best_loss = loaded_loss
        drop_counter = 0

        epoch_bar = tqdm(range(max_epochs), desc="Epochs")
        epoch_total = loaded_epoch

        for epoch in epoch_bar:
            epoch_total+=1

            train_loss, train_acc = self.train_one_epoch()
            val_loss, val_acc, auc_score = self.validate()
            self.scheduler.step(val_loss)

            if val_loss < best_loss-1e-3:

                best_loss = val_loss

                best_acc = val_acc

                self.save_checkpoint(best_loss, best_acc, epoch_total, ROOT / Path("model") / self.model_type / "best.pt")

                epoch_bar.write(f"Best loss found: {best_loss:.3f}, acc at best loss: {best_acc:.3f} for epoch {epoch_total}")

                drop_counter = 0
            else:

                drop_counter+=1

                epoch_bar.write(f"No loss improvement for epoch {epoch_total}, current loss: {val_loss}, best loss: {best_loss}")

            if drop_counter >= patience:
                break

            epoch_bar.set_postfix(
                train_loss=f"{train_loss:.3f}",
                train_acc=f"{train_acc:.3f}",
                val_loss=f"{val_loss:.3f}",
                val_acc=f"{val_acc:.3f}",
                best_loss=f"{best_loss}",
                best_acc=f"{best_acc:.3f}",
                auc_score=f"{auc_score:.3f}"
            )

        self.save_checkpoint(best_loss, best_acc, epoch_total, ROOT / Path("model") / self.model_type / "final.pt")

    #Note may want to remove layer 3.
    def fit_resnet(self, max_epochs, patience):
        #reenabling layer 4 in the resnet function for fine tuning
        for param in self.model.resnet.layer4.parameters():
            param.requires_grad=True

        loaded_loss, loaded_acc, loaded_epoch = self.load_checkpoint()

        #change optimizer to shift focus on resnet finetuning layer4
        self.optimizer = AdamW([
            {"params": self.model.classify.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
            {"params": self.model.resnet.layer4.parameters(), "lr": 1e-5, "weight_decay": 3e-4}
        ])

        #if optimizer is reinstantiated, so does scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            patience=2,
            mode="min",
            factor=0.3
        )

        self.fit_head(max_epochs, patience, loaded_loss=loaded_loss, loaded_acc=loaded_acc, loaded_epoch=loaded_epoch)

        for param in self.model.resnet.layer3.parameters():
            param.requires_grad=True

        loaded_loss, loaded_acc, loaded_epoch = self.load_checkpoint()

        #change optimizer so that layer3 of resnet can now be fine-tuned
        self.optimizer = AdamW([
            {"params": self.model.classify.parameters(), "lr": 5e-5, "weight_decay": 1e-4},
            {"params": self.model.resnet.layer4.parameters(), "lr": 1e-5, "weight_decay": 3e-4},
            {"params": self.model.resnet.layer3.parameters(), "lr":5e-6, "weight_decay": 5e-4}
        ])

        #if optimizer is reinstantiated, so does scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            patience=2,
            mode="min",
            factor=0.3
        )

        self.fit_head(max_epochs, patience, loaded_loss=loaded_loss, loaded_acc=loaded_acc, loaded_epoch=loaded_epoch)
