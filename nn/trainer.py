import torch
from tqdm.auto import tqdm
from pathlib import Path
from torchvision.transforms import v2
from torch.optim import AdamW
import torchvision.transforms.functional as F

ROOT = Path(__file__).resolve().parent.parent

class Trainer:
    def __init__(self, model, optimizer, criterion, train_loader, val_loader, device, scheduler, model_type, metric):
        self.model = model.to(device)

        self.optimizer = optimizer

        self.criterion = criterion

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device

        self.model_type = model_type

        self.scheduler = scheduler

        self.metric = metric

        #create augmentations. Note: Validate should not have any augmentations, just training.
        self.augmentations = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=90),
            v2.RandomAffine(
                degrees=10,
                translate=(0.05,0.05)
            )
        ])

    def save_checkpoint(self, accuracy, epoch, path):
        #making directory incase it isn't already there
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        torch.save(
            {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "checkpoint_accuracy": accuracy,
            "checkpoint_epoch": epoch
            },
            path
        )

    def load_checkpoint(self):
        all_data = torch.load(ROOT / "model" / self.model_type / "best.pt")

        #Loading the state_dict information
        self.model.load_state_dict(all_data["model_state"])
        self.optimizer.load_state_dict(all_data["optimizer_state"])
        self.scheduler.load_state_dict(all_data["scheduler_state"])

        #return epoch and best accuracy data
        return all_data["checkpoint_accuracy"], all_data["checkpoint_epoch"]

    def TTA_avg(self, x):
        flipped_horizontal = F.hflip(x)
        flipped_vertical = F.vflip(x)

        pred = (
            self.model(x) +
            self.model(flipped_horizontal) +
            self.model(flipped_vertical)
        ) / 3.0

        return pred

    def train_one_epoch(self):
        total_loss = 0.0

        total = 0

        correct = 0

        self.model = self.model.train()

        pbar = tqdm(self.train_loader, desc="Training")

        for x, y in pbar:

            x = x.to(self.device)

            y = y.to(self.device)

            #apply augmentations
            x = self.augmentations(x)

            self.optimizer.zero_grad()

            raw_outputs = self.model(x)

            predictions = torch.sigmoid(raw_outputs)

            predictions = torch.where(predictions > 0.5, 1, 0)

            loss = self.criterion(raw_outputs, y)

            loss.backward()

            self.optimizer.step()

            total_loss += loss.item() * y.size[0]

            correct += (predictions==y).sum().item()

            total += y.size[0]

            pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(correct/total):.3f}%")

        accuracy = correct/total
        avg_loss = total_loss/total

        return avg_loss, accuracy

    def validate(self):
        total_loss = 0.0

        correct = 0

        total = 0

        self.model = self.model.eval()

        pbar = tqdm(self.val_loader, desc="Validate")

        with torch.no_grad():
            for x, y in pbar:
                x = x.to(self.device)
                y = y.to(self.device)

                raw_outputs = self.TTA_avg(x)

                loss = self.criterion(raw_outputs, y)

                predictions = torch.sigmoid(raw_outputs)

                auc_score = self.metric(predictions, y)

                predictions = torch.where(predictions > 0.5, 1, 0)

                total_loss += loss.item() * y.size[0]

                correct += (predictions==y).sum().item()

                total += y.size[0]

                pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(correct/total):.3f}%", auc=f"{auc_score.item():.3f}")

        avg_loss = total_loss/total
        accuracy = correct/total

        return avg_loss, accuracy

    def fit_head(self, max_epochs, patience, loaded_acc=0.0, loaded_epoch=0):
        #measuring the amount of epochs in which accuracy drops
        best_acc = loaded_acc
        drop_counter = 0

        epoch_bar = tqdm(max_epochs, desc="Epochs")
        epoch_total = loaded_epoch

        for epoch in epoch_bar:
            epoch_total+=1

            train_loss, train_acc = self.train_one_epoch()
            val_loss, val_acc = self.validate()
            self.scheduler.step(val_loss)

            if val_acc > best_acc+1e-3:

                best_acc = val_acc

                self.save_checkpoint(best_acc, epoch, ROOT / Path("model") / self.model_type / "best.pt")

                epoch_bar.write(f"Best acc found: {best_acc:.3f} for epoch {epoch}")

                drop_counter = 0
            else:

                drop_counter+=1

                epoch_bar.write(f"No acc improvement for epoch {epoch}, current acc: {val_acc}, best acc: {best_acc}")

            if drop_counter>patience:
                break

            epoch_bar.set_postfix(
                train_loss=f"{train_loss:.3f}",
                train_acc=f"{train_acc:.3f}",
                val_loss=f"{val_loss:.3f}",
                val_acc=f"{val_acc:.3f}",
                best_acc=f"{best_acc:.3f}"
            )

        self.save_checkpoint(best_acc, epoch_total, ROOT / Path("model") / self.model_type / "final.pt")

    #Note may want to remove layer 3.
    def fit_layers(self, max_epochs, patience):
        #reenabling layer 4 in the resnet function for fine tuning
        for param in self.model.resnet.layer4.parameters():
            param.requires_grad=True

        loaded_acc, loaded_epoch = self.load_checkpoint()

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

        self.fit_head(max_epochs, patience, loaded_acc=loaded_acc, loaded_epoch=loaded_epoch)

        for param in self.model.resnet.layer3.parameters():
            param.requires_grad=True

        loaded_acc, loaded_epoch = self.load_checkpoint()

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

        self.fit_head(max_epochs, patience, loaded_acc=loaded_acc, loaded_epoch=loaded_epoch)
