import torch
import numpy as np
from tqdm.auto import tqdm
from pathlib import Path

class Trainer:
    def __init__(self, model, optimizer, criterion, train_loader, val_loader, device, scheduler, model_type):
        self.model = model.to(device)

        self.optimizer = optimizer

        self.criterion = criterion

        self.scheduler = scheduler

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device

        self.model_type = model_type

    def save_checkpoint(self, accuracy, epoch, path):
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "checkpoint_accuracy": accuracy,
            "checkpoint_epoch": epoch
        })

    def train_one_epoch(self):
        total_loss = 0.0

        total = 0

        correct = 0

        self.model = self.model.train()

        pbar = tqdm(self.train_loader, desc="Training")

        for x, y in pbar:

            x = x.to(self.device)

            y = y.to(self.device)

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

                raw_outputs = self.model(x)

                loss = self.criterion(raw_outputs, y)

                predictions = torch.sigmoid(raw_outputs)

                predictions = torch.where(predictions > 0.5, 1, 0)

                total_loss += loss.item() * y.size[0]

                correct += (predictions==y).sum().item()

                total += y.size[0]

                pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(correct/total):.3f}%")

        avg_loss = total_loss/total
        accuracy = correct/total

        return avg_loss, accuracy

    def fit_head(self, max_epochs, patience):
        #measuring the amount of epochs in which accuracy drops
        best_acc = 0.0
        drop_counter = 0

        epoch_bar = tqdm(max_epochs, desc="Epochs")
        epoch_total = 0

        for epoch in epoch_bar:
            epoch_total+=1

            train_loss, train_acc = self.train_one_epoch()
            val_loss, val_acc = self.validate()
            self.scheduler.step(val_loss)

            if val_acc > best_acc+0.001:

                best_acc = val_acc

                self.save_checkpoint(best_acc, epoch, Path("model") / self.model_type / "best.pt")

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

        self.save_checkpoint(best_acc, epoch_total, Path("model") / self.model_type / "final.pt")
    def fit_layer4(self, max_epochs, patience):
        #reenabling layer 4 in the resnet function for fine tuning
        for param in self.model.resnet.layer4.parameters():
            param.requires_grad=True

        self.fit_head(max_epochs, patience)
