"""
Training entry point for MobileViTNet and baseline grading models.

Author: Md Firoz Kabir
"""

import argparse
import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_loader import build_loaders
from models import get_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--model", default="mobilevitnet",
                   choices=["mobilevitnet", "resnet50", "densenet121",
                            "efficientnet_b1", "efficientnet_b7"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--out_dir", default="checkpoints")
    return p.parse_args()


def epoch_step(model, loader, criterion, optimiser=None, device="cuda"):
    train = optimiser is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0

    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

    return loss_sum / total, correct / total


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, _, classes = build_loaders(args.data_dir, args.batch_size)
    model = get_model(args.model, num_classes=len(classes)).to(device)
    optimiser = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        tl, ta = epoch_step(model, train_loader, criterion, optimiser, device)
        vl, va = epoch_step(model, val_loader, criterion, None, device)
        scheduler.step()
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        print(f"[{args.model}] epoch {epoch:02d} "
              f"train_loss={tl:.4f} train_acc={ta:.4f} "
              f"val_loss={vl:.4f} val_acc={va:.4f}")
        if va > best_val:
            best_val = va
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.model}_best.pt"))

    with open(os.path.join(args.out_dir, f"{args.model}_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"best validation accuracy: {best_val:.4f}")


if __name__ == "__main__":
    main()
