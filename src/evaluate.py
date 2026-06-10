"""
Evaluate Gleason grading models with quadratic-weighted Cohen's kappa.

Author: Md Firoz Kabir
"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, cohen_kappa_score, f1_score,
)

from data_loader import build_loaders
from models import get_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--model", default="mobilevitnet")
    p.add_argument("--weights", required=True)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader, classes = build_loaders(args.data_dir, args.batch_size)
    model = get_model(args.model, num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            all_pred.append(model(x).argmax(1).cpu().numpy())
            all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, digits=4)

    with open(os.path.join(args.out_dir, f"{args.model}_report.txt"), "w") as f:
        f.write(
            f"Overall accuracy:   {acc:.4f}\n"
            f"Macro F1:           {macro_f1:.4f}\n"
            f"Quadratic kappa:    {qwk:.4f}\n\n{report}"
        )

    with open(os.path.join(args.out_dir, f"{args.model}_metrics.json"), "w") as f:
        json.dump({
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "quadratic_kappa": float(qwk),
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)


if __name__ == "__main__":
    main()
