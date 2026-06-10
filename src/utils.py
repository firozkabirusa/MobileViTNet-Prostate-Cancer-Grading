"""
Plot helpers.

Author: Md Firoz Kabir
"""

import json
import matplotlib.pyplot as plt


def plot_history(history_json: str, out_path: str):
    with open(history_json) as f:
        h = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(h["train_loss"], label="train")
    axes[0].plot(h["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(h["train_acc"], label="train")
    axes[1].plot(h["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
