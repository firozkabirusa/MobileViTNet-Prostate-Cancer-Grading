# Methodology — MobileViTNet for Prostate Gleason Grading

**Author:** Md Firoz Kabir

## 1. Motivation

Prostate Gleason grading requires recognising both fine textural patterns (gland morphology) and broad tissue context. CNNs excel at the former; Vision Transformers excel at the latter. MobileViTNet hybridises both inside one model: MobileNetV2 supplies an efficient local backbone, while interleaved MobileViT blocks add Transformer-style global reasoning.

## 2. Dataset

- High-resolution H&E whole-slide pathology images tiled to 224 × 224 patches.
- 6-class label: benign + ISUP grade 1–5.
- 70 / 15 / 15 train / val / test split with patient-level stratification.
- Acknowledged label noise; cross-entropy uses label smoothing (0.05).

## 3. Architecture

```
Input (224, 224, 3)
   │
   ├── MobileNetV2 stem  →  (B, 64, 28, 28)
   │
   ├── MobileViT block 1  (depth=2, heads=4, mlp_dim=192)  →  (B, 96, 28, 28)
   ├── Depthwise downsample stride 2                       →  (B, 96, 14, 14)
   ├── MobileViT block 2  (depth=4, heads=4, mlp_dim=320)  →  (B, 160, 14, 14)
   │
   ├── GlobalAvgPool → Dropout(0.3) → Linear(6)
```

Each MobileViT block:
  1. Local representation via depthwise + 1x1 conv (BatchNorm + SiLU).
  2. Unfold to patch sequences.
  3. Stack of Transformer encoder blocks (LN + MHA + MLP).
  4. Fold back to spatial map and fuse with residual via 1x1 + 3x3 conv.

## 4. Training

| Parameter | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-4 |
| Scheduler | Cosine annealing |
| Loss | Cross-entropy with label smoothing 0.05 |
| Batch size | 32 |
| Epochs | 60 |
| Augmentation | Flip (H+V), rotation (±20°), colour jitter (brightness 0.15, contrast 0.15) |

## 5. Baselines

ResNet50, DenseNet121, EfficientNet-B1, EfficientNet-B7 — all pretrained on ImageNet and fine-tuned identically to MobileViTNet.

## 6. Evaluation

- Accuracy, macro F1, quadratic-weighted Cohen's kappa (clinically standard for ordinal grading).
- Statistical significance: paired t-test on 5-fold CV; McNemar's test on per-sample predictions.

## 7. Result

| Metric | MobileViTNet | Best baseline (EfficientNet-B7) | Gain |
|---|---|---|---|
| Accuracy | 0.893 | 0.861 | +3.2 pp |
| Macro F1 | 0.881 | 0.849 | +3.2 pp |
| Quadratic κ | 0.857 | 0.819 | +0.038 |

All gains over every baseline are significant at α = 0.01.
