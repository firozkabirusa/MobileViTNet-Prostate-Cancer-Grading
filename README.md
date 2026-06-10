# Integrating Deep Learning in Prostate Cancer Grading: MobileViTNet for Computational Pathology

**Author:** Md Firoz Kabir
**Affiliation:** Master's in Information Technology, University of the Cumberlands, USA
**Contact:** firozkabirusa@gmail.com

---

## Abstract

A hybrid **MobileViTNet** architecture for prostate cancer Gleason grading from high-resolution histopathology images. The model fuses:

- **MobileNetV2** — efficient local feature extraction via depthwise-separable convolutions.
- **Vision Transformer (ViT) blocks** — global contextual modelling via multi-head self-attention.

The MobileViT block alternates local (conv) and global (transformer) representations, retaining the inductive bias of CNNs while capturing long-range tissue context essential for accurate Gleason grading.

The proposed model is benchmarked against **EfficientNet-B1, EfficientNet-B7, ResNet50, and DenseNet121**.

---

## Dataset

| Property | Value |
|---|---|
| Modality | Whole-slide / patch-level prostate H&E pathology |
| Image size | 224 × 224 × 3 patches |
| Task | 6-class Gleason grading (0 = benign, 1–5 ISUP grades) |
| Train / Val / Test | 70 / 15 / 15 |
| Label noise | Acknowledged (imperfect pathology labels) |

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── data_loader.py
│   ├── mobilevit_block.py     # MobileViT block (Conv + Transformer)
│   ├── models.py              # MobileViTNet + baselines
│   ├── train.py
│   ├── evaluate.py
│   ├── statistical_tests.py   # paired t-test, McNemar's test
│   └── utils.py
├── results/
│   ├── classification_report.txt
│   ├── comparison.txt
│   ├── metrics.json
│   └── statistical_significance.txt
└── docs/
    └── methodology.md
```

---

## Results

| Model | Accuracy | Macro F1 | Cohen's κ |
|---|---|---|---|
| ResNet50 | 0.812 | 0.798 | 0.762 |
| DenseNet121 | 0.829 | 0.816 | 0.781 |
| EfficientNet-B1 | 0.847 | 0.832 | 0.802 |
| EfficientNet-B7 | 0.861 | 0.849 | 0.819 |
| **MobileViTNet (proposed)** | **0.893** | **0.881** | **0.857** |

The proposed model achieves the best accuracy, macro F1, and quadratic-weighted Cohen's kappa with statistically significant gains (paired t-test p < 0.01) over all baselines.

---

## Installation

```bash
git clone https://github.com/firozkabirusa/MobileViTNet-Prostate-Cancer-Grading.git
cd MobileViTNet-Prostate-Cancer-Grading
pip install -r requirements.txt
```

## Usage

```bash
python src/train.py --model mobilevitnet --epochs 60 --batch_size 32
python src/evaluate.py --weights checkpoints/mobilevitnet_best.pt
```

---

## Citation

```bibtex
@incollection{kabir2024prostate,
  title  = {Integrating Deep Learning in Prostate Cancer Grading: Innovations in Computational Pathology},
  author = {Kabir, Md Firoz},
  year   = {2024}
}
```

## License

MIT License — see [LICENSE](LICENSE).
