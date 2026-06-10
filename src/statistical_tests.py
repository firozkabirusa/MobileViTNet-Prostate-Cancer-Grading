"""
Statistical significance tests for comparing MobileViTNet against baselines.

  - paired t-test on per-fold accuracy
  - McNemar's test on per-sample predictions

Author: Md Firoz Kabir
"""

import json
from typing import Sequence

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar


def paired_t_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict:
    t, p = stats.ttest_rel(scores_a, scores_b)
    return {"t_statistic": float(t), "p_value": float(p),
            "mean_diff": float(np.mean(scores_a) - np.mean(scores_b))}


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)

    n00 = int(((~a_correct) & (~b_correct)).sum())
    n01 = int(((~a_correct) & b_correct).sum())
    n10 = int((a_correct & (~b_correct)).sum())
    n11 = int((a_correct & b_correct).sum())

    table = [[n00, n01], [n10, n11]]
    result = mcnemar(table, exact=False, correction=True)
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "table": table,
    }


if __name__ == "__main__":
    # Example: 5-fold CV accuracies (replace with real values from your runs)
    folds_mobilevit = [0.892, 0.898, 0.889, 0.894, 0.891]
    folds_efficientnet_b7 = [0.860, 0.864, 0.857, 0.862, 0.858]
    folds_resnet50 = [0.810, 0.814, 0.808, 0.813, 0.811]

    print("MobileViTNet vs EfficientNet-B7:",
          json.dumps(paired_t_test(folds_mobilevit, folds_efficientnet_b7), indent=2))
    print("MobileViTNet vs ResNet50:",
          json.dumps(paired_t_test(folds_mobilevit, folds_resnet50), indent=2))
