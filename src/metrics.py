"""Evaluation metrics for ordinal relevance labeling.

Primary metric: Linear weighted Cohen's kappa (following LinkedIn SAGE).
Secondary metrics: F1-Good+, F1-Poor-, accuracy, confusion matrix.
"""

import numpy as np
from collections import Counter
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, confusion_matrix


def linear_weighted_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Compute linear weighted Cohen's kappa for ordinal classification.

    Parameters
    ----------
    y_true : list[int]
        Ground truth ordinal labels.
    y_pred : list[int]
        Predicted ordinal labels.

    Returns
    -------
    float
        Linear weighted kappa score. Range: -1 to 1.
        >= 0.7 is substantial agreement (LinkedIn's production threshold).
    """
    return cohen_kappa_score(y_true, y_pred, weights="linear")


def quadratic_weighted_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Compute quadratic weighted Cohen's kappa."""
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def f1_good_plus(
    y_true: list[int],
    y_pred: list[int],
    good_threshold: int = 3,
) -> float:
    """F1 for identifying high-quality results (label >= threshold).

    For 5-tier (0-4): tiers 3,4 = Good+.
    For 4-tier (0-3): tiers 2,3 = Good+.
    For 3-tier (0-2): tier 2 = Good+.
    """
    y_true_bin = [1 if y >= good_threshold else 0 for y in y_true]
    y_pred_bin = [1 if y >= good_threshold else 0 for y in y_pred]
    if sum(y_true_bin) == 0:
        return float("nan")
    return f1_score(y_true_bin, y_pred_bin)


def f1_poor_minus(
    y_true: list[int],
    y_pred: list[int],
    poor_threshold: int = 1,
) -> float:
    """F1 for identifying poor results (label <= threshold).

    For 5-tier (0-4): tiers 0,1 = Poor-.
    For 4-tier (0-3): tier 0 = Poor-.
    For 3-tier (0-2): tier 0 = Poor-.
    """
    y_true_bin = [1 if y <= poor_threshold else 0 for y in y_true]
    y_pred_bin = [1 if y <= poor_threshold else 0 for y in y_pred]
    if sum(y_true_bin) == 0:
        return float("nan")
    return f1_score(y_true_bin, y_pred_bin)


def full_eval(
    y_true: list[int],
    y_pred: list[int],
    n_classes: int = 5,
) -> dict:
    """Compute all evaluation metrics.

    Parameters
    ----------
    y_true : list[int]
        Ground truth labels.
    y_pred : list[int]
        Predicted labels.
    n_classes : int
        Number of ordinal classes (3, 4, or 5).

    Returns
    -------
    dict
        Dictionary with all metrics.
    """
    if n_classes == 5:
        good_thresh, poor_thresh = 3, 1
    elif n_classes == 4:
        good_thresh, poor_thresh = 2, 0
    elif n_classes == 3:
        good_thresh, poor_thresh = 2, 0
    else:
        good_thresh, poor_thresh = n_classes - 2, 1

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    return {
        "linear_kappa": linear_weighted_kappa(y_true, y_pred),
        "quadratic_kappa": quadratic_weighted_kappa(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_good_plus": f1_good_plus(y_true, y_pred, good_thresh),
        "f1_poor_minus": f1_poor_minus(y_true, y_pred, poor_thresh),
        "n_samples": len(y_true),
        "n_classes": n_classes,
        "confusion_matrix": cm.tolist(),
        "label_distribution_true": dict(Counter(y_true)),
        "label_distribution_pred": dict(Counter(y_pred)),
    }


def print_eval(results: dict, name: str = "") -> None:
    """Pretty-print evaluation results."""
    header = f"Evaluation: {name}" if name else "Evaluation Results"
    print(f"\n{'='*50}")
    print(header)
    print(f"{'='*50}")
    print(f"  Samples:          {results['n_samples']}")
    print(f"  Classes:          {results['n_classes']}")
    print(f"  Linear Kappa:     {results['linear_kappa']:.4f}")
    print(f"  Quadratic Kappa:  {results['quadratic_kappa']:.4f}")
    print(f"  Accuracy:         {results['accuracy']:.4f}")
    print(f"  F1 Good+:         {results['f1_good_plus']:.4f}")
    print(f"  F1 Poor-:         {results['f1_poor_minus']:.4f}")
    print(f"  True dist:        {results['label_distribution_true']}")
    print(f"  Pred dist:        {results['label_distribution_pred']}")

    cm = np.array(results["confusion_matrix"])
    print(f"\n  Confusion Matrix:")
    for i, row in enumerate(cm):
        print(f"    {i}: {row.tolist()}")


if __name__ == "__main__":
    np.random.seed(42)
    y_true = np.random.randint(0, 5, 100).tolist()
    y_pred = [min(4, max(0, t + np.random.randint(-1, 2))) for t in y_true]
    results = full_eval(y_true, y_pred, n_classes=5)
    print_eval(results, "Random Sanity Check (5-class)")
