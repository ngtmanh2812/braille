"""Character error rate and spatial dot matching metrics."""

import numpy as np


def levenshtein_distance(reference: str, hypothesis: str) -> int:
    """Compute edit distance using two rows of dynamic programming."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Return Levenshtein distance divided by reference length (0 for both empty)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein_distance(reference, hypothesis) / len(reference)


def _dot_counts(predicted: list[tuple[float, float]], expected: list[tuple[float, float]],
                tolerance: float = 5.0) -> tuple[int, int, int]:
    """Count spatial dot TP/FP/FN using maximum bipartite matching within tolerance."""
    if not predicted or not expected:
        return 0, len(predicted), len(expected)
    adjacency: list[list[int]] = []
    for px, py in predicted:
        neighbors = [
            (float(np.hypot(px - ex, py - ey)), exp_idx)
            for exp_idx, (ex, ey) in enumerate(expected)
        ]
        neighbors = [item for item in neighbors if item[0] <= tolerance]
        neighbors.sort()
        adjacency.append([exp_idx for _, exp_idx in neighbors])

    matched_pred_for_exp = [-1] * len(expected)

    def _augment(pred_idx: int, visited: list[bool]) -> bool:
        for exp_idx in adjacency[pred_idx]:
            if visited[exp_idx]:
                continue
            visited[exp_idx] = True
            owner = matched_pred_for_exp[exp_idx]
            if owner == -1 or _augment(owner, visited):
                matched_pred_for_exp[exp_idx] = pred_idx
                return True
        return False

    true_positive = 0
    for pred_idx in range(len(predicted)):
        if _augment(pred_idx, [False] * len(expected)):
            true_positive += 1
    return true_positive, len(predicted) - true_positive, len(expected) - true_positive


