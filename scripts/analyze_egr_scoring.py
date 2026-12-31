#!/usr/bin/env python3
"""Compare retrieval scoring strategies on held-out participants (paper Fig. 2).

Input: ``sub-XX/fold-YY/held_out_scores.npz`` files written by
``run_encoding_guided_rerank.py --save-score-components``. No training or GPU is needed.

* ``base``: brain-to-text similarity only.
* ``encoding_only``: text-to-neural consistency only.
* ``shuffled_egr``: EGR after permuting the text-to-neural class scores across
  candidate words, with one permutation shared by all queries of a fold.
* ``full_egr``: EGR.

Shuffled and full EGR use the weight selected on source validation data.
Metrics are averaged over shuffles, then folds, within each participant.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np

CONDITIONS = ("base", "encoding_only", "shuffled_egr", "full_egr")
METRICS = ("auc_roc", "mrr", "top_10", "top_50")


def zscore_rows(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-8)


def class_scores(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average candidate occurrences of the same word, as in the main evaluation."""
    if scores.shape != (len(labels), len(labels)) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite square [query, candidate] score matrix")
    classes, truth = np.unique(labels, return_inverse=True)
    values = np.column_stack([scores[:, truth == k].mean(1) for k in range(len(classes))])
    return values, truth


def retrieval_metrics(values: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    ranks = 1 + (values > values[np.arange(len(truth)), truth][:, None]).sum(1)
    auc = []
    for k in range(values.shape[1]):
        positive = values[truth == k, k]
        negative = np.sort(values[truth != k, k])
        if len(positive) and len(negative):
            below = np.searchsorted(negative, positive, side="left")
            not_above = np.searchsorted(negative, positive, side="right")
            auc.append(np.mean((below + 0.5 * (not_above - below)) / len(negative)))
    return {"auc_roc": float(np.mean(auc)), "mrr": float(np.mean(1.0 / ranks)),
            "top_10": float(np.mean(ranks <= 10)), "top_50": float(np.mean(ranks <= 50))}


def evaluate_fold(task: tuple[Path, int, int]) -> tuple[str, dict[str, dict[str, float]]]:
    path, repeats, base_seed = task
    subject, fold = path.parent.parent.name, int(path.parent.name.removeprefix("fold-"))
    with np.load(path, allow_pickle=False) as data:
        semantic, neural, labels = data["semantic"], data["neural"], data["labels"]
        weight, mode = float(data["fusion_weight"]), str(data["score_mode"])
    base, truth = class_scores(semantic, labels)
    encoding, _ = class_scores(neural, labels)
    if mode == "zscore":
        first = class_scores(zscore_rows(semantic), labels)[0]
        second = class_scores(zscore_rows(neural), labels)[0]
    else:
        first, second = base, encoding
    rng = np.random.default_rng(base_seed + int(subject.removeprefix("sub-")) * 1000 + fold)
    shuffled = [retrieval_metrics(first + weight * second[:, rng.permutation(second.shape[1])], truth)
                for _ in range(repeats)]
    return subject, {
        "base": retrieval_metrics(base, truth),
        "encoding_only": retrieval_metrics(encoding, truth),
        "shuffled_egr": {m: float(np.mean([row[m] for row in shuffled])) for m in METRICS},
        "full_egr": retrieval_metrics(first + weight * second, truth),
    }


def sign_flip(difference: np.ndarray) -> float:
    """Two-sided exact paired sign-flip test."""
    signs = np.array(list(itertools.product((-1, 1), repeat=len(difference))))
    return float(np.mean(np.abs((signs * difference).mean(1)) >= abs(difference.mean()) - 1e-12))


def paired_tests(table: dict[str, dict[str, dict[str, float]]]) -> dict:
    """Full EGR against each alternative, Holm-corrected over the three tests per metric."""
    output = {}
    for metric in METRICS:
        tests = {}
        for control in CONDITIONS[:-1]:
            delta = np.array([row["full_egr"][metric] - row[control][metric] for row in table.values()])
            tests[control] = {"mean_difference": float(delta.mean()), "p_two_sided": sign_flip(delta),
                              "participants_improved": int((delta > 0).sum())}
        running = 0.0
        for index, control in enumerate(sorted(tests, key=lambda name: tests[name]["p_two_sided"])):
            running = max(running, min(1.0, (len(tests) - index) * tests[control]["p_two_sided"]))
            tests[control]["p_holm"] = running
        output[metric] = {f"full_egr minus {name}": value for name, value in tests.items()}
    return output


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores-root", type=Path, default=project / "results/egr")
    parser.add_argument("--output-root", type=Path, default=project / "results/egr_scoring")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--shuffle-repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    paths = sorted(args.scores_root.glob("sub-*/fold-*/held_out_scores.npz"))
    if not paths:
        parser.error(f"no held_out_scores.npz under {args.scores_root}; "
                     "run run_encoding_guided_rerank.py --save-score-components first")
    folds: dict[str, list] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for subject, row in pool.map(evaluate_fold, [(p, args.shuffle_repeats, args.seed) for p in paths]):
            folds.setdefault(subject, []).append(row)
    incomplete = [name for name, rows in folds.items() if len(rows) != args.outer_folds]
    if incomplete:
        parser.error(f"expected {args.outer_folds} folds for: {', '.join(incomplete)}")
    table = {subject: {c: {m: float(np.mean([row[c][m] for row in rows])) for m in METRICS}
                       for c in CONDITIONS} for subject, rows in folds.items()}
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "participant_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["participant", "condition", "metric", "value"])
        writer.writerows([s, c, m, table[s][c][m]] for s in table for c in CONDITIONS for m in METRICS)
    if len(table) > 1:
        (args.output_root / "statistics.json").write_text(
            json.dumps(paired_tests(table), indent=2) + "\n", encoding="utf-8")
    for condition in CONDITIONS:
        print(condition, {m: round(float(np.mean([row[condition][m] for row in table.values()])), 4) for m in METRICS})
    print(f"Saved: {args.output_root}")


if __name__ == "__main__":
    main()
