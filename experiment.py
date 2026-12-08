"""Experiment: does a neural network beat the simpler models?

Run with:  python experiment.py   (needs requirements-torch.txt)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from riskscorer.data import build_database, connect
from riskscorer.features import FEATURES, training_frame
from riskscorer.model import _scores, build_models, time_split
from riskscorer.torch_model import fit_network, predict

DB_PATH = Path("data/invoices.db")
ARTIFACTS = Path("artifacts")
SEEDS = range(5)


def auc_difference_interval(labels, first, second, resamples: int = 2000, seed: int = 0):
    """ROC AUC(first) - ROC AUC(second) on the same rows, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    labels, first, second = map(np.asarray, (labels, first, second))
    differences = []
    for _ in range(resamples):
        rows = rng.integers(0, len(labels), len(labels))
        differences.append(
            roc_auc_score(labels[rows], first[rows]) - roc_auc_score(labels[rows], second[rows])
        )
    return {
        "estimate": float(roc_auc_score(labels, first) - roc_auc_score(labels, second)),
        "ci95": [float(v) for v in np.percentile(differences, [2.5, 97.5])],
    }


def main() -> None:
    build_database(DB_PATH)
    connection = connect(DB_PATH)
    try:
        frame = training_frame(connection)
    finally:
        connection.close()
    train, test = time_split(frame)

    predictions = {"baseline_customer_history": test["prior_late_rate"].to_numpy()}
    for name, pipeline in build_models().items():
        pipeline.fit(train[FEATURES], train["late"])
        predictions[name] = pipeline.predict_proba(test[FEATURES])[:, 1]

    runs = []
    for seed in SEEDS:
        prepare, network, history = fit_network(train, seed=seed)
        runs.append(predict(prepare, network, test))
        print(f"seed {seed}: stopped after {len(history)} epochs, "
              f"ROC AUC {roc_auc_score(test['late'], runs[-1]):.3f}")

    per_seed = [_scores(test["late"], run) for run in runs]
    report = {name: _scores(test["late"], p) for name, p in predictions.items()}
    report["neural_network_mean"] = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    report["neural_network_roc_auc_std"] = float(np.std([s["roc_auc"] for s in per_seed], ddof=1))

    ensemble = np.mean(runs, axis=0)
    report["roc_auc_difference"] = {
        "network_minus_logistic": auc_difference_interval(
            test["late"], ensemble, predictions["logistic_regression"]),
        "network_minus_baseline": auc_difference_interval(
            test["late"], ensemble, predictions["baseline_customer_history"]),
        "logistic_minus_baseline": auc_difference_interval(
            test["late"], predictions["logistic_regression"], predictions["baseline_customer_history"]),
    }

    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "experiment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
