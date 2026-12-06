"""Generate synthetic data, train the model and write an evaluation report."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from riskscorer.data import build_database, connect
from riskscorer.features import training_frame
from riskscorer.model import train_and_evaluate

DB_PATH = Path("data/invoices.db")
ARTIFACTS = Path("artifacts")


def main() -> None:
    build_database(DB_PATH)
    connection = connect(DB_PATH)
    try:
        frame = training_frame(connection)
    finally:
        connection.close()

    model, report = train_and_evaluate(frame)

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Train rows: {report['train_rows']}  Test rows: {report['test_rows']}")
    print(f"Test late rate: {report['test_late_rate']:.1%}\n")
    print(f"{'Model':28}{'ROC AUC':>9}{'PR AUC':>9}{'Brier':>9}")
    for name, s in report["models"].items():
        print(f"{name:28}{s['roc_auc']:>9.3f}{s['pr_auc']:>9.3f}{s['brier']:>9.3f}")


if __name__ == "__main__":
    main()
