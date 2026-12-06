"""Training, evaluation and explanation."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, NUMERIC


def time_split(frame: pd.DataFrame, train_fraction: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time, not at random.

    Training rows must also have been PAID before the cutoff: otherwise their
    labels would not have been known when the model was supposedly trained.
    """
    cutoff = frame["issue_date"].sort_values().iloc[int(len(frame) * train_fraction)]
    train = frame[frame["paid_date"] < cutoff]
    test = frame[frame["issue_date"] >= cutoff]
    return train, test


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [("prepare", _preprocessor()), ("model", LogisticRegression(max_iter=1000))]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prepare", _preprocessor()),
                ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, random_state=0)),
            ]
        ),
    }


def _scores(labels, probabilities) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
    }


def train_and_evaluate(frame: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Fit candidate models and report them against a simple baseline.

    The logistic regression is the model that gets served, because each of its
    predictions can be explained to the person acting on it.
    """
    train, test = time_split(frame)
    report: dict = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_late_rate": float(test["late"].mean()),
        # Baseline: rank invoices by the customer's past late rate alone.
        "models": {"baseline_customer_history": _scores(test["late"], test["prior_late_rate"])},
    }
    fitted = {}
    for name, pipeline in build_models().items():
        pipeline.fit(train[FEATURES], train["late"])
        fitted[name] = pipeline
        report["models"][name] = _scores(test["late"], pipeline.predict_proba(test[FEATURES])[:, 1])
    return fitted["logistic_regression"], report


def explain(pipeline: Pipeline, row: pd.DataFrame, top: int = 3) -> list[dict]:
    """Largest contributions to the log-odds of one logistic regression prediction."""
    prepare, model = pipeline.named_steps["prepare"], pipeline.named_steps["model"]
    values = prepare.transform(row[FEATURES])[0]
    contributions = values * model.coef_[0]
    named = zip(prepare.get_feature_names_out(), contributions)
    ranked = sorted(named, key=lambda item: abs(item[1]), reverse=True)
    return [
        {
            "feature": name.split("__", 1)[1],
            "effect": "raises risk" if value > 0 else "lowers risk",
            "weight": round(float(value), 3),
        }
        for name, value in ranked[:top]
        if value != 0
    ]


def risk_band(probability: float) -> str:
    if probability >= 0.5:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"
