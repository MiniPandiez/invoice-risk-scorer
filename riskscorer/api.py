"""Flask API that scores new invoices."""

from __future__ import annotations

import math
import os
from datetime import date
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

from .data import connect
from .features import scoring_frame
from .model import explain, risk_band


def create_app(db_path: str | Path | None = None, model_path: str | Path | None = None) -> Flask:
    db_path = Path(db_path or os.environ.get("DB_PATH", "data/invoices.db"))
    model_path = Path(model_path or os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    if not db_path.exists() or not model_path.exists():
        raise FileNotFoundError("Database or model missing. Run `python train.py` first.")

    app = Flask(__name__)
    pipeline = joblib.load(model_path)  # only ever load model files you created

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/score")
    def score():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Send a JSON object."), 400
        try:
            customer_id = _positive_int(body, "customer_id")
            terms_days = _positive_int(body, "terms_days")
            amount = _positive_number(body, "amount")
            issue_date = date.fromisoformat(str(body.get("issue_date", ""))).isoformat()
        except ValueError as error:
            return jsonify(error=str(error)), 400

        connection = connect(db_path)
        try:
            row = scoring_frame(connection, customer_id, amount, terms_days, issue_date)
        finally:
            connection.close()
        if row.empty:
            return jsonify(error=f"Unknown customer_id {customer_id}."), 404

        probability = float(pipeline.predict_proba(row)[0, 1])
        return jsonify(
            customer_id=customer_id,
            late_probability=round(probability, 3),
            risk_band=risk_band(probability),
            top_factors=explain(pipeline, row),
        )

    return app


def _positive_int(body: dict, key: str) -> int:
    value = body.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 < value < 10**9:
        raise ValueError(f"'{key}' must be a positive integer.")
    return value


def _positive_number(body: dict, key: str) -> float:
    value = body.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"'{key}' must be a positive number.")
    if not 0 < value < 10**12 or not math.isfinite(value):
        raise ValueError(f"'{key}' must be a positive number.")
    return float(value)
