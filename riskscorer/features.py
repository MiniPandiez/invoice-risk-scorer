"""Feature queries shared by training and serving, so the two cannot drift apart."""

from __future__ import annotations

import sqlite3

import pandas as pd

from .data import SQL_DIR

# `prior_invoices` is queried but not modelled: it only grows over time, so later
# invoices would fall outside the range seen in training.
NUMERIC = [
    "amount",
    "terms_days",
    "issue_month",
    "prior_late_rate",
    "prior_avg_days_late",
    "amount_vs_usual",
]
CATEGORICAL = ["industry"]
FEATURES = NUMERIC + CATEGORICAL

_FEATURE_SQL = (SQL_DIR / "features.sql").read_text(encoding="utf-8")


def training_frame(connection: sqlite3.Connection) -> pd.DataFrame:
    """Features, label and dates for every historical invoice."""
    query = "WITH targets AS (SELECT * FROM invoices)\n" + _FEATURE_SQL
    features = pd.read_sql_query(query, connection)
    outcomes = pd.read_sql_query(
        "SELECT invoice_id, issue_date, paid_date, paid_date > due_date AS late FROM invoices",
        connection,
    )
    return features.merge(outcomes, on="invoice_id", validate="one_to_one")


def scoring_frame(
    connection: sqlite3.Connection, customer_id: int, amount: float, terms_days: int, issue_date: str
) -> pd.DataFrame:
    """Features for one new invoice. Returns an empty frame for an unknown customer."""
    query = (
        "WITH targets AS (SELECT 0 AS invoice_id, :customer_id AS customer_id, "
        ":amount AS amount, :terms_days AS terms_days, :issue_date AS issue_date)\n" + _FEATURE_SQL
    )
    parameters = {
        "customer_id": customer_id,
        "amount": amount,
        "terms_days": terms_days,
        "issue_date": issue_date,
    }
    return pd.read_sql_query(query, connection, params=parameters)
