"""Synthetic invoice data and database access.

All data is generated. It does not come from, or describe, any real company.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from math import exp, log
from pathlib import Path

SQL_DIR = Path(__file__).parent / "sql"
INDUSTRIES = {"construction": 0.5, "logistics": 0.2, "retail": 0.0, "staffing": -0.1, "software": -0.4}
TERMS = (15, 30, 45, 60)
START_DATE = date(2023, 1, 1)
SPAN_DAYS = 1095


def connect(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _late_probability(reliability: float, amount: float, terms: int, industry: str, month: int) -> float:
    """The hidden rule that generates outcomes. The model never sees it."""
    score = (
        -1.1
        - 1.3 * reliability
        + 0.45 * log(amount / 5000)
        + (0.6 if terms == 15 else 0.0)
        + INDUSTRIES[industry]
        + (0.4 if month in (12, 1) else 0.0)
    )
    return 1.0 / (1.0 + exp(-score))


def build_database(
    path: str | Path, n_customers: int = 400, n_invoices: int = 12_000, seed: int = 42
) -> None:
    """Create a fresh database filled with reproducible synthetic invoices."""
    rng = random.Random(seed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    customers = []
    for customer_id in range(1, n_customers + 1):
        customers.append(
            (customer_id, rng.choice(list(INDUSTRIES)), rng.gauss(0, 1), rng.lognormvariate(log(5000), 0.6))
        )

    invoices = []
    for invoice_id in range(1, n_invoices + 1):
        customer_id, industry, reliability, typical_amount = rng.choice(customers)
        amount = round(typical_amount * rng.lognormvariate(0, 0.5), 2)
        terms = rng.choice(TERMS)
        issued = START_DATE + timedelta(days=rng.randrange(SPAN_DAYS))
        due = issued + timedelta(days=terms)
        late = rng.random() < _late_probability(reliability, amount, terms, industry, issued.month)
        days_late = 1 + int(rng.expovariate(1 / 14)) if late else -rng.randrange(0, 11)
        paid = due + timedelta(days=days_late)
        invoices.append(
            (invoice_id, customer_id, amount, terms, issued.isoformat(), due.isoformat(), paid.isoformat())
        )

    connection = connect(path)
    try:
        with connection:
            connection.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
            connection.executemany(
                "INSERT INTO customers VALUES (?, ?)", [(c[0], c[1]) for c in customers]
            )
            connection.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?)", invoices)
    finally:
        connection.close()
