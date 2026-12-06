import pytest

from riskscorer.data import build_database, connect
from riskscorer.features import FEATURES, scoring_frame, training_frame


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, n_customers=1, n_invoices=1, seed=1)
    connection = connect(path)
    connection.execute("DELETE FROM invoices")
    yield connection
    connection.close()


def add(connection, invoice_id, issued, due, paid, amount=100.0):
    connection.execute(
        "INSERT INTO invoices VALUES (?, 1, ?, 30, ?, ?, ?)", (invoice_id, amount, issued, due, paid)
    )


def test_new_customer_gets_smoothed_defaults(db):
    row = scoring_frame(db, 1, 500.0, 30, "2025-01-01").iloc[0]
    assert row["prior_invoices"] == 0
    assert row["prior_late_rate"] == pytest.approx(1 / 3)
    assert row["prior_avg_days_late"] == 0
    assert row["amount_vs_usual"] == 1.0


def test_history_is_aggregated_correctly(db):
    add(db, 1, "2024-01-01", "2024-01-31", "2024-02-10", amount=100.0)  # 10 days late
    add(db, 2, "2024-03-01", "2024-03-31", "2024-03-25", amount=300.0)  # early
    row = scoring_frame(db, 1, 400.0, 30, "2025-01-01").iloc[0]
    assert row["prior_invoices"] == 2
    assert row["prior_late_rate"] == pytest.approx(2 / 5)
    assert row["prior_avg_days_late"] == pytest.approx(5.0)
    assert row["amount_vs_usual"] == pytest.approx(2.0)


def test_unpaid_at_issue_date_is_not_visible(db):
    # Issued before the scoring date but paid after it: its outcome is still unknown.
    add(db, 1, "2024-12-01", "2024-12-31", "2025-02-15")
    row = scoring_frame(db, 1, 100.0, 30, "2025-01-01").iloc[0]
    assert row["prior_invoices"] == 0


def test_unknown_customer_returns_no_rows(db):
    assert scoring_frame(db, 999, 100.0, 30, "2025-01-01").empty


def test_training_and_serving_features_match(trained):
    connection = connect(trained["db"])
    stored = connection.execute(
        "SELECT invoice_id, customer_id, amount, terms_days, issue_date FROM invoices "
        "ORDER BY issue_date DESC LIMIT 1"
    ).fetchone()
    served = scoring_frame(connection, *stored[1:])
    connection.close()
    expected = trained["frame"].set_index("invoice_id").loc[stored[0]]
    for name in FEATURES:
        assert served.iloc[0][name] == pytest.approx(expected[name]), name


def test_every_invoice_gets_one_feature_row(trained):
    connection = connect(trained["db"])
    frame = training_frame(connection)
    count = connection.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
    connection.close()
    assert len(frame) == count
    assert not frame[FEATURES].isna().any().any()
