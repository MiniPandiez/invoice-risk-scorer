import pytest

from riskscorer.api import create_app

VALID = {"customer_id": 1, "amount": 12000, "terms_days": 15, "issue_date": "2025-12-15"}


@pytest.fixture
def client(trained):
    return create_app(trained["db"], trained["model_path"]).test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_score_returns_probability_and_reasons(client):
    body = client.post("/score", json=VALID).get_json()
    assert 0 <= body["late_probability"] <= 1
    assert body["risk_band"] in ("low", "medium", "high")
    assert body["top_factors"]


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -5},
        {"amount": "100"},
        {"customer_id": "1 OR 1=1"},
        {"terms_days": 0},
        {"issue_date": "15/12/2025"},
        {"customer_id": None},
    ],
)
def test_bad_input_is_rejected(client, change):
    assert client.post("/score", json={**VALID, **change}).status_code == 400


def test_non_json_body_is_rejected(client):
    assert client.post("/score", data="hello").status_code == 400


def test_unknown_customer_is_404(client):
    assert client.post("/score", json={**VALID, "customer_id": 10**6}).status_code == 404


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        create_app(tmp_path / "no.db", tmp_path / "no.joblib")
