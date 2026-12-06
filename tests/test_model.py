from riskscorer.features import FEATURES
from riskscorer.model import explain, risk_band, time_split


def test_split_never_trains_on_the_future(trained):
    train, test = time_split(trained["frame"])
    assert train["paid_date"].max() < test["issue_date"].min()
    assert len(train) > 0 and len(test) > 0


def test_model_beats_random_and_the_history_baseline(trained):
    models = trained["report"]["models"]
    assert models["logistic_regression"]["roc_auc"] > 0.65
    assert models["logistic_regression"]["roc_auc"] > models["baseline_customer_history"]["roc_auc"]


def test_explanations_are_ranked_by_size(trained):
    factors = explain(trained["model"], trained["frame"].head(1)[FEATURES], top=3)
    sizes = [abs(f["weight"]) for f in factors]
    assert sizes == sorted(sizes, reverse=True)
    assert all(f["effect"] in ("raises risk", "lowers risk") for f in factors)


def test_risk_bands():
    assert [risk_band(p) for p in (0.1, 0.25, 0.49, 0.5)] == ["low", "medium", "medium", "high"]
