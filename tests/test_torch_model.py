import numpy as np
import pytest

pytest.importorskip("torch")

from sklearn.metrics import roc_auc_score  # noqa: E402

from riskscorer.model import time_split  # noqa: E402
from riskscorer.torch_model import build_network, fit_network, predict  # noqa: E402


@pytest.fixture(scope="module")
def fitted(trained):
    train, test = time_split(trained["frame"])
    prepare, network, history = fit_network(train, seed=1, max_epochs=40)
    return {"train": train, "test": test, "prepare": prepare, "network": network, "history": history}


def test_network_outputs_one_value_per_row():
    import torch

    assert build_network(10)(torch.zeros(4, 10)).shape == (4, 1)


def test_predictions_are_probabilities(fitted):
    probabilities = predict(fitted["prepare"], fitted["network"], fitted["test"])
    assert len(probabilities) == len(fitted["test"])
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_network_learns_a_signal(fitted):
    probabilities = predict(fitted["prepare"], fitted["network"], fitted["test"])
    assert roc_auc_score(fitted["test"]["late"], probabilities) > 0.65


def test_same_seed_gives_same_result(fitted):
    prepare, network, _ = fit_network(fitted["train"], seed=1, max_epochs=40)
    np.testing.assert_allclose(
        predict(prepare, network, fitted["test"]),
        predict(fitted["prepare"], fitted["network"], fitted["test"]),
        atol=1e-5,
    )
