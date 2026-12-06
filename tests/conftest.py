import joblib
import pytest

from riskscorer.data import build_database, connect
from riskscorer.features import training_frame
from riskscorer.model import train_and_evaluate


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A small database and model shared by the tests."""
    folder = tmp_path_factory.mktemp("risk")
    db_path, model_path = folder / "invoices.db", folder / "model.joblib"
    build_database(db_path, n_customers=150, n_invoices=4000, seed=7)
    connection = connect(db_path)
    frame = training_frame(connection)
    connection.close()
    model, report = train_and_evaluate(frame)
    joblib.dump(model, model_path)
    return {"db": db_path, "model_path": model_path, "model": model, "frame": frame, "report": report}
