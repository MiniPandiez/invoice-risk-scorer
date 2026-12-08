# Invoice Risk Scorer

[![CI](https://github.com/MiniPandiez/invoice-risk-scorer/actions/workflows/ci.yml/badge.svg)](https://github.com/MiniPandiez/invoice-risk-scorer/actions/workflows/ci.yml)

Predicts which invoices are likely to be paid late, and says why. An end-to-end machine learning service: SQL features, a scikit-learn model, a Flask API and a Docker container.

> **All data is synthetic**, generated with a fixed seed. The results show that the pipeline works. They do not describe any real company or how the model would perform on real invoices.

## How it works

```mermaid
flowchart LR
    A[Synthetic invoices] --> B[(SQLite)]
    B -->|point-in-time SQL| C[Features]
    C --> D[Model training and evaluation]
    D --> E[Flask API]
    B -->|same SQL| E
    E --> F[Risk score and reasons]
```

## Design decisions

| Decision | Why |
|---|---|
| History counts only invoices **paid before** the new invoice's issue date | A feature must not use an outcome that was unknown at scoring time |
| Train/test split by time, with training labels known before the cutoff | A random split would let the model learn from the future |
| Training and serving run the **same** [`features.sql`](riskscorer/sql/features.sql) | Avoids training/serving skew |
| Compared against a one-column baseline | A model has to earn its complexity |
| Logistic regression is served | Each score can be explained to the person acting on it |

## Results

Test period: 3,609 invoices, 32.8% paid late.

| Model | ROC AUC | PR AUC | Brier (lower is better) |
|---|---|---|---|
| Baseline: customer's past late rate | 0.777 | 0.631 | 0.173 |
| **Logistic regression (served)** | **0.785** | **0.648** | **0.171** |
| Gradient boosting | 0.784 | 0.641 | 0.171 |

**Reading the results:** the customer's payment history carries most of the signal. The full model adds only a small improvement over it, and gradient boosting adds nothing further, so the simpler, explainable model is the right choice here. Its other benefit is the explanation returned with each score.

## Experiment: does a neural network help?

**Hypothesis:** a neural network can find non-linear patterns that logistic regression misses, and so rank late invoices better.

**Method:** a two-layer network in PyTorch ([`torch_model.py`](riskscorer/torch_model.py)) with the same features and time-based split. Early stopping uses the latest part of the training period, never the test period. [`experiment.py`](experiment.py) trains five seeds and bootstraps the difference in ROC AUC (using the five-seed average prediction).

| Model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| Neural network (mean of 5 seeds) | 0.784 | 0.648 | 0.171 |
| Logistic regression | 0.785 | 0.648 | 0.171 |

| ROC AUC difference | 95% bootstrap interval |
|---|---|
| Network minus logistic regression | -0.003 to +0.002 |
| Network minus baseline | +0.003 to +0.012 |

**Result:** the hypothesis is not supported. The network beats the baseline, but shows no measurable improvement over logistic regression, so the explainable model stays in service.

```bash
pip install -r requirements-torch.txt
python experiment.py
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python train.py                  # build data, train, write artifacts/
flask --app riskscorer.api:create_app run --port 8000
pytest                           # 25 tests (4 need PyTorch and are skipped without it)
```

Or with Docker:

```bash
docker build -t invoice-risk-scorer .
docker run -p 8000:8000 invoice-risk-scorer
```

## API

`POST /score`

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"customer_id": 1, "amount": 12000, "terms_days": 15, "issue_date": "2025-12-15"}'
```

```json
{
  "customer_id": 1,
  "late_probability": 0.412,
  "risk_band": "medium",
  "top_factors": [
    {"feature": "amount_vs_usual", "effect": "raises risk", "weight": 1.124},
    {"feature": "prior_late_rate", "effect": "lowers risk", "weight": -0.964},
    {"feature": "terms_days", "effect": "raises risk", "weight": 0.21}
  ]
}
```

Invalid input returns `400`; an unknown customer returns `404`. `GET /health` reports readiness.

## More

- [Model card](docs/model-card.md): intended use, limitations and risks
- [Azure deployment guide](docs/azure.md): how to run it on Azure Container Apps (not currently deployed)

## License

MIT
