# TrustML: a reliable machine learning platform

A classifier that reports calibrated-or-checked probabilities, flags unfamiliar inputs and abstains when unsure.
Data: Wisconsin Diagnostic Breast Cancer (UCI, 569 rows, bundled with scikit-learn).
**Research demo only. Not for medical use.**

## Architecture
    data -> split 60/20/20 -> train + model choice (CV) -> artifacts/model.joblib
    calibration split -> conformal threshold, OOD distance limit
    test split -> metrics.json
    trustml/core.py <- api/main.py (FastAPI)
                    <- app/dashboard.py (Streamlit; imports the core directly)

## Setup (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m trustml.train
    python -m unittest
    streamlit run app/dashboard.py   # http://localhost:8501
    uvicorn api.main:app --reload    # second terminal, http://localhost:8000/docs

## Methods
- **Calibration:** none, sigmoid and isotonic are compared by training-set CV.
- **Uncertainty:** entropy and split conformal prediction sets (90% target).
- **Out of distribution:** Mahalanobis distance with a Ledoit-Wolf covariance.
- **Abstention:** unfamiliar input, ambiguous set, or confidence below 90%.
- **Monitoring:** Population Stability Index per feature, 50+ rows.

API: `GET /health`, `GET /model`, `POST /predict` `{"features": {...30 values}}`, `POST /monitor` `{"rows": [...]}`.

## Screenshots
_Add `docs/predict.png`, `docs/reliability.png` and `docs/monitoring.png`._

## Limitations
- Small single-source dataset and one split (114 test rows), so metrics are noisy.
- Conformal coverage holds on average for exchangeable data, not per patient or under drift.
- The calibration-method comparison was added after seeing first test results, so test metrics are not fully blind.
- The stress test scales features artificially; it is not real out-of-distribution data.
- PSI is noisy for small batches. No authentication, persistence or alerting.
