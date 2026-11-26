# Credit Default Prediction

An end-to-end machine learning application that estimates the probability that a credit card customer will miss their payment next month. An XGBoost classification pipeline is served through a FastAPI backend and an interactive Streamlit interface, and the whole system can be run locally or with Docker Compose.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6C00)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

> **Educational and portfolio project.** This is not a validated credit-risk system and must not be used for lending, credit approval, or any decision about real people. See [Limitations and responsible use](#limitations-and-responsible-use).

## Table of contents

- [Project overview](#project-overview)
- [Key features](#key-features)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Machine learning workflow](#machine-learning-workflow)
- [Model performance](#model-performance)
- [Model interpretability](#model-interpretability)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Installation and local execution](#installation-and-local-execution)
- [Docker deployment](#docker-deployment)
- [API documentation](#api-documentation)
- [Testing](#testing)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future improvements](#future-improvements)
- [Author](#author)
- [Acknowledgements](#acknowledgements)

## Project overview

Credit card issuers need to anticipate which customers are likely to fall behind on payments. This project addresses that as a binary classification problem: given a customer's profile, credit limit, and six months of repayment status, bill amounts, and payment amounts, predict whether the customer will default on the next month's payment.

The model outputs a **default probability** between 0 and 1. A probability is more informative than a bare yes/no label: it lets a reviewer see how confident the model is, rank customers by relative risk, and choose a decision threshold that suits the cost of missing a defaulter versus flagging a customer who would have paid. In this project, a customer is classified as likely to default when the probability is at or above **0.55**.

From the user's point of view, the application works as follows:

1. The user enters the 23 customer features in the Streamlit form.
2. Streamlit sends them as JSON to the FastAPI `POST /predict` endpoint.
3. FastAPI validates the input and calls the reusable prediction module (`src/predict.py`).
4. The prediction module loads the saved scikit-learn pipeline (preprocessing and XGBoost), computes the probability, and applies the threshold.
5. The result (probability, predicted class, label, threshold) is returned to the interface and displayed with a probability gauge.

## Key features

- End-to-end machine learning workflow, from exploration to a deployable model artifact
- Data preprocessing and feature engineering inside a single scikit-learn pipeline
- XGBoost classification with hyperparameter tuning (`RandomizedSearchCV`)
- Model evaluation on a held-out, stratified test set
- SHAP-based interpretability: global feature importance and individual customer explanations
- Reusable prediction module (`src/predict.py`) shared by every interface
- REST API built with FastAPI: input validation, health check, single and batch prediction
- Interactive Streamlit interface that calls the API (it never loads the model itself)
- Automated tests with pytest for the API, the API client, and the Streamlit app
- Docker and Docker Compose support

## System architecture

```mermaid
flowchart LR
    U(["User"]) --> S["Streamlit frontend<br/>app/streamlit_app.py"]
    S -->|"POST /predict (JSON, 23 features)"| A["FastAPI backend<br/>api/main.py"]
    A -->|"validated input"| P["Prediction module<br/>src/predict.py"]
    subgraph M ["Saved pipeline: models/final_xgboost_pipeline.joblib"]
        direction TB
        T["ColumnTransformer<br/>preprocessing"] --> X["XGBoost classifier"]
    end
    P -->|"education mapping, DataFrame"| T
    X -->|"default probability"| P
    P -->|"probability, class, label, threshold"| A
    A -->|"JSON response"| S
    S -->|"result and gauge"| U
```

Preprocessing is part of the saved pipeline, so the API and any other consumer pass raw customer features and receive identical transformations to those used in training. The 0.55 threshold is applied in `src/predict.py`, not in the model file.

## Dataset

The project uses the [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset from the UCI Machine Learning Repository, which contains records of credit card customers in Taiwan collected between April and September 2005.

| Property | Value |
|---|---|
| Original records | 30,000 |
| Input features | 23 |
| Target | `default_payment_next_month` (1 = default, 0 = no default) |
| Class balance | Imbalanced; defaulters are the minority class |

The 23 features fall into five groups:

| Group | Features | Notes |
|---|---|---|
| Customer demographics | `gender`, `education`, `marital_status`, `age` | Categorical codes plus age in years |
| Credit limit | `credit_limit` | Includes individual and supplementary (family) credit |
| Repayment history | `repayment_status_sep` ... `repayment_status_apr` | Six months; -2 to 8 (see below) |
| Bill amounts | `bill_amount_sep` ... `bill_amount_apr` | Monthly statement amounts |
| Payment amounts | `payment_amount_sep` ... `payment_amount_apr` | Amounts paid in each month |

Columns use descriptive names in this project; for example `repayment_status_sep` corresponds to the dataset's `PAY_0` column and `bill_amount_sep` to `BILL_AMT1`.

Repayment status codes: `-2` no consumption, `-1` paid duly, `0` revolving credit, `1`-`8` payment delay in months.

**Preprocessing assumptions.** The dataset documentation defines education codes 1-4, but the data also contains 0, 5, and 6. The prediction module maps 5 and 6 to 0 (the same bucket as 0), consistent with the training notebooks, and rejects any education value outside 0-6.

<!-- TODO: Describe the duplicate-record handling exactly as done in the notebooks (how many duplicate rows were found/removed, and the resulting record count). -->
<!-- TODO: Describe any other cleaning steps from the notebooks (e.g. other category merges, outlier handling) and the final modelling-set size. -->

## Machine learning workflow

The development process is documented in the notebooks in `notebooks/`.

1. **Data understanding and exploration.** Distributions, class balance, and relationships between features and the target.
2. **Data preprocessing.** Cleaning and encoding decisions, including the education grouping described above.
3. **Stratified train-test split.** The split preserves the default rate in both sets, which matters because defaults are the minority class.
4. **ColumnTransformer-based preprocessing.** Transformations are defined per column group and bundled with the model in one scikit-learn `Pipeline`.
5. **Model development and baseline comparison.** Baseline models were compared before settling on XGBoost.
6. **Hyperparameter tuning.** Tuning with `RandomizedSearchCV` produced the final XGBoost configuration.
7. **Model evaluation.** The tuned model was evaluated on the held-out test set (see [Model performance](#model-performance)).
8. **SHAP-based model interpretation.** See [Model interpretability](#model-interpretability).

<!-- TODO: Name the baseline models compared and summarise their results, if you want them in the README. -->
<!-- TODO: State the tuning scoring metric, number of CV folds, and number of search iterations, and list the final hyperparameters. -->

**Why preprocessing is fitted on the training data only.** Any statistic learned during preprocessing (for example scaling parameters or category encodings) must come from the training set alone. Fitting on the full dataset would let information from the test set influence the model, a form of data leakage that makes test results look better than real performance. Placing the preprocessing inside the pipeline guarantees that it is fitted on training data and then applied unchanged to test data and to new inputs at prediction time.

## Model performance

Final metrics on the held-out test set, with the default class (1) as the positive class:

| Metric | Value |
|---|---|
| Accuracy | ~0.78 |
| Precision (default class) | ~0.50 |
| Recall (default class) | ~0.58 |
| F1-score (default class) | ~0.54 |
| ROC-AUC | 0.7772 |
| PR-AUC | 0.5572 |
| Classification threshold | 0.55 |

<!-- TODO: Confirm these values against the final evaluation cell in the notebook, and confirm that precision/recall/F1 are measured at the 0.55 threshold. -->

These numbers describe a model with real limitations. At this operating point, a recall of about 0.58 means roughly four in ten customers who actually default are not flagged, and a precision of about 0.50 means roughly half of the customers flagged as likely to default would have paid. Because most customers do not default, accuracy alone is not evidence of quality: a model could score well on it while identifying few defaulters. ROC-AUC and PR-AUC are more informative about ranking quality on imbalanced data, and even they indicate moderate rather than strong separation.

## Model interpretability

SHAP (SHapley Additive exPlanations) was used to explain the tuned model in two ways:

- **Global feature importance.** Aggregating SHAP values across the test set shows which features contribute most to the model's predictions overall.
- **Individual prediction explanations.** For a single customer, SHAP values show how each feature pushed that customer's predicted probability up or down relative to the model's baseline output.

<!-- TODO: Add 2-4 findings that are directly supported by your saved SHAP analysis (e.g. which features rank highest globally and the direction of their effect). Do not add findings you have not confirmed in the notebook. -->
<!-- TODO: Optionally embed the SHAP summary plot, e.g. save it under docs/images/ and reference it here. -->

SHAP describes what the model relies on; it does not establish that a feature causes default.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn (pipelines, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost, joblib |
| Explainability | SHAP |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Requests |
| Testing | pytest, HTTPX (FastAPI test client), Streamlit `AppTest` |
| Containerization | Docker, Docker Compose |

<!-- TODO: Check this table against requirements.txt (e.g. add matplotlib/seaborn if used in the notebooks). -->

## Repository structure

```text
credit-default-prediction/
├── .streamlit/
│   └── config.toml          # Streamlit theme
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app and endpoints
│   └── schemas.py           # Pydantic request/response models
├── app/
│   ├── api_client.py        # HTTP client, payload building, error handling
│   └── streamlit_app.py     # Streamlit interface
├── data/
│   ├── raw/                 # Original dataset
│   └── processed/           # Cleaned data
├── experiments/             # Experiment outputs
├── models/
│   └── final_xgboost_pipeline.joblib   # Saved preprocessing + XGBoost pipeline
├── notebooks/               # Four Jupyter notebooks (EDA through interpretation)
├── src/
│   ├── __init__.py
│   └── predict.py           # Reusable prediction module (predict_default)
├── tests/
│   ├── test_api.py          # Backend tests
│   └── test_frontend.py     # API client and Streamlit app tests
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
└── README.md
```

<!-- TODO: Replace this tree with your real one (PowerShell: `tree /F /A`), including the notebook file names and anything excluded by .gitignore (data, model artifact). -->

## Installation and local execution

Prerequisites: Python and Git. The commands below are for Windows PowerShell.

```powershell
git clone <YOUR_REPOSITORY_URL>
cd credit-default-prediction

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.

The saved model is a joblib artifact, so it should be loaded with the scikit-learn and XGBoost versions it was trained with; `requirements.txt` is the reference for those versions.

**Terminal 1: start the FastAPI backend** (from the project root):

```powershell
uvicorn api.main:app --reload
```

The API is available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

**Terminal 2: start the Streamlit frontend** (from the project root, in a new terminal):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`. The frontend reads the backend address from the `API_BASE_URL` environment variable and defaults to `http://127.0.0.1:8000`. To point it elsewhere:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:9000"
streamlit run app/streamlit_app.py
```

Run both commands from the project root so that `src` is importable and `.streamlit/config.toml` is picked up.

## Docker deployment

The repository includes a `Dockerfile` and a `docker-compose.yml` to run the API and the Streamlit interface together. Docker Desktop (or Docker Engine with the Compose plugin) is required.

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f
docker compose down
```

| Service | URL |
|---|---|
| Streamlit interface | http://localhost:8501 |
| FastAPI Swagger documentation | http://localhost:8000/docs |
| API health endpoint | http://localhost:8000/health |

<!-- TODO: Verify these commands and ports against docker-compose.yml. -->
<!-- TODO: Confirm the Streamlit container reaches the API through the API_BASE_URL environment variable (e.g. API_BASE_URL=http://<api-service-name>:8000 in docker-compose.yml). Without it, the frontend falls back to http://127.0.0.1:8000, which points to the Streamlit container itself. -->
<!-- TODO: Note whether the model file is copied into the image or mounted as a volume. -->

## API documentation

The backend exposes four endpoints. Interactive documentation is generated at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Welcome message and link to the documentation |
| `GET` | `/health` | Health check; `200` when the model is loaded, `503` otherwise |
| `POST` | `/predict` | Predict default probability for one customer |
| `POST` | `/predict/batch` | Predict for 1 to 1000 customers in one request |

All predictions are computed by `src.predict.predict_default`; the API does not duplicate any prediction logic.

### Request

`POST /predict` takes a JSON object with exactly these 23 fields. Missing or unknown fields are rejected.

| Field(s) | Type | Constraint |
|---|---|---|
| `credit_limit` | number | greater than 0, finite |
| `gender` | integer | 1 to 2 |
| `education` | integer | 0 to 6 |
| `marital_status` | integer | 1 to 3 |
| `age` | integer | greater than 0 |
| `repayment_status_sep`, `_aug`, `_jul`, `_jun`, `_may`, `_apr` | integer | -2 to 8 |
| `bill_amount_sep`, `_aug`, `_jul`, `_jun`, `_may`, `_apr` | number | any finite value (negatives allowed) |
| `payment_amount_sep`, `_aug`, `_jul`, `_jun`, `_may`, `_apr` | number | any finite value |

Categorical and status fields must be JSON integers; values such as `1.5` or `"1"` are rejected. `NaN` and infinite values are rejected.

```json
{
  "credit_limit": 20000,
  "gender": 2,
  "education": 2,
  "marital_status": 1,
  "age": 24,
  "repayment_status_sep": 2,
  "repayment_status_aug": 2,
  "repayment_status_jul": -1,
  "repayment_status_jun": -1,
  "repayment_status_may": -2,
  "repayment_status_apr": -2,
  "bill_amount_sep": 3913,
  "bill_amount_aug": 3102,
  "bill_amount_jul": 689,
  "bill_amount_jun": 0,
  "bill_amount_may": 0,
  "bill_amount_apr": 0,
  "payment_amount_sep": 0,
  "payment_amount_aug": 689,
  "payment_amount_jul": 0,
  "payment_amount_jun": 0,
  "payment_amount_may": 0,
  "payment_amount_apr": 0
}
```

### Response

The response has the following structure. The values below are illustrative; the actual numbers depend on the model and the input.

```json
{
  "default_probability": 0.3468803763,
  "prediction": 0,
  "result": "Unlikely to default",
  "threshold": 0.55
}
```

| Field | Description |
|---|---|
| `default_probability` | Predicted probability of default, at full precision |
| `prediction` | `1` if the probability is at or above the threshold, otherwise `0` |
| `result` | `"Likely to default"` or `"Unlikely to default"` |
| `threshold` | Decision threshold applied (0.55) |

<!-- TODO: Optionally replace the illustrative response with the real output for the request above (run it in Swagger UI at /docs). -->

### Batch requests

`POST /predict/batch` takes `{"customers": [ ... ]}` with 1 to 1000 customer objects in the format above, and returns the predictions in the same order:

```json
{
  "count": 2,
  "predictions": [
    { "default_probability": 0.35, "prediction": 0, "result": "Unlikely to default", "threshold": 0.55 },
    { "default_probability": 0.71, "prediction": 1, "result": "Likely to default", "threshold": 0.55 }
  ]
}
```

The values in this example are illustrative.

### Status codes and errors

| Status | Meaning |
|---|---|
| `200` | Success |
| `422` | Validation error; the body lists each invalid field, for example `{"detail": [{"loc": ["body", "gender"], "msg": "...", "type": "..."}]}` |
| `500` | Prediction failed; a generic message is returned and details are logged server-side only |
| `503` | The model could not be loaded at startup |

Internal stack traces and file paths are never returned to clients.

## Testing

Run the full test suite from the project root:

```powershell
pytest -q
```

The tests cover:

- **API (`tests/test_api.py`):** response structure, validation of every constrained field (ranges, missing and unknown fields, `NaN`/infinity, wrong types), batch predictions, `503` behaviour when the model is unavailable, and that internal errors are not exposed. The predictor is replaced with a fake, so these tests do not need the model file.
- **Frontend (`tests/test_frontend.py`):** payload construction against the backend schema, client-side validation, HTTP error handling, and headless runs of the Streamlit app (prediction flow, backend-down message, form reset).
- **Integration:** one test sends the example customer through the real model and checks the response shape and threshold. It runs only if `models/final_xgboost_pipeline.joblib` exists and is skipped otherwise.

<!-- TODO: Run `pytest -q` and add the actual result line (e.g. "N passed") here. Add any additional test files you have (e.g. tests for src/predict.py) to the list above. -->

## Limitations and responsible use

- This is an educational and portfolio project. It is not a validated credit-risk assessment system.
- It must not be used for real lending, credit approval, or other financial decisions.
- The model is trained on historical data from one market and period (Taiwan, 2005). That data can contain biases and may not reflect other populations or current conditions. No fairness or bias evaluation has been performed.
- Predictions are probabilistic and can be wrong. The model misses a substantial share of actual defaulters and flags many customers who would have paid (see [Model performance](#model-performance)).
- The 0.55 threshold is an experimental operating point chosen during this project, not a universal business threshold. The right threshold depends on the relative costs of missed defaults and false alarms.
- The default probability is not calibrated against real-world default rates.

## Future improvements

These are ideas, not implemented features:

- External model monitoring and prediction logging
- Data drift detection on incoming features
- Model versioning and a model registry
- CI/CD automation for tests, image builds, and deployment
- Fairness and bias evaluation across demographic groups
- Probability calibration and a fuller threshold analysis based on error costs
- Cloud deployment

## Author

**<Haseeb-Tariq>**

- GitHub: <https://github.com/haseeb-ml-engineer>
- LinkedIn: <https://www.linkedin.com/in/haseeb-tariq-0x>

## Acknowledgements

- Dataset: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licensed under CC BY 4.0.
- Introductory paper associated with the dataset: Yeh, I. C., and Lien, C. H. (2009), published in *Expert Systems with Applications*.