# Event-Driven MLOps: Continuous Training with Champion/Challenger

## 1. Project Overview

This project implements an event-driven MLOps pipeline for continuous data validation, drift detection, model retraining, and model version management.

The objective is to maintain a reliable machine learning model by comparing a newly trained candidate (Challenger) with the currently deployed reference model (Champion).

The project uses the NYC Yellow Taxi dataset to predict taxi fares based on trip characteristics.

## 2. Architecture

The pipeline is orchestrated with Apache Airflow and integrates data versioning, data quality validation, drift detection, experiment tracking, and model evaluation.

### Pipeline workflow

1. **Data arrival:** Airflow waits for a new monthly Yellow Taxi Parquet file in the incoming directory.
2. **Data ingestion:** The file is moved to the raw data directory.
3. **Data versioning:** DVC retrieves versioned project data.
4. **Preprocessing:** Invalid trips are removed and trip duration is calculated.
5. **Data validation:** Great Expectations checks data quality.
6. **Feature engineering:** Features are prepared for model training and evaluation.
7. **Drift detection:** Evidently compares the new data with the January 2026 reference dataset.
8. **Conditional retraining:** If significant drift is detected, a Challenger model is trained.
9. **Shadow prediction:** The candidate model generates predictions in a simulation.
10. **Champion/Challenger evaluation:** The candidate is evaluated against the current Champion.
11. **Model registration:** MLflow updates the Champion alias only if the candidate satisfies the evaluation criteria.

If no significant drift is detected, the current Champion is retained.

## 3. Technologies

- **Python:** Main development language.
- **Apache Airflow 3.3.1:** Workflow orchestration.
- **Docker Compose:** Local containerized Airflow environment.
- **DVC:** Dataset versioning and remote storage.
- **Pandas and PyArrow:** Data processing.
- **Great Expectations:** Data quality validation.
- **Evidently:** Data drift detection.
- **Scikit-learn:** Machine learning models.
- **MLflow:** Experiment tracking and model registry.
- **Git and GitHub:** Source code versioning.
- **GitHub Actions:** Continuous integration.
- **Pytest:** Automated unit testing.

## 4. Repository Structure

```text
event-driven-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── airflow/
│   ├── dags/
│   │   └── event_driven_mlops.py
│   ├── config/
│   ├── plugins/
│   ├── Dockerfile
│   └── docker-compose.yaml
│
├── api/
├── data/
│   ├── incoming/
│   ├── raw/
│   └── processed/
│
├── reports/
│   ├── data_drift_report.html
│   ├── model_comparison.json
│   └── audit/
│
├── src/
├── tests/
│   └── test_preprocessing.py
│
├── preprocess_data.py
├── validate_data.py
├── prepare_features.py
├── detect_drift.py
├── train_challenger.py
├── shadow_predict.py
├── compare_models.py
├── evaluate_champion.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## 5. Installation and Configuration

### Prerequisites

- Python 3.11
- Docker Desktop
- Docker Compose
- Git

### Clone the repository

```bash
git clone https://github.com/Zoubaida123/event-driven-mlops.git
cd event-driven-mlops
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure DVC

The project uses a Google Drive remote for versioned data.

Configure the required Google Drive authentication before running:

```bash
dvc pull
```

### Configure Airflow

Airflow is configured using Docker Compose in the `airflow/` directory.

Start the services:

```powershell
cd airflow
docker compose up -d --build
```

Initialize Airflow if it has not already been initialized:

```powershell
docker compose up airflow-init
```

Access the Airflow interface:

```text
http://localhost:8082
```

The default administrator credentials in the Compose configuration are `airflow` / `airflow`, unless overridden by environment variables.

## 6. Running the Pipeline

The DAG is named:

```text
event_driven_mlops
```

It can be triggered manually from the Airflow interface.

The Python sensor waits for a monthly Parquet file matching this naming convention:

```text
yellow_tripdata_YYYY-MM.parquet
```

Place a valid new dataset in:

```text
data/incoming/
```

The pipeline then performs ingestion, preprocessing, validation, feature engineering, and drift detection.

If drift is detected, the Challenger training, shadow prediction, and model comparison tasks are executed.

If no drift is detected, the current Champion is retained.

**Note:** The DAG currently uses `schedule=None`, so it is not automatically scheduled. GitHub Actions does not currently trigger the Airflow DAG.

## 7. Champion/Challenger Strategy

The project uses a model registry named:

```text
NYC-Taxi-Fare-Predictor
```

The current Champion is identified through the MLflow `champion` alias.

A newly trained model is registered as a candidate and evaluated on a frozen recent-data test slice.

The evaluation uses three metrics:

- Mean Absolute Error (MAE): lower is better.
- Root Mean Squared Error (RMSE): lower is better.
- R² score: higher is better.

The candidate is promoted only when it improves all three metrics.

If the candidate does not satisfy the evaluation criteria, the current Champion remains unchanged.

## 8. Experimental Results

The project evaluated multiple model versions.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest v1 | 4.2470 | 9.0828 | 0.7452 |
| Extra Trees v2 | 4.2317 | 9.0444 | 0.7474 |

Extra Trees v2 became the current Champion.

A later candidate, v3, was trained using January and February data.

On the frozen evaluation slice:

| Metric | Champion v2 | Challenger v3 |
|---|---:|---:|
| MAE | 3.3135 | 3.4631 |
| RMSE | 7.0937 | 6.8757 |
| R² | 0.8290 | 0.8393 |

Although v3 improved RMSE and R², its MAE was worse. Therefore, it was rejected and Champion v2 was retained.

This illustrates why model promotion should consider multiple evaluation metrics rather than a single score.

## 9. Data Drift and Quality

The project compares monthly datasets against January 2026 as the reference period.

The drift detection process uses Evidently and evaluates the project's model features.

The January-versus-February comparison detected no drift among the eight evaluated features under the configured threshold.

Great Expectations is used to validate incoming processed data before feature engineering and model training.

## 10. Continuous Integration and Testing

GitHub Actions runs the CI workflow on pushes and pull requests targeting the `main` branch when relevant Python, Airflow DAG, or requirements files change.

The workflow performs:

- Python syntax compilation.
- Automated unit tests with Pytest.
- Critical lint checks with Flake8.

The preprocessing tests cover:

- Data cleaning rules and valid boundaries.
- Missing values.
- Invalid date handling.
- Preservation of the original DataFrame.

Current local test result:

```text
4 passed
```

## 11. Auditability

The model comparison process generates:

- A JSON model comparison report.
- A timestamped audit report.
- The Git commit associated with the evaluation.
- Champion and Challenger versions.
- Evaluation metrics and promotion decision.

These artifacts help track model evolution and explain why a candidate was accepted or rejected.

## 12. Current Limitations and Future Improvements

- Airflow execution is currently triggered manually rather than automatically by GitHub Actions.
- Shadow prediction is simulated and is not connected to live production traffic.
- The pipeline has not yet been validated through a complete end-to-end execution with a new production-like dataset.
- The drift reference period is currently fixed to January 2026.
- The current CI workflow focuses on syntax, unit tests, and critical lint checks; integration tests could be added.

Future improvements include:

- Automating the connection between GitHub Actions and Airflow through a secure deployment environment.
- Implementing a real shadow deployment with prediction logging.
- Adding integration and end-to-end tests.
- Making the reference dataset configurable.
- Deploying the selected Champion through a model-serving API.

## 13. Conclusion

This project demonstrates an MLOps workflow that combines data quality validation, drift monitoring, conditional retraining, experiment tracking, and controlled model promotion.

The Champion/Challenger strategy ensures that a new model is not promoted simply because it has been trained: it must demonstrate better performance according to predefined evaluation criteria.

The result is a reproducible and auditable foundation for continuous machine learning model management.