
# Fraud Detection & Risk Intelligence System

An end-to-end machine learning and AI-powered fraud detection platform designed to identify suspicious financial transactions, calculate risk scores, explain model decisions, and support fraud investigation.

This project demonstrates an end-to-end ML engineering workflow, including data processing, model training, anomaly detection, risk scoring, model explainability, API development, MLOps, and agent-based investigation.

---

## Project Overview

Traditional fraud detection systems often rely on fixed rules and manually configured thresholds. These approaches can struggle to identify evolving fraud patterns.

This project combines supervised machine learning, unsupervised anomaly detection, risk calibration, and AI-assisted investigation to create a more comprehensive fraud intelligence platform.

### Key capabilities

- Transaction-level fraud probability prediction.
- Supervised fraud classification using Random Forest and XGBoost.
- Unsupervised anomaly detection using Isolation Forest.
- Autoencoder-based anomaly detection (optional PyTorch dependency).
- Risk score fusion and calibration.
- Low, Medium, High, and Critical risk categorization.
- Real-time transaction scoring through FastAPI.
- Online transaction feature management using Redis or an in-memory store.
- PostgreSQL-backed transaction persistence.
- Explainability using SHAP and built-in explanation methods.
- AI-assisted fraud investigation with guardrails and policy retrieval.
- Model registration, versioning, promotion, and rollback.
- Data drift and prediction drift monitoring.
- Retraining evaluation and champion-versus-challenger comparison.
- Docker-based API deployment.
- GitHub Actions continuous integration.

---

## Architecture

```text
                 Transaction Data
                        |
                        v
                Data Processing
                        |
                        v
               Feature Engineering
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
     Random Forest   XGBoost    Isolation Forest
          |             |             |
          +-------------+-------------+
                        |
                        v
                 Risk Score Fusion
                        |
                        v
                 Risk Calibration
                        |
                        v
                Risk Categorization
                        |
             +----------+----------+
             |                     |
             v                     v
        FastAPI Service       Explainability
             |                     |
             v                     v
      PostgreSQL / Redis      SHAP / Built-in
             |
             v
       Fraud Investigation
             |
             v
       AI Agent Workflow
             |
             v
       Investigation Result

       MLOps:
       Model Registry | Drift Monitoring
       Retraining Evaluation | Audit Trail
```

---

## Technology Stack

| Category          | Technologies                                   |
| ----------------- | ---------------------------------------------- |
| Programming       | Python                                         |
| Data Processing   | NumPy, Pandas                                  |
| Machine Learning  | Scikit-learn, XGBoost                          |
| Deep Learning     | PyTorch (optional)                             |
| Anomaly Detection | Isolation Forest, Autoencoder                  |
| Explainable AI    | SHAP, built-in explanations                    |
| API Development   | FastAPI, Uvicorn                               |
| Database          | PostgreSQL, SQLite                             |
| Feature Store     | Redis, in-memory implementation                |
| AI Agents         | Agent workflow, guardrails, policy retrieval   |
| MLOps             | MLflow (optional), custom model registry       |
| Drift Monitoring  | Built-in drift detection, Evidently (optional) |
| Deployment        | Docker, Docker Compose                         |
| Testing           | Pytest                                         |
| CI/CD             | GitHub Actions                                 |

---

## Project Structure

```text
Fraud-Detection-Risk-Intelligence-System/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docker/
│   ├── Dockerfile
│   └── pins.txt
│
├── docs/
│   └── policies/
│       └── fraud_investigation_policy.md
│
├── models/
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   ├── phase8_explainability_upi.md
│   ├── phase9_mlops_upi.md
│   └── model evaluation reports and CSV files
│
├── src/
│   ├── agents/
│   ├── common/
│   ├── data/
│   ├── explain/
│   ├── features/
│   ├── mlops/
│   ├── models/
│   ├── risk/
│   ├── serving/
│   └── __init__.py
│
├── tests/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .dockerignore
├── .env.example
├── .gitignore
├── docker-compose.yml
├── requirements-phase2.txt
├── requirements-serving.txt
├── requirements-mlops.txt
└── README.md
```

Generated datasets, trained model artifacts, environment files, and other local runtime data are intentionally excluded from Git.

---

## Getting Started

### 1. Prerequisites

Install the following:

- Python 3.11 or 3.12 recommended for the CI-tested environment.
- Git.
- Docker Desktop (for Docker deployment).
- PowerShell on Windows or a terminal on Linux/macOS.

### 2. Clone the repository

```bash
git clone https://github.com/sonupal0029/Fraud-Detection-Risk-Intelligence-System.git

cd Fraud-Detection-Risk-Intelligence-System
```

### 3. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv

source .venv/bin/activate
```

### 4. Install dependencies

Install the core machine learning dependencies:

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements-phase2.txt
```

Install API dependencies if you plan to run FastAPI locally:

```bash
python -m pip install -r requirements-serving.txt
```

Optional MLOps integrations:

```bash
python -m pip install -r requirements-mlops.txt
```

The optional MLOps requirements include MLflow, Evidently, and SHAP.

PyTorch is optional. Install a compatible CPU or GPU build separately if you want to run the Autoencoder component.

### 5. Generate the dataset

```bash
python -m src.data.build_dataset
```

The project includes a synthetic data workflow.

Dataset files and generated model artifacts are intentionally excluded from Git. Generate the required local data before running training or the API.

If you use an external credit-card dataset, obtain it from an authorized source and place it at the path configured for that dataset. Do not commit private or licensed datasets.

### 6. Train a model

For the UPI dataset:

```bash
python -m src.models.train --dataset upi
```

Follow the project's configuration and command-line options when selecting other datasets or training components.

### 7. Run the API locally

After generating the required dataset and model artifacts, activate your virtual environment and run:

```bash
uvicorn --factory src.serving.app:create_app --reload
```

The API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

By default, local development uses SQLite and an in-memory feature store unless environment variables configure other services.

---

## Docker Deployment

Docker Compose starts the API, PostgreSQL, and Redis services.

### 1. Prepare local data and model artifacts

Complete dataset generation and model training first.

The Compose configuration mounts local `data` and `models` directories into the API container. These artifacts are excluded from Git, so a fresh clone must generate or obtain them locally.

### 2. Configure environment variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace the development placeholder values with suitable local secrets.

Never commit `.env` to GitHub.

### 3. Start the services

```bash
docker compose up --build
```

API endpoint:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

The Docker image installs the pinned ML runtime dependencies from `docker/pins.txt` together with `requirements-serving.txt`. Optional MLOps integrations are not required by the API image.

To stop the services:

```bash
docker compose down
```

This preserves the named PostgreSQL and Redis volumes. Avoid `docker compose down -v` unless you intentionally want to delete their stored data.

---

## API Capabilities

The FastAPI service provides transaction scoring and fraud investigation functionality.

The service includes:

- Transaction risk prediction.
- Transaction lookup.
- Risk categorization.
- Investigation workflow integration.
- API-key authentication when configured.
- Online feature management.
- Persistent transaction storage.

Explore the available routes through the interactive Swagger documentation:

```text
http://localhost:8000/docs
```

---

## Explainable AI

The explainability module helps understand why a supervised model assigns a particular fraud probability.

It includes:

- Local explanations for individual transactions.
- Global feature importance analysis.
- SHAP-based explanations when the optional dependency is available.
- Built-in explanation support.
- Explanation reports and visualizations.

The explanation reports distinguish the supervised model's raw fraud probability from the final calibrated risk score.

This distinction is important because the risk engine can combine multiple signals before producing the final risk assessment.

---

## Agent-Based Fraud Investigation

The investigation workflow provides AI-assisted analysis of suspicious transactions.

Its components include:

- Investigation pipeline.
- Agent workflow and coordination.
- Transaction analysis tools.
- Fraud investigation policies.
- Guardrails.
- Structured investigation outputs.

The agent-assisted investigation is designed to support human decision-making. It should not be treated as an autonomous replacement for a bank's fraud operations or compliance team.

---

## MLOps and Model Lifecycle

The MLOps component demonstrates a model lifecycle workflow.

### Model registry

- Register model versions.
- Store evaluation metrics.
- Track model artifact hashes.
- Promote a candidate model.
- Roll back to a previous production version.
- Maintain an audit trail.

### Drift monitoring

- Monitor feature distribution changes.
- Calculate Population Stability Index (PSI).
- Monitor prediction score distribution.
- Generate drift reports.

### Retraining evaluation

- Evaluate retraining decisions.
- Compare champion and challenger models.
- Evaluate precision, recall, PR-AUC, and business cost.
- Use bootstrap confidence intervals.
- Avoid automatic promotion when evidence does not justify it.

### Phase 9 evaluation

The Phase 9 report documents a simulated drift and retraining experiment.

The tested challenger was not promoted because the evaluation did not provide sufficient evidence of improvement under the configured business-cost criteria. The existing production champion was retained.

See:

```text
reports/phase9_mlops_upi.md
```

---

## Testing

Run the complete test suite from the project root:

```bash
python -m pytest -q
```

The tests cover:

- Data and feature processing.
- Model training and evaluation.
- Risk scoring and calibration.
- Online feature management.
- API and service behavior.
- Agent workflows.
- Explainability.
- Model registry lifecycle.

Some Autoencoder tests may be skipped when PyTorch is unavailable.

---

## Security Considerations

- Never commit API keys, database passwords, or `.env` files.
- Use `.env.example` only for placeholder configuration.
- Keep datasets and trained model artifacts out of source control unless their redistribution is explicitly permitted.
- Configure strong secrets before exposing services beyond localhost.
- Apply appropriate authentication, authorization, monitoring, and network controls before any real-world deployment.

The default Docker Compose credentials are for local development only.

---

## Limitations

This project is an engineering and portfolio demonstration, not a production-certified banking fraud detection system.

Important limitations:

- Synthetic datasets do not represent every real-world fraud pattern.
- Evaluation results depend on dataset quality and train/test design.
- Simulated drift does not establish performance under actual production distribution changes.
- Model explanations are diagnostic tools and do not prove causation.
- Agent-generated investigation narratives require human review.
- Production deployment would require additional security, reliability, governance, and operational validation.

---

## Future Improvements

- Integrate an authorized real-time transaction data source.
- Add streaming ingestion with Kafka.
- Introduce stronger online feature consistency guarantees.
- Improve model monitoring and alert management.
- Add role-based access control.
- Deploy the service to a cloud environment.
- Add production-grade observability and tracing.
- Expand automated integration and deployment testing.

---

## Author

**Pal Sonu Kamlesh**

Machine Learning | Data Science | Generative AI | Agentic AI

This project was developed as an end-to-end portfolio project to demonstrate practical Machine Learning Engineering, MLOps, API development, explainability, and AI-assisted investigation skills.

---

## License

Add an appropriate license before permitting reuse or redistribution of this project. Until a license is included, do not assume that the repository is open for unrestricted reuse.
