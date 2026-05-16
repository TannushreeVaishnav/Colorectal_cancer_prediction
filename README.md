# 🚀 End-to-End MLOps: Colorectal Cancer Pipeline on Minikube & Kubeflow

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Kubeflow](https://img.shields.io/badge/Kubeflow-Pipelines-orange?logo=kubeflow&logoColor=white)](https://www.kubeflow.org/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Minikube-blue?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-green?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-blue?logo=docker&logoColor=white)](https://www.docker.com/)
[![Flask](https://img.shields.io/badge/Flask-Serving-lightgrey?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

An end-to-end production-grade MLOps project that automates the lifecycle of a **Colorectal Cancer Survival Prediction** model using **Kubeflow Pipelines**, **Minikube**, and **DAGSHub (MLflow)**.

---

## Project Overview
Predicting the 5-year survival rate of colorectal cancer patients is critical for personalized treatment planning. This project implements a robust machine learning pipeline to:
1.  **Process raw medical data**: Handling missing values, encoding, and feature selection (Chi-Square).
2.  **Train a Predictive Model**: Gradient Boosting Classifier with class balancing.
3.  **Deploy for Inference**: A Flask web application for real-time survival prediction.

---

## MLOps Architecture

The project is built on a scalable cloud-native architecture using **Kubernetes** and **Kubeflow**.

```mermaid
graph TD
    A[Raw Data] --> B(Kubeflow Pipeline)
    subgraph K8S [Minikube Cluster]
        B --> C[Data Processing Task]
        C --> D[Model Training Task]
        D --> E[Artifacts Storage]
    end
    D --> F[DAGSHub / MLflow]
    E --> G[Flask App Serving]
    G --> H[User Interface]
```

### Key Components:
- **Orchestration**: **Kubeflow Pipelines (KFP)** manage the workflow DAG.
- **Environment**: **Minikube** provides a local Kubernetes cluster for container orchestration.
- **Storage**: **Persistent Volume Claims (PVC)** ensure data persistence across pipeline steps.
- **Security**: **Kubernetes Secrets** are used to manage sensitive credentials like DAGSHub tokens.
- **Experiment Tracking**: Integrated with **DAGSHub** for remote MLflow tracking, logging metrics (Accuracy, F1, ROC-AUC), and model artifacts.

---

## Tech Stack

| Category | Tools |
| :--- | :--- |
| **ML Frameworks** | Scikit-learn (Gradient Boosting), Pandas, NumPy |
| **MLOps & Orchestration** | Kubeflow Pipelines, Minikube, Kubernetes |
| **Tracking & Registry** | MLflow, DAGSHub |
| **Containerization** | Docker, Docker Hub |
| **Backend/Serving** | Flask, Gunicorn |
| **CI/CD & Storage** | GitHub, Kubernetes PVC |

---

## Project Structure

```text
├── artifacts/              # Model and processed data artifacts
├── kubeflow_pipeline/      # KFP pipeline definition (DSL)
│   └── mlops_pipeline.py   # Main pipeline script
├── src/                    # Modular source code
│   ├── data_processing.py  # Data cleaning & feature selection
│   ├── model_training.py   # Model training & MLflow logging
│   └── logger.py           # Custom logging utility
├── templates/              # Flask UI templates
├── application.py          # Flask Serving script
├── Dockerfile              # Container definition
├── pvc.yaml                # Kubernetes Persistent Volume Claim
└── requirements.txt        # Project dependencies
```

---

## How to Run

### 1. Prerequisites
- Docker Desktop
- Minikube installed and running
- Kubeflow Pipelines installed on Minikube

### 2. Setup Kubernetes Secrets
```bash
kubectl create secret generic dagshub-secret --from-literal=DAGSHUB_TOKEN=your_token_here
```

### 3. Deploy Persistent Volume
```bash
kubectl apply -f pvc.yaml
```

### 4. Compile and Run Pipeline
```bash
python kubeflow_pipeline/mlops_pipeline.py
# Upload the generated colorectal_cancer_pipeline.yaml to Kubeflow UI
```

---

## Model Performance
The model is optimized using **Gradient Boosting** with a focus on **Recall** to ensure survival chances are not overestimated for high-risk patients. All experiments are tracked in MLflow.

---

## 👨Author
**Tannushree Vaishnav**
*Aspiring MLOps Engineer*

---
