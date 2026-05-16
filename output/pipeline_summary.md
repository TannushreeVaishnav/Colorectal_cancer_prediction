# 🚀 Colorectal Cancer Prediction - Pipeline & Performance Summary

This report summarizes the results of the end-to-end MLOps pipeline execution, including model performance metrics and orchestration details.

## 📊 Model Performance (MLflow / DAGSHub)
The model was trained using a **Gradient Boosting Classifier** with class balancing. Below are the key metrics from the latest run (`stylish-sponge-35`):

| Metric | Value |
| :--- | :--- |
| **Accuracy** | 0.4979 |
| **F1 Score** | 0.5348 |
| **Precision** | 0.6016 |
| **Recall** | 0.4813 |
| **ROC AUC** | 0.4999 |

### 🔍 Feature Importance
The top features influencing the survival prediction are:
1.  **Healthcare Costs**: 63.69%
2.  **Tumor Size (mm)**: 18.81%
3.  **Mortality Rate per 100K**: 11.05%
4.  **Diabetes**: 4.29%

---

## 🏗️ Orchestration (Kubeflow Pipelines)
The pipeline was successfully executed on **Minikube** with the following stages:
1.  **Data Processing**: Handled missing values and feature scaling.
2.  **Model Training**: Executed model training with MLflow logging.

**Run Details:**
- **Pipeline Name**: CCP Pipeline 1
- **Status**: Completed Successfully ✅
- **Duration**: 1 minute 15 seconds

---

## 💻 Application Interface
The Flask application provides a real-time interface for survival prediction.

### Sample Predictions:
- **Positive Case**: Patient with high healthcare costs and smaller tumor size showed a 51.4% survival probability.
- **Negative Case**: Patient with specific radiotherapy treatment and diabetes showed a 51.3% non-survival probability.

---
*Report generated on 2026-05-16*
