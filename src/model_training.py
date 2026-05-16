import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from logger import get_logger
from custom_exception import CustomException
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, roc_auc_score, classification_report
from dotenv import load_dotenv

import mlflow
import mlflow.sklearn
import dagshub

load_dotenv()

# ---- DagsHub Auth Fix for Kubeflow (no browser/OAuth in container) ----
dagshub_token = os.environ.get("DAGSHUB_TOKEN")
if dagshub_token:
    os.environ["MLFLOW_TRACKING_USERNAME"] = "vaishnavtannushree"
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    mlflow.set_tracking_uri(
        "https://dagshub.com/vaishnavtannushree/Colorectral-Cancer-Prediction.mlflow"
    )
else:
    dagshub.init(
        repo_owner="vaishnavtannushree",
        repo_name="Colorectral-Cancer-Prediction",
        mlflow=True
    )
# -----------------------------------------------------------------------

mlflow.set_experiment("Colorectal_Cancer_Prediction")

mlflow.set_experiment("Colorectal_Cancer_Prediction")
logger = get_logger(__name__)


class ModelTraining:
    def __init__(self, processed_data_path="artifacts/processed"):
        self.processed_data_path = processed_data_path
        self.model_dir = "artifacts/model"
        os.makedirs(self.model_dir, exist_ok=True)
        logger.info(f"Model Training initialized")

    def load_data(self):
        try:
            self.X_train = joblib.load(os.path.join(self.processed_data_path, "X_train.pkl"))
            self.X_test  = joblib.load(os.path.join(self.processed_data_path, "X_test.pkl"))
            self.y_train = joblib.load(os.path.join(self.processed_data_path, "y_train.pkl"))
            self.y_test  = joblib.load(os.path.join(self.processed_data_path, "y_test.pkl"))

            
            counts = pd.Series(self.y_train).value_counts()
            logger.info(f"Training class distribution:\n{counts}")
            print("\nTraining class distribution:")
            print(counts)
            print(f"\nImbalance ratio: {counts.max() / counts.min():.2f}x\n")

            logger.info("Processed data loaded successfully")
        except Exception as e:
            logger.error(f"Error loading processed data: {e}")
            raise CustomException(f"Error loading processed data: {e}", sys)

    def train_model(self):
        try:
            
            sample_weights = compute_sample_weight(class_weight="balanced", y=self.y_train)

            logger.info("Training GradientBoostingClassifier with balanced sample weights...")

            self.model = GradientBoostingClassifier(
                n_estimators=200,       
                learning_rate=0.05,     
                max_depth=4,            
                min_samples_leaf=20,    
                subsample=0.8,          
                random_state=42
            )

    
            self.model.fit(self.X_train, self.y_train, sample_weight=sample_weights)

            joblib.dump(self.model, os.path.join(self.model_dir, "gradient_boosting_model.pkl"))
            logger.info("Model training completed with balanced weights")

            mlflow.log_param("n_estimators", 200)
            mlflow.log_param("learning_rate", 0.05)
            mlflow.log_param("max_depth", 4)
            mlflow.log_param("class_balancing", "sample_weight_balanced")
            mlflow.sklearn.log_model(self.model, "model")

        except Exception as e:
            logger.error(f"Error during model training: {e}")
            raise CustomException(f"Error during model training: {e}", sys)

    def log_feature_importance(self):
        try:
            feature_names_path = os.path.join(self.processed_data_path, "feature_names.pkl")
            if os.path.exists(feature_names_path):
                feature_names = joblib.load(feature_names_path)
            elif hasattr(self.X_train, "columns"):
                feature_names = list(self.X_train.columns)
            else:
                feature_names = [f"feature_{i}" for i in range(self.X_train.shape[1])]

            importances = self.model.feature_importances_
            feature_importance_df = pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            }).sort_values(by="importance", ascending=False)

            top5 = feature_importance_df.head(5)
            logger.info("Top 5 Important Features:")
            for rank, (_, row) in enumerate(top5.iterrows(), start=1):
                logger.info(f"  Rank {rank}: {row['feature']} -> {row['importance']:.4f}")

            for rank, (_, row) in enumerate(top5.iterrows(), start=1):
                mlflow.log_param(f"top{rank}_feature_name", row["feature"])
                mlflow.log_metric(f"top{rank}_feature_importance", round(row["importance"], 4))

            importance_path = os.path.join(self.model_dir, "feature_importance.csv")
            feature_importance_df.to_csv(importance_path, index=False)
            mlflow.log_artifact(importance_path)

        except Exception as e:
            logger.error(f"Error logging feature importance: {e}")
            raise CustomException(f"Error logging feature importance: {e}", sys)

    def evaluate_model(self):
        try:
            self.y_pred  = self.model.predict(self.X_test)
            self.y_proba = self.model.predict_proba(self.X_test)[:, 1]

            accuracy  = accuracy_score(self.y_test, self.y_pred)
            precision = precision_score(self.y_test, self.y_pred, pos_label="Yes")
            recall    = recall_score(self.y_test, self.y_pred, pos_label="Yes")
            f1        = f1_score(self.y_test, self.y_pred, pos_label="Yes")
            roc_auc   = roc_auc_score(
                (pd.Series(self.y_test) == "Yes").astype(int), self.y_proba
            )

            mlflow.log_metric("accuracy",  accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall",    recall)
            mlflow.log_metric("f1_score",  f1)
            mlflow.log_metric("roc_auc",   roc_auc)

            logger.info(f"Accuracy : {accuracy:.4f}")
            logger.info(f"Precision: {precision:.4f}")
            logger.info(f"Recall   : {recall:.4f}")
            logger.info(f"F1 Score : {f1:.4f}")
            logger.info(f"ROC AUC  : {roc_auc:.4f}")

            report = classification_report(self.y_test, self.y_pred)
            logger.info(f"\nClassification Report:\n{report}")
            print("\nClassification Report:")
            print(report)

    
            pred_counts = pd.Series(self.y_pred).value_counts()
            logger.info(f"Prediction distribution on test set:\n{pred_counts}")
            print("\nPrediction distribution on test set:")
            print(pred_counts)

        except Exception as e:
            logger.error(f"Error during model evaluation: {e}")
            raise CustomException(f"Error during model evaluation: {e}", sys)

    def run(self):
        try:
            self.load_data()
            self.train_model()
            self.log_feature_importance()
            self.evaluate_model()
            logger.info("Model training and evaluation completed successfully")
        except Exception as e:
            logger.error(f"Error in model training pipeline: {e}")
            raise CustomException(f"Error in model training pipeline: {e}", sys)


if __name__ == "__main__":
    with mlflow.start_run():
        trainer = ModelTraining()
        trainer.run()