import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from logger import get_logger
from custom_exception import CustomException
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, roc_auc_score

import mlflow
import mlflow.sklearn


# Use absolute path to ensure the UI and Script sync perfectly on Windows
MLFLOW_DB_PATH = os.path.abspath("mlflow.db").replace("\\", "/")
db_path = f"sqlite:///{MLFLOW_DB_PATH}"
mlflow.set_tracking_uri(db_path)
mlflow.set_experiment("Colorectal_Cancer_Prediction")



logger = get_logger(__name__)

class ModelTraining:
    def __init__(self, processed_data_path="artifacts/processed"):
        self.processed_data_path = processed_data_path
        self.model_dir = "artifacts/model"
        os.makedirs(self.model_dir, exist_ok=True)
        logger.info(f"Model Training initialized with processed data path: {self.processed_data_path} and model output path: {self.model_dir}")

    def load_data(self):
        try:
            self.X_train = joblib.load(os.path.join(self.processed_data_path, "X_train.pkl"))
            self.X_test = joblib.load(os.path.join(self.processed_data_path, "X_test.pkl"))
            self.y_train = joblib.load(os.path.join(self.processed_data_path, "y_train.pkl"))
            self.y_test = joblib.load(os.path.join(self.processed_data_path, "y_test.pkl"))
            logger.info("Processed data loaded successfully for model training")
        except Exception as e:
            logger.error(f"Error loading processed data: {e}")
            raise CustomException(f"Error loading processed data: {e}", sys)

    def train_model(self):
        try:
            self.model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
            self.model.fit(self.X_train, self.y_train)
            joblib.dump(self.model, os.path.join(self.model_dir, "gradient_boosting_model.pkl"))
            logger.info("Model training completed successfully")
            mlflow.log_param("n_estimators", 100)
            mlflow.log_param("learning_rate", 0.1)
            mlflow.sklearn.log_model(self.model, "model")
        except Exception as e:
            logger.error(f"Error during model training: {e}")
            raise CustomException(f"Error during model training: {e}", sys)

    def evaluate_model(self):
        try:
            self.y_pred = self.model.predict(self.X_test)
            self.y_proba = self.model.predict_proba(self.X_test)[:, 1] if len(np.unique(self.y_test)) == 2 else None
            precision = precision_score(self.y_test, self.y_pred, pos_label="Yes")
            recall = recall_score(self.y_test, self.y_pred, pos_label="Yes")
            f1 = f1_score(self.y_test, self.y_pred, pos_label="Yes")
            accuracy = accuracy_score(self.y_test, self.y_pred)

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)

            logger.info(f'Model Accuracy: {accuracy:.2f}')
            logger.info(f'Model Precision: {precision:.2f}')
            logger.info(f'Model Recall: {recall:.2f}')
            logger.info(f'Model F1 Score: {f1:.2f}')
            if self.y_proba is not None:
                roc_auc = roc_auc_score(self.y_test, self.y_proba)
                logger.info(f'ROC AUC Score: {roc_auc:.2f}')
                mlflow.log_metric("roc_auc", roc_auc)
        except Exception as e:
            logger.error(f"Error during model evaluation: {e}")
            raise CustomException(f"Error during model evaluation: {e}", sys)

    def run(self):
        try:
            self.load_data()
            self.train_model()
            self.evaluate_model()
            logger.info("Model training and evaluation process completed successfully")
        except Exception as e:
            logger.error(f"Error in model training pipeline: {e}")
            raise CustomException(f"Error in model training pipeline: {e}", sys)

if __name__ == "__main__":
    with mlflow.start_run():
        trainer = ModelTraining()
        trainer.run()