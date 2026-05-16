import os
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from logger import get_logger
from custom_exception import CustomException
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2

logger=get_logger(__name__)

class DataProcessing:

    def __init__(self, input_path,output_path):
        self.input_path=input_path
        self.output_path=output_path
        self.label_encoder={}
        self.scaler=StandardScaler()
        self.df=None
        self.X=None
        self.y=None
        self.selected_features=[]

        os.makedirs(self.output_path, exist_ok=True)
        logger.info(f"DataProcessing initialized with input path: {self.input_path} and output path: {self.output_path}")
       
       

    def load_data(self):
        try:
            self.df = pd.read_csv(self.input_path)
            logger.info(f"Data loaded successfully from {self.input_path}")
           
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise CustomException(f"Error loading data: {e}", sys)

    def preprocess_data(self):
        try:
            self.df=self.df.drop(columns=['Patient_ID'])
            self.X=self.df.drop(columns=['Survival_Prediction'])
            self.y=self.df['Survival_Prediction']

            categorical_cols=self.X.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                le=LabelEncoder()
                self.X[col]=le.fit_transform(self.X[col])
                self.label_encoder[col]=le
            logger.info("Basic Processing Done")
            
        except Exception as e:
            logger.error(f"Error preprocessing data: {e}")
            raise CustomException(f"Error preprocessing data: {e}", sys)

    def feature_selection(self):
        try:
            X_train,_,y_train,_=train_test_split(self.X,self.y,test_size=0.2,random_state=42)

            X_cat=X_train.select_dtypes(include=['int64','float64'])
            chi2_selector=SelectKBest(chi2, k='all')
            chi2_selector.fit(X_cat,y_train)
            chi2_scores=pd.DataFrame({
                'Feature':X_cat.columns,
                'Chi2_Score':chi2_selector.scores_
            }).sort_values(by='Chi2_Score',ascending=False)
            top_features=chi2_scores['Feature'].head(5).tolist()
            self.selected_features=top_features
            logger.info("Selected features based on chi2 scores are : "+str(self.selected_features))
            self.X=self.X[self.selected_features]
            logger.info("Feature Selection Done")
        except Exception as e:
            logger.error(f"Error in feature selection: {e}")
            raise CustomException(f"Error in feature selection: {e}", sys)
        
    def split_and_save_data(self):
        try:
            X_train,X_test,y_train,y_test=train_test_split(self.X,self.y,test_size=0.2,random_state=42,stratify=self.y )
            X_train=self.scaler.fit_transform(X_train)
            X_test=self.scaler.transform(X_test)
            logger.info("Data split into train and test sets and scaled successfully")
            return X_train,X_test,y_train,y_test
        except Exception as e:
            logger.error(f"Error splitting and saving data: {e}")
            raise CustomException(f"Error splitting and saving data: {e}", sys)
    
    def save_data_and_scaler(self,X_train,X_test,y_train,y_test):
        try:
            joblib.dump(X_train, os.path.join(self.output_path,'X_train.pkl'))
            joblib.dump(X_test, os.path.join(self.output_path,'X_test.pkl'))
            joblib.dump(y_train, os.path.join(self.output_path,'y_train.pkl'))
            joblib.dump(y_test, os.path.join(self.output_path,'y_test.pkl'))
            joblib.dump(self.scaler, os.path.join(self.output_path,'scaler.pkl'))
            joblib.dump(self.selected_features, os.path.join(self.output_path, 'feature_names.pkl'))  # <-- added
            logger.info(f"Feature names saved: {self.selected_features}")
            logger.info("Data saved successfully in output path")
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            raise CustomException(f"Error saving data: {e}", sys)
    
    def run(self):
        self.load_data()
        self.preprocess_data()
        self.feature_selection()
        X_train,X_test,y_train,y_test=self.split_and_save_data()
        self.save_data_and_scaler(X_train,X_test,y_train,y_test)

        logger.info("Data processing completed successfully")

if __name__=="__main__":
    input_path = os.path.join("artifacts", "raw", "colorectal_cancer_dataset.csv")
    output_path = os.path.join("artifacts", "processed")
    data_processor = DataProcessing(input_path, output_path)
    data_processor.run()



