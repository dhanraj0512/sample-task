import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

class AnomalyDetector:
    def __init__(self, contamination=0.01, drift_threshold=0.1, model_path="model.pkl"):
        self.contamination = contamination
        self.drift_threshold = drift_threshold
        self.model_path = model_path
        self.model = None
        self.preprocessor = None
        self.reference_distribution = None

    def _build_pipeline(self, categorical_features, numerical_features):
        numeric_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore')

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        self.model = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('classifier', IsolationForest(contamination=self.contamination, random_state=42, n_jobs=-1))
        ])

    def train(self, df, categorical_features, numerical_features):
        """
        Trains the Isolation Forest model on the provided dataframe.
        """
        print("Training Anomaly Detector...")
        self._build_pipeline(categorical_features, numerical_features)
        self.model.fit(df)
        
      
        scores = self.model.decision_function(df)
        self.reference_distribution = {
            "mean_score": scores.mean(),
            "std_score": scores.std()
        }
        
        self.save()
        print("Training complete.")

    def predict(self, df):
        """
        Returns a dictionary with 'is_anomaly' (bool) and 'anomaly_score' (float).
        Lower scores = more anomalous.
        """
        if self.model is None:
            self.load()
        
       
        preds = self.model.predict(df)
        scores = self.model.decision_function(df)
        
        results = []
        for pred, score in zip(preds, scores):
            results.append({
                "is_anomaly": bool(pred == -1),
                "anomaly_score": float(score),
                "raw_pred": int(pred)
            })
            
        return results

    def check_drift(self, recent_data_scores):
        """
        Simple drift check: if recent data's mean anomaly score deviates significantly 
        from training distribution.
        """
        if self.reference_distribution is None:
            return False
            
        current_mean = np.mean(recent_data_scores)
        ref_mean = self.reference_distribution["mean_score"]
        ref_std = self.reference_distribution["std_score"]
        
        
        z_score = abs(current_mean - ref_mean) / (ref_std + 1e-9)
        
        drift_detected = z_score > 3.0 
        return drift_detected

    def save(self):
        joblib.dump({
            "model": self.model,
            "ref_dist": self.reference_distribution
        }, self.model_path)
        print(f"Model saved to {self.model_path}")

    def load(self):
        if os.path.exists(self.model_path):
            data = joblib.load(self.model_path)
            self.model = data["model"]
            self.reference_distribution = data.get("ref_dist")
            print(f"Model loaded from {self.model_path}")
        else:
            raise FileNotFoundError(f"No model found at {self.model_path}")

