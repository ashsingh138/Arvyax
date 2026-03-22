import numpy as np
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

class EmotionIntensityModel:
    def __init__(self):
        # Part 1: Emotional State Prediction (Classification)
        self.emotion_model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Part 2: Intensity Prediction 
        # Treated as Classification since it's an ordinal 1-5 scale, though Regression (XGBRegressor) is also valid.
        self.intensity_model = xgb.XGBClassifier(objective='multi:softprob', random_state=42)
        
        self.emotion_classes = None

    def fit(self, X, y_emotion, y_intensity):
        self.emotion_model.fit(X, y_emotion)
        self.emotion_classes = self.emotion_model.classes_
        # Note: XGBoost expects labels 0-4 instead of 1-5, so subtract 1 before fitting
        self.intensity_model.fit(X, y_intensity - 1) 

    def predict_with_uncertainty(self, X):
        """Part 4: Uncertainty Modeling"""
        # Emotion Predictions
        emotion_probs = self.emotion_model.predict_proba(X)
        emotion_preds_idx = np.argmax(emotion_probs, axis=1)
        emotion_preds = self.emotion_classes[emotion_preds_idx]
        emotion_confidence = np.max(emotion_probs, axis=1)
        
        # Intensity Predictions (add 1 back to shift 0-4 back to 1-5)
        intensity_probs = self.intensity_model.predict_proba(X)
        intensity_preds = np.argmax(intensity_probs, axis=1) + 1 
        
        # Uncertainty Flag logic (Thresholding)
        # If the highest probability is less than 0.50, the model is uncertain
        uncertain_flags = (emotion_confidence < 0.50).astype(int)
        
        return emotion_preds, intensity_preds, emotion_confidence, uncertain_flags

    def save(self, path="models/saved_weights/"):
        joblib.dump(self.emotion_model, f"{path}emotion_model.pkl")
        self.intensity_model.save_model(f"{path}intensity_model.json")