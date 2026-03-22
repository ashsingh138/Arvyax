import pandas as pd
import joblib
import os
import xgboost as xgb
from data_processor import DataProcessor
from models import EmotionIntensityModel
from decision_engine import DecisionEngine

def main():
    print("Loading test dataset...")
    try:
        test_df = pd.read_csv("data/raw/test.csv")
    except FileNotFoundError:
        print("Error: data/raw/test.csv not found. Please place the test file in the correct directory.")
        return

    print("Loading trained models and preprocessors...")
    processor = DataProcessor()
    model = EmotionIntensityModel()
    decision_engine = DecisionEngine()
    
    weights_dir = "models/saved_weights/"
    
    try:
        processor.vectorizer = joblib.load(f"{weights_dir}vectorizer.pkl")
        processor.scaler = joblib.load(f"{weights_dir}scaler.pkl")
        processor.num_imputer = joblib.load(f"{weights_dir}num_imputer.pkl")
        processor.cat_imputer = joblib.load(f"{weights_dir}cat_imputer.pkl")
        processor.ohe = joblib.load(f"{weights_dir}ohe.pkl")
        
        model.emotion_model = joblib.load(f"{weights_dir}emotion_model.pkl")
        model.emotion_classes = model.emotion_model.classes_
        
        model.intensity_model = xgb.XGBClassifier()
        model.intensity_model.load_model(f"{weights_dir}intensity_model.json")
    except Exception as e:
        print(f"Error loading models. Have you run the training notebook yet? Details: {e}")
        return

    print("Processing data and generating predictions...")
    X_test = processor.transform(test_df)
    
    states, intensities, confidences, uncertainties = model.predict_with_uncertainty(X_test)
    
    results = []
    for i in range(len(test_df)):
        stress = test_df['stress_level'].iloc[i] if pd.notna(test_df['stress_level'].iloc[i]) else 3
        energy = test_df['energy_level'].iloc[i] if pd.notna(test_df['energy_level'].iloc[i]) else 3
        time_of_day = test_df['time_of_day'].iloc[i]
        
        what, when = decision_engine.decide(
            predicted_state=states[i],
            intensity=intensities[i],
            stress=stress,
            energy=energy,
            time_of_day=time_of_day
        )
        
        results.append({
            'id': test_df['id'].iloc[i],
            'predicted_state': states[i],
            'predicted_intensity': intensities[i],
            'confidence': round(confidences[i], 3),
            'uncertain_flag': uncertainties[i],
            'what_to_do': what,
            'when_to_do': when
        })
        
    predictions_df = pd.DataFrame(results)
    predictions_df.to_csv("predictions.csv", index=False)
    print("Success! predictions.csv has been generated.")

if __name__ == "__main__":
    main()