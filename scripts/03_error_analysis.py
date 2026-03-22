import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
import xgboost as xgb
import sys
import os

sys.path.append(os.path.abspath('src'))
from data_processor import DataProcessor
from models import EmotionIntensityModel

def main():
    print("Running Error Analysis...")
    train_df = pd.read_csv('data/raw/train.csv')

    X_raw = train_df.drop(columns=['emotional_state', 'intensity'])
    y_emotion = train_df['emotional_state']
    y_intensity = train_df['intensity']

    # Isolate validation set so we evaluate unseen data
    _, X_val, _, y_val_emo, _, _ = train_test_split(
        X_raw, y_emotion, y_intensity, test_size=0.2, random_state=42
    )

    print("Loading saved models...")
    processor = DataProcessor()
    model = EmotionIntensityModel()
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
        print(f"Error loading models. Run 01_eda_and_baseline.py first. Details: {e}")
        return

    print("Generating predictions on validation set...")
    X_val_processed = processor.transform(X_val)
    preds, int_preds, confs, uncerts = model.predict_with_uncertainty(X_val_processed)

    # Create results dataframe
    results = X_val.copy()
    results['actual_state'] = y_val_emo
    results['predicted_state'] = preds
    results['confidence'] = confs
    results['uncertain_flag'] = uncerts

    # Filter for errors
    errors = results[results['actual_state'] != results['predicted_state']]
    print(f"\nTotal Errors Found: {len(errors)}")

    # Get the 10 "worst" errors (high confidence but incorrect prediction)
    worst_errors = errors.sort_values(by='confidence', ascending=False).head(10)

    print("\n--- Top 10 Failure Cases ---")
    for idx, row in worst_errors.iterrows():
        print(f"\n[ID: {row.get('id', 'N/A')}]")
        print(f"Text: '{row['journal_text']}'")
        print(f"Actual: {row['actual_state']} | Predicted: {row['predicted_state']} (Conf: {row['confidence']:.2f})")
        print(f"Context -> Stress: {row['stress_level']}, Energy: {row['energy_level']}, Ambience: {row['ambience_type']}")

    # Save to CSV so you can read them easily while writing the Markdown deliverable
    worst_errors.to_csv("top_10_errors.csv", index=False)
    print("\nSaved top 10 errors to 'top_10_errors.csv' to help you write ERROR_ANALYSIS.md.")

if __name__ == "__main__":
    main()