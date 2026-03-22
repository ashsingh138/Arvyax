import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import sys
import os

# Add src to path so we can import our pipeline components
sys.path.append(os.path.abspath('src'))
from data_processor import DataProcessor
from models import EmotionIntensityModel

def main():
    print("Loading training data...")
    train_df = pd.read_csv('data/raw/train.csv')
    
    print(f"Dataset Shape: {train_df.shape}")
    print("\nMissing Values:")
    print(train_df.isnull().sum()[train_df.isnull().sum() > 0])
    
    # Prepare Features and Targets
    X_raw = train_df.drop(columns=['emotional_state', 'intensity'])
    y_emotion = train_df['emotional_state']
    y_intensity = train_df['intensity']

    # Split for local validation
    X_train, X_val, y_train_emo, y_val_emo, y_train_int, y_val_int = train_test_split(
        X_raw, y_emotion, y_intensity, test_size=0.2, random_state=42
    )

    print("\nProcessing features (Text + Categorical + Numeric)...")
    processor = DataProcessor()
    X_train_processed = processor.fit_transform(X_train)
    X_val_processed = processor.transform(X_val)

    print("Training models...")
    model = EmotionIntensityModel()
    model.fit(X_train_processed, y_train_emo, y_train_int)

    print("Evaluating Baseline on Validation Set...")
    y_pred_emo, y_pred_int, conf, uncert = model.predict_with_uncertainty(X_val_processed)

    print("\n--- Emotional State Classification Report ---")
    print(classification_report(y_val_emo, y_pred_emo))

    print("\n--- Intensity Classification Report ---")
    print(classification_report(y_val_int, y_pred_int))

    print("Saving preprocessors and models...")
    os.makedirs("models/saved_weights", exist_ok=True)
    processor.save(path="models/saved_weights/")
    model.save(path="models/saved_weights/")
    print("Success! Pipeline components saved to models/saved_weights/")

if __name__ == "__main__":
    main()