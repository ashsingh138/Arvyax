import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys
import os

sys.path.append(os.path.abspath('src'))
from data_processor import DataProcessor
from models import EmotionIntensityModel

def main():
    print("Starting Ablation Study (Text-Only vs. Text+Metadata)...")
    
    train_df = pd.read_csv('data/raw/train.csv')
    # Handle missing text for the pure text baseline
    train_df['journal_text'] = train_df['journal_text'].fillna("short_response")

    X_train, X_val, y_train, y_val = train_test_split(
        train_df, train_df['emotional_state'], test_size=0.2, random_state=42
    )

    print("\n--- Training Text-Only Model ---")
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_train_text = vectorizer.fit_transform(X_train['journal_text']).toarray()
    X_val_text = vectorizer.transform(X_val['journal_text']).toarray()

    text_model = RandomForestClassifier(n_estimators=100, random_state=42)
    text_model.fit(X_train_text, y_train)

    text_preds = text_model.predict(X_val_text)
    text_accuracy = accuracy_score(y_val, text_preds)
    print(f"Text-Only Model Accuracy: {text_accuracy:.4f}")

    print("\n--- Training Full Model (Text + Metadata) ---")
    processor = DataProcessor()
    X_train_full = processor.fit_transform(X_train)
    X_val_full = processor.transform(X_val)

    full_model = EmotionIntensityModel()
    full_model.fit(X_train_full, y_train, X_train['intensity']) # intensity is a dummy here
    full_preds, _, _, _ = full_model.predict_with_uncertainty(X_val_full)

    full_accuracy = accuracy_score(y_val, full_preds)
    print(f"Text + Metadata Model Accuracy: {full_accuracy:.4f}")

    improvement = ((full_accuracy - text_accuracy) / text_accuracy) * 100
    print(f"\n=> Improvement using Metadata: {improvement:.2f}%")

if __name__ == "__main__":
    main()