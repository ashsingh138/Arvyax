import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

class DataProcessor:
    def __init__(self):
        # Text processing
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        # Numeric processing
        self.scaler = StandardScaler()
        self.num_imputer = SimpleImputer(strategy='median')
        
        # Categorical processing
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        # handle_unknown='ignore' ensures the pipeline doesn't break if test.csv has a new category
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False) 
        
        # Define exact columns based on the dataset
        self.numeric_cols = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level']
        self.categorical_cols = ['ambience_type', 'time_of_day', 'previous_day_mood', 
                                 'face_emotion_hint', 'reflection_quality']
        
    def clean_text(self, text_series):
        """Handles missing text and very short text."""
        text_series = text_series.fillna("")
        text_series = text_series.apply(lambda x: "short_response" if len(str(x).strip()) < 5 else str(x))
        return text_series

    def fit_transform(self, df):
        """Fits the processors on training data."""
        # 1. Text Features
        cleaned_text = self.clean_text(df['journal_text'])
        text_features = self.vectorizer.fit_transform(cleaned_text).toarray()
        
        # 2. Numeric Features
        df_num = df.copy()
        df_num[self.numeric_cols] = self.num_imputer.fit_transform(df_num[self.numeric_cols])
        num_features = self.scaler.fit_transform(df_num[self.numeric_cols])
        
        # 3. Categorical Features
        df_cat = df.copy()
        df_cat[self.categorical_cols] = self.cat_imputer.fit_transform(df_cat[self.categorical_cols])
        cat_features = self.ohe.fit_transform(df_cat[self.categorical_cols])
        
        # Combine all features into one large array for the model
        X = np.hstack((text_features, num_features, cat_features))
        return X

    def transform(self, df):
        """Transforms unseen data (like test.csv) for inference."""
        # 1. Text
        cleaned_text = self.clean_text(df['journal_text'])
        text_features = self.vectorizer.transform(cleaned_text).toarray()
        
        # 2. Numeric
        df_num = df.copy()
        df_num_imputed = self.num_imputer.transform(df_num[self.numeric_cols])
        num_features = self.scaler.transform(df_num_imputed)
        
        # 3. Categorical
        df_cat = df.copy()
        df_cat_imputed = self.cat_imputer.transform(df_cat[self.categorical_cols])
        cat_features = self.ohe.transform(df_cat_imputed)
        
        # Combine
        X = np.hstack((text_features, num_features, cat_features))
        return X

    def save(self, path="models/saved_weights/"):
        joblib.dump(self.vectorizer, f"{path}vectorizer.pkl")
        joblib.dump(self.scaler, f"{path}scaler.pkl")
        joblib.dump(self.num_imputer, f"{path}num_imputer.pkl")
        joblib.dump(self.cat_imputer, f"{path}cat_imputer.pkl")
        joblib.dump(self.ohe, f"{path}ohe.pkl")