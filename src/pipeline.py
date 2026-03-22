import pandas as pd
from .data_processor import DataProcessor
from .models import EmotionIntensityModel
from .decision_engine import DecisionEngine

class ArvyaXPipeline:
    def __init__(self, is_training=False):
        self.processor = DataProcessor()
        self.model = EmotionIntensityModel()
        self.decision_engine = DecisionEngine()
        self.is_training = is_training
        
        # In a real scenario, you'd load saved weights here if is_training=False

    def process_and_predict(self, df):
        # 1. Process Data
        X = self.processor.transform(df)
        
        # 2. Get Model Predictions
        states, intensities, confidences, uncertainties = self.model.predict_with_uncertainty(X)
        
        results = []
        for i in range(len(df)):
            # 3. Decision Engine
            what, when = self.decision_engine.decide(
                predicted_state=states[i],
                intensity=intensities[i],
                stress=df['stress_level'].iloc[i],
                energy=df['energy_level'].iloc[i],
                time_of_day=df['time_of_day'].iloc[i]
            )
            
            results.append({
                'id': df['id'].iloc[i],
                'predicted_state': states[i],
                'predicted_intensity': intensities[i],
                'confidence': round(confidences[i], 3),
                'uncertain_flag': uncertainties[i],
                'what_to_do': what,
                'when_to_do': when
            })
            
        return pd.DataFrame(results)