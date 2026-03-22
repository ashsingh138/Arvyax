from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import sys
import os

# Add the src directory to the path so we can import the pipeline
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.pipeline import ArvyaXPipeline

app = FastAPI(title="ArvyaX Local API")
pipeline = ArvyaXPipeline(is_training=False) # Assumes weights are saved

class JournalEntry(BaseModel):
    id: int
    journal_text: str
    duration_min: float
    sleep_hours: float
    energy_level: int
    stress_level: int
    time_of_day: str

@app.post("/predict")
def predict_state(entry: JournalEntry):
    # Convert incoming JSON to DataFrame
    df = pd.DataFrame([entry.dict()])
    
    # Run through pipeline
    try:
        predictions = pipeline.process_and_predict(df)
        return predictions.to_dict(orient="records")[0]
    except Exception as e:
        return {"error": str(e)}

# Run with: uvicorn app.api:app --reload