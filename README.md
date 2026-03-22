# ArvyaX: Human Emotional Guidance System 🧠

## Overview
This repository contains an end-to-end Machine Learning pipeline designed to understand human emotional states from noisy journal entries and contextual signals, predict emotional intensity, and guide users toward better mental states with actionable decisions. 

## Approach
Our system operates in three phases:
1. **Understand:** A lightweight, local NLP pipeline (TF-IDF + Random Forest) combined with an XGBoost predictor processes text and metadata.
2. **Decide:** A rule-based `DecisionEngine` evaluates the predicted state, stress, energy, and time of day to determine *what* the user should do and *when*.
3. **Guide:** The system outputs actionable interventions (e.g., `box_breathing`, `deep_work`).

## Feature Engineering
- **Text Features:** Handled via TF-IDF (max 1000 features). Very short text inputs are padded to prevent vectorization errors.
- **Categorical Metadata:** `ambience_type`, `time_of_day`, `previous_day_mood`, etc., are processed using `OneHotEncoder` with `handle_unknown='ignore'` to ensure robustness in production.
- **Handling Missing Data:** Missing numerical signals fallback to population medians, and missing categoricals fallback to the mode.

## Ablation Study Insights (Part 6)
We compared a Text-Only model against a Full Model (Text + Metadata). 
* **Text-Only Accuracy:** 66.25%
* **Text + Metadata Accuracy:** 65.00%
* **Insight:** Interestingly, naively concatenating metadata resulted in a **1.89% drop in accuracy**. This suggests that TF-IDF features dominate the Random Forest splits, and the current metadata might be adding noise. For future iterations, exploring non-linear feature interactions or using a Gradient Boosting Tree for the main emotion classifier might better utilize the metadata.

## Setup & Execution
1. Install dependencies: `pip install -r requirements.txt`
2. Place the raw datasets in `data/raw/train.csv` and `data/raw/test.csv`
3. Train the model: `python scripts/01_eda_and_baseline.py`
4. Run inference: `python src/inference.py`
5. Results will be saved to `predictions.csv`