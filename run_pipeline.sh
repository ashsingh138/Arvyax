#!/bin/bash
echo "Starting ArvyaX ML Pipeline..."

# Ensure data directories exist
mkdir -p data/raw data/processed models/saved_weights

# Run the inference script
echo "Running inference to generate predictions.csv..."
python src/inference.py

echo "Pipeline complete! Check predictions.csv"