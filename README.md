@"
# Domain Quality Classifier (Malaysia .MY Domains)

This project develops a machine learning model to classify Malaysian domain names into High, Medium, or Low quality using rule-based linguistic features and a supervised classifier.

## Overview
The main workflow is implemented in **quick3.ipynb**:
1) Dictionary- and rule-based preprocessing (English + Malay).
2) Feature engineering: entropy, digit ratio, vowel/consonant runs, dictionary match.
3) Supervised training using Logistic Regression with character-level TF-IDF.
4) Validation accuracy: **0.94**.

## Key Features
- Rule-based preprocessing with bilingual dictionary scoring.
- Character-level TF-IDF (n-grams 3–5) + Logistic Regression.
- Evaluation: Accuracy/Precision/Recall/F1.
- Model persistence via joblib (kept out of Git).

## Tech Stack
Python · Jupyter · scikit-learn · pandas · numpy · tldextract · joblib · matplotlib/seaborn

## Project Structure
domains/
├── quick3.ipynb                # Main notebook (rules, features, training)
├── data_TRAIN.csv              # Training data (excluded via .gitignore)
├── NEAP_list.csv               # Word list (optional; include a small sample only)
├── domain_quality_saved.joblib # Trained model (excluded via .gitignore)
├── app.py                      # Optional CLI/UI runner
├── requirements.txt            # Dependencies
└── README.md                   # This file

## Setup
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

## Usage
# Open notebook
jupyter notebook quick3.ipynb

# or run an app if provided
python app.py

## Notes
- Large data/model artifacts are excluded from version control by design.
- Include only a small sample of NEAP_list.csv if necessary for demonstration.
"@ | Set-Content -Encoding UTF8 README.md


