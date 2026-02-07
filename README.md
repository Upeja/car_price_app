# Used Car Price Predictor (Kaggle)

## Project Summary
This project predicts used car prices using a LightGBM regression model trained on Kaggle competition data.
To reduce the impact of price outliers and skewness, the final model was trained on log-transformed prices and converted back to the original scale for predictions.

## Model File
- used_car_price_lgb_log_with_choices.joblib

## App
Streamlit web app:
- Single prediction via form inputs (dropdowns are searchable for categorical fields)
- Batch prediction via CSV upload + download of predictions

## How to Run
1) Install dependencies:
```bash
pip install -r requirements.txt
