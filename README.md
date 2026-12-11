# Used Car Price Predictor

Estimates the market value of a used car from its make, model, year, mileage, engine and condition. It uses a LightGBM regression model trained on Kaggle used car data, served through a Streamlit web app.

<!-- Add a screenshot here, e.g.
![Single prediction form](screenshot.png) -->

## Features

- **Single prediction:** fill in a form to get an estimated price. Categorical fields such as brand, model and colour use searchable dropdowns built from the training data.
- **Batch prediction:** upload a CSV of cars and download the same file with a predicted price for each row.

## How the model works

- **Model:** LightGBM gradient-boosted trees for regression.
- **Data:** a Kaggle competition dataset of used car listings.
- **Log-transformed target:** used car prices are heavily skewed, with a long tail of very expensive cars. The model is trained on `log(1 + price)`, which reduces the effect of outliers, and predictions are converted back with `exp(x) - 1`.
- **Input features:** `brand`, `model`, `model_year`, `milage`, `fuel_type`, `engine`, `transmission`, `ext_col`, `int_col`, `accident`, `clean_title`.

The trained model and the dropdown choices are saved together in `used_car_price_lgb_log_with_choices.joblib`, so the app needs no training step.

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the app in your browser, usually at http://localhost:8501.

## Batch CSV format

Use the same columns as [`sample_input.csv`](sample_input.csv):

```csv
brand,model,model_year,milage,fuel_type,engine,transmission,ext_col,int_col,accident,clean_title
Nissan,Murano SV,2022,23677,Gasoline,3.5L V6 24V MPFI DOHC,Automatic CVT,Sunset Drift Chromaflair,Graphite,None reported,
```

## Tech stack

Python · LightGBM · scikit-learn · pandas · NumPy · Streamlit · joblib

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit app |
| `used_car_price_lgb_log_with_choices.joblib` | Trained model plus dropdown options (used by the app) |
| `used_car_price_lgb_log.joblib` | Trained model only |
| `sample_input.csv` | Example file for batch prediction |
| `requirements.txt` | Python dependencies |

## Author

**Upeja Perera**, full stack developer, Colombo, Sri Lanka
[GitHub](https://github.com/Upeja) · [LinkedIn](https://www.linkedin.com/in/upeja-perera-7528a7260/)
