# California Housing Price Prediction

## Project Overview
This project builds a machine learning model to predict median house values 
in California districts based on demographic and geographic features. 
The model is intended to assist banks and property developers in making 
objective, data-driven property valuations.

## Problem Statement
Manual property valuation is inconsistent and prone to subjective bias, 
which can lead to over-lending risks. This model provides a consistent 
and measurable reference for property pricing.

## Dataset
- Source: California Housing Price (1990 Census)
- Rows: 14,448 | Columns: 10
- Target variable: `median_house_value`

## Methodology
| Step | Method |
|------|--------|
| Missing Values | Fillna with Median |
| Outliers | Log Transformation (np.log1p) |
| Encoding | One-Hot Encoding |
| Feature Engineering | rooms_per_household, bedrooms_per_room, population_per_household, income_x_rooms |
| Algorithm | XGBoost Regressor |

## Results
| Metric | Value |
|--------|-------|
| R² | 0.8478 |
| MAE | 0.15 |
| RMSE | 0.22 |
| CV Mean R² | 0.8463 |
| CV Std R² | 0.0042 |

## Key Findings
- Most dominant feature: `ocean_proximity_INLAND` (importance: 0.672)
- Model is reliable for house prices between $15,000 - $480,000
- Cross validation confirms model consistency — no overfitting

## Limitations
- Data from 1990 census — does not reflect current market conditions
- `median_house_value` is capped at $500,000 — model less accurate above this threshold

## Files
| File | Description |
|------|-------------|
| `California_Housing_Price-1.ipynb` | Main notebook — end-to-end ML pipeline |
| `xgboost_california_housing.pkl` | Saved XGBoost model |

## Tools & Libraries
Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn
