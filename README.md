# Polynomial and Date-Time Feature Engineering

## Project Overview
This project creates new features from a sales dataset using Python and Scikit-learn.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn

## Key Features
1. Identifies numeric columns.
2. Scales numeric features using StandardScaler.
3. Generates polynomial features using PolynomialFeatures.
4. Extracts year, month, day and weekday from date columns.
5. Combines transformed features into a DataFrame.
6. Exports the engineered dataset as CSV.

## Output
The final engineered dataset is saved as `engineered_sales_data.csv`.

## How to Run
```bash
pip install -r requirements.txt
python feature_engineering.py
```