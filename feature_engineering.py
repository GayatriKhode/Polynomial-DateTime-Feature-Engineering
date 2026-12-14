
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Find dataset folder (Data or data)
data_folder = BASE_DIR / "Data"
if not data_folder.exists():
    data_folder = BASE_DIR / "data"

output_folder = BASE_DIR / "output"
output_folder.mkdir(exist_ok=True)

DATA_PATH = data_folder / "sales_data.csv"


def load_data():
    print("\nLoading dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Dataset loaded successfully!")
    return df


def clean_data(df):
    print("\nCleaning dataset...")

    df = df.drop_duplicates().copy()

    required_columns = [
        "Order_ID", "Order_Date", "Quantity",
        "Unit_Price", "Discount", "Region"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    numeric_columns = [
        "Quantity", "Unit_Price", "Discount"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )
        df[col] = df[col].fillna(df[col].median())

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    df = df.dropna(subset=["Order_Date"])

    df["Region"] = df["Region"].fillna("Unknown")

    print("Data cleaning completed!")
    return df


def create_datetime_features(df):
    print("\nCreating date-time features...")

    df["Year"] = df["Order_Date"].dt.year
    df["Month"] = df["Order_Date"].dt.month
    df["Day"] = df["Order_Date"].dt.day
    df["Quarter"] = df["Order_Date"].dt.quarter
    df["Day_Of_Week"] = df["Order_Date"].dt.dayofweek

    df["Month_Name"] = df["Order_Date"].dt.month_name()
    df["Is_Weekend"] = (
        df["Day_Of_Week"] >= 5
    ).astype(int)

    print("Date-time features created!")
    return df


def create_sales_features(df):
    print("\nCalculating sales features...")

    df["Gross_Sales"] = (
        df["Quantity"] * df["Unit_Price"]
    )

    df["Discount_Amount"] = (
        df["Gross_Sales"] * df["Discount"]
    )

    df["Net_Sales"] = (
        df["Gross_Sales"] - df["Discount_Amount"]
    )

    return df


def create_polynomial_features(df):
    print("\nGenerating polynomial features...")

    numeric_columns = [
        "Quantity", "Unit_Price", "Discount"
    ]

    scaler = StandardScaler()

    scaled_array = scaler.fit_transform(
        df[numeric_columns]
    )

    scaled_df = pd.DataFrame(
        scaled_array,
        columns=[
            col + "_Scaled" for col in numeric_columns
        ],
        index=df.index
    )

    polynomial = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    poly_array = polynomial.fit_transform(
        scaled_df
    )

    poly_names = polynomial.get_feature_names_out(
        scaled_df.columns
    )

    poly_df = pd.DataFrame(
        poly_array,
        columns=poly_names,
        index=df.index
    )

    return pd.concat([df, scaled_df, poly_df], axis=1)


def save_results(df):
    print("\nSaving results...")

    output_file = (
        output_folder / "engineered_sales_data.csv"
    )

    df.to_csv(output_file, index=False)

    # Generate summary report
    summary = df.describe(include="all").transpose()

    summary.to_csv(
        output_folder / "data_summary.csv"
    )

    # Save feature names
    feature_list = pd.DataFrame({
        "Feature_Name": df.columns
    })

    feature_list.to_csv(
        output_folder / "feature_list.csv",
        index=False
    )

    print("\nAll output files saved successfully!")
    print("Output location:", output_folder)


def main():
    try:
        df = load_data()

        print("\nOriginal shape:", df.shape)

        df = clean_data(df)
        df = create_datetime_features(df)
        df = create_sales_features(df)

        final_df = create_polynomial_features(df)

        save_results(final_df)

        print("\nFinal dataset shape:", final_df.shape)

        print("\nProject completed successfully!")

        print("\nFinal dataset preview:")
        print(final_df.head())

    except Exception as error:
        print("\nERROR:", error)


if __name__ == "__main__":
    main()
