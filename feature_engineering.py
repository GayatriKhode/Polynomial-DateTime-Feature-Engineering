
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Step 1: Load dataset
df = pd.read_csv("data/sales_data.csv")

print("Original Dataset:")
print(df.head())

# Step 2: Identify numeric columns
numeric_columns = ["Quantity", "Unit_Price", "Discount"]

numeric_data = df[numeric_columns]

# Step 3: Scale numeric columns
scaler = StandardScaler()

scaled_data = scaler.fit_transform(numeric_data)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=[col + "_Scaled" for col in numeric_columns]
)

# Step 4: Generate polynomial features
poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

poly_data = poly.fit_transform(scaled_df)

poly_columns = poly.get_feature_names_out(
    scaled_df.columns
)

poly_df = pd.DataFrame(
    poly_data,
    columns=poly_columns
)

# Step 5: Extract date-time features
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

date_df = pd.DataFrame()

date_df["Order_Year"] = df["Order_Date"].dt.year
date_df["Order_Month"] = df["Order_Date"].dt.month
date_df["Order_Day"] = df["Order_Date"].dt.day
date_df["Day_Of_Week"] = df["Order_Date"].dt.dayofweek

# Step 6: Combine all features
final_df = pd.concat(
    [
        df[["Order_ID", "Region"]],
        date_df,
        scaled_df,
        poly_df
    ],
    axis=1
)

# Step 7: Export engineered dataset
final_df.to_csv(
    "output/engineered_sales_data.csv",
    index=False
)

print("\nFeature Engineering Completed!")
print("\nFinal Dataset:")
print(final_df.head())

print("\nOutput saved successfully!")
