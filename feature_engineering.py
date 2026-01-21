import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("cleaned_house_prices.csv")

print("\nOriginal Dataset:")
print(df.head())

# -----------------------------
# 1. Identify feature types
# -----------------------------
categorical_cols = df.select_dtypes(include=['object']).columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

print("\nCategorical Columns:", list(categorical_cols))
print("Numerical Columns:", list(numerical_cols))

# -----------------------------
# 2. Label Encoding (ordered data)
# Example: OverallQual (quality has order)
# -----------------------------
le = LabelEncoder()
df['OverallQual'] = le.fit_transform(df['OverallQual'])

print("\nLabel Encoding applied on OverallQual")

# -----------------------------
# 3. One-Hot Encoding (no order)
# Example: GarageType
# -----------------------------
df = pd.get_dummies(df, columns=['GarageType'], drop_first=True)

print("\nOne-Hot Encoding applied on GarageType")

# -----------------------------
# 4. Feature Scaling (StandardScaler)
# -----------------------------
scaler = StandardScaler()

scale_cols = ['LotArea', 'TotalBsmtSF', 'GrLivArea', 'SalePrice']
df[scale_cols] = scaler.fit_transform(df[scale_cols])

print("\nNumerical Features Scaled using StandardScaler")

# -----------------------------
# 5. Compare before vs after scaling
# -----------------------------
print("\nAfter Preprocessing:")
print(df.head())

# -----------------------------
# 6. Save processed dataset
# -----------------------------
df.to_csv("processed_house_prices.csv", index=False)

print("\nProcessed dataset saved as processed_house_prices.csv")
