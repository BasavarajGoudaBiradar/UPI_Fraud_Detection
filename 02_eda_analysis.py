import pandas as pd


df = pd.read_parquet(r"D:\Project_upi\UPI_Dataset\master_upi_data.parquet")
print(df["is_fraud"].value_counts(normalize=True) * 100)

print(pd.crosstab(df["type"], df["is_fraud"]))

print(df.groupby("is_fraud")["amount"].describe())

print(pd.crosstab(df["isUnauthorizedOverdraft"], df["is_fraud"]))
