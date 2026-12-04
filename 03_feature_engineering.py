import pandas as pd

df = pd.read_parquet(r"D:\Project_upi\Upi_dataset\master_upi_data.parquet")
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
print("After filtering:", df.shape)



df["type_encoded"] = df["type"].map({"TRANSFER": 1, "CASH_OUT": 0})

df["orig_drain_ratio"] = df["amount"] / (df["oldBalanceOrig"] + 1)

df["error_balance_orig"] = df["oldBalanceOrig"] - df["amount"] - df["newBalanceOrig"]
df["error_balance_dest"] = df["oldBalanceDest"] + df["amount"] - df["newBalanceDest"]

df["hour_of_day"] = df["step"] % 24
df["is_dest_cc"] = df["nameDest"].str.startswith("CC").astype(int)

print(df[["type_encoded", "orig_drain_ratio", "hour_of_day", "is_dest_cc"]].head(3))
cols_to_drop = ["id", "customer_id", "nameOrig", "nameDest", "type", "countryOrig", "countryDest"]
df_clean = df.drop(columns=cols_to_drop, errors="ignore")

df_clean.to_parquet(r"D:\Project_upi\Upi_dataset\features_upi_data.parquet", index=False)
print("Saved final ML dataset:", df_clean.shape)
print("Final columns:", df_clean.columns.tolist())

