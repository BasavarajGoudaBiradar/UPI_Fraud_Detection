import glob
import os
import pandas as pd

base_path = r"D:\Project_upi\UPI_Dataset\data_for_fraud_detection"

# 1. Load 5 transaction JSON files (only once!)
txn_files = sorted(glob.glob(os.path.join(base_path, "transactions", "*.json")))
df_txns = pd.concat((pd.read_json(f, lines=True) for f in txn_files[:5]), ignore_index=True)

# 2. Load fraud labels
fraud_files = glob.glob(os.path.join(base_path, "fraud_report", "*.csv"))
df_fraud = pd.concat((pd.read_csv(f) for f in fraud_files), ignore_index=True)

# 3. Merge & fill missing fraud flags with 0
df_master = pd.merge(df_txns, df_fraud, on="id", how="left")
df_master["is_fraud"] = df_master["is_fraud"].fillna(0).astype(int)

# 4. SAVE THE FILE TO DISK (This was missing at the bottom!)
os.makedirs(r"D:\Project_upi\Upi_dataset", exist_ok=True)
df_master.to_parquet(r"D:\Project_upi\Upi_dataset\master_upi_data.parquet", index=False)

print("Saved successfully! Shape:", df_master.shape)
print("Columns:", df_master.columns.tolist())

