import os   
import glob
import pandas as pd

base_path = r"D:\Project_upi\UPI_Dataset\data_for_fraud_detection"

for folder_name in os.listdir(base_path):
    folder_path = os.path.join(base_path, folder_name)
    if os.path.isdir(folder_path):
        # Find ANY .csv or .json file inside the folder
        sample_files = glob.glob(os.path.join(folder_path, "*.csv")) + \
                       glob.glob(os.path.join(folder_path, "*.json"))
        if sample_files:
            sample = next(iter(sample_files))
            if sample.endswith(".csv"):
                cols = pd.read_csv(sample, nrows=1).columns.tolist()
            else:
                cols = pd.read_json(sample, lines=True, nrows=1).columns.tolist()
            print(f"Folder: {folder_name} ({len(sample_files)} files) -> Columns: {cols}")


txn_folder = r"D:\Project_upi\UPI_Dataset\data_for_fraud_detection\transactions"
all_files = sorted(glob.glob(os.path.join(txn_folder, "*.json")))

df_sample = pd.concat((pd.read_json(f, lines=True) for f in all_files[:5]), ignore_index=True)

print("Sample shape:", df_sample.shape)

base_path_1=r"D:\Project_upi\UPI_Dataset\data_for_fraud_detection"

txn_files= sorted(glob.glob(os.path.join(base_path, "transactions", "*.json")))
df_txns = pd.concat((pd.read_json(f, lines=True) for f in txn_files[:5]), ignore_index=True)

fraud_files = glob.glob(os.path.join(base_path, "fraud_report", "*.csv"))
df_fraud = pd.concat((pd.read_csv(f) for f in fraud_files), ignore_index=True)

df_master = pd.merge(df_txns, df_fraud, on="id", how="left")
df_master["is_fraud"] = df_master["is_fraud"].fillna(0).astype(int)
print(df_master["is_fraud"].value_counts())

print(df_master.columns.tolist())      
print(df_master[["id", "is_fraud"]].head())  
df_master.to_parquet(r"D:\Project_upi\master_upi_data.parquet", index=False)

