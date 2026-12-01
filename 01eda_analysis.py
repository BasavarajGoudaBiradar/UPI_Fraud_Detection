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