# Obtaining training and testing dataset shape
import pandas as pd
from sklearn.model_selection import train_test_split
import os, joblib

df = pd.read_parquet(r"D:\Project_upi\Upi_dataset\features_upi_data.parquet")

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

model= RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1,class_weight="balanced")
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("\nConfusion Matrix:\n",confusion_matrix(y_test,y_pred))
print("\n classification_report\n",classification_report(y_test,y_pred))

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop Feature Importances:\n", importances)

os.makedirs(r"D:\Project_upi\models", exist_ok=True)
joblib.dump(model, r"D:\Project_upi\models\upi_fraud_rf.pkl")
print("\nModel saved successfully to D:\\Project_upi\\models\\upi_fraud_rf.pkl")
