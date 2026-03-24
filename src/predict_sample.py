import pandas as pd
import joblib

# 1. load trained model
model = joblib.load("models/xgboost_model.pkl")

df = pd.read_csv("data/insurance_claims.csv")

sample = df.iloc[0].copy()

if "fraud_reported" in sample.index:
    sample = sample.drop("fraud_reported")

sample_df = pd.DataFrame([sample])


proba = model.predict_proba(sample_df)[0][1]
pred = model.predict(sample_df)[0]

print("Predicted fraud class (1=fraud, 0=not found):", int(pred))
print("Predicted fraud probability:", round(proba, 4))

