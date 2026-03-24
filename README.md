# Insurance Claim Fraud Detection

This repository trains and compares several supervised machine-learning models for insurance-claim fraud detection using a tabular claims dataset. The workflow covers preprocessing, model training, evaluation, artifact export, and a simple sample-prediction script.

## Models included

- Logistic Regression
- Random Forest
- XGBoost

Each model is wrapped in a preprocessing pipeline that handles mixed numeric and categorical claim features before classification.

## Holdout results

Using the saved models against the project's `train_test_split` holdout set (`test_size=0.2`, `random_state=42`, `stratify=y`):

- Logistic Regression ROC-AUC: `0.6101`
- Random Forest ROC-AUC: `0.8607`
- XGBoost ROC-AUC: `0.8357`

The repository also includes saved confusion matrices, ROC curves, an AUC comparison chart, and a SHAP summary plot for the XGBoost model.

## Project structure

- `src/train_model.py`
  End-to-end training script for all three models plus evaluation plots and SHAP analysis.
- `src/predict_sample.py`
  Loads the saved XGBoost model and scores one example claim.
- `data/insurance_claims.csv`
  Input dataset used by the training workflow.
- `models/`
  Saved pipelines and generated visualizations.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\train_model.py
python src\predict_sample.py
```

## Notes

- The repository keeps trained model artifacts in version control so the project can be explored without retraining first.
- `venv/` is intentionally excluded from Git and should remain local-only.
