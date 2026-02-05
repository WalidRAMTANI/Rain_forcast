# Rain Forecast

Predict whether it will rain tomorrow using machine learning (scikit-learn, NumPy, pandas).

## Table of contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Getting started](#getting-started)
  - [Requirements](#requirements)
  - [Install](#install)
- [Quickstart](#quickstart)
  - [Train a model](#train-a-model)
  - [Evaluate a model](#evaluate-a-model)
- [Example training pipeline (scikit-learn)](#example-training-pipeline-scikit-learn)
- [Evaluation & metrics](#evaluation--metrics)
- [Reproducibility](#reproducibility)
- [Project structure](#project-structure)
- [Tips & feature ideas](#tips--feature-ideas)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Project Overview
This repository provides code and guidance for building a machine learning model to forecast rain (binary classification: RainTomorrow: Yes/No). The implementation uses pandas & NumPy for data processing and scikit-learn for modeling and evaluation. Lightweight, reproducible pipelines and scripts are provided so you can train, evaluate, and export models for inference.

## Features
- End-to-end training pipeline with preprocessing (imputation, scaling, categorical encoding)
- Model training with scikit-learn (Random Forest by default)
- Evaluation scripts (accuracy, precision, recall, ROC AUC, confusion matrix)
- Model serialization (joblib)
- Notebook / examples for experimentation

## Dataset
Expect a CSV (or pandas-readable) dataset with a structure similar to the Australian weather dataset (example columns):

- Date
- Location
- MinTemp
- MaxTemp
- Rainfall
- Evaporation
- Sunshine
- WindGustDir, WindGustSpeed
- WindDir9am, WindDir3pm
- WindSpeed9am, WindSpeed3pm
- Humidity9am, Humidity3pm
- Pressure9am, Pressure3pm
- Temp9am, Temp3pm
- RainToday (Yes/No)
- RainTomorrow (Yes/No)  <-- target

Make sure the target column is present and named `RainTomorrow`. If using other column names, update the scripts accordingly.

If you need sample data, the "Rain in Australia" dataset on Kaggle is a good starting point: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

## Getting started

### Requirements
- Python 3.8+
- pip (or conda)
- Recommended packages:
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - joblib
  - jupyter (optional)

Example requirements.txt entry:
```
numpy>=1.20
pandas>=1.3
scikit-learn>=1.0
matplotlib
seaborn
joblib
jupyterlab
```

### Install
Clone the repo and install dependencies:
```bash
git clone https://github.com/WalidRAMTANI/Rain_forcast.git
cd Rain_forcast
python -m pip install -r requirements.txt
```
(or create a conda env with the same packages).

## Quickstart

### Train a model
Assuming you have a `data/weather.csv` file and a training script `scripts/train.py`:

```bash
python scripts/train.py --data data/weather.csv --model models/rain_rf.joblib --random-state 42
```

This should:
- load the CSV
- split train/test
- build a preprocessing + model pipeline
- train the model
- save the trained model to `models/rain_rf.joblib`

### Evaluate a model
Evaluate using a saved model and a test set:

```bash
python scripts/evaluate.py --data data/test_weather.csv --model models/rain_rf.joblib --output reports/eval.json
```

The evaluation script should print metrics and optionally save plots (ROC curve, confusion matrix) and a JSON summary.

## Example training pipeline (scikit-learn)
Below is a compact example showing typical preprocessing and training with scikit-learn. Use this as reference for `scripts/train.py`.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from joblib import dump

# Load
df = pd.read_csv("data/weather.csv")

# Target
y = (df["RainTomorrow"] == "Yes").astype(int)
X = df.drop(columns=["RainTomorrow", "Date"])  # drop date or other non-feature columns

# Identify numeric and categorical columns
num_features = X.select_dtypes(include=["number"]).columns.tolist()
cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

# Preprocessing pipelines
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features),
])

# Full pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fit
pipeline.fit(X_train, y_train)

# Save model
dump(pipeline, "models/rain_rf.joblib")
```

## Evaluation & metrics
When evaluating classification models, consider:
- Accuracy
- Precision, Recall, F1-score
- ROC AUC
- Confusion matrix
- Precision-recall curve (useful for imbalanced classes)

Example evaluation snippet:

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
```

## Reproducibility
- Fix random seeds via `random_state` for train/test split and models.
- Save preprocessing pipeline together with the model (as shown above) so inference uses the same transformations.
- Keep a `requirements.txt` or `environment.yml` for environment reproducibility.

## Project structure (suggested)
```
.
├── README.md
├── requirements.txt
├── data/
│   └── weather.csv         # raw data (not checked in for large files)
├── notebooks/
│   └── exploration.ipynb
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── rain_rf.joblib
├── reports/
│   └── figures/
└── tests/
```

## Tips & feature ideas
- Add time features derived from `Date` (month, day-of-year) and lag features (rain last day, 3-day rolling humidity).
- Handle class imbalance with stratified sampling, class weights, or resampling techniques.
- Try gradient boosting (XGBoost / LightGBM) for potential performance gains.
- Build a calibration step if you need well-calibrated probabilities (CalibratedClassifierCV).
- Expose a simple REST API for inference (e.g., FastAPI) for production serving.

## Contributing
Contributions are welcome:
1. Fork the repo
2. Create a feature branch
3. Add tests and update docs
4. Open a PR describing the change

Please follow consistent coding style (PEP8) and include unit tests for critical functions.

## License
This project is licensed under the MIT License. See LICENSE for details.

## Contact
Maintainer: WalidRAMTANI  
Repository: https://github.com/WalidRAMTANI/Rain_forcast
