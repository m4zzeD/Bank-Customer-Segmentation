import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

def load_data(path):
    df = pd.read_csv(path)
    return df

def build_preprocessor(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
    # pipeline: impute median + standard scale
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    return pipeline, numeric_cols

def fit_transform_preprocessor(pipeline, df, feature_cols):
    X = df[feature_cols].values
    pipeline.fit(X)
    X_scaled = pipeline.transform(X)
    return X_scaled

def save_artifacts(model, scaler, model_path, scaler_path):
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
