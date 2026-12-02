# -*- coding: utf-8 -*-
"""
preprocessing.py
================
Builds and returns the Scikit-learn ColumnTransformer preprocessing pipeline
used across Notebooks 06-13 and the prediction tool.

Usage (import):
    from src.preprocessing import build_preprocessor, get_feature_lists

Usage (standalone):
    python src/preprocessing.py
"""

import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing  import StandardScaler, OneHotEncoder
from sklearn.impute          import SimpleImputer
from sklearn.compose         import ColumnTransformer
from sklearn.pipeline        import Pipeline

# ── Paths ─────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FE_DATA     = os.path.join(BASE, 'data', 'processed', 'feature_engineered_data.csv')
MODELS_DIR  = os.path.join(BASE, 'models')


def get_feature_lists(X: pd.DataFrame):
    """Return (numeric_features, categorical_features) based on dtypes of X."""
    numeric_features = X.select_dtypes(
        include=['int64', 'float64', 'Int64']
    ).columns.tolist()

    categorical_features = [
        col for col in X.select_dtypes(include=['object']).columns
        if X[col].nunique() > 2
    ]
    return numeric_features, categorical_features


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer pipeline:
      Numerical  : median imputation → StandardScaler
      Categorical: mode imputation  → OneHotEncoder(drop='first')
    """
    numeric_features, categorical_features = get_feature_lists(X)

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore',
                                  drop='first',
                                  sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline,     numeric_features),
        ('cat', categorical_pipeline, categorical_features),
    ], remainder='drop')

    return preprocessor


def build_and_save(fe_data_path: str = FE_DATA,
                   models_dir:   str = MODELS_DIR):
    """Load feature-engineered data, build and save the preprocessor."""
    df = pd.read_csv(fe_data_path)
    X  = df.drop(columns=['CustomerID', 'Churn'], errors='ignore')

    preprocessor = build_preprocessor(X)

    # Fit on full dataset for artefact saving (actual training fits on X_train only)
    preprocessor.fit(X)

    num_feats, cat_feats = get_feature_lists(X)
    feature_config = {
        'numeric_features'    : num_feats,
        'categorical_features': cat_feats,
    }

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(preprocessor,   os.path.join(models_dir, 'preprocessor.joblib'))
    joblib.dump(feature_config, os.path.join(models_dir, 'feature_config.joblib'))

    print(f'Preprocessor saved  → {os.path.join(models_dir, "preprocessor.joblib")}')
    print(f'Feature config saved → {os.path.join(models_dir, "feature_config.joblib")}')
    print(f'  Numerical features  ({len(num_feats)}): {num_feats[:5]} ...')
    print(f'  Categorical features ({len(cat_feats)}): {cat_feats}')
    return preprocessor, feature_config


if __name__ == '__main__':
    print('=' * 50)
    print('  Customer Churn — Preprocessing Script')
    print('=' * 50)
    build_and_save()
