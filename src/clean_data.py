# -*- coding: utf-8 -*-
"""
clean_data.py
=============
Standalone script that reads the raw customer churn CSV, applies all
cleaning steps used in Notebook 02, and writes the cleaned file to
data/processed/cleaned_customer_churn.csv.

Usage (from project root):
    python src/clean_data.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH    = os.path.join(BASE, 'data', 'raw',       'customer_churn.csv')
CLEAN_PATH  = os.path.join(BASE, 'data', 'processed', 'cleaned_customer_churn.csv')


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f'[1] Loaded raw data : {df.shape[0]:,} rows × {df.shape[1]} columns')
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values — median for numerical, mode for categorical."""
    num_cols = ['SatisfactionScore', 'DaysSinceLastContact', 'AvgMonthlyDataUsageGB']
    for col in num_cols:
        if col in df.columns:
            med = df[col].median()
            n   = df[col].isnull().sum()
            df[col] = df[col].fillna(med)
            print(f'[2] Median imputation  {col}: {n} nulls → {med:.2f}')

    cat_cols = ['OnlineBackup']
    for col in cat_cols:
        if col in df.columns:
            mode_val = df[col].mode()[0]
            n        = df[col].isnull().sum()
            df[col]  = df[col].fillna(mode_val)
            print(f'[2] Mode imputation    {col}: {n} nulls → "{mode_val}"')

    remaining = df.isnull().sum().sum()
    print(f'[2] Remaining nulls after imputation: {remaining}')
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n = df.duplicated().sum()
    if n > 0:
        df = df.drop_duplicates()
        print(f'[3] Removed {n} duplicate rows')
    else:
        print('[3] No duplicate rows found')
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = ['MonthlyCharges', 'TotalCharges', 'SatisfactionScore',
                'AvgMonthlyDataUsageGB', 'DaysSinceLastContact',
                'TenureMonths', 'SupportCallsLast90Days',
                'AvgMonthlyCalls', 'SeniorCitizen']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    print('[4] Numeric dtypes verified')
    return df


def standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    obj_cols = df.select_dtypes(include='object').columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip().str.title()
    print('[5] Categorical values title-cased and whitespace stripped')
    return df


def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    cap_cols = ['SupportCallsLast90Days', 'AvgMonthlyDataUsageGB',
                'AvgMonthlyCalls', 'DaysSinceLastContact']
    for col in cap_cols:
        if col in df.columns:
            p01 = df[col].quantile(0.01)
            p99 = df[col].quantile(0.99)
            df[col] = df[col].clip(lower=p01, upper=p99)
    print('[6] Outlier capping applied (p01-p99) on 4 columns')
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    strict = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'ComplaintRaised']
    for col in strict:
        if col in df.columns:
            df[col] = df[col].replace({'Yes': 1, 'No': 0}).pipe(
                pd.to_numeric, errors='coerce').fillna(0).astype(int)

    # MultipleLines
    if 'MultipleLines' in df.columns:
        df['MultipleLines'] = df['MultipleLines'].replace('No Phone Service', 'No')
        df['MultipleLines'] = df['MultipleLines'].replace({'Yes': 1, 'No': 0}).pipe(
            pd.to_numeric, errors='coerce').fillna(0).astype(int)

    # Internet-dependent services
    internet_svc = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in internet_svc:
        if col in df.columns:
            df[col] = df[col].replace('No Internet Service', 'No')
            df[col] = df[col].replace({'Yes': 1, 'No': 0}).pipe(
                pd.to_numeric, errors='coerce').fillna(0).astype(int)

    print('[7] Binary columns encoded to 0/1')
    return df


def clean(raw_path: str = RAW_PATH,
          clean_path: str = CLEAN_PATH) -> pd.DataFrame:
    df = load_raw(raw_path)
    df = handle_missing(df)
    df = remove_duplicates(df)
    df = fix_dtypes(df)
    df = standardise_categories(df)
    df = cap_outliers(df)
    df = encode_binary(df)

    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False)
    print(f'\n[Done] Cleaned dataset saved → {clean_path}')
    print(f'       Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns')
    print(f'       Remaining nulls: {df.isnull().sum().sum()}')
    return df


if __name__ == '__main__':
    print('=' * 50)
    print('  Customer Churn — Data Cleaning Script')
    print('=' * 50)
    clean()
