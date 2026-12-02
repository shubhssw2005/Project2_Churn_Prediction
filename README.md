# 1. Project Title

# 📉 Customer Churn Prediction
**TechnoSignia Software Training Institute | Project 2 | Days 36–50**

---

## 2. Project Overview

This project builds a complete machine learning pipeline to predict customer churn for a telecommunications company. Using historical data from 8,000 customers, the project covers the full data science workflow: data understanding, cleaning, exploratory analysis, statistical testing, feature engineering, preprocessing, model training, evaluation, hyperparameter tuning, interpretation, and a live prediction tool.

---

## 3. Business Problem

A telecommunications company loses customers every month when they cancel their subscriptions — this is called **customer churn**. The company wants to identify *which customers are likely to leave* before they do, so it can take proactive retention action.

> Acquiring a new customer costs 5–7× more than retaining an existing one. Early identification of at-risk customers is therefore a high-value business problem.

**Main business questions:**
- Which customers are likely to leave?
- Which characteristics are associated with churn?
- Which factors are most useful for predicting churn?
- How accurately can ML models predict churn?
- Which model performs best?
- How can predictions improve customer retention?

---

## 4. Objectives

1. Understand historical customer churn patterns
2. Identify features associated with churn through EDA and statistical testing
3. Examine factors that drive churn
4. Develop a supervised binary classification model
5. Evaluate and compare multiple ML models
6. Identify the most important predictive features
7. Suggest data-driven customer retention strategies

---

## 5. Dataset Description

| Property | Value |
|----------|-------|
| File | `data/raw/customer_churn.csv` |
| Rows | 8,000 customers |
| Columns | 27 features + 1 target |
| Target | `Churn` (Yes = churned, No = retained) |
| Churn rate | 18% (1,440 churned) |
| Retained rate | 82% (6,560 retained) |

**Unique columns in this dataset (not in standard telecom datasets):**
- `SatisfactionScore` — customer-reported satisfaction (1.0–5.0)
- `ComplaintRaised` — whether the customer raised a formal complaint
- `SupportCallsLast90Days` — number of support calls in last 90 days
- `DaysSinceLastContact` — days since last company contact

---

## 6. Tools and Technologies

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | ML models, preprocessing, evaluation |
| SciPy | Statistical tests (Chi-square, Mann-Whitney U) |
| Joblib | Model serialisation |
| Jupyter Notebook | Interactive analysis environment |
| Git & GitHub | Version control and submission |

---

## 7. Project Structure

```
Customer_Churn_Prediction/
│
├── data/
│   ├── raw/
│   │   └── customer_churn.csv          ← original dataset (never modified)
│   └── processed/
│       └── cleaned_customer_churn.csv  ← after cleaning
│
├── notebooks/
│   ├── 01_Dataset_Understanding.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Churn_EDA.ipynb
│   ├── 04_Statistical_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Preprocessing.ipynb
│   ├── 07_Train_Test_Split.ipynb
│   ├── 08_Logistic_Regression.ipynb
│   ├── 09_Decision_Tree.ipynb
│   ├── 10_Random_Forest.ipynb
│   ├── 11_Model_Evaluation.ipynb
│   ├── 12_Hyperparameter_Tuning.ipynb
│   └── 13_Feature_Importance.ipynb
│
├── src/
│   ├── clean_data.py       ← standalone data cleaning script
│   ├── preprocessing.py    ← builds and saves the preprocessing pipeline
│   └── predict_churn.py    ← interactive prediction tool
│
├── models/
│   └── final_model.joblib  ← Tuned Random Forest with preprocessing pipeline
│
├── reports/
│   ├── Final_Report.pdf
│   ├── Model_Comparison.csv
│   └── [20+ chart images]
│
├── presentation/
│   └── Customer_Churn_Presentation.pptx
│
├── README.md
└── requirements.txt
```

---

## 8. Data Cleaning Process

| Step | Action | Detail |
|------|--------|--------|
| Missing values | Median imputation | SatisfactionScore (202), AvgMonthlyDataUsageGB (101), DaysSinceLastContact (99) |
| Missing values | Mode imputation | OnlineBackup (62 nulls) |
| Duplicates | Check and remove | 0 duplicates found — no rows removed |
| Data types | Verify numeric columns | All 9 numerical columns confirmed with pd.to_numeric() |
| Standardisation | Title-case categories | Unified inconsistent casing (e.g. "month-to-month" → "Month-To-Month") |
| Outliers | p01-p99 capping | SupportCallsLast90Days, AvgMonthlyDataUsageGB, AvgMonthlyCalls, DaysSinceLastContact |
| Binary encoding | Yes/No → 1/0 | 12 columns encoded; "No Internet Service" → 0 |

**Result:** 8,000 rows × 27 columns | 0 null values remaining

---

## 9. Exploratory Data Analysis

**Key findings:**

| Feature | Finding |
|---------|---------|
| Contract Type | Month-To-Month: 27.8% churn | One Year: 7.4% | Two Year: 3.7% |
| Payment Method | Electronic Check: 22.1% churn (highest) |
| Satisfaction Score | Churned mean = 2.85/5 vs retained 3.56/5 |
| Complaint Raised | Complaint = 44.4% churn vs No Complaint = 15.8% |
| Tenure Group | New (0-12 mo): 27.1% churn vs Long-term: 11.3% |
| Internet Service | Fiber Optic: 21.9% churn vs DSL: 16.1% |
| Senior Citizens | Higher churn rate than non-seniors |
| Gender | No statistically significant difference in churn |

---

## 10. Feature Engineering

6 new features created from existing columns:

| Feature | Formula | Business Rationale |
|---------|---------|-------------------|
| `Tenure_Group` | pd.cut(TenureMonths, [0,12,36,∞]) | Captures lifecycle risk stages |
| `Spending_Category` | pd.cut(MonthlyCharges, p33/p67) | Pricing tier risk |
| `ChargePerTenureMonth` | MonthlyCharges ÷ (TenureMonths + 1) | Cost-loyalty ratio |
| `ServiceCount` | Sum of 8 binary service columns | Ecosystem embeddedness |
| `EngagementRiskIndex` | (5-Sat)*3 + Complaint*2.5 + SupportCalls*2.5 + Contact*2 | Custom composite risk score |
| `PaperlessElectronic` | PaperlessBilling=1 AND ElectronicCheck | Highest-risk billing combination |

> All features validated as leakage-free — none use the target or future information.

---

## 11. Machine Learning Workflow

1. **Train-Test Split:** 80% train (6,400 rows) / 20% test (1,600 rows) — stratified on target
2. **Preprocessing pipeline:** Scikit-learn ColumnTransformer fitted on training data only
3. **Model training:** Logistic Regression → Decision Tree → Random Forest
4. **Hyperparameter tuning:** GridSearchCV (LR, DT) and RandomizedSearchCV (RF) with Stratified 5-Fold CV
5. **Final evaluation:** One pass on held-out test set

---

## 12. Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 76.9% | 42.1% | **75.0%** | 53.9% | **85.6%** |
| Decision Tree | 76.2% | 40.8% | 70.5% | 51.7% | 80.8% |
| **Random Forest ✓** | **82.0%** | **50.0%** | 62.5% | **55.6%** | 83.9% |

**Random Forest selected as final model** — best Accuracy and F1-Score.

---

## 13. Evaluation Metrics

- **Accuracy** — proportion of correct predictions (misleading for imbalanced data alone)
- **Precision** — of predicted churners, how many actually churned
- **Recall** — of actual churners, how many were identified
- **F1-Score** — harmonic mean of precision and recall
- **ROC-AUC** — ability to rank churners above non-churners across all thresholds

> A naive model predicting all "Retained" achieves 82% accuracy but 0% recall — proving accuracy alone is insufficient.

---

## 14. Final Model

**Tuned Random Forest** (`models/final_model.joblib`)

- 200 decision trees with bootstrap sampling and random feature selection
- `class_weight='balanced'` to handle 18% minority class
- Full preprocessing pipeline embedded — new data receives identical transformations
- Hyperparameters tuned with RandomizedSearchCV (30 configurations, Stratified 5-Fold CV)

**Test-set performance (1,600 unseen customers):**
- Accuracy: 82.0% | Precision: 50.0% | Recall: 62.5% | F1: 55.6% | ROC-AUC: 83.9%

---

## 15. Important Features

Top churn predictors from Random Forest feature importance:

1. `SatisfactionScore` — strongest single predictor
2. `EngagementRiskIndex` — custom composite score
3. `TenureMonths` — longer tenure = lower churn risk
4. `MonthlyCharges` — higher charges correlate with churn
5. `TotalCharges` — proxy for loyalty × spend
6. `ContractType_Two Year` — two-year contract strongly reduces churn
7. `SupportCallsLast90Days` — friction signal
8. `ComplaintRaised` — 44.4% churn rate when complaint raised

---

## 16. Results and Business Interpretation

| Risk Level | Threshold | Recommended Action |
|-----------|-----------|-------------------|
| HIGH | P ≥ 70% | Personal call within 24hrs, contract upgrade offer, dedicated manager |
| MEDIUM | 40–70% | Check-in within 2 weeks, satisfaction survey, bundle highlight |
| LOW | < 40% | Standard monthly engagement, NPS survey |

**Key business insights:**
- Focus on Month-To-Month contract customers (27.8% churn rate)
- Invest in first 12 months of customer relationship
- Deploy proactive satisfaction surveys to low-scorers
- Resolve complaints within 48 hours

---

## 17. Limitations

- Recall = 62.5%: 37.5% of real churners are still missed
- Precision = 50.0%: 1 in 2 predicted churners does not actually churn
- Feature importance does not establish causation
- Model trained on historical data — may drift over time
- Satisfaction scores are self-reported and subject to response bias
- No A/B validation of retention strategy effectiveness yet
- Model should be retrained every 6 months with fresh data

---

## 18. How to Run the Project

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run all notebooks in order
```bash
jupyter notebook
# Open and run: 01_Dataset_Understanding.ipynb → 13_Feature_Importance.ipynb
```

### Run standalone scripts
```bash
# Clean raw data
python src/clean_data.py

# Rebuild preprocessing pipeline
python src/preprocessing.py

# Generate predictions for sample customers
python src/predict_churn.py
```

### Load the final model for custom predictions
```python
import joblib, pandas as pd

model = joblib.load('models/final_model.joblib')
# Create a customer DataFrame with required features
predictions = model.predict(customer_df)
probabilities = model.predict_proba(customer_df)[:, 1]
```

---

## 19. Future Scope

1. Implement SHAP values for individual customer-level explanation
2. Test XGBoost / LightGBM for potential performance improvement
3. Build an automated retraining pipeline triggered by data drift detection
4. Deploy as a REST API so the CRM team can query predictions in real time
5. Conduct A/B testing of retention offers to measure actual uplift
6. Explore customer lifetime value (CLV) weighting to prioritise high-value at-risk customers
7. Add time-series features (satisfaction trend, usage decline patterns)

---

*Project 2 — Customer Churn Prediction | TechnoSignia Software Training Institute | Days 36–50*
