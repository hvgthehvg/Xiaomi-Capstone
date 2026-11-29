# 🏦 Loan Default Risk Predictor

> **Catches 87% of likely loan defaulters and cuts expected lending losses by ~65% versus approving everyone** – delivered as an easy Streamlit app for loan officers.

**🔗 Live demo:** `<paste your Streamlit Community Cloud link here>`  
**Dataset:** UCI Statlog *German Credit* – 1,000 real loan applications, 20 attributes  
**Tech:** Python · pandas · scikit-learn · Streamlit

---

## 1. Problem statement
*Currently, **bank loan officers** struggle with **spotting risky applicants quickly and consistently**. My solution uses a **machine-learning classifier** to achieve **75%+ recall on likely defaulters** by processing **historical loan-application records**.*

Why it matters: approving a bad loan costs far more than rejecting a good applicant (the dataset's cost matrix: **5 : 1**), so the model is tuned for **business cost**, not accuracy.

## 2. Results (held-out test set, 200 applicants, 60 defaulters)

| Metric | Value |
|---|---|
| **Recall (defaulters caught)** | **87%** (52 of 60) |
| Precision | 45% |
| F1-score | 0.59 |
| ROC-AUC | 0.81 |
| Business cost (5×FN + 1×FP) | **104** vs 300 if all approved (**-65%**) |

Final model: **Logistic Regression** with class weights and a cost-optimised threshold of 0.33. It tied with Random Forest on business cost and was chosen for being simpler and more explainable.

| Model (5-fold CV) | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.774 | 0.696 | 0.513 | 0.590 |
| Random Forest | 0.795 | 0.642 | 0.555 | 0.595 |
| Gradient Boosting | 0.776 | 0.417 | 0.604 | 0.489 |

![Confusion matrix and ROC](images/08_confusion_roc.png)

## 3. Approach
1. **Data cleaning & EDA** (`notebooks/01_eda_cleaning.ipynb`) – no missing values/duplicates; kept real large-loan outliers and log-transformed them; 7 charts, each with an insight.
2. **Feature engineering** (`features.py`) – `monthly_payment`, `log_amount`, `burden`, `long_loan`, `age_group`.
3. **Modelling** (`notebooks/02_modeling.ipynb`) – stratified 80/20 split, baseline vs. Random Forest vs. Gradient Boosting, grid-search tuning, **cost-based threshold tuning** (on training CV predictions only, so no test leakage).
4. **Deployment** (`app.py`) – Streamlit app with risk score, decision, top risk factors and a performance dashboard.

Key insights: checking-account status is the strongest signal (49% default for low balance vs 12% for no account); defaulters take longer and larger loans; applicants ≤25 default most (42%).

## 4. Limitations (honest failures)
- Only 1,000 rows → test metrics are noisy (one extra miss ≈ 1.7 points of recall).
- High recall means **low precision**: many good applicants get flagged for *review* (not rejection).
- Historical 1990s German data; needs fresh local data and drift monitoring before real use.
- Contains sensitive attributes (age, personal status/sex, foreign worker) → **fairness audit required**. The tool supports, and never replaces, a human decision.
- A counter-intuitive pattern in the dataset (credit-history category with 62% defaults, n=40) is flagged, not trusted blindly.

## 5. Future scope
More recent data · fairness audit and bias mitigation · SHAP explanations · probability calibration · monitoring for drift · REST API (FastAPI) for integration into loan-origination systems.

## 6. How to run
```bash
git clone <your-repo-url> && cd capstone-loan-default
pip install -r requirements.txt
streamlit run app.py
```
To retrain, run the two notebooks in order (`data/raw.csv` is included). They regenerate `model.pkl`, `metrics.json` and `images/`.

## 7. Repository structure
```
├── README.md
├── app.py                  # Streamlit app
├── features.py             # shared feature engineering
├── model.pkl               # trained pipeline + threshold
├── metrics.json            # test metrics used by the app
├── requirements.txt
├── data/                   # raw.csv, clean.csv, results tables
├── notebooks/              # 01_eda_cleaning, 02_modeling
├── images/                 # charts
└── docs/                   # executive summary + 5-slide pitch
```

## 8. Data source & credits
Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository. Used for educational purposes.
