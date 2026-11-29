"""Shared feature engineering so training and the Streamlit app use identical logic."""
import numpy as np
import pandas as pd

TARGET = "credit_risk"   # original coding: 1 = good, 0 = bad

NUM_COLS = ["duration", "amount", "installment_rate", "present_residence", "age",
            "number_credits", "people_liable",
            "monthly_payment", "log_amount", "burden", "long_loan"]
CAT_COLS = ["status", "credit_history", "purpose", "savings", "employment_duration",
            "personal_status_sex", "other_debtors", "property",
            "other_installment_plans", "housing", "job", "telephone",
            "foreign_worker", "age_group"]
RAW_INPUTS = ["duration", "amount", "installment_rate", "present_residence", "age",
              "number_credits", "people_liable"] + [c for c in CAT_COLS if c != "age_group"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features from the raw application columns."""
    df = df.copy()
    df["monthly_payment"] = df["amount"] / df["duration"]            # loan size per month
    df["log_amount"] = np.log1p(df["amount"])                        # tame right skew
    df["burden"] = df["monthly_payment"] * df["installment_rate"]    # payment vs. income pressure
    df["long_loan"] = (df["duration"] > 24).astype(int)              # long-tenor flag
    df["age_group"] = pd.cut(df["age"], [0, 25, 35, 50, 120],
                             labels=["<=25", "26-35", "36-50", "50+"]).astype(str)
    return df
