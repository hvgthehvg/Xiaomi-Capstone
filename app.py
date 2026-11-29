"""Loan Default Risk Predictor – Streamlit app.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import RAW_INPUTS, add_features  # noqa: F401  (add_features is needed to unpickle the pipeline)

BASE = Path(__file__).parent
st.set_page_config(page_title="Loan Default Risk Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "clean.csv")


art = load_model()
pipe, THRESH = art["pipeline"], art["threshold"]
data = load_data()
metrics = json.load(open(BASE / "metrics.json"))


def options(col):
    return sorted(data[col].unique())


def explain(row: pd.DataFrame, top=4):
    """Per-input contribution to the log-odds (works for the linear model)."""
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None
    Xt = pipe.named_steps["pre"].transform(pipe.named_steps["fe"].transform(row))
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    names = pipe.named_steps["pre"].get_feature_names_out()
    contrib = pd.Series(Xt[0] * model.coef_[0], index=names)
    # Clean up names such as "cat__status_... < 100 DM"
    contrib.index = [n.split("__", 1)[1].replace("_", " ", 1) if "__" in n else n for n in contrib.index]
    # Keep only meaningful contributions (hide near-zero)
    contrib = contrib[contrib.abs() > 0.05]
    return contrib.sort_values(ascending=False).head(top), contrib.sort_values().head(top)


st.title("🏦 Loan Default Risk Predictor")
st.caption("A decision-support tool for loan officers. Trained on the German Credit (Statlog) dataset – 1,000 historical loan applications.")

tab_pred, tab_perf, tab_about = st.tabs(["🔮 Predict", "📊 Model performance", "ℹ️ About & limits"])

# ------------------------------------------------------------------ Predict
with tab_pred:
    st.subheader("Applicant details")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Loan**")
        amount = st.number_input("Loan amount (DM)", 250, 20000, 3000, step=100)
        duration = st.slider("Duration (months)", 4, 72, 18)
        purpose = st.selectbox("Purpose", options("purpose"))
        installment_rate = st.slider("Instalment rate (% of disposable income, 1–4)", 1, 4, 3)
        other_installment_plans = st.selectbox("Other instalment plans", options("other_installment_plans"))
    with c2:
        st.markdown("**Financial profile**")
        status = st.selectbox("Checking-account status", options("status"))
        savings = st.selectbox("Savings", options("savings"))
        credit_history = st.selectbox("Credit history", options("credit_history"))
        number_credits = st.slider("Existing credits at this bank", 1, 4, 1)
        other_debtors = st.selectbox("Other debtors / guarantors", options("other_debtors"))
        property_ = st.selectbox("Property", options("property"))
    with c3:
        st.markdown("**Personal**")
        age = st.slider("Age", 18, 75, 35)
        employment_duration = st.selectbox("Employment duration", options("employment_duration"))
        job = st.selectbox("Job", options("job"))
        housing = st.selectbox("Housing", options("housing"))
        present_residence = st.slider("Years at present residence (1–4 scale)", 1, 4, 2)
        personal_status_sex = st.selectbox("Personal status / sex", options("personal_status_sex"))
        people_liable = st.slider("People liable for maintenance", 1, 2, 1)
        telephone = st.selectbox("Telephone", options("telephone"))
        foreign_worker = st.selectbox("Foreign worker", options("foreign_worker"))

    row = pd.DataFrame([{
        "duration": duration, "amount": amount, "installment_rate": installment_rate,
        "present_residence": present_residence, "age": age, "number_credits": number_credits,
        "people_liable": people_liable, "status": status, "credit_history": credit_history,
        "purpose": purpose, "savings": savings, "employment_duration": employment_duration,
        "personal_status_sex": personal_status_sex, "other_debtors": other_debtors,
        "property": property_, "other_installment_plans": other_installment_plans,
        "housing": housing, "job": job, "telephone": telephone, "foreign_worker": foreign_worker,
    }])[RAW_INPUTS]

    if st.button("Assess risk", type="primary", width="stretch"):
        p = float(pipe.predict_proba(row)[0, 1])
        flagged = p >= THRESH
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.metric("Estimated default probability", f"{p:.0%}")
            st.progress(min(p, 1.0))
            st.caption(f"Decision threshold: {THRESH:.0%} (tuned so a missed defaulter costs 5× a wrongly rejected applicant)")
        with right:
            if flagged:
                st.error("⚠️ **HIGH RISK – recommend manual review / further checks**")
            else:
                st.success("✅ **LOWER RISK – within acceptable range**")
            ex = explain(row)
            if ex is not None:
                up, down = ex
                a, b = st.columns(2)
                with a:
                    st.markdown("**Factors raising risk**")
                    for k, v in up[up > 0].items():
                        st.write(f"🔺 {k}")
                with b:
                    st.markdown("**Factors lowering risk**")
                    for k, v in down[down < 0].items():
                        st.write(f"🟢 {k}")
        st.info("This score supports, but never replaces, a loan officer's judgement. Do not use it for automatic rejection.")

# ------------------------------------------------------------------ Performance
with tab_perf:
    st.subheader("How well does the model work? (held-out test set, 200 applicants)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall (defaulters caught)", f"{metrics['recall']:.0%}")
    m2.metric("Precision", f"{metrics['precision']:.0%}")
    m3.metric("F1-score", f"{metrics['f1']:.2f}")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")
    saved = 1 - metrics["test_cost"] / metrics["cost_if_approve_all"]
    st.success(f"💰 Business impact: expected cost is **{metrics['test_cost']}** vs **{metrics['cost_if_approve_all']}** if every applicant were approved – a **{saved:.0%} reduction** "
               f"(cost = 5 × missed defaulters + 1 × wrongly rejected good customers).")
    st.write(f"Model: **{metrics['model']}** · threshold **{metrics['threshold']:.2f}** · "
             f"caught {metrics['tp']} of {metrics['tp'] + metrics['fn']} defaulters, but flagged {metrics['fp']} good applicants for review.")
    img = BASE / "images"
    if (img / "08_confusion_roc.png").exists():
        st.image(str(img / "08_confusion_roc.png"), width="stretch")
    c1, c2 = st.columns(2)
    if (img / "10_feature_importance.png").exists():
        c1.image(str(img / "10_feature_importance.png"), caption="What drives the model", width="stretch")
    if (img / "09_model_comparison.png").exists():
        c2.image(str(img / "09_model_comparison.png"), caption="Model comparison", width="stretch")

# ------------------------------------------------------------------ About
with tab_about:
    st.markdown("""
### Problem
Loan officers must decide quickly and consistently which applicants are likely to default.

### Approach
Cleaned and explored 1,000 loan applications, engineered 5 features (monthly payment, log-amount, payment burden, long-loan flag, age group),
compared Logistic Regression, Random Forest and Gradient Boosting, and tuned the decision threshold on a **business cost** rather than accuracy.

### Limitations – please read
- Small, historical (1990s German bank) dataset: not suitable for production use without fresh local data.
- Recall is prioritised, so the tool **over-flags** (precision is modest). Flagged ≠ rejected; it means *review*.
- Dataset includes sensitive attributes (age, personal status/sex, foreign worker). A fairness audit is required before any real deployment.
- Currency units are Deutsche Marks (DM) as in the original data.
""")
