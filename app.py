"""Simple Streamlit web app for CS4232 Credit Card Default Prediction (Track A).

Run locally with:
    streamlit run app.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Add the project root to sys.path so joblib can load the saved pipeline's cleaning function
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Paths to the saved best model pipeline and metadata config
MODEL_PATH = PROJECT_ROOT / "models" / "best_credit_default_pipeline.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"

# Use a simple centered page layout (no emojis or heavy styling)
st.set_page_config(
    page_title="CS4232 Credit Risk Prediction",
    layout="centered",
)

# Clean, easy-to-read font and prevent metric values (like "0 (Non-default)") from being cut off
st.markdown(
    """
    <style>
        html, body, [class*="css"] {
            font-family: "Segoe UI", "Roboto", "Helvetica Neue", Arial, sans-serif;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Official UCI categorical codes (display label -> integer code expected by the model)
SEX_OPTIONS = {
    "Male (1)": 1,
    "Female (2)": 2,
}

EDUCATION_OPTIONS = {
    "Graduate School (1)": 1,
    "University (2)": 2,
    "High School (3)": 3,
    "Others (4)": 4,
}

MARRIAGE_OPTIONS = {
    "Married (1)": 1,
    "Single (2)": 2,
    "Others (3)": 3,
}

PAY_STATUS_OPTIONS = {
    "No consumption (-2)": -2,
    "Paid duly (-1)": -1,
    "Revolving credit paid on time (0)": 0,
    "1 month delay (1)": 1,
    "2 months delay (2)": 2,
    "3 months delay (3)": 3,
    "4 months delay (4)": 4,
    "5 months delay (5)": 5,
    "6 months delay (6)": 6,
    "7 months delay (7)": 7,
    "8 months delay (8)": 8,
}


@st.cache_resource
def load_model_and_config():
    """Load the saved Gradient Boosting pipeline and model_config.json once."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return pipeline, config


def validate_borrower_inputs(record):
    """Check that numeric inputs fall within sensible bounds before predicting."""
    errors = []
    if record["LIMIT_BAL"] <= 0:
        errors.append("Credit Limit (LIMIT_BAL) must be greater than 0.")
    if not (18 <= record["AGE"] <= 100):
        errors.append("Age (AGE) must be between 18 and 100.")
    for i in range(1, 7):
        if record[f"PAY_AMT{i}"] < 0:
            errors.append(f"Payment Amount Month {i} (PAY_AMT{i}) cannot be negative.")
    return errors


def predict_default_risk(pipeline, config, input_record):
    """Run the fitted pipeline on one borrower and apply the saved decision threshold."""
    # Build a 1-row DataFrame with the exact 23 columns in the order used during training
    expected_features = config["input_features"]
    input_df = pd.DataFrame([[input_record[col] for col in expected_features]], columns=expected_features)

    # Look up which probability column belongs to Class 1 (Default) using classifier.classes_
    classifier = pipeline.named_steps["classifier"]
    class_list = list(classifier.classes_)
    if 1 not in class_list:
        raise ValueError(f"Default class (1) not found in classifier classes: {class_list}")
    default_idx = class_list.index(1)

    # Calculate probability of default and compare against the frozen threshold (0.12)
    prob_default = float(pipeline.predict_proba(input_df)[0, default_idx])
    threshold = float(config["selected_threshold"])
    predicted_class = 1 if prob_default >= threshold else 0

    return {
        "predicted_class": predicted_class,
        "predicted_label": config["target_classes"][str(predicted_class)],
        "prob_default": prob_default,
        "threshold": threshold,
        "input_df": input_df,
    }


def main():
    # Load the trained model and configuration safely
    try:
        pipeline, config = load_model_and_config()
    except Exception as exc:
        st.error(f"Error loading model files: {exc}")
        st.stop()

    # ------------------------------------------------------------------
    # 1. Project Overview
    # ------------------------------------------------------------------
    st.title("Credit Card Default Prediction")
    st.caption("CS4232 Machine Learning Examination - Track A (Credit Risk) | Academic City University")

    st.header("1. Project Overview")
    st.write(
        "This web application predicts whether a borrower is likely to default on their next monthly "
        "credit payment (0 = Non-default, 1 = Default). It uses my tuned Gradient Boosting pipeline "
        "trained on the UCI Default of Credit Card Clients dataset (30,000 clients) with a decision "
        "threshold of 0.12 selected on the validation set to prioritise Recall on the default class."
    )
    st.caption(
        "Note: Predictions are intended only as decision support for loan officers and should not be "
        "used for automatic loan approval or rejection."
    )

    # ------------------------------------------------------------------
    # 2. Borrower Information & 3. Repayment History
    # ------------------------------------------------------------------
    with st.form("borrower_form"):
        st.header("2. Borrower Information")
        c1, c2 = st.columns(2)
        with c1:
            limit_bal = st.number_input("Credit Limit (LIMIT_BAL)", min_value=1000.0, max_value=2000000.0, value=120000.0, step=10000.0)
            sex_label = st.selectbox("Sex (SEX)", list(SEX_OPTIONS.keys()), index=1)
            edu_label = st.selectbox("Education (EDUCATION)", list(EDUCATION_OPTIONS.keys()), index=1)
        with c2:
            age = st.number_input("Age (AGE)", min_value=18, max_value=100, value=32, step=1)
            mar_label = st.selectbox("Marital Status (MARRIAGE)", list(MARRIAGE_OPTIONS.keys()), index=1)

        st.header("3. Repayment History (Past 6 Months)")
        st.write("Enter the borrower's repayment status, monthly bill amounts, and monthly payment amounts.")

        # Repayment status (PAY_0, PAY_2 to PAY_6)
        st.subheader("Repayment Status")
        pay_fields = [
            ("PAY_0", "Month 1 - Most Recent (PAY_0)"),
            ("PAY_2", "Month 2 (PAY_2)"),
            ("PAY_3", "Month 3 (PAY_3)"),
            ("PAY_4", "Month 4 (PAY_4)"),
            ("PAY_5", "Month 5 (PAY_5)"),
            ("PAY_6", "Month 6 (PAY_6)"),
        ]
        pay_cols = st.columns(2)
        pay_keys = list(PAY_STATUS_OPTIONS.keys())
        pay_values = {}
        for idx, (col_name, label) in enumerate(pay_fields):
            with pay_cols[idx % 2]:
                chosen = st.selectbox(label, pay_keys, index=2, key=f"sel_{col_name}")
                pay_values[col_name] = PAY_STATUS_OPTIONS[chosen]

        # Monthly bill statement amounts (BILL_AMT1 to BILL_AMT6)
        st.subheader("Monthly Bill Amounts")
        bill_cols = st.columns(2)
        bill_values = {}
        for i in range(1, 7):
            with bill_cols[(i - 1) % 2]:
                bill_values[f"BILL_AMT{i}"] = st.number_input(
                    f"Bill Amount Month {i} (BILL_AMT{i})",
                    min_value=-500000.0,
                    max_value=2000000.0,
                    value=25000.0,
                    step=1000.0,
                    key=f"bill_{i}",
                )

        # Monthly payment amounts (PAY_AMT1 to PAY_AMT6)
        st.subheader("Monthly Payment Amounts")
        pamt_cols = st.columns(2)
        pamt_values = {}
        for i in range(1, 7):
            with pamt_cols[(i - 1) % 2]:
                pamt_values[f"PAY_AMT{i}"] = st.number_input(
                    f"Payment Amount Month {i} (PAY_AMT{i})",
                    min_value=0.0,
                    max_value=2000000.0,
                    value=2500.0,
                    step=500.0,
                    key=f"pay_{i}",
                )

        submitted = st.form_submit_button("Predict Default Risk")

    # ------------------------------------------------------------------
    # 4. Credit Risk Assessment
    # ------------------------------------------------------------------
    st.header("4. Credit Risk Assessment")

    if submitted:
        borrower_record = {
            "LIMIT_BAL": float(limit_bal),
            "SEX": SEX_OPTIONS[sex_label],
            "EDUCATION": EDUCATION_OPTIONS[edu_label],
            "MARRIAGE": MARRIAGE_OPTIONS[mar_label],
            "AGE": int(age),
            **pay_values,
            **bill_values,
            **pamt_values,
        }

        errors = validate_borrower_inputs(borrower_record)
        if errors:
            for err in errors:
                st.error(err)
        else:
            try:
                result = predict_default_risk(pipeline, config, borrower_record)
                pred_class = result["predicted_class"]
                pred_label = result["predicted_label"]
                prob_default = result["prob_default"]
                threshold = result["threshold"]

                col_a, col_b, col_c = st.columns([1.4, 1, 1])
                col_a.metric("Predicted Class", f"{pred_class} ({pred_label})")
                col_b.metric("Default Probability", f"{prob_default:.2%}")
                col_c.metric("Decision Threshold", f"{threshold:.2%}")

                st.progress(min(max(prob_default, 0.0), 1.0))

                if pred_class == 1:
                    st.warning(
                        f"The estimated default probability ({prob_default:.2%}) is at or above the "
                        f"selected threshold ({threshold:.2%}). A loan officer should review this account "
                        "for early outreach."
                    )
                else:
                    st.success(
                        f"The estimated default probability ({prob_default:.2%}) is below the "
                        f"selected threshold ({threshold:.2%}). Standard monitoring is sufficient."
                    )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    else:
        st.write("Enter borrower details above and click **Predict Default Risk** to view the result.")

    # ------------------------------------------------------------------
    # 5. Model Information and Limitations
    # ------------------------------------------------------------------
    st.header("5. Model Information and Limitations")
    eval_ref = config.get("evaluation_reference", {})
    val_tun = eval_ref.get("validation_threshold_0_12", {})
    test_tun = eval_ref.get("test_threshold_0_12", {})

    st.write(
        f"- **Selected Model:** {config['best_model_name']} (5-fold CV Recall: {eval_ref.get('best_5fold_cv_recall', 0):.4f})\n"
        f"- **Decision Threshold:** {config['selected_threshold']:.2f} (chosen by maximising validation F2-score)\n"
        f"- **Validation Performance (Threshold 0.12):** Recall = {val_tun.get('recall', 0):.4f}, Precision = {val_tun.get('precision', 0):.4f}, F2 = {val_tun.get('f2_score', 0):.4f}\n"
        f"- **Untouched Test Performance (Threshold 0.12):** Recall = {test_tun.get('overall_recall', 0):.4f}, ROC-AUC = {test_tun.get('overall_roc_auc', 0):.4f}\n"
        f"- **Gender Fairness Audit (Test Recall):** Male = {test_tun.get('male_recall', 0):.4f}, Female = {test_tun.get('female_recall', 0):.4f} (Difference = {test_tun.get('recall_difference', 0):.4f})\n"
        "- **Top 5 Features (Permutation Importance on Recall):** `PAY_0`, `PAY_2`, `BILL_AMT1`, `PAY_3`, `PAY_6`"
    )
    st.write(
        "**Limitations:** This model was trained on historical UCI credit card data from Taiwan (2005) and "
        "would need retraining on local microfinance data before live commercial use. Because the 0.12 "
        "threshold favours high Recall, Precision is around 32%, so human review is always required."
    )


if __name__ == "__main__":
    main()
