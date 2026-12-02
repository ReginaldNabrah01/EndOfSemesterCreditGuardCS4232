"""CREDITGUARD - Intelligent Credit Risk Assessment System (CS4232 Track A).

Run locally from the project root with:
    streamlit run app.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure the project root is on sys.path so joblib can find src.preprocessing when loading the pipeline
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Relative paths to the saved best model pipeline and metadata config
MODEL_PATH = PROJECT_ROOT / "models" / "best_credit_default_pipeline.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"

# Configure Streamlit page title, layout, and sidebar state
st.set_page_config(
    page_title="CREDITGUARD - Credit Risk Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Official UCI categorical coding maps (human-readable label -> exact integer code)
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

# Official UCI repayment status options (label -> exact integer code)
PAY_STATUS_OPTIONS = {
    "No consumption / zero bill (-2)": -2,
    "Paid duly in full (-1)": -1,
    "Revolving credit paid on time (0)": 0,
    "Payment delay for 1 month (1)": 1,
    "Payment delay for 2 months (2)": 2,
    "Payment delay for 3 months (3)": 3,
    "Payment delay for 4 months (4)": 4,
    "Payment delay for 5 months (5)": 5,
    "Payment delay for 6 months (6)": 6,
    "Payment delay for 7 months (7)": 7,
    "Payment delay for 8 months (8)": 8,
}


@st.cache_resource
def load_model_and_config():
    """Load the saved fitted scikit-learn Pipeline and model_config.json once and cache them."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model pipeline not found at: {MODEL_PATH}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Model configuration file not found at: {CONFIG_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return pipeline, config


def validate_borrower_inputs(record):
    """Validate borrower input values before passing them to the machine learning pipeline."""
    errors = []
    if record["LIMIT_BAL"] <= 0:
        errors.append("Credit Limit (LIMIT_BAL) must be greater than 0.")
    if not (18 <= record["AGE"] <= 100):
        errors.append("Borrower Age (AGE) must be between 18 and 100.")
    for i in range(1, 7):
        if record[f"PAY_AMT{i}"] < 0:
            errors.append(f"Payment Amount Month {i} (PAY_AMT{i}) cannot be negative.")
    return errors


def predict_default_risk(pipeline, config, input_record):
    """Run the fitted pipeline on one borrower record and apply the frozen decision threshold."""
    # Build a 1-row DataFrame with the EXACT column names and order expected by the pipeline
    expected_features = config["input_features"]
    input_df = pd.DataFrame([[input_record[col] for col in expected_features]], columns=expected_features)

    # Find the exact column index for Class 1 (Default) from the classifier's classes_ attribute
    classifier = pipeline.named_steps["classifier"]
    class_list = list(classifier.classes_)
    if 1 not in class_list:
        raise ValueError(f"Default class (1) not found in classifier classes: {class_list}")
    default_class_index = class_list.index(1)

    # Get predicted probability for Class 1 (Default) and apply the frozen decision threshold
    prob_default = float(pipeline.predict_proba(input_df)[0, default_class_index])
    threshold = float(config["selected_threshold"])
    predicted_class = 1 if prob_default >= threshold else 0

    return {
        "predicted_class": predicted_class,
        "predicted_label": config["target_classes"][str(predicted_class)],
        "prob_default": prob_default,
        "threshold": threshold,
        "input_df": input_df,
    }


def render_risk_chart(prob_default, threshold):
    """Draw a clean horizontal probability bar comparing predicted risk against the decision threshold."""
    fig, ax = plt.subplots(figsize=(7.2, 1.8))
    bar_color = "#d9534f" if prob_default >= threshold else "#2e8b57"
    ax.barh(["Default Risk"], [prob_default * 100], color=bar_color, height=0.45, edgecolor="black")
    ax.axvline(threshold * 100, color="#1f2937", linestyle="--", linewidth=2.0, label=f"Decision Threshold ({threshold:.2%})")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Estimated Probability of Default (%)")
    ax.text(min(prob_default * 100 + 2, 84), 0, f"{prob_default:.2%}", va="center", fontweight="bold", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def main():
    # Load model pipeline and metadata safely with clear error reporting
    try:
        pipeline, config = load_model_and_config()
    except Exception as exc:
        st.error(f"Could not load the trained credit risk model: {exc}")
        st.stop()

    # Sidebar quick summary
    with st.sidebar:
        st.title("🛡️ CREDITGUARD")
        st.caption("CS4232 Machine Learning - Track A (FinTech)")
        st.divider()
        st.markdown("**Active Model:** " + config["best_model_name"])
        st.markdown(f"**Frozen Threshold:** `{config['selected_threshold']:.2f}`")
        st.markdown("**Primary Metric:** Recall (Class 1)")
        eval_ref = config.get("evaluation_reference", {})
        test_ref = eval_ref.get("test_threshold_0_12", {})
        if test_ref:
            st.markdown(f"**Test Recall:** `{test_ref.get('overall_recall', 0):.4f}`")
            st.markdown(f"**Test ROC-AUC:** `{test_ref.get('overall_roc_auc', 0):.4f}`")
        st.divider()
        st.info(
            "Decision-support tool only. Predictions must be reviewed by a qualified loan officer "
            "and must not be used for automatic loan denial."
        )

    # ------------------------------------------------------------------
    # SECTION 1: PROJECT OVERVIEW
    # ------------------------------------------------------------------
    st.title("CREDITGUARD - Intelligent Credit Risk Assessment System")
    st.subheader("1. Project Overview")
    st.markdown(
        "CREDITGUARD supports loan officers at DataHarbor Analytics' microfinance client by estimating "
        "whether an active borrower is likely to default on their next monthly credit repayment "
        "(`default.payment.next.month`: **0 = Non-default**, **1 = Default**). "
        "The model is a tuned **Gradient Boosting Classifier** trained on the official UCI Default of Credit Card Clients "
        "dataset (30,000 clients) using a leakage-free scikit-learn preprocessing pipeline and a validation-selected "
        "decision threshold of **0.12** (maximising F2-score to prioritise catching actual defaulters early)."
    )
    st.warning(
        "**Decision-Support Notice:** This system provides early-warning risk estimates to help loan officers "
        "prioritise supportive outreach (such as reminders or repayment restructuring). It is **not** an automated "
        "loan approval or rejection system."
    )

    st.divider()

    # ------------------------------------------------------------------
    # SECTIONS 2 & 3: BORROWER INFORMATION & REPAYMENT HISTORY FORM
    # ------------------------------------------------------------------
    with st.form("borrower_assessment_form"):
        st.subheader("2. Borrower Information")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            limit_bal = st.number_input(
                "Credit Limit (LIMIT_BAL)",
                min_value=1000.0,
                max_value=2000000.0,
                value=120000.0,
                step=10000.0,
                help="Total credit limit granted to the borrower (NT dollars).",
            )
        with col2:
            sex_label = st.selectbox("Sex (SEX)", list(SEX_OPTIONS.keys()), index=1)
        with col3:
            edu_label = st.selectbox("Education (EDUCATION)", list(EDUCATION_OPTIONS.keys()), index=1)
        with col4:
            mar_label = st.selectbox("Marital Status (MARRIAGE)", list(MARRIAGE_OPTIONS.keys()), index=1)
        with col5:
            age = st.number_input("Age (AGE)", min_value=18, max_value=100, value=32, step=1)

        st.divider()
        st.subheader("3. Repayment History (Past 6 Months)")
        st.caption(
            "Enter the borrower's repayment status (PAY_0 = most recent month through PAY_6 = 6 months ago), "
            "monthly bill statement amounts (BILL_AMT1 to BILL_AMT6), and monthly payment amounts (PAY_AMT1 to PAY_AMT6)."
        )

        # Repayment Status selectors (PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6)
        st.markdown("**Repayment Status (`PAY_0` to `PAY_6`)**")
        pay_cols = st.columns(3)
        pay_field_names = [
            ("PAY_0", "Month 1 - Most Recent (PAY_0)"),
            ("PAY_2", "Month 2 (PAY_2)"),
            ("PAY_3", "Month 3 (PAY_3)"),
            ("PAY_4", "Month 4 (PAY_4)"),
            ("PAY_5", "Month 5 (PAY_5)"),
            ("PAY_6", "Month 6 - Oldest (PAY_6)"),
        ]
        pay_status_values = {}
        pay_keys = list(PAY_STATUS_OPTIONS.keys())
        for idx, (field_key, label) in enumerate(pay_field_names):
            with pay_cols[idx % 3]:
                selected_lbl = st.selectbox(label, pay_keys, index=2, key=f"sel_{field_key}")
                pay_status_values[field_key] = PAY_STATUS_OPTIONS[selected_lbl]

        # Monthly Bill Statement Amounts (BILL_AMT1 to BILL_AMT6)
        st.markdown("**Monthly Bill Statement Amounts (`BILL_AMT1` to `BILL_AMT6`)**")
        bill_cols = st.columns(3)
        bill_values = {}
        for i in range(1, 7):
            with bill_cols[(i - 1) % 3]:
                bill_values[f"BILL_AMT{i}"] = st.number_input(
                    f"Bill Amount Month {i} (BILL_AMT{i})",
                    min_value=-500000.0,
                    max_value=2000000.0,
                    value=25000.0,
                    step=1000.0,
                    key=f"num_BILL_AMT{i}",
                )

        # Monthly Payment Amounts (PAY_AMT1 to PAY_AMT6)
        st.markdown("**Monthly Payment Amounts (`PAY_AMT1` to `PAY_AMT6`)**")
        pamt_cols = st.columns(3)
        pay_amt_values = {}
        for i in range(1, 7):
            with pamt_cols[(i - 1) % 3]:
                pay_amt_values[f"PAY_AMT{i}"] = st.number_input(
                    f"Payment Amount Month {i} (PAY_AMT{i})",
                    min_value=0.0,
                    max_value=2000000.0,
                    value=2500.0,
                    step=500.0,
                    key=f"num_PAY_AMT{i}",
                )

        submitted = st.form_submit_button("Assess Credit Default Risk", type="primary", width="stretch")

    # ------------------------------------------------------------------
    # SECTION 4: CREDIT RISK ASSESSMENT OUTPUT
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("4. Credit Risk Assessment")

    if submitted:
        # Assemble all 23 features into one dictionary
        borrower_record = {
            "LIMIT_BAL": float(limit_bal),
            "SEX": SEX_OPTIONS[sex_label],
            "EDUCATION": EDUCATION_OPTIONS[edu_label],
            "MARRIAGE": MARRIAGE_OPTIONS[mar_label],
            "AGE": int(age),
            **pay_status_values,
            **bill_values,
            **pay_amt_values,
        }

        # Validate inputs before running prediction
        validation_errors = validate_borrower_inputs(borrower_record)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
        else:
            try:
                result = predict_default_risk(pipeline, config, borrower_record)
                pred_class = result["predicted_class"]
                pred_label = result["predicted_label"]
                prob_default = result["prob_default"]
                threshold = result["threshold"]

                # Top KPI cards
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Class", f"{pred_class} ({pred_label})")
                m2.metric("Estimated Default Probability", f"{prob_default:.2%}")
                m3.metric("Selected Decision Threshold", f"{threshold:.2%}")

                # Risk probability bar chart
                fig = render_risk_chart(prob_default, threshold)
                st.pyplot(fig)
                plt.close(fig)

                # Clear plain-English explanation for loan officers
                if pred_class == 1:
                    st.error(
                        f"**High Risk Alert (Class 1 - Default):** The model estimates a **{prob_default:.2%}** "
                        f"probability of default next month, which meets or exceeds the selected decision threshold "
                        f"of **{threshold:.2%}**. Recommended action: prioritise early loan-officer outreach "
                        "(e.g., payment reminder, repayment check-in, or restructuring support)."
                    )
                else:
                    st.success(
                        f"**Lower Risk (Class 0 - Non-default):** The model estimates a **{prob_default:.2%}** "
                        f"probability of default next month, which is below the selected decision threshold of "
                        f"**{threshold:.2%}**. Recommended action: continue standard account monitoring."
                    )

                with st.expander("View Submitted Feature Payload (23 Model Inputs)"):
                    st.dataframe(result["input_df"], width="stretch")
            except Exception as exc:
                st.error(f"An error occurred while generating the prediction: {exc}")
    else:
        st.info("Fill in the borrower details above and click **Assess Credit Default Risk** to run the model.")

    # ------------------------------------------------------------------
    # SECTION 5: MODEL INFORMATION AND LIMITATIONS
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("5. Model Information and Limitations")

    eval_ref = config.get("evaluation_reference", {})
    val_def = eval_ref.get("validation_threshold_0_50", {})
    val_tun = eval_ref.get("validation_threshold_0_12", {})
    test_tun = eval_ref.get("test_threshold_0_12", {})

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.markdown("**Model & Preprocessing Summary**")
        st.markdown(f"- **Algorithm:** {config['best_model_name']}")
        st.markdown(f"- **Target Variable:** `{config['target_variable']}` (0 = Non-default, 1 = Default)")
        st.markdown(f"- **Cleaning:** {config['preprocessing']['cleaning']}")
        st.markdown(f"- **Scaling:** {config['preprocessing']['numerical_scaler']}")
        st.markdown(f"- **Encoding:** {config['preprocessing']['categorical_encoder']}")
        st.markdown("- **Top 5 Predictive Drivers (Permutation Importance on Recall):** `PAY_0`, `PAY_2`, `BILL_AMT1`, `PAY_3`, `PAY_6`.")

    with info_col2:
        st.markdown("**Verified Evaluation Metrics**")
        summary_rows = [
            {"Evaluation": "Validation (Default 0.50)", "Recall": val_def.get("recall"), "Precision": val_def.get("precision"), "F1": val_def.get("f1_score"), "F2": val_def.get("f2_score")},
            {"Evaluation": "Validation (Tuned 0.12)", "Recall": val_tun.get("recall"), "Precision": val_tun.get("precision"), "F1": val_tun.get("f1_score"), "F2": val_tun.get("f2_score")},
            {"Evaluation": "Untouched Test (Tuned 0.12)", "Recall": test_tun.get("overall_recall"), "Precision": test_tun.get("overall_precision"), "F1": test_tun.get("overall_f1_score"), "F2": test_tun.get("overall_f2_score")},
        ]
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
        st.caption(
            f"Gender Fairness Audit (Test Set, Threshold 0.12): Male Recall = {test_tun.get('male_recall', 0):.4f}, "
            f"Female Recall = {test_tun.get('female_recall', 0):.4f}, Difference = {test_tun.get('recall_difference', 0):.4f}."
        )

    st.markdown(
        "**Limitations & Responsible AI Disclaimer:** "
        "This model was trained on historical Taiwanese credit card records (2005 UCI dataset) and should be recalibrated "
        "on local Ghanaian microfinance data before live commercial use. Because the 0.12 threshold prioritises high Recall "
        "(catching ~85% of defaulters), Precision is roughly 32%, meaning many flagged clients will not default. "
        "All alerts must therefore be treated as supportive early-warning signals reviewed by human loan officers."
    )


if __name__ == "__main__":
    main()
