"""Day 1 training script: EDA figures, Task 2 pipeline, and Task 3(a) Logistic Regression baseline.

Run from the project root with:
    .venv\\Scripts\\python.exe -m src.train
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
    load_raw_dataset,
    split_features_target,
    stratified_train_val_test_split,
)
from src.evaluation import evaluate_binary_classifier
from src.preprocessing import build_logistic_regression_pipeline

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


def generate_eda_artefacts(df):
    """Generate and save Day 1 EDA charts and summary statistics."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Target class distribution bar chart
    target_counts = df[TARGET_COL].value_counts().sort_index()
    target_pct = (target_counts / len(df) * 100).round(2)

    plt.figure(figsize=(6.8, 4.8))
    bars = plt.bar(
        ["Non-default (0)", "Default (1)"],
        target_counts.values,
        color=["#2b8cbe", "#e34a33"],
        width=0.55,
        edgecolor="black",
    )
    for bar, count, pct in zip(bars, target_counts.values, target_pct.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 450,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    plt.ylim(0, target_counts.max() * 1.18)
    plt.ylabel("Number of Clients")
    plt.title("Target Class Distribution (default.payment.next.month)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_target_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Key numerical feature distributions (2x2 grid)
    num_plot_cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col, color in zip(axes.ravel(), num_plot_cols, palette):
        sns.histplot(df[col], bins=40, kde=True, color=color, ax=ax)
        ax.set_title(f"Distribution of {col}", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    fig.suptitle("Key Numerical Feature Distributions", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_numerical_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Default rates by SEX, EDUCATION, MARRIAGE, and PAY_0
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sex_rate = df.groupby("SEX")[TARGET_COL].mean().mul(100)
    sex_labels = ["Male (1)", "Female (2)"]
    sns.barplot(x=sex_labels, y=sex_rate.values, hue=sex_labels, palette=["#386cb0", "#f0027f"], legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Default Rate (%) by Sex", fontweight="bold")
    axes[0, 0].set_ylabel("Default Rate (%)")
    for idx, val in enumerate(sex_rate.values):
        axes[0, 0].text(idx, val + 0.6, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[0, 0].set_ylim(0, max(sex_rate.values) * 1.2)

    edu_rate = df.groupby("EDUCATION")[TARGET_COL].mean().mul(100)
    edu_x = [str(c) for c in edu_rate.index]
    sns.barplot(x=edu_x, y=edu_rate.values, hue=edu_x, palette="viridis", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Default Rate (%) by Raw EDUCATION Code (0, 5, 6 Undocumented)", fontweight="bold")
    axes[0, 1].set_xlabel("EDUCATION Code")
    axes[0, 1].set_ylabel("Default Rate (%)")
    axes[0, 1].set_ylim(0, max(edu_rate.values) * 1.2)

    mar_rate = df.groupby("MARRIAGE")[TARGET_COL].mean().mul(100)
    mar_x = [str(c) for c in mar_rate.index]
    sns.barplot(x=mar_x, y=mar_rate.values, hue=mar_x, palette="Set2", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Default Rate (%) by Raw MARRIAGE Code (0 Undocumented)", fontweight="bold")
    axes[1, 0].set_xlabel("MARRIAGE Code")
    axes[1, 0].set_ylabel("Default Rate (%)")
    axes[1, 0].set_ylim(0, max(mar_rate.values) * 1.2)

    pay0_rate = df.groupby("PAY_0")[TARGET_COL].mean().mul(100)
    pay0_x = [str(c) for c in pay0_rate.index]
    sns.barplot(x=pay0_x, y=pay0_rate.values, hue=pay0_x, palette="rocket_r", legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Default Rate (%) by Most Recent Repayment Status (PAY_0)", fontweight="bold")
    axes[1, 1].set_xlabel("PAY_0 Status")
    axes[1, 1].set_ylabel("Default Rate (%)")
    axes[1, 1].set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_categorical_default_rates.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Correlation heatmap (excluding customer ID)
    corr_matrix = df.drop(columns=["ID"]).corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    plt.figure(figsize=(14, 11))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.4,
    )
    plt.title("Feature Correlation Heatmap (Excluding Customer ID)", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save summary statistics CSV and EDA summary JSON
    df.drop(columns=["ID"]).describe().T.round(2).to_csv(RESULTS_DIR / "eda_descriptive_statistics.csv")

    eda_summary = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rows_excluding_id": int(df.drop(columns=["ID"]).duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_percentages": {str(k): float(v) for k, v in target_pct.items()},
        "undocumented_education_counts": {str(code): int((df["EDUCATION"] == code).sum()) for code in [0, 5, 6]},
        "undocumented_marriage_zero_count": int((df["MARRIAGE"] == 0).sum()),
    }
    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


def main():
    """Run Day 1 end-to-end: EDA, stratified split, pipeline, and Logistic Regression baseline."""
    print("=" * 65)
    print("CS4232 DAY 1 – EDA, DATA PREPARATION & LOGISTIC REGRESSION BASELINE")
    print("=" * 65)

    # 1. Load dataset
    df = load_raw_dataset()
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 2. Generate EDA figures and tables
    eda_summary = generate_eda_artefacts(df)
    print("Generated EDA figures and summary tables in reports/figures/ and reports/results/.")
    print(f"Target distribution: {eda_summary['target_counts']} ({eda_summary['target_percentages']}%)")

    # 3. Separate features/target (dropping ID) and split 70 / 15 / 15
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_train_val_test_split(
        X, y, random_state=RANDOM_STATE
    )

    split_summary = {
        "random_state": RANDOM_STATE,
        "train": {"n_samples": int(len(X_train)), "default_count": int(y_train.sum()), "default_rate_pct": round(float(y_train.mean() * 100), 2)},
        "validation": {"n_samples": int(len(X_val)), "default_count": int(y_val.sum()), "default_rate_pct": round(float(y_val.mean() * 100), 2)},
        "test": {"n_samples": int(len(X_test)), "default_count": int(y_test.sum()), "default_rate_pct": round(float(y_test.mean() * 100), 2)},
    }
    with open(RESULTS_DIR / "data_split_summary.json", "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)

    print("\nStratified Data Split Summary:")
    for split_name in ["train", "validation", "test"]:
        s = split_summary[split_name]
        print(f"  {split_name.capitalize():10s}: {s['n_samples']:5,d} rows | Defaults: {s['default_count']:4,d} ({s['default_rate_pct']:.2f}%)")

    # 4. Fit Logistic Regression baseline pipeline on training data ONLY
    pipeline = build_logistic_regression_pipeline(random_state=RANDOM_STATE)
    pipeline.fit(X_train, y_train)

    # 5. Evaluate on validation data ONLY at threshold 0.5 (test set stays untouched)
    metrics = evaluate_binary_classifier(
        model=pipeline,
        X_val=X_val,
        y_val=y_val,
        model_name="Logistic Regression Baseline",
        threshold=0.5,
        figures_dir=FIGURES_DIR,
        results_dir=RESULTS_DIR,
        file_prefix="logreg_baseline",
    )

    print("\nLogistic Regression Baseline – Validation Metrics (Threshold = 0.5):")
    print(f"  Recall (Default Class 1):    {metrics['recall_default_class_1']:.4f}")
    print(f"  Precision (Default Class 1): {metrics['precision_default_class_1']:.4f}")
    print(f"  F1-Score (Default Class 1):  {metrics['f1_score_default_class_1']:.4f}")
    print(f"  ROC-AUC:                     {metrics['roc_auc']:.4f}")
    print(f"  Accuracy (reference):        {metrics['accuracy']:.4f}")
    print(f"  Confusion Matrix:            {metrics['confusion_matrix']}")
    print("\nClassification Report (Validation Set):")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
