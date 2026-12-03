"""Day 2 experiments for CS4232 Track A:
- Task 3(b): Random Forest & Gradient Boosting with 5-fold Stratified CV
- Task 3(b): Validation comparison of Logistic Regression, Random Forest, and Gradient Boosting
- Task 3(d): Decision-threshold tuning (maximizing F2-score on validation set)
- Task 3(d): Permutation feature importance (top 5 features using recall on validation set)
- Task 4(a): Learning curve (5-fold Stratified CV on training set using recall)
- Task 4(b): Gender-based fairness audit with Fairlearn MetricFrame on untouched test set

Run from the project root with:
    .venv\\Scripts\\python.exe -m src.day2_experiments
"""

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, learning_curve

from src.data_loader import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_raw_dataset,
    split_features_target,
    stratified_train_val_test_split,
)
from src.preprocessing import (
    build_gradient_boosting_pipeline,
    build_random_forest_pipeline,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def compute_validation_metrics(model, X_val, y_val, threshold=0.5):
    """Compute Recall, Precision, F1, F2, ROC-AUC, Accuracy, and confusion matrix on validation data."""
    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "recall": round(float(recall_score(y_val, y_pred, pos_label=1)), 4),
        "precision": round(float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_val, y_pred, beta=2, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def tune_ensemble_model(pipeline, param_distributions, X_train, y_train, cv, n_iter=12):
    """Run RandomizedSearchCV with 5-fold Stratified CV optimizing Recall on Class 1."""
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="recall",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search


def plot_model_comparison(comparison_df, save_path):
    """Plot a grouped bar chart comparing Recall, Precision, F1-score, and ROC-AUC across 3 models."""
    plot_df = comparison_df.melt(
        id_vars="Model",
        value_vars=["Recall (Class 1)", "Precision (Class 1)", "F1-Score (Class 1)", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )

    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="Set2")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    plt.ylim(0, 1.05)
    plt.ylabel("Validation Score (Threshold = 0.50)")
    plt.xlabel("")
    plt.title("Validation Model Comparison: Logistic Regression vs. Random Forest vs. Gradient Boosting", fontweight="bold")
    plt.legend(title="Model", loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_threshold_tradeoff(thresh_df, best_threshold, save_path):
    """Plot Precision, Recall, F1, and F2 across decision thresholds on validation data."""
    plt.figure(figsize=(9.5, 5.5))
    plt.plot(thresh_df["threshold"], thresh_df["recall"], label="Recall (Class 1)", color="#e34a33", linewidth=2.2)
    plt.plot(thresh_df["threshold"], thresh_df["precision"], label="Precision (Class 1)", color="#2b8cbe", linewidth=2.2)
    plt.plot(thresh_df["threshold"], thresh_df["f1_score"], label="F1-Score", color="#31a354", linewidth=1.8, linestyle="--")
    plt.plot(thresh_df["threshold"], thresh_df["f2_score"], label="F2-Score (Selection Metric)", color="#756bb1", linewidth=2.4)

    plt.axvline(0.50, color="gray", linestyle=":", linewidth=1.6, label="Default Threshold (0.50)")
    plt.axvline(best_threshold, color="black", linestyle="-.", linewidth=1.8, label=f"Selected Threshold ({best_threshold:.2f})")

    plt.xlabel("Decision Threshold")
    plt.ylabel("Validation Score")
    plt.title("Precision-Recall and F2 Trade-Off Across Decision Thresholds (Validation Set)", fontweight="bold")
    plt.xlim(thresh_df["threshold"].min(), thresh_df["threshold"].max())
    plt.ylim(0, 1.02)
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_top5_feature_importance(top5_df, model_name, save_path):
    """Plot horizontal bar chart of the 5 most important features (permutation importance on recall)."""
    plot_df = top5_df.sort_values("importance_mean", ascending=True)

    plt.figure(figsize=(8.8, 5.0))
    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="#2b8cbe",
        edgecolor="black",
        capsize=4,
    )
    for idx, row in enumerate(plot_df.itertuples()):
        plt.text(
            row.importance_mean + row.importance_std + 0.002,
            idx,
            f"{row.importance_mean:.4f} (+/- {row.importance_std:.4f})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    plt.xlim(0, (plot_df["importance_mean"] + plot_df["importance_std"]).max() * 1.35)
    plt.xlabel("Mean Decrease in Validation Recall (Permutation Importance)")
    plt.ylabel("Customer Feature")
    plt.title(f"Top 5 Most Important Features - {model_name} (Validation Recall)", fontweight="bold")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_learning_curve_chart(lc_df, model_name, save_path):
    """Plot training vs. 5-fold cross-validation recall across training set sizes."""
    plt.figure(figsize=(8.8, 5.2))

    # Training recall curve and +/- 1 std band
    plt.plot(lc_df["train_size"], lc_df["train_recall_mean"], "o-", color="#1b9e77", linewidth=2.2, label="Training Recall")
    plt.fill_between(
        lc_df["train_size"],
        lc_df["train_recall_mean"] - lc_df["train_recall_std"],
        lc_df["train_recall_mean"] + lc_df["train_recall_std"],
        color="#1b9e77",
        alpha=0.15,
    )

    # Cross-validation recall curve and +/- 1 std band
    plt.plot(lc_df["train_size"], lc_df["cv_recall_mean"], "s-", color="#d95f02", linewidth=2.2, label="5-Fold CV Recall")
    plt.fill_between(
        lc_df["train_size"],
        lc_df["cv_recall_mean"] - lc_df["cv_recall_std"],
        lc_df["cv_recall_mean"] + lc_df["cv_recall_std"],
        color="#d95f02",
        alpha=0.15,
    )

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Recall (Default Class 1)")
    plt.title(f"Learning Curve (5-Fold Stratified CV) - {model_name}", fontweight="bold")
    plt.ylim(0, 1.05)
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fairness_by_sex(fairness_df, overall_recall, threshold, save_path):
    """Plot group-specific test recall by SEX with sample sizes annotated."""
    plt.figure(figsize=(7.2, 4.8))
    bars = plt.bar(
        fairness_df["group_label"],
        fairness_df["recall"],
        color=["#386cb0", "#f0027f"],
        width=0.5,
        edgecolor="black",
    )
    plt.axhline(overall_recall, color="black", linestyle="--", linewidth=1.4, label=f"Overall Test Recall ({overall_recall:.4f})")

    for bar, row in zip(bars, fairness_df.itertuples()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"Recall: {row.recall:.4f}\n(n = {row.n_samples:,}, defaults = {row.n_defaults:,})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.ylim(0, min(1.05, fairness_df["recall"].max() + 0.18))
    plt.ylabel("Test Recall (Default Class 1)")
    plt.title(f"Gender Fairness Audit: Test Recall by SEX (Frozen Threshold = {threshold:.2f})", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("=" * 70)
    print("CS4232 DAY 2 - ENSEMBLES, IMBALANCE, IMPORTANCE, GENERALISATION & FAIRNESS")
    print("=" * 70)

    # 1. Load dataset and recreate the exact Day 1 stratified 70 / 15 / 15 split
    df = load_raw_dataset()
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_train_val_test_split(
        X, y, random_state=RANDOM_STATE
    )
    print(f"Loaded exact Day 1 splits: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")

    # Retrieve Day 1 Logistic Regression validation results
    with open(RESULTS_DIR / "logreg_baseline_metrics.json", "r", encoding="utf-8") as f:
        logreg_metrics = json.load(f)

    # 5-fold stratified cross-validation splitter used strictly on X_train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # TASK 3(b) - A: Random Forest Classifier + 5-Fold Stratified CV
    # ------------------------------------------------------------------
    print("\n[Task 3b] Tuning Random Forest with 5-fold Stratified CV (scoring='recall')...")
    rf_param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 10, 15, 20, 25],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2", 0.5],
    }
    rf_search = tune_ensemble_model(
        build_random_forest_pipeline(random_state=RANDOM_STATE),
        rf_param_grid,
        X_train,
        y_train,
        cv=cv,
        n_iter=12,
    )
    rf_best = rf_search.best_estimator_
    rf_val_metrics = compute_validation_metrics(rf_best, X_val, y_val, threshold=0.5)
    joblib.dump(rf_best, MODELS_DIR / "random_forest_best.joblib")

    pd.DataFrame(rf_search.cv_results_).sort_values("rank_test_score").to_csv(
        RESULTS_DIR / "rf_cv_results.csv", index=False
    )
    rf_summary = {
        "model": "Random Forest (Tuned)",
        "search_method": "RandomizedSearchCV",
        "cv_folds": 5,
        "n_iter": 12,
        "scoring": "recall",
        "param_space": rf_param_grid,
        "best_params": rf_search.best_params_,
        "best_cv_recall": round(float(rf_search.best_score_), 4),
        "validation_metrics_threshold_0_5": rf_val_metrics,
    }
    with open(RESULTS_DIR / "rf_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(rf_summary, f, indent=2)

    print("  RF Best Params:", rf_search.best_params_)
    print(f"  RF Best 5-Fold CV Recall: {rf_summary['best_cv_recall']:.4f}")
    print("  RF Validation (0.5):", rf_val_metrics)

    # ------------------------------------------------------------------
    # TASK 3(b) - B: Gradient Boosting Classifier + 5-Fold Stratified CV
    # ------------------------------------------------------------------
    print("\n[Task 3b] Tuning Gradient Boosting with 5-fold Stratified CV (scoring='recall')...")
    gb_param_grid = {
        "classifier__n_estimators": [100, 150, 200],
        "classifier__learning_rate": [0.03, 0.05, 0.1, 0.15],
        "classifier__max_depth": [3, 4, 5],
        "classifier__subsample": [0.8, 1.0],
        "classifier__min_samples_leaf": [1, 5, 10],
    }
    gb_search = tune_ensemble_model(
        build_gradient_boosting_pipeline(random_state=RANDOM_STATE),
        gb_param_grid,
        X_train,
        y_train,
        cv=cv,
        n_iter=12,
    )
    gb_best = gb_search.best_estimator_
    gb_val_metrics = compute_validation_metrics(gb_best, X_val, y_val, threshold=0.5)
    joblib.dump(gb_best, MODELS_DIR / "gradient_boosting_best.joblib")

    pd.DataFrame(gb_search.cv_results_).sort_values("rank_test_score").to_csv(
        RESULTS_DIR / "gb_cv_results.csv", index=False
    )
    gb_summary = {
        "model": "Gradient Boosting (Tuned)",
        "search_method": "RandomizedSearchCV",
        "cv_folds": 5,
        "n_iter": 12,
        "scoring": "recall",
        "param_space": gb_param_grid,
        "best_params": gb_search.best_params_,
        "best_cv_recall": round(float(gb_search.best_score_), 4),
        "validation_metrics_threshold_0_5": gb_val_metrics,
    }
    with open(RESULTS_DIR / "gb_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(gb_summary, f, indent=2)

    print("  GB Best Params:", gb_search.best_params_)
    print(f"  GB Best 5-Fold CV Recall: {gb_summary['best_cv_recall']:.4f}")
    print("  GB Validation (0.5):", gb_val_metrics)

    # ------------------------------------------------------------------
    # TASK 3(b) - D: Three-Model Validation Comparison (Threshold = 0.5)
    # ------------------------------------------------------------------
    comparison_rows = [
        {
            "Model": "Logistic Regression (Baseline)",
            "Best 5-Fold CV Recall": None,
            "Recall (Class 1)": logreg_metrics["recall_default_class_1"],
            "Precision (Class 1)": logreg_metrics["precision_default_class_1"],
            "F1-Score (Class 1)": logreg_metrics["f1_score_default_class_1"],
            "ROC-AUC": logreg_metrics["roc_auc"],
            "Accuracy (Ref)": logreg_metrics["accuracy"],
        },
        {
            "Model": "Random Forest (Tuned)",
            "Best 5-Fold CV Recall": rf_summary["best_cv_recall"],
            "Recall (Class 1)": rf_val_metrics["recall"],
            "Precision (Class 1)": rf_val_metrics["precision"],
            "F1-Score (Class 1)": rf_val_metrics["f1_score"],
            "ROC-AUC": rf_val_metrics["roc_auc"],
            "Accuracy (Ref)": rf_val_metrics["accuracy"],
        },
        {
            "Model": "Gradient Boosting (Tuned)",
            "Best 5-Fold CV Recall": gb_summary["best_cv_recall"],
            "Recall (Class 1)": gb_val_metrics["recall"],
            "Precision (Class 1)": gb_val_metrics["precision"],
            "F1-Score (Class 1)": gb_val_metrics["f1_score"],
            "ROC-AUC": gb_val_metrics["roc_auc"],
            "Accuracy (Ref)": gb_val_metrics["accuracy"],
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    with open(RESULTS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_rows, f, indent=2)

    plot_model_comparison(comparison_df, FIGURES_DIR / "model_comparison.png")
    print("\n[Task 3b] Validation Comparison Table (Threshold = 0.50):")
    print(comparison_df.to_string(index=False))

    # Select best ensemble model based on validation Recall (with ROC-AUC tie-breaker)
    candidates = [
        ("Random Forest (Tuned)", rf_best, rf_val_metrics, rf_search.best_params_),
        ("Gradient Boosting (Tuned)", gb_best, gb_val_metrics, gb_search.best_params_),
    ]
    best_model_name, best_model, best_default_metrics, best_model_params = max(
        candidates, key=lambda item: (item[2]["recall"], item[2]["roc_auc"])
    )
    print(f"\nSelected Best Model (Validation Recall): {best_model_name}")

    # ------------------------------------------------------------------
    # TASK 3(d) - A: Decision-Threshold Tuning (Maximize F2 on Validation)
    # ------------------------------------------------------------------
    print(f"\n[Task 3d] Running Decision-Threshold Tuning on Validation Set for {best_model_name}...")
    y_val_prob = best_model.predict_proba(X_val)[:, 1]
    thresholds = np.round(np.arange(0.10, 0.71, 0.02), 2)

    thresh_rows = []
    for t in thresholds:
        y_pred_t = (y_val_prob >= t).astype(int)
        thresh_rows.append(
            {
                "threshold": float(t),
                "recall": round(float(recall_score(y_val, y_pred_t, pos_label=1)), 4),
                "precision": round(float(precision_score(y_val, y_pred_t, pos_label=1, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_val, y_pred_t, pos_label=1, zero_division=0)), 4),
                "f2_score": round(float(fbeta_score(y_val, y_pred_t, beta=2, pos_label=1, zero_division=0)), 4),
            }
        )

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(RESULTS_DIR / "threshold_tuning_results.csv", index=False)

    best_thresh_row = thresh_df.loc[thresh_df["f2_score"].idxmax()]
    selected_threshold = float(best_thresh_row["threshold"])
    tuned_val_metrics = compute_validation_metrics(best_model, X_val, y_val, threshold=selected_threshold)

    threshold_summary = {
        "best_model": best_model_name,
        "selection_criterion": "Maximum F2-score on validation set",
        "default_threshold_0_5": best_default_metrics,
        "selected_threshold": selected_threshold,
        "selected_threshold_metrics": tuned_val_metrics,
    }
    with open(RESULTS_DIR / "threshold_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(threshold_summary, f, indent=2)

    plot_threshold_tradeoff(
        thresh_df,
        best_threshold=selected_threshold,
        save_path=FIGURES_DIR / "threshold_precision_recall_comparison.png",
    )
    print(f"  Default (0.50) -> Recall={best_default_metrics['recall']:.4f}, Precision={best_default_metrics['precision']:.4f}, F1={best_default_metrics['f1_score']:.4f}, F2={best_default_metrics['f2_score']:.4f}")
    print(f"  Selected ({selected_threshold:.2f}) -> Recall={tuned_val_metrics['recall']:.4f}, Precision={tuned_val_metrics['precision']:.4f}, F1={tuned_val_metrics['f1_score']:.4f}, F2={tuned_val_metrics['f2_score']:.4f}")
    print("  Selected Confusion Matrix (Validation):", tuned_val_metrics["confusion_matrix"])

    # Save frozen best pipeline and configuration (for Day 2 audit and future deployment)
    joblib.dump(best_model, MODELS_DIR / "best_credit_default_pipeline.joblib")
    model_config = {
        "best_model_name": best_model_name,
        "best_params": best_model_params,
        "selected_threshold": selected_threshold,
        "threshold_selection_criterion": "max_validation_f2",
        "random_state": RANDOM_STATE,
        "primary_metric": "recall_class_1",
    }
    with open(MODELS_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)

    # ------------------------------------------------------------------
    # TASK 3(d) - B: Permutation Feature Importance (Validation, Recall)
    # ------------------------------------------------------------------
    print(f"\n[Task 3d] Computing Permutation Importance on Validation Set (scoring='recall')...")
    perm = permutation_importance(
        best_model,
        X_val,
        y_val,
        scoring="recall",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": X_val.columns,
                "importance_mean": perm.importances_mean.round(4),
                "importance_std": perm.importances_std.round(4),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["rank"] = imp_df.index + 1
    imp_df = imp_df[["rank", "feature", "importance_mean", "importance_std"]]
    imp_df.to_csv(RESULTS_DIR / "feature_importance_full.csv", index=False)

    top5_df = imp_df.head(5).copy()
    top5_df.to_csv(RESULTS_DIR / "top5_feature_importance.csv", index=False)
    plot_top5_feature_importance(
        top5_df,
        model_name=best_model_name,
        save_path=FIGURES_DIR / "best_model_feature_importance.png",
    )
    print("  Top 5 Features (Permutation Importance on Recall):")
    print(top5_df.to_string(index=False))

    # ------------------------------------------------------------------
    # TASK 4(a): Learning Curve (5-Fold Stratified CV on Training Set)
    # ------------------------------------------------------------------
    print(f"\n[Task 4a] Generating Learning Curve on Training Set (5-fold CV, scoring='recall')...")
    train_sizes, train_scores, val_scores = learning_curve(
        clone(best_model),
        X_train,
        y_train,
        cv=cv,
        scoring="recall",
        train_sizes=np.linspace(0.1, 1.0, 6),
        n_jobs=-1,
    )
    lc_df = pd.DataFrame(
        {
            "train_size": train_sizes,
            "train_recall_mean": train_scores.mean(axis=1).round(4),
            "train_recall_std": train_scores.std(axis=1).round(4),
            "cv_recall_mean": val_scores.mean(axis=1).round(4),
            "cv_recall_std": val_scores.std(axis=1).round(4),
        }
    )
    lc_df.to_csv(RESULTS_DIR / "learning_curve_results.csv", index=False)
    plot_learning_curve_chart(
        lc_df,
        model_name=best_model_name,
        save_path=FIGURES_DIR / "best_model_learning_curve.png",
    )
    print(lc_df.to_string(index=False))

    # ------------------------------------------------------------------
    # TASK 4(b): Gender-Based Fairness Audit on Untouched Test Set
    # ------------------------------------------------------------------
    print(f"\n[Task 4b] Running Fairlearn Gender Fairness Audit on Untouched Test Set (Frozen Threshold = {selected_threshold:.2f})...")
    # UCI coding verification: SEX 1 = Male, SEX 2 = Female
    sex_map = {1: "Male (SEX=1)", 2: "Female (SEX=2)"}
    sensitive_sex_test = X_test["SEX"].map(sex_map)

    y_test_prob = best_model.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_prob >= selected_threshold).astype(int)

    metric_frame = MetricFrame(
        metrics={
            "recall": lambda yt, yp: recall_score(yt, yp, pos_label=1, zero_division=0),
            "precision": lambda yt, yp: precision_score(yt, yp, pos_label=1, zero_division=0),
            "f1_score": lambda yt, yp: f1_score(yt, yp, pos_label=1, zero_division=0),
            "selection_rate": selection_rate,
        },
        y_true=y_test,
        y_pred=y_test_pred,
        sensitive_features=sensitive_sex_test,
    )

    by_group = metric_frame.by_group.copy()
    group_counts = sensitive_sex_test.value_counts()
    group_defaults = y_test.groupby(sensitive_sex_test).sum()

    fairness_rows = []
    for grp in ["Male (SEX=1)", "Female (SEX=2)"]:
        fairness_rows.append(
            {
                "group_label": grp,
                "n_samples": int(group_counts[grp]),
                "n_defaults": int(group_defaults[grp]),
                "actual_default_rate": round(float(group_defaults[grp] / group_counts[grp]), 4),
                "recall": round(float(by_group.loc[grp, "recall"]), 4),
                "precision": round(float(by_group.loc[grp, "precision"]), 4),
                "f1_score": round(float(by_group.loc[grp, "f1_score"]), 4),
                "selection_rate": round(float(by_group.loc[grp, "selection_rate"]), 4),
            }
        )
    fairness_df = pd.DataFrame(fairness_rows)
    fairness_df.to_csv(RESULTS_DIR / "fairness_by_sex.csv", index=False)

    overall_test_recall = round(float(metric_frame.overall["recall"]), 4)
    recall_diff = round(float(metric_frame.difference(method="between_groups")["recall"]), 4)
    recall_ratio = round(float(metric_frame.ratio(method="between_groups")["recall"]), 4)
    test_tn, test_fp, test_fn, test_tp = confusion_matrix(y_test, y_test_pred).ravel()

    fairness_audit = {
        "model": best_model_name,
        "dataset_split": "test (untouched until final fairness audit)",
        "frozen_threshold": selected_threshold,
        "sensitive_attribute": "SEX (UCI definition: 1 = Male, 2 = Female)",
        "overall_test_metrics": {
            "n_samples": int(len(y_test)),
            "recall": overall_test_recall,
            "precision": round(float(metric_frame.overall["precision"]), 4),
            "f1_score": round(float(metric_frame.overall["f1_score"]), 4),
            "f2_score": round(float(fbeta_score(y_test, y_test_pred, beta=2, pos_label=1)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
            "selection_rate": round(float(metric_frame.overall["selection_rate"]), 4),
            "confusion_matrix": {
                "true_negatives": int(test_tn),
                "false_positives": int(test_fp),
                "false_negatives": int(test_fn),
                "true_positives": int(test_tp),
            },
        },
        "by_group": fairness_rows,
        "recall_difference_between_groups": recall_diff,
        "recall_ratio_between_groups": recall_ratio,
    }
    with open(RESULTS_DIR / "fairness_audit_results.json", "w", encoding="utf-8") as f:
        json.dump(fairness_audit, f, indent=2)

    plot_fairness_by_sex(
        fairness_df,
        overall_recall=overall_test_recall,
        threshold=selected_threshold,
        save_path=FIGURES_DIR / "fairness_recall_by_sex.png",
    )
    print(fairness_df.to_string(index=False))
    print(f"  Overall Test Recall: {overall_test_recall:.4f} | Group Recall Difference: {recall_diff:.4f} | Ratio: {recall_ratio:.4f}")
    print("\nDay 2 experiments finished successfully!")


if __name__ == "__main__":
    main()
