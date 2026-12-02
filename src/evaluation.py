"""Simple validation evaluation and plotting functions for Track A – Credit Risk."""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def plot_confusion_matrix(tn, fp, fn, tp, title, save_path):
    """Plot and save a labelled 2x2 confusion matrix."""
    cm = np.array([[tn, fp], [fn, tp]])
    total = cm.sum()

    # Label each square with its name, exact count, and percentage
    labels = np.array(
        [
            [f"TN\n{tn:,}\n({tn/total:.1%})", f"FP\n{fp:,}\n({fp/total:.1%})"],
            [f"FN\n{fn:,}\n({fn/total:.1%})", f"TP\n{tp:,}\n({tp/total:.1%})"],
        ]
    )

    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Non-default (0)", "Predicted Default (1)"],
        yticklabels=["Actual Non-default (0)", "Actual Default (1)"],
        annot_kws={"size": 11, "weight": "bold"},
    )
    plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_curve(y_true, y_prob, roc_auc, title, save_path):
    """Plot and save the validation ROC curve."""
    # Compute False Positive Rate and True Positive Rate across all thresholds
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    plt.figure(figsize=(6.5, 5.2))
    plt.plot(
        fpr,
        tpr,
        color="#1f77b4",
        linewidth=2.2,
        label=f"Logistic Regression (ROC-AUC = {roc_auc:.4f})",
    )
    plt.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1.4,
        label="Random Classifier (ROC-AUC = 0.5000)",
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=11)
    plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_binary_classifier(
    model,
    X_val,
    y_val,
    model_name="Logistic Regression Baseline",
    threshold=0.5,
    figures_dir=None,
    results_dir=None,
    file_prefix="logreg_baseline",
):
    """Evaluate a trained binary classifier on validation data and save plots/metrics."""
    # Get predicted probability of default (Class 1) for each validation client
    y_prob = model.predict_proba(X_val)[:, 1]

    # Classify as 1 (Default) if probability >= 0.5, otherwise 0 (Non-default)
    y_pred = (y_prob >= threshold).astype(int)

    # Calculate confusion matrix counts and evaluation metrics
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    recall = float(recall_score(y_val, y_pred, pos_label=1))
    precision = float(precision_score(y_val, y_pred, pos_label=1))
    f1 = float(f1_score(y_val, y_pred, pos_label=1))
    roc_auc = float(roc_auc_score(y_val, y_prob))
    accuracy = float(accuracy_score(y_val, y_pred))

    # Store all metrics in a dictionary so I can print and save them easily
    metrics = {
        "model": model_name,
        "dataset_split": "validation",
        "n_samples": int(len(y_val)),
        "threshold": float(threshold),
        "recall_default_class_1": round(recall, 4),
        "precision_default_class_1": round(precision, 4),
        "f1_score_default_class_1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "accuracy": round(accuracy, 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "classification_report": classification_report(
            y_val, y_pred, target_names=["Non-default (0)", "Default (1)"]
        ),
    }

    # Save Confusion Matrix and ROC Curve PNGs if figures_dir is provided
    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_confusion_matrix(
            tn,
            fp,
            fn,
            tp,
            title=f"{model_name} – Validation Confusion Matrix (Threshold = {threshold})",
            save_path=figures_dir / f"{file_prefix}_confusion_matrix.png",
        )
        plot_roc_curve(
            y_val,
            y_prob,
            roc_auc=roc_auc,
            title=f"{model_name} – Validation ROC Curve",
            save_path=figures_dir / f"{file_prefix}_roc_curve.png",
        )

    # Save metrics to JSON and CSV if results_dir is provided
    if results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=True)
        with open(results_dir / f"{file_prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        summary_row = {
            "Model": model_name,
            "Split": "Validation",
            "Threshold": threshold,
            "Recall (Class 1)": round(recall, 4),
            "Precision (Class 1)": round(precision, 4),
            "F1-Score (Class 1)": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "Accuracy": round(accuracy, 4),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }
        pd.DataFrame([summary_row]).to_csv(
            results_dir / f"{file_prefix}_metrics.csv", index=False
        )

    return metrics
