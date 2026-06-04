"""
ml_model.py
Trains a Decision Tree classifier to predict the best iterative method.
Includes: training, evaluation, confusion matrix, feature importance,
and model persistence (joblib).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import joblib
import os

from dataset_generator import generate_dataset

# ─── Label mapping ───
METHOD_LABELS = ["Bisection", "Newton-Raphson", "Secant", "Fixed-Point"]
FEATURE_COLS = ["func_type", "has_derivative", "abs_fx0",
                "interval_valid", "fx0_fx1_ratio", "log_abs_fx0"]

# ─── Feature explanations (for UI display) ───
FEATURE_EXPLANATIONS = {
    "func_type": "Function category (0=Poly, 1=Exp, 2=Trig, 3=Mixed) — affects smoothness and oscillation",
    "has_derivative": "Is f'(x) analytically available? (1=Yes) — enables Newton-Raphson",
    "abs_fx0": "|f(x0)| — distance of initial guess from root; large = harder",
    "interval_valid": "Is f(a)·f(b) < 0? (1=Yes) — bisection is guaranteed to work",
    "fx0_fx1_ratio": "|f(x0)/f(x1)| — stability indicator for the Secant method",
    "log_abs_fx0": "log(1 + |f(x0)|) — compressed scale magnitude of initial error",
}


def train_model(save_dir="."):
    """Full training pipeline. Returns trained model and label encoder."""
    print("=" * 55)
    print("  INTELLIGENT SOLVER — ML TRAINING PIPELINE")
    print("=" * 55)

    # 1. Generate dataset
    print("\n[1/5] Generating synthetic dataset...")
    df = generate_dataset(n_variations=10)
    print(f"      Total samples: {len(df)}")
    print(f"      Class distribution:\n{df['best_method'].value_counts()}")

    # 2. Encode labels
    le = LabelEncoder()
    le.fit(METHOD_LABELS)
    df["label"] = le.transform(df["best_method"])

    X = df[FEATURE_COLS].values
    y = df["label"].values

    # 3. Train/test split
    print("\n[2/5] Splitting dataset (80% train / 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    # 4. Train Decision Tree
    print("\n[3/5] Training Decision Tree classifier...")
    clf = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # 5. Evaluate
    print("\n[4/5] Evaluating model...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"      Accuracy: {acc * 100:.1f}%")
    print("\n      Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=le.inverse_transform(np.unique(y_test))))

    # 6. Save model
    print("\n[5/5] Saving model artifacts...")
    model_path = os.path.join(save_dir, "solver_model.joblib")
    encoder_path = os.path.join(save_dir, "label_encoder.joblib")
    joblib.dump(clf, model_path)
    joblib.dump(le, encoder_path)
    print(f"      Model saved: {model_path}")

    # 7. Generate plots
    _plot_confusion_matrix(clf, X_test, y_test, le, save_dir)
    _plot_feature_importance(clf, save_dir)
    _plot_decision_tree(clf, le, save_dir)

    print("\n  Training complete!")
    print("=" * 55)
    return clf, le, acc


def _plot_confusion_matrix(clf, X_test, y_test, le, save_dir):
    y_pred = clf.predict(X_test)
    labels_present = np.unique(np.concatenate([y_test, y_pred]))
    label_names = le.inverse_transform(labels_present)

    fig, ax = plt.subplots(figsize=(7, 5))
    cm = confusion_matrix(y_test, y_pred, labels=labels_present)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — Method Prediction", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=120)
    plt.close()
    print("      Confusion matrix saved.")


def _plot_feature_importance(clf, save_dir):
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    names = [FEATURE_COLS[i] for i in indices]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names[::-1], importances[indices[::-1]],
                   color=["#2563eb", "#16a34a", "#dc2626", "#9333ea",
                          "#ea580c", "#0891b2"])
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title("Feature Importance — Decision Tree", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(importances) * 1.2)
    for bar, val in zip(bars, importances[indices[::-1]]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "feature_importance.png"), dpi=120)
    plt.close()
    print("      Feature importance plot saved.")


def _plot_decision_tree(clf, le, save_dir):
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        clf,
        feature_names=FEATURE_COLS,
        class_names=le.classes_,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
        max_depth=3
    )
    ax.set_title("Decision Tree Structure (depth ≤ 3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "decision_tree.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("      Decision tree plot saved.")


def load_model(save_dir="."):
    """Load saved model and label encoder."""
    clf = joblib.load(os.path.join(save_dir, "solver_model.joblib"))
    le = joblib.load(os.path.join(save_dir, "label_encoder.joblib"))
    return clf, le


def predict_best_method(clf, le, features: dict) -> str:
    """
    Given a feature dict, return the predicted best method name.
    features keys: func_type, has_derivative, abs_fx0,
                   interval_valid, fx0_fx1_ratio, log_abs_fx0
    """
    x = np.array([[features[col] for col in FEATURE_COLS]])
    label = clf.predict(x)[0]
    return le.inverse_transform([label])[0]


if __name__ == "__main__":
    import sys
    save_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    train_model(save_dir=save_dir)
