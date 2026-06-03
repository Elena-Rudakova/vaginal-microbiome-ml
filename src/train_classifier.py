"""
train_classifier.py
===================
Trains and evaluates machine learning classifiers to predict BV from microbiome data.

THE ML PROBLEM
--------------
Input  (X): CLR-transformed OTU table — one row per sample, one column per taxon
Output (y): Binary label — 0 = healthy, 1 = BV

We train three classifiers and compare them:
  1. Logistic Regression — linear, highly interpretable
  2. Random Forest       — ensemble of decision trees, captures non-linear patterns
  3. Support Vector Machine (SVM) — works well in high-dimensional spaces

KEY CONCEPTS
------------
CROSS-VALIDATION (5-fold):
  We split data into 5 equal "folds". We train on 4 folds, test on 1 fold,
  rotating which fold is the test set. This gives 5 independent AUC estimates.
  This is critical with small datasets — we can't afford to just use one
  train/test split because results would be too sensitive to which samples
  ended up where.

AUC-ROC (Area Under the ROC Curve):
  Measures how well a model distinguishes BV from healthy across ALL possible
  decision thresholds. AUC = 0.5 means random guessing. AUC = 1.0 is perfect.
  AUC > 0.8 is generally considered a good classifier in clinical research.

CLASS IMBALANCE:
  BV prevalence is ~35%, so our dataset is slightly imbalanced.
  We use class_weight='balanced' to up-weight the minority class
  (prevents the model from just predicting "healthy" for everyone).

FEATURE SCALING:
  Logistic Regression and SVM require features to be on similar scales.
  We use StandardScaler (subtract mean, divide by std) within the CV loop.
  IMPORTANT: fit the scaler only on training data, then apply to test data.
  Fitting on both would be "data leakage" — a common mistake.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)


# ── Model definitions ────────────────────────────────────────────────────────

def build_models() -> dict:
    """
    Return a dictionary of sklearn Pipeline objects.
    
    A Pipeline chains preprocessing and model into one object.
    This ensures the scaler is always fitted on training data only,
    preventing data leakage during cross-validation.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,                    # regularisation strength (lower = more regularised)
                class_weight="balanced",  # handle class imbalance
                max_iter=1000,
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline([
            # Note: RandomForest doesn't need scaling (tree-based)
            # but we include a passthrough step for consistent API
            ("model", RandomForestClassifier(
                n_estimators=200,         # number of trees
                max_depth=10,             # prevent overfitting
                class_weight="balanced",
                random_state=42,
                n_jobs=-1                 # use all CPU cores
            ))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",             # radial basis function — captures non-linearity
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,         # needed to get probability scores for AUC
                random_state=42
            ))
        ])
    }


# ── Cross-validation ─────────────────────────────────────────────────────────

def cross_validate_models(X: np.ndarray, y: np.ndarray,
                           models: dict, n_splits: int = 5) -> dict:
    """
    Run stratified k-fold cross-validation for each model.
    
    Stratified means each fold preserves the BV/healthy ratio —
    important so every fold sees representative data.
    
    Returns dict: model_name -> array of AUC scores (one per fold)
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {}

    for name, pipeline in models.items():
        print(f"  Cross-validating {name}...")
        scores = cross_val_score(pipeline, X, y, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        results[name] = scores
        print(f"    AUC: {scores.mean():.3f} ± {scores.std():.3f}  (folds: {scores.round(3).tolist()})")

    return results


# ── Final model training & evaluation ────────────────────────────────────────

def train_and_evaluate_final(X_train, X_test, y_train, y_test,
                              models: dict, save_dir: Path) -> dict:
    """
    Train each model on the full training set and evaluate on the held-out test set.
    Save model files and plots.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    roc_fig, roc_ax = plt.subplots(figsize=(7, 6))

    final_results = {}

    for name, pipeline in models.items():
        print(f"\n  Training {name} on full training set...")
        pipeline.fit(X_train, y_train)

        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred  = pipeline.predict(X_test)
        auc     = roc_auc_score(y_test, y_proba)

        print(f"    Test AUC: {auc:.3f}")
        print(f"    Classification report:")
        print(classification_report(y_test, y_pred,
                                    target_names=["Healthy", "BV"],
                                    indent=6))

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")

        # Save model
        safe_name = name.lower().replace(" ", "_")
        model_path = save_dir / f"{safe_name}.pkl"
        joblib.dump(pipeline, model_path)
        print(f"    Saved model: {model_path}")

        final_results[name] = {
            "auc": auc, "y_pred": y_pred, "y_proba": y_proba,
            "pipeline": pipeline
        }

    # Finalise ROC plot
    roc_ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
    roc_ax.set_xlabel("False Positive Rate (1 - Specificity)")
    roc_ax.set_ylabel("True Positive Rate (Sensitivity)")
    roc_ax.set_title("ROC Curves — BV Classification", fontsize=13, fontweight="bold")
    roc_ax.legend(frameon=False, loc="lower right")
    roc_ax.spines["top"].set_visible(False)
    roc_ax.spines["right"].set_visible(False)
    roc_fig.tight_layout()
    roc_fig.savefig("results/figures/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(roc_fig)
    print("\n  Saved: results/figures/roc_curves.png")

    return final_results


# ── Feature importance (for Random Forest) ───────────────────────────────────

def plot_feature_importance(pipeline: Pipeline, feature_names: list,
                             save_path: Path, top_n: int = 15):
    """
    Plot the top N most important features from the Random Forest.
    
    Feature importance in Random Forest = mean decrease in Gini impurity
    when splitting on that feature, averaged across all trees.
    Higher importance = that taxon is more useful for distinguishing BV/healthy.
    
    NOTE: Random Forest feature importance has known biases (favours high-cardinality
    features). SHAP values (computed in shap_analysis.py) are more reliable
    — but this gives a quick overview.
    """
    rf_model = pipeline.named_steps["model"]
    importances = rf_model.feature_importances_

    df = pd.DataFrame({
        "taxon": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#E91E63" if "Lacto" not in t else "#2196F3" for t in df["taxon"]]
    ax.barh(df["taxon"][::-1], df["importance"][::-1], color=colors[::-1])
    ax.set_xlabel("Feature Importance (Mean Decrease Gini)")
    ax.set_title(f"Top {top_n} Taxa — Random Forest Importance", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    from matplotlib.patches import Patch
    legend = [Patch(color="#2196F3", label="Lactobacillus (protective)"),
              Patch(color="#E91E63", label="BV-associated taxa")]
    ax.legend(handles=legend, frameon=False, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    from sklearn.model_selection import train_test_split

    print("Loading CLR-transformed data...")
    X_df = pd.read_csv("data/processed/otu_clr.csv", index_col=0)
    meta = pd.read_csv("data/raw/metadata.csv", index_col=0)
    meta = meta.loc[X_df.index]

    X = X_df.values
    y = meta["bv_status"].values
    feature_names = X_df.columns.tolist()

    print(f"  Feature matrix: {X.shape[0]} samples × {X.shape[1]} taxa")
    print(f"  Class balance: {y.sum()} BV, {len(y)-y.sum()} healthy")

    # Train/test split — stratified to preserve class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nSplit: {len(X_train)} train / {len(X_test)} test")

    models = build_models()

    print("\n=== Cross-validation (5-fold) ===")
    cv_results = cross_validate_models(X_train, y_train, models)

    print("\n=== Final evaluation on held-out test set ===")
    final = train_and_evaluate_final(
        X_train, X_test, y_train, y_test,
        models, save_dir=Path("results/models")
    )

    print("\n=== Random Forest feature importance ===")
    plot_feature_importance(
        final["Random Forest"]["pipeline"],
        feature_names,
        save_path=Path("results/figures/feature_importance.png")
    )

    # Save CV summary
    cv_summary = pd.DataFrame({
        name: {"mean_auc": scores.mean(), "std_auc": scores.std()}
        for name, scores in cv_results.items()
    }).T
    cv_summary.to_csv("results/cv_summary.csv")
    print(f"\nCV summary saved: results/cv_summary.csv")
    print("\nDone! Now run: python src/shap_analysis.py")


if __name__ == "__main__":
    main()
