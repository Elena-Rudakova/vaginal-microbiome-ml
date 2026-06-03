"""
shap_analysis.py
================
Uses SHAP (SHapley Additive exPlanations) to interpret why the model
makes each prediction.

WHY INTERPRETABILITY MATTERS IN CLINICAL ML
--------------------------------------------
A Random Forest might achieve AUC = 0.87, but if you can't explain WHY
it predicts BV, clinicians won't trust it and regulators won't approve it.
SHAP solves this by answering: "Which features pushed this prediction
towards BV, and by how much?"

WHAT ARE SHAP VALUES?
---------------------
SHAP values come from game theory (Shapley values). For each prediction,
each feature gets a SHAP value representing its contribution:

  POSITIVE SHAP value → this feature pushed the prediction TOWARDS BV
  NEGATIVE SHAP value → this feature pushed the prediction AWAY from BV

Example: For sample_0042 predicted as BV with probability 0.91:
  Gardnerella_vaginalis  SHAP = +0.42  (strongly suggests BV)
  Lactobacillus_crispatus SHAP = -0.28  (but this pushed against BV)
  Prevotella_bivia       SHAP = +0.31  (also suggests BV)

The sum of all SHAP values = log-odds of prediction - baseline log-odds.

SHAP PLOTS WE GENERATE
-----------------------
1. Beeswarm / summary plot: Shows distribution of SHAP values for all
   features across all samples. Each dot = one sample.
   - X position = SHAP value (left = lowers BV prediction, right = raises it)
   - Colour = feature value (pink = high, blue = low)
   Lets you see: "High Lactobacillus → negative SHAP → protective"

2. Bar plot: Mean absolute SHAP value per feature = global importance.
   More honest than Random Forest's built-in importance.

3. Waterfall plot: For a SINGLE sample — shows exactly which features
   contributed to that specific prediction. Great for explainability.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
from pathlib import Path


def load_best_model(models_dir: Path = Path("results/models")) -> object:
    """Load the Random Forest model (best performer)."""
    return joblib.load(models_dir / "random_forest.pkl")


def compute_shap_values(pipeline, X: np.ndarray, feature_names: list):
    """
    Compute SHAP values using TreeExplainer (fast for tree-based models).
    
    TreeExplainer is exact (not approximate) for Random Forests — it
    computes true Shapley values by tracing each sample through every tree.
    
    For other model types you'd use:
    - shap.LinearExplainer  for Logistic Regression
    - shap.KernelExplainer  for any model (slow, approximate)
    """
    rf_model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(rf_model)

    # Compute SHAP values for both classes; take class 1 (BV) values
    shap_values = explainer.shap_values(X)
    
    # shap_values is a list [class_0_vals, class_1_vals]
    # We want class 1 (BV positive)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    return explainer, sv


def plot_shap_summary(shap_vals: np.ndarray, X: np.ndarray,
                      feature_names: list, save_path: Path):
    """
    Beeswarm summary plot: shows SHAP value distribution per feature.
    
    Each row = one taxon.
    Each dot = one sample.
    X-axis = SHAP value (impact on BV prediction).
    Colour = feature value (high/low relative abundance).
    """
    # Create a SHAP Explanation object for the new API
    explanation = shap.Explanation(
        values=shap_vals,
        data=X,
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP Feature Importance — BV Classification",
              fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_shap_bar(shap_vals: np.ndarray, feature_names: list, save_path: Path):
    """
    Bar chart of mean |SHAP| per feature — global importance ranking.
    
    Unlike Random Forest's built-in importance, SHAP accounts for
    feature interactions and gives a more interpretable measure.
    """
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    df = pd.DataFrame({
        "taxon": feature_names,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3" if "Lacto" in t else "#E91E63" for t in df["taxon"]]
    ax.barh(df["taxon"], df["mean_abs_shap"], color=colors)
    ax.set_xlabel("Mean |SHAP value|  (average impact on BV prediction)")
    ax.set_title("Global Feature Importance (SHAP)", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_shap_waterfall(explainer, X: np.ndarray, feature_names: list,
                        sample_idx: int, save_path: Path):
    """
    Waterfall plot for a single sample — shows the contribution of each
    feature to that specific prediction, starting from the base rate.
    
    Read it like a waterfall:
    - Start at E[f(X)] = the model's average prediction across all samples
    - Each bar = how much that feature moved the prediction up or down
    - End at f(x) = the final prediction for this sample
    """
    shap_vals_sample = explainer.shap_values(X[sample_idx:sample_idx+1])
    if isinstance(shap_vals_sample, list):
        sv = shap_vals_sample[1][0]
        base = explainer.expected_value[1]
    else:
        sv = shap_vals_sample[0]
        base = explainer.expected_value

    explanation = shap.Explanation(
        values=sv,
        base_values=base,
        data=X[sample_idx],
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(f"SHAP Waterfall — Sample {sample_idx}", fontsize=11, pad=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    from sklearn.model_selection import train_test_split

    print("Loading data and model...")
    X_df = pd.read_csv("data/processed/otu_clr.csv", index_col=0)
    meta = pd.read_csv("data/raw/metadata.csv", index_col=0)
    meta = meta.loc[X_df.index]

    X = X_df.values
    y = meta["bv_status"].values
    feature_names = X_df.columns.tolist()

    # Use the same split as training
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = load_best_model()
    print("  Model loaded: Random Forest")

    print("\nComputing SHAP values (this may take ~30 seconds)...")
    explainer, shap_vals = compute_shap_values(pipeline, X_test, feature_names)

    # Save SHAP values for further analysis
    shap_df = pd.DataFrame(shap_vals, columns=feature_names)
    shap_df.to_csv("results/shap_values.csv", index=False)
    print("  SHAP values saved: results/shap_values.csv")

    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating SHAP plots...")
    plot_shap_bar(shap_vals, feature_names, fig_dir / "shap_bar.png")
    plot_shap_waterfall(explainer, X_test, feature_names,
                        sample_idx=0, save_path=fig_dir / "shap_waterfall_sample0.png")

    # Print top features
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:5]
    print("\nTop 5 most predictive taxa (by mean |SHAP|):")
    for i in top_idx:
        direction = "→ BV" if shap_vals[:, i].mean() > 0 else "→ protective"
        print(f"  {feature_names[i]}: {mean_abs[i]:.4f} ({direction})")

    print("\nAll done! Check results/figures/ for plots.")


if __name__ == "__main__":
    main()
