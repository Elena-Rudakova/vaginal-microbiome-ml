"""
preprocess.py
=============
Loads raw OTU counts and prepares them for machine learning.

WHY THIS STEP IS CRITICAL FOR MICROBIOME DATA
----------------------------------------------
Raw OTU counts cannot be fed directly into most ML models.
Two major problems:

1. COMPOSITIONALITY
   Sequencing produces a fixed total number of reads per sample (e.g. 10,000).
   This means the counts of all taxa in a sample must sum to the same total.
   If one taxon goes up, others must go down — even if their true abundances
   haven't changed. This creates spurious negative correlations between taxa.
   Solution: CLR (Centred Log-Ratio) transformation.

2. SPARSITY
   Many taxa are absent in most samples (lots of zeros).
   We filter out very rare taxa before normalisation.

CLR TRANSFORMATION EXPLAINED
-----------------------------
CLR is the standard transformation for compositional data (Aitchison, 1986).

Step 1: Replace zeros with a small pseudocount (0.5)
        (Log of zero is undefined, and zero counts can mean "not detected"
         rather than truly absent)

Step 2: Take the log of each count:  log(x)

Step 3: Subtract the mean of logs across all taxa in that sample:
        CLR(x_i) = log(x_i) - mean(log(x_j) for all j)

Result: Values centred around zero. Positive = relatively abundant.
        Negative = relatively low. Now safe for ML.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import zscore


def load_data(data_dir: str = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load OTU table and metadata from CSV files."""
    data_dir = Path(data_dir)
    otu = pd.read_csv(data_dir / "otu_table.csv", index_col=0)
    meta = pd.read_csv(data_dir / "metadata.csv", index_col=0)
    # Align: keep only samples present in both files
    shared = otu.index.intersection(meta.index)
    return otu.loc[shared], meta.loc[shared]


def filter_low_prevalence_taxa(otu: pd.DataFrame, min_prevalence: float = 0.05) -> pd.DataFrame:
    """
    Remove taxa detected in fewer than min_prevalence fraction of samples.
    
    WHY: Very rare taxa add noise and computational cost without contributing
    useful signal. If a taxon is only detected in 2% of samples, we can't
    reliably learn from it.
    
    min_prevalence=0.05 means a taxon must be present (count > 0) in at
    least 5% of samples to be kept.
    """
    prevalence = (otu > 0).mean(axis=0)  # fraction of samples with detection
    keep = prevalence[prevalence >= min_prevalence].index
    removed = len(otu.columns) - len(keep)
    print(f"  Prevalence filter: removed {removed} taxa with <{min_prevalence*100:.0f}% prevalence")
    print(f"  Retained {len(keep)} taxa")
    return otu[keep]


def clr_transform(otu: pd.DataFrame, pseudocount: float = 0.5) -> pd.DataFrame:
    """
    Apply Centred Log-Ratio (CLR) transformation.
    
    This converts compositional count data into a form suitable for ML.
    See module docstring for explanation.
    
    Parameters
    ----------
    otu : DataFrame of raw integer read counts (samples × taxa)
    pseudocount : small value added before log to handle zeros (default 0.5)
    
    Returns
    -------
    DataFrame of CLR-transformed values (same shape, float values)
    """
    # Add pseudocount to handle zeros
    X = otu.values.astype(float) + pseudocount
    
    # Log transform
    log_X = np.log(X)
    
    # Subtract row-wise geometric mean (mean of logs)
    geometric_mean = log_X.mean(axis=1, keepdims=True)
    clr = log_X - geometric_mean
    
    return pd.DataFrame(clr, index=otu.index, columns=otu.columns)


def relative_abundance(otu: pd.DataFrame) -> pd.DataFrame:
    """
    Convert counts to relative abundance (proportions summing to 1).
    
    Simpler than CLR but still useful for diversity analysis and visualisation.
    Not recommended for ML (still compositional) but good for plotting.
    """
    return otu.div(otu.sum(axis=1), axis=0)


def main():
    print("Loading data...")
    otu_raw, meta = load_data()
    print(f"  Loaded {otu_raw.shape[0]} samples × {otu_raw.shape[1]} taxa")

    print("\nFiltering low-prevalence taxa...")
    otu_filtered = filter_low_prevalence_taxa(otu_raw, min_prevalence=0.05)

    print("\nApplying CLR transformation...")
    otu_clr = clr_transform(otu_filtered)
    print(f"  CLR range: {otu_clr.values.min():.2f} to {otu_clr.values.max():.2f}")

    print("\nCalculating relative abundance (for visualisation)...")
    otu_rel = relative_abundance(otu_filtered)

    # Save processed files
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    otu_clr.to_csv(out_dir / "otu_clr.csv")
    otu_rel.to_csv(out_dir / "otu_relative_abundance.csv")
    otu_filtered.to_csv(out_dir / "otu_filtered_counts.csv")

    print(f"\nSaved to {out_dir}/")
    print("  otu_clr.csv              — CLR-transformed (use for ML)")
    print("  otu_relative_abundance.csv — proportions (use for visualisation)")
    print("  otu_filtered_counts.csv  — raw counts after filtering")
    print(f"\nDone! Now run: python src/diversity.py")


if __name__ == "__main__":
    main()
