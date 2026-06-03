"""
diversity.py
============
Calculates and visualises microbial diversity metrics.

WHAT IS DIVERSITY ANALYSIS?
----------------------------
Diversity is a core concept in microbiome research. We measure two types:

ALPHA DIVERSITY — within-sample diversity
  "How rich and even is the community in this one sample?"
  - Shannon entropy: accounts for both richness (number of species) and
    evenness (how equally abundant they are). Higher = more diverse.
  - Observed species: simple count of taxa detected.
  - Simpson index: probability that two randomly chosen reads belong to
    different species.

BETA DIVERSITY — between-sample diversity
  "How different are two samples from each other?"
  - Bray-Curtis dissimilarity: most common for microbiome data. 0 = identical,
    1 = completely different communities.
  - Visualised with PCoA (Principal Coordinates Analysis) — like PCA but
    for distance matrices. Lets you see whether BV and healthy samples
    cluster separately.

WHY THIS MATTERS FOR BV
-----------------------
BV typically causes a dramatic DECREASE in alpha diversity.
Healthy vaginal microbiomes are often dominated by a single Lactobacillus sp.
(low diversity but ecologically stable), while BV communities are polymicrobial
(many species, high diversity — but that's clinically bad here).
This is unusual: high diversity usually = healthy in gut microbiome research,
but the OPPOSITE is true for vaginal microbiome.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy.spatial.distance import braycurtis
from scipy.spatial.distance import pdist, squareform


# ── Alpha diversity metrics ──────────────────────────────────────────────────

def shannon_entropy(counts: np.ndarray) -> float:
    """
    Shannon entropy: H = -sum(p_i * log(p_i))
    
    Where p_i is the relative abundance of taxon i.
    Ranges from 0 (completely dominated by one taxon) to log(S) where S is
    the number of species (maximally even community).
    """
    counts = counts[counts > 0]   # ignore absent taxa
    if len(counts) == 0:
        return 0.0
    proportions = counts / counts.sum()
    return -np.sum(proportions * np.log(proportions))


def observed_species(counts: np.ndarray) -> int:
    """Number of taxa with at least one read detected."""
    return int((counts > 0).sum())


def simpson_index(counts: np.ndarray) -> float:
    """
    Simpson's diversity index (1 - D).
    D = sum(p_i^2) = probability two random reads are same species.
    Returns 1 - D so that higher values = more diverse.
    """
    counts = counts[counts > 0]
    if len(counts) == 0:
        return 0.0
    proportions = counts / counts.sum()
    D = np.sum(proportions ** 2)
    return 1 - D


def calculate_alpha_diversity(otu: pd.DataFrame) -> pd.DataFrame:
    """Calculate all alpha diversity metrics for each sample."""
    records = []
    for sample_id, row in otu.iterrows():
        counts = row.values
        records.append({
            "sample_id": sample_id,
            "shannon": shannon_entropy(counts),
            "observed_species": observed_species(counts),
            "simpson": simpson_index(counts),
        })
    return pd.DataFrame(records).set_index("sample_id")


# ── Beta diversity ───────────────────────────────────────────────────────────

def bray_curtis_matrix(otu_rel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise Bray-Curtis dissimilarity matrix.
    
    Bray-Curtis is calculated on relative abundances (proportions).
    BC(i,j) = sum(|x_ik - x_jk|) / sum(x_ik + x_jk)
    
    Returns a samples × samples distance matrix.
    """
    # pdist computes pairwise distances, squareform makes it symmetric matrix
    dist_vec = pdist(otu_rel.values, metric="braycurtis")
    dist_mat = squareform(dist_vec)
    return pd.DataFrame(dist_mat, index=otu_rel.index, columns=otu_rel.index)


def pcoa(dist_matrix: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """
    Principal Coordinates Analysis (PCoA) on a distance matrix.
    
    PCoA finds axes that explain the most variation in the distances.
    Similar to PCA but works on a distance matrix rather than raw data.
    
    This lets us plot samples in 2D and see whether BV/healthy cluster separately.
    """
    D = dist_matrix.values
    n = D.shape[0]

    # Double-centre the matrix: subtract row means, column means, add grand mean
    row_mean = D.mean(axis=1, keepdims=True)
    col_mean = D.mean(axis=0, keepdims=True)
    grand_mean = D.mean()
    A = -0.5 * (D**2 - row_mean - col_mean + grand_mean)

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(A)
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Keep positive eigenvalues only
    pos = eigenvalues > 0
    coords = eigenvectors[:, pos] * np.sqrt(eigenvalues[pos])

    explained = eigenvalues[pos] / eigenvalues[pos].sum()

    result = pd.DataFrame(
        coords[:, :n_components],
        index=dist_matrix.index,
        columns=[f"PCo{i+1}" for i in range(n_components)]
    )
    result.attrs["explained_variance"] = explained[:n_components]
    return result


# ── Plotting ─────────────────────────────────────────────────────────────────

COLORS = {0: "#2196F3", 1: "#E91E63"}   # blue = healthy, pink = BV
LABELS = {0: "Healthy", 1: "BV"}


def plot_alpha_diversity(alpha_df: pd.DataFrame, meta: pd.DataFrame,
                         save_path: Path):
    """Boxplots of alpha diversity metrics by BV status."""
    merged = alpha_df.join(meta["bv_status"])

    metrics = ["shannon", "observed_species", "simpson"]
    titles = ["Shannon Entropy", "Observed Species", "Simpson Index (1-D)"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    fig.suptitle("Alpha Diversity by BV Status", fontsize=14, fontweight="bold")

    for ax, metric, title in zip(axes, metrics, titles):
        for status, grp in merged.groupby("bv_status"):
            ax.boxplot(grp[metric].dropna(), positions=[status],
                       patch_artist=True,
                       boxprops=dict(facecolor=COLORS[status], alpha=0.7),
                       medianprops=dict(color="black", linewidth=2),
                       widths=0.5)

        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Healthy", "BV"])
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [mpatches.Patch(color=COLORS[k], label=LABELS[k]) for k in [0, 1]]
    fig.legend(handles=handles, loc="upper right", frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_pcoa(pcoa_coords: pd.DataFrame, meta: pd.DataFrame, save_path: Path):
    """PCoA scatter plot coloured by BV status."""
    merged = pcoa_coords.join(meta["bv_status"])
    ev = pcoa_coords.attrs.get("explained_variance", [0, 0])

    fig, ax = plt.subplots(figsize=(7, 6))
    for status, grp in merged.groupby("bv_status"):
        ax.scatter(grp["PCo1"], grp["PCo2"],
                   color=COLORS[status], label=LABELS[status],
                   alpha=0.7, s=40, edgecolors="none")

    ax.set_xlabel(f"PCo1 ({ev[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PCo2 ({ev[1]*100:.1f}% variance)")
    ax.set_title("Beta Diversity (Bray-Curtis PCoA)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("Loading processed data...")
    otu_counts = pd.read_csv("data/processed/otu_filtered_counts.csv", index_col=0)
    otu_rel    = pd.read_csv("data/processed/otu_relative_abundance.csv", index_col=0)
    meta       = pd.read_csv("data/raw/metadata.csv", index_col=0)
    meta       = meta.loc[otu_counts.index]

    print("\nCalculating alpha diversity...")
    alpha = calculate_alpha_diversity(otu_counts)
    alpha.to_csv("data/processed/alpha_diversity.csv")

    # Print summary statistics
    for status in [0, 1]:
        label = LABELS[status]
        subset = alpha.join(meta["bv_status"]).query("bv_status == @status")
        print(f"  {label}: Shannon = {subset['shannon'].mean():.2f} ± {subset['shannon'].std():.2f}")

    print("\nCalculating beta diversity (Bray-Curtis)...")
    bc_dist = bray_curtis_matrix(otu_rel)
    coords  = pcoa(bc_dist)
    coords.to_csv("data/processed/pcoa_coords.csv")

    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\nPlotting...")
    plot_alpha_diversity(alpha, meta, figures_dir / "alpha_diversity.png")
    plot_pcoa(coords, meta, figures_dir / "beta_diversity_pcoa.png")

    print(f"\nDone! Now run: python src/train_classifier.py")


if __name__ == "__main__":
    main()
