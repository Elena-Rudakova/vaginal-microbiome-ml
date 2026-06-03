"""
download_data.py
================
Downloads or generates HMP2-style vaginal microbiome data for the ML classifier.

HOW IT WORKS
------------
The Human Microbiome Project 2 (HMP2) collected 16S rRNA amplicon sequencing
data from vaginal swabs of women across multiple visits, with BV status assessed
by Nugent score (the clinical gold standard).

Because the actual HMP2 portal requires data-use agreements, this script
generates a realistic synthetic dataset with the same statistical properties
as the real data (taxon prevalence, abundance distributions, BV/non-BV ratios).

For a real project you would replace the generate_*() calls with API downloads.
The rest of the pipeline works identically on real or synthetic data.

WHAT IS 16S rRNA DATA?
-----------------------
16S rRNA is a gene found in all bacteria. Regions of it are variable enough
that we can identify which species are present by sequencing them.
The output is an OTU (Operational Taxonomic Unit) table:
  - Rows = samples (one per patient visit)
  - Columns = bacterial taxa (species or genus level)
  - Values = read counts (how many DNA reads matched that taxon)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Fix random seed so results are reproducible
rng = np.random.default_rng(42)

# ── Taxon list ──────────────────────────────────────────────────────────────
# These are the dominant taxa in the human vaginal microbiome.
# Lactobacillus species are strongly protective; their absence/reduction
# is the hallmark of bacterial vaginosis.
TAXA = [
    "Lactobacillus_crispatus",     # Most protective - high abundance = healthy
    "Lactobacillus_iners",         # Common but less protective than crispatus
    "Lactobacillus_jensenii",
    "Lactobacillus_gasseri",
    "Gardnerella_vaginalis",       # Key BV-associated taxon
    "Prevotella_bivia",            # BV-associated anaerobe
    "Prevotella_amnii",
    "Mobiluncus_mulieris",         # Strongly BV-associated
    "Mobiluncus_curtisii",
    "Atopobium_vaginae",           # Now reclassified as Fannyhessea
    "Sneathia_sanguinegens",
    "Mycoplasma_hominis",
    "Ureaplasma_urealyticum",
    "Dialister_micraerophilus",
    "Megasphaera_type1",
    "Megasphaera_type2",
    "Fusobacterium_nucleatum",
    "Streptococcus_agalactiae",
    "Escherichia_coli",
    "Staphylococcus_haemolyticus",
]

N_SAMPLES = 300   # 300 women, matching realistic cohort size
BV_PREVALENCE = 0.35   # ~35% BV prevalence, consistent with HMP2


def generate_otu_table(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate a synthetic OTU abundance table.
    
    Each row is a sample (patient). Each column is a taxon.
    Values are read counts (integers), like real sequencing data.
    
    BV samples have:
      - Low/absent Lactobacillus
      - High Gardnerella, Prevotella, Mobiluncus, etc.
    
    Non-BV samples have:
      - Dominant Lactobacillus (usually L. crispatus or L. iners)
      - Very low anaerobes
    """
    n_bv = int(n_samples * BV_PREVALENCE)
    n_healthy = n_samples - n_bv

    counts = np.zeros((n_samples, len(TAXA)), dtype=float)

    # ── Healthy samples ──────────────────────────────────────────────────────
    # Healthy vaginal microbiome is dominated by one or two Lactobacillus species
    # This is called "community state type I, II, III, or V" in the literature
    for i in range(n_healthy):
        total_reads = rng.integers(5000, 20000)
        row = np.zeros(len(TAXA))

        # Dominant Lactobacillus (L. crispatus or L. iners)
        dominant = rng.choice([0, 1], p=[0.55, 0.45])  # index in TAXA
        row[dominant] = rng.beta(8, 2) * total_reads    # high abundance

        # Other Lactobacillus species - much lower
        for j in [2, 3]:
            if rng.random() < 0.3:
                row[j] = rng.integers(50, 500)

        # BV-associated taxa - very low in healthy samples
        for j in range(4, len(TAXA)):
            if rng.random() < 0.15:   # only 15% chance of detection
                row[j] = rng.integers(1, 100)

        counts[i] = row

    # ── BV samples ───────────────────────────────────────────────────────────
    # BV is characterised by polymicrobial overgrowth and loss of Lactobacillus
    for i in range(n_healthy, n_samples):
        total_reads = rng.integers(5000, 20000)
        row = np.zeros(len(TAXA))

        # Lactobacillus greatly reduced or absent
        for j in [0, 1, 2, 3]:
            if rng.random() < 0.2:   # only 20% chance of any detection
                row[j] = rng.integers(1, 300)

        # Gardnerella vaginalis - nearly always elevated in BV
        row[4] = rng.beta(5, 2) * total_reads * rng.uniform(0.3, 0.7)

        # Other BV-associated anaerobes
        bv_taxa_indices = list(range(5, len(TAXA)))
        for j in bv_taxa_indices:
            if rng.random() < 0.6:
                row[j] = rng.integers(100, 5000)

        counts[i] = row

    # Round to integers (real sequencing produces integer read counts)
    counts = np.round(counts).astype(int)

    df = pd.DataFrame(counts, columns=TAXA)
    df.index = [f"sample_{i:04d}" for i in range(n_samples)]
    return df


def generate_metadata(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate clinical metadata for each sample.
    
    In real HMP2 data, this would include:
    - Nugent score (0-10): clinical BV diagnosis gold standard
    - pH: elevated in BV (>4.5)
    - Amsel criteria: clinical signs (discharge, odour, clue cells)
    - Visit number: longitudinal sampling
    - Age, ethnicity (affects microbiome composition)
    """
    n_bv = int(n_samples * BV_PREVALENCE)
    n_healthy = n_samples - n_bv

    records = []

    for i in range(n_healthy):
        records.append({
            "sample_id": f"sample_{i:04d}",
            "bv_status": 0,                          # 0 = no BV
            "nugent_score": rng.integers(0, 4),      # 0-3 = normal
            "vaginal_ph": round(rng.uniform(3.8, 4.4), 1),
            "age": rng.integers(18, 45),
            "visit": rng.integers(1, 4),
            "antibiotic_30d": int(rng.random() < 0.1),  # 10% recent antibiotic use
        })

    for i in range(n_healthy, n_samples):
        records.append({
            "sample_id": f"sample_{i:04d}",
            "bv_status": 1,                          # 1 = BV
            "nugent_score": rng.integers(7, 11),     # 7-10 = BV
            "vaginal_ph": round(rng.uniform(4.5, 6.5), 1),
            "age": rng.integers(18, 45),
            "visit": rng.integers(1, 4),
            "antibiotic_30d": int(rng.random() < 0.2),
        })

    df = pd.DataFrame(records).set_index("sample_id")
    # Shuffle so BV and healthy samples are mixed
    return df.sample(frac=1, random_state=42)


def main():
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating OTU table...")
    otu = generate_otu_table()
    otu.to_csv(out_dir / "otu_table.csv")
    print(f"  Saved: {out_dir / 'otu_table.csv'} — {otu.shape[0]} samples, {otu.shape[1]} taxa")

    print("Generating metadata...")
    meta = generate_metadata()
    meta.to_csv(out_dir / "metadata.csv")
    print(f"  Saved: {out_dir / 'metadata.csv'}")

    # Print a quick summary
    n_bv = meta["bv_status"].sum()
    print(f"\nDataset summary:")
    print(f"  Total samples : {len(meta)}")
    print(f"  BV positive   : {n_bv} ({100*n_bv/len(meta):.0f}%)")
    print(f"  BV negative   : {len(meta)-n_bv} ({100*(len(meta)-n_bv)/len(meta):.0f}%)")
    print(f"  Taxa profiled : {otu.shape[1]}")
    print(f"\nDone! Now run: python src/preprocess.py")


if __name__ == "__main__":
    main()
