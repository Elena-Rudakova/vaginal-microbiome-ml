# Snakemake pipeline — Vaginal Microbiome ML Classifier
#
# HOW SNAKEMAKE WORKS
# -------------------
# Snakemake is a workflow manager for bioinformatics. Instead of running scripts
# manually in order, you define RULES that specify:
#   - input files a rule needs
#   - output files a rule produces
#   - the shell command or Python script to run
#
# Snakemake figures out the correct order automatically by tracing which
# rule's output is another rule's input. It also only re-runs steps where
# inputs have changed (like Make, but readable).
#
# Run the full pipeline with: snakemake --cores 4
# Visualise the DAG with:     snakemake --dag | dot -Tpng > dag.png

rule all:
    """
    The 'all' rule is the target — it lists the final outputs we want.
    Snakemake works backwards from here to figure out what needs to run.
    """
    input:
        "results/figures/alpha_diversity.png",
        "results/figures/beta_diversity_pcoa.png",
        "results/figures/roc_curves.png",
        "results/figures/feature_importance.png",
        "results/figures/shap_bar.png",
        "results/shap_values.csv",
        "results/cv_summary.csv",


rule download_data:
    """Step 1: Generate/download OTU table and metadata."""
    output:
        "data/raw/otu_table.csv",
        "data/raw/metadata.csv",
    shell:
        "python src/download_data.py"


rule preprocess:
    """Step 2: Filter low-prevalence taxa and apply CLR transformation."""
    input:
        "data/raw/otu_table.csv",
        "data/raw/metadata.csv",
    output:
        "data/processed/otu_clr.csv",
        "data/processed/otu_relative_abundance.csv",
        "data/processed/otu_filtered_counts.csv",
    shell:
        "python src/preprocess.py"


rule diversity:
    """Step 3: Calculate and plot alpha and beta diversity."""
    input:
        "data/processed/otu_filtered_counts.csv",
        "data/processed/otu_relative_abundance.csv",
        "data/raw/metadata.csv",
    output:
        "data/processed/alpha_diversity.csv",
        "data/processed/pcoa_coords.csv",
        "results/figures/alpha_diversity.png",
        "results/figures/beta_diversity_pcoa.png",
    shell:
        "python src/diversity.py"


rule train:
    """Step 4: Train ML classifiers and evaluate with cross-validation."""
    input:
        "data/processed/otu_clr.csv",
        "data/raw/metadata.csv",
    output:
        "results/models/random_forest.pkl",
        "results/models/logistic_regression.pkl",
        "results/models/svm.pkl",
        "results/figures/roc_curves.png",
        "results/figures/feature_importance.png",
        "results/cv_summary.csv",
    shell:
        "python src/train_classifier.py"


rule shap:
    """Step 5: Compute SHAP values and generate interpretability plots."""
    input:
        "data/processed/otu_clr.csv",
        "data/raw/metadata.csv",
        "results/models/random_forest.pkl",
    output:
        "results/figures/shap_bar.png",
        "results/figures/shap_waterfall_sample0.png",
        "results/shap_values.csv",
    shell:
        "python src/shap_analysis.py"
