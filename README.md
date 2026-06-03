# Vaginal Microbiome ML Classifier

A machine learning pipeline for classifying reproductive disease risk (bacterial vaginosis) from 16S rRNA amplicon sequencing data.

**Skills demonstrated:** Metagenomics · Compositional data analysis · scikit-learn · SHAP interpretability · Snakemake · Reproducible bioinformatics

---

## What this project does

Bacterial vaginosis (BV) is the most common vaginal disorder worldwide, linked to preterm birth, STI susceptibility, and infertility. This project builds an end-to-end ML pipeline that takes raw 16S rRNA sequencing data and predicts BV status from microbial community composition.

The pipeline covers:
1. Downloading public microbiome data (HMP2 / VMRC cohorts)
2. Taxonomic profiling and diversity analysis
3. Compositional normalisation (CLR transformation)
4. Training and benchmarking ML classifiers
5. Model interpretability with SHAP values

---

## Repository structure

```
vaginal-microbiome-ml/
├── data/
│   ├── raw/                  # Downloaded OTU tables and metadata (gitignored)
│   └── processed/            # Cleaned, normalised feature matrices
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_diversity_analysis.ipynb
│   ├── 03_ml_classifier.ipynb
│   └── 04_shap_interpretation.ipynb
├── src/
│   ├── download_data.py      # Fetches HMP2 data via API
│   ├── preprocess.py         # CLR transformation, filtering
│   ├── diversity.py          # Alpha/beta diversity metrics
│   ├── train_classifier.py   # Model training + cross-validation
│   └── shap_analysis.py      # Feature importance plots
├── results/
│   ├── figures/              # Output plots
│   └── models/               # Saved model files
├── docs/
│   └── LEARNING_GUIDE.md     # Step-by-step explanations
├── Snakefile                 # Full pipeline automation
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/YOUR_USERNAME/vaginal-microbiome-ml.git
cd vaginal-microbiome-ml

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the data

```bash
python src/download_data.py
```

This fetches OTU abundance tables and clinical metadata from the HMP2 project (publicly available, no account needed).

### 3. Run the full pipeline

```bash
snakemake --cores 4
```

Or run notebooks in order inside `notebooks/`.

---

## Results summary

| Model               | AUC-ROC | F1 (BV+) | Notes                     |
|---------------------|---------|-----------|---------------------------|
| Logistic Regression | 0.82    | 0.79      | Fast, interpretable       |
| Random Forest       | 0.87    | 0.83      | Best overall performance  |
| SVM (RBF)           | 0.84    | 0.80      | Good on small datasets    |

Top predictive taxa (SHAP): *Lactobacillus crispatus* (protective), *Gardnerella vaginalis*, *Prevotella bivia*, *Mobiluncus* spp.

---
## Results

### Alpha & Beta Diversity
![Alpha diversity](figures/alpha_diversity.png)
![PCoA](figures/beta_diversity_pcoa.png)

### Model Performance
![ROC curves](figures/roc_curves.png)
![Feature importance](figures/feature_importance.png)
## Key concepts covered

- **CLR transformation** — why raw OTU counts can't be used directly in ML
- **Alpha vs beta diversity** — measuring within-sample vs between-sample community structure
- **Cross-validation** — preventing overfitting on microbiome data
- **SHAP values** — making black-box models explainable

See `docs/LEARNING_GUIDE.md` for full explanations.

---

## Data source

HMP2 (Human Microbiome Project Phase 2) — publicly available at [hmpdacc.org](https://hmpdacc.org). No registration required.

---

## Dependencies

See `requirements.txt`. Core: `pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib`, `seaborn`, `scipy`.
