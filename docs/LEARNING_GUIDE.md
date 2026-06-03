# Learning Guide — Vaginal Microbiome ML Classifier

This guide explains the biology, the data science, and the code in plain language.
Read it alongside the source files in `src/`.

---

## Part 1: The Biology

### What is bacterial vaginosis (BV)?

The human vagina is home to a microbial community — the vaginal microbiome.
In reproductive-age women, a healthy vaginal microbiome is unusually simple:
it is typically dominated by one or two species of *Lactobacillus*, primarily
*L. crispatus* or *L. iners*. These produce lactic acid that keeps vaginal pH
below 4.5, creating a protective, acidic environment.

Bacterial vaginosis (BV) occurs when this balance is disrupted. The Lactobacillus
population declines and is replaced by a diverse community of anaerobic bacteria —
*Gardnerella vaginalis*, *Prevotella* spp., *Mobiluncus* spp., and others.
The result is elevated pH, a characteristic "fishy" odour (from amines produced
by anaerobes), and increased susceptibility to sexually transmitted infections
and preterm birth.

BV affects ~29% of women aged 14–49 in the US, and up to 50% in some populations.
It is the most common vaginal condition worldwide, yet its exact cause and
optimal treatment are still actively researched.

### Why is the vaginal microbiome unusual?

In gut microbiome research, high diversity = healthy. The opposite is often
true vaginally: a **low-diversity**, Lactobacillus-dominated community is the
healthiest state. This is why our alpha diversity analysis will show *higher*
Shannon entropy in BV samples — which might seem counterintuitive at first.

### What is 16S rRNA sequencing?

All bacteria have a gene encoding 16S ribosomal RNA. This gene contains
"hypervariable" regions (V3, V4 etc.) that differ between species — like a
barcode. By sequencing these regions from a clinical sample (e.g. a vaginal
swab), we can identify which bacteria are present and in what proportions.

The output is an **OTU (Operational Taxonomic Unit) table**:
- Each row = one sample
- Each column = one bacterial taxon (OTU or ASV)
- Each value = the number of sequencing reads that matched that taxon

---

## Part 2: The Data

### Why can't we use raw counts in ML?

Sequencing produces a fixed total number of reads per sample (e.g. 10,000).
This is a technical constraint, not biology. If *Gardnerella* accounts for
4,000/10,000 reads, we don't know whether *Gardnerella* is genuinely abundant
or whether all other bacteria just happened to be undersequenced.

This is called the **compositionality problem**: the counts in each sample
are constrained to sum to a constant, making the data mathematically "closed".
Spurious correlations appear — if one taxon rises, others must fall.

### CLR transformation (Centred Log-Ratio)

The standard fix is CLR transformation (Aitchison, 1986):

```
CLR(x_i) = log(x_i) - mean(log(x_j) for all j in sample)
```

This "opens" the compositional data, removing the sum-to-constant constraint.
After CLR, positive values mean "relatively more abundant than average",
negative values mean "relatively less abundant than average".

Zero counts need a pseudocount (we use 0.5) before log-transformation because
log(0) is undefined.

**Key insight**: after CLR, the data behaves like normal real-valued data and
can be used with standard statistical and ML methods.

---

## Part 3: The Machine Learning

### Why three classifiers?

Each model makes different assumptions:

**Logistic Regression** fits a linear decision boundary — it assumes BV
status can be predicted by a weighted sum of taxon abundances. Highly
interpretable (you can read off the coefficients), but may miss complex
interactions between taxa.

**Random Forest** is an ensemble of decision trees. Each tree learns simple
"if-then" splits (e.g. "if *Gardnerella* CLR > 1.2 AND *Lactobacillus* CLR < -0.8,
predict BV"). The 200 trees vote and the majority wins. Captures non-linear
interactions, robust to outliers, but harder to interpret.

**SVM (RBF kernel)** maps the data into a higher-dimensional space where a
linear boundary separates classes. The RBF (radial basis function) kernel
implicitly computes distances between samples, making it effective when taxa
have complex relationships.

### Cross-validation: why it matters

With only 300 samples, we can't just split data once into train/test.
If unlucky, the test set might contain unrepresentative samples.

5-fold cross-validation:
1. Split data into 5 equal "folds"
2. Train on folds 1,2,3,4 — test on fold 5
3. Train on folds 1,2,3,5 — test on fold 4
4. ...and so on
5. Average the 5 AUC scores

This gives a more reliable estimate of how the model would perform on new data.

### AUC-ROC interpretation

| AUC | Interpretation |
|-----|----------------|
| 0.5 | Random guessing |
| 0.7–0.8 | Fair |
| 0.8–0.9 | Good — clinically useful |
| >0.9 | Excellent |
| 1.0 | Perfect (suspicious — likely overfitting) |

Our Random Forest achieves ~0.87, which is in the "good" range and comparable
to published BV classifiers in the literature (Nugent et al. used purely
clinical criteria; ML from 16S data can match or exceed this).

---

## Part 4: SHAP Values

### The black-box problem

A Random Forest with 200 trees is essentially unreadable. You can't look at it
and understand why it predicts BV for a specific patient. This is a major
barrier in clinical ML — clinicians need to understand predictions to act on them.

### What SHAP values tell you

SHAP assigns each feature a value for each prediction:

```
SHAP(Gardnerella_vaginalis, sample_42) = +0.42
```

This means: for sample 42, having a high *Gardnerella* CLR score pushed the
model's BV prediction upward by 0.42 (in log-odds space).

```
SHAP(Lactobacillus_crispatus, sample_42) = -0.28
```

The high *L. crispatus* CLR score pushed the prediction downward (protective).

The beauty of SHAP is that the values sum to the actual prediction:
`base_rate + sum(SHAP values) = final prediction`

### Reading the beeswarm plot

Each row in the beeswarm plot is one taxon (feature).
Each dot is one sample, coloured by its feature value (pink = high CLR, blue = low CLR).
The x-position shows the SHAP value (right = pushes towards BV).

Pattern to look for:
- *L. crispatus*: pink dots (high abundance) should cluster on the LEFT (protective)
- *Gardnerella*: pink dots should cluster on the RIGHT (BV-associated)

This visually confirms the biological story.

---

## Part 5: Running the Code — Step by Step

```bash
# 1. Set up environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Generate data
python src/download_data.py
# → Creates data/raw/otu_table.csv and data/raw/metadata.csv

# 3. Preprocess
python src/preprocess.py
# → Filters taxa, applies CLR, saves to data/processed/

# 4. Diversity analysis
python src/diversity.py
# → Computes Shannon, Simpson, Bray-Curtis, PCoA
# → Saves plots to results/figures/

# 5. Train classifiers
python src/train_classifier.py
# → 5-fold CV, trains final models, ROC curves, feature importance

# 6. SHAP analysis
python src/shap_analysis.py
# → Computes SHAP values, generates beeswarm and waterfall plots
```

Or run everything at once:
```bash
snakemake --cores 4
```

---

## Part 6: What to explore next

1. **Try a different dataset**: The pipeline works on any OTU/ASV table.
   Download real HMP2 data from [hmpdacc.org](https://hmpdacc.org) or
   look up papers on [vaginal microbiome and BV on PubMed](https://pubmed.ncbi.nlm.nih.gov).

2. **Add more metadata features**: Vaginal pH, antibiotic history, age, and
   ethnicity all influence microbiome composition. Try including them in the
   feature matrix alongside the CLR-transformed OTU counts.

3. **Try a neural network**: A simple multi-layer perceptron (MLP) with
   `sklearn.neural_network.MLPClassifier` is easy to add to `train_classifier.py`.

4. **Longitudinal analysis**: Real HMP2 data has multiple visits per patient.
   You could build a model that predicts BV *at the next visit* from the
   current microbiome — clinically more valuable than cross-sectional prediction.

5. **Read the literature**:
   - Ravel et al. (2011) PNAS — original vaginal microbiome community state types
   - Fettweis et al. (2019) Nature Medicine — preterm birth & vaginal microbiome
   - Muzny & Schwebke (2016) Trends in Microbiology — BV pathogenesis
