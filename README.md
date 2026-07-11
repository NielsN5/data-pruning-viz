# Tree-Based Visualization of Data Interaction Effects in Data Pruning

Research project investigating how **combinations of training examples interact** to influence a
neural network's prediction on individual test samples — going beyond classical, single-example
data attribution (leave-one-out / Data Shapley) towards **higher-order interaction effects**
between training points. The methodology and an interactive Streamlit dashboard are demonstrated on
a CNN trained on FashionMNIST.

<p align="center">
  <img src="docs/figures/top_bottom_influence.png" alt="Top and bottom influential training examples for a test sample" width="850">
</p>

## Motivation

Data attribution methods (e.g. TRAK, Data Shapley, influence functions) typically ask: *"How much
does removing training example X change the model's accuracy on test example Y?"* — one training
point at a time. In practice, training examples rarely act independently: two examples might be
redundant (their combined effect is smaller than the sum of their individual effects), or
synergistic (their combined effect is larger). This project makes those **interaction effects**
visible and quantifiable by:

1. Building a **tree of all subset combinations** of a small set of candidate training indices, and
   empirically measuring the model's accuracy on a fixed test point for every subset.
2. Computing a **Shapley-style interaction index** on that tree to isolate the "synergy" that is
   *not* explained by the individual (first-order) contributions.
3. Visualizing the resulting tree, distributions, and top/bottom-influential examples interactively.

## Method

**1. Baseline data attribution.** For a large number of random training subsets, the model is
retrained and evaluated per test example, producing an influence score per (train, test) pair
(`data_attribution.py`, `TRAK_code_.py`, `fashion_mnist_attribution.py`). This surfaces the most
and least helpful training examples for a given prediction (`top_bottom_analysis.py`) and their
distribution across the dataset (`plotly_distributions.py`, `echarts_distributions.py`).

<p align="center">
  <img src="docs/figures/influence_distribution.png" alt="Distribution of influence values across all test instances" width="500">
  <img src="docs/figures/cluster_kmeans.png" alt="K-means clustering of influence values" width="420">
</p>

**2. Interaction tree ("Baumstruktur").** For a fixed test example and a small candidate set of
training indices, every subset (the *powerset*) of those indices is evaluated: the model is
retrained multiple times per subset with the fixed subset always included/excluded and a random
background of additional training points, then the mean accuracy and variance on the test point are
recorded as a tree node (`Baumstruktur.py`, `danilo_baum.py`). Depth in the tree corresponds to
subset size (`build_tree`, depth = number of jointly considered training examples).

**3. Interaction index.** On top of the tree, `interaction_shap_index.py` implements the
**Faith-SHAP interaction index** ("Faith-SHAP: The Faithful Shapley Interaction Index"), a
generalization of Shapley values to sets of features/points via a Möbius transform over the
powerset — quantifying genuine higher-order synergy rather than just summed individual effects.
Statistical significance of accuracy differences between tree nodes is checked with a **McNemar
test** (`mcnemar_test.py`) and binomial p-values (`p_value_calculator.py`).

**4. Interactive visualization.** A Streamlit app (`st_app.py`) ties everything together: an
interactive tree view (networkx + Plotly, `Baumstruktur_visualisierung.py`), distribution plots,
and a top/bottom-attribution browser for individual FashionMNIST images.

## Model & Dataset

- **Dataset:** [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) (60k train / 10k
  test grayscale images, 10 classes), loaded via `torchvision` and optionally reduced to a fixed
  random subset for faster experimentation (`data_utils.py`).
- **Model:** a compact CNN (`EnhancedFashionMNISTModel` in `cnn_model.py`) — 4 convolutional blocks
  with batch normalization, global average pooling, and a small fully-connected head — trained from
  scratch for each subset configuration.

## Tech Stack

| Purpose | Library |
|---|---|
| Deep learning | PyTorch, torchvision |
| Data / numerics | NumPy, pandas, SciPy, scikit-learn |
| Graph / tree structures | NetworkX |
| Visualization | Matplotlib, Seaborn, Plotly, streamlit-echarts |
| Dashboard | Streamlit |

## Setup

```bash
git clone <this-repo>
cd data-pruning-viz
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

FashionMNIST is downloaded automatically by `torchvision` on first run into `data/FashionMNIST/`
(no manual download needed).

## Running

**Interactive dashboard:**

```bash
streamlit run src/st_app.py
```

This opens the tree visualization, distribution plots, and top/bottom attribution browser at
`http://localhost:8501`.

**Building an interaction tree from scratch** (retrains the model many times — expect this to be
slow without a GPU). Run from the repository root so relative data paths resolve correctly:

```bash
python src/Baumstruktur.py
```

**Data attribution / influence computation** is driven from the corresponding notebooks in
`notebooks/` (e.g. the `_30_01_2025_*` and `_04_02_2025_*` experiments), which call into
`data_attribution.py` / `TRAK_code_.py` and write results to `data_attribution_results/`.

## Results

- **Top/bottom influence.** For a given test image, the training examples with the strongest
  positive and negative influence on its prediction accuracy are visually inspectable — often
  correlating with visual similarity or label ambiguity (see figure above).
- **Influence distribution.** Aggregated influence scores across all test instances form a
  bimodal distribution, separating a majority of mildly-positive, low-impact training points from a
  smaller cluster of strongly influential ones — confirmed by k-means clustering into two centers.
- **Interaction effects.** The Faith-SHAP interaction index on the tree structure reveals pairs/
  sets of training examples whose joint effect deviates measurably from the sum of their individual
  (first-order) attributions, i.e. genuine data interaction beyond classical single-point
  attribution.

*Figures above are illustrative outputs extracted from the experiment notebooks in `notebooks/`.*

## Project Structure

```
.
├── src/
│   ├── cnn_model.py                  # CNN architecture + train/eval loop
│   ├── data_utils.py                 # FashionMNIST loading & subset reduction
│   ├── Baumstruktur.py                # Interaction-tree construction (core algorithm)
│   ├── danilo_baum.py                # Alternative tree-building variant
│   ├── interaction_shap_index.py     # Faith-SHAP interaction index on tree structures
│   ├── mcnemar_test.py                # McNemar significance test between tree nodes
│   ├── p_value_calculator.py          # Binomial p-value utilities
│   ├── data_attribution.py            # Random-subset attribution experiments
│   ├── TRAK_code_.py                  # TRAK-style attribution
│   ├── fashion_mnist_attribution.py   # Attribution results for FashionMNIST images
│   ├── top_bottom_analysis.py         # Top/bottom influential example extraction
│   ├── cluster_code.py                # K-means clustering of influence values
│   ├── st_app.py                      # Streamlit dashboard (entry point)
│   ├── Baumstruktur_visualisierung.py # Tree rendering (networkx + Plotly)
│   ├── plotly_distributions.py        # Distribution plots (Plotly)
│   ├── echarts_distributions.py       # Distribution plots (ECharts)
│   └── Verteilungen_code.py           # Distribution plots (Matplotlib/Seaborn)
├── data/                          # Reduced-dataset CSVs + downloaded FashionMNIST (gitignored)
├── data_attribution_results/      # Example attribution result CSVs
├── baum_strukturen/               # Generated tree pickles (not tracked in git)
├── notebooks/                     # Chronological experiment notebooks
└── docs/figures/                  # Figures used in this README
```

All modules in `src/` import each other as flat siblings (no package prefix), so run scripts from
the repository root as shown above — Python resolves both the sibling imports and the relative
`data/` paths correctly that way.

## Attribution

- Interaction index based on **Faith-SHAP: The Faithful Shapley Interaction Index**.
- Dataset: [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research).
- Author: Niels Nahrstedt.
