<h1 align="center">Tree-Based Visualization of Data Interaction Effects in Data Pruning</h1>

<p align="center">
  An interactive dashboard that shows how training examples <b>interact</b>,<br>
  so that data pruning can take combined effects into account.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.5">
  <img src="https://img.shields.io/badge/Streamlit-1.42-FF4B4B?logo=streamlit&amp;logoColor=white" alt="Streamlit 1.42">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#at-a-glance">At a glance</a> ·
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#project-structure">Project structure</a>
</p>

<p align="center">
  <img src="docs/figures/app_screenshot.png" alt="Live screenshot of the Streamlit dashboard showing the interactive tree visualization" width="850">
</p>
<p align="center"><em>The live Streamlit dashboard: each node is a specific combination of training points, colored by
the resulting model accuracy on the selected test example (3485). Dashed red edges mark statistically
significant McNemar-test transitions.</em></p>

## At a glance

<table>
  <tr><td><b>Problem</b></td><td>Additive data attribution scores each training point on its own, so combined effects stay hidden.</td></tr>
  <tr><td><b>Approach</b></td><td>Retrain a CNN for subsets of a few selected training points and show the results as an interactive tree.</td></tr>
  <tr><td><b>Scale</b></td><td>7,000 training runs on a subset of 10,000 FashionMNIST images, plus 60 retrainings per tree node.</td></tr>
  <tr><td><b>Example&nbsp;result</b></td><td>Two training points together raise accuracy on one test image from 0.30 to 0.75; adding their separate effects predicts 0.64.</td></tr>
  <tr><td><b>Built&nbsp;with</b></td><td>Python, PyTorch, Streamlit, Plotly, NetworkX, scikit-learn</td></tr>
</table>

Research project (Forschungsarbeit) exploring whether a **tree-based structure can visualize
interaction effects between training examples**, in order to better understand and improve **data
pruning** decisions. Conducted at the [Fraunhofer Institute for Manufacturing Engineering and
Automation (IPA)](https://www.ipa.fraunhofer.de/) / University of Stuttgart (Dec 2024 – May 2025),
supervised by Prof. Dr. Marco Huber and M.Sc. Danilo Brajovic. Methodology and results are
demonstrated with a CNN trained on FashionMNIST, via an interactive Streamlit dashboard.

## Research question

> Can a tree structure be used to visualize interactions, in order to improve and understand data
> pruning?

Broken into three sub-questions, answered in the results below:
1. Is a tree structure suitable for visualizing interaction effects?
2. Do non-trivial interaction effects actually exist between training points?
3. Can the resulting insights be used for data pruning decisions?

## Motivation

Established data attribution and data valuation methods — Shapley values, influence functions,
[TRAK](https://arxiv.org/abs/2303.14186), [STI-KNN](https://arxiv.org/abs/2304.01224),
[OpenDataVal](https://arxiv.org/abs/2306.10577) — quantify the influence of training points under
an implicit **additivity assumption**: a training set's effect is modeled as the sum of independent,
per-point contributions. This is often false for non-linear models. Two training points can be:

- **Synergistic**: their combined effect on a prediction exceeds the sum of their individual effects.
- **Antagonistic**: they counteract each other.
- **Test-point-dependent**: helpful for one test case, harmful for another.

For data pruning — removing training points to shrink a dataset — ignoring these effects is
risky: a point with a negligible *individual* effect may be essential in combination with another,
and would be wrongly discarded by additive scoring. This project makes such interactions visible and
measurable rather than assumed away.

## Results

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/figures/synergy_case_study.png"><img src="docs/figures/synergy_case_study.png" alt="Synergy case study" width="100%"></a>
      <br><b>Synergy</b><br>Points {1642, 4864}, test 3485: accuracy 0.30 → 0.75, additive expectation 0.64.
    </td>
    <td width="50%" valign="top">
      <a href="docs/figures/multi_test_synergy.png"><img src="docs/figures/multi_test_synergy.png" alt="Case study across two test points" width="100%"></a>
      <br><b>Two test points at once</b><br>Points {115, 1642}: test 3485 from 0.30 to 0.67, test 4947 from 0.38 to 0.48.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/figures/nonmonotone_subset.png"><img src="docs/figures/nonmonotone_subset.png" alt="Non-monotone subset case study" width="100%"></a>
      <br><b>Non-monotone subsets</b><br>Pair {1642, 2437}: accuracy 0.68 on test 3485, above its larger supersets in this tree.
    </td>
    <td width="50%" valign="top">
      <a href="docs/figures/antagonistic_case_study.png"><img src="docs/figures/antagonistic_case_study.png" alt="Antagonistic case study" width="100%"></a>
      <br><b>Test-point-dependent effects</b><br>Adding 2437 to {1215}: test 4947 from 0.22 to 0.47, test 1152 from 0.38 to 0.22.
    </td>
  </tr>
</table>

<details>
<summary><b>Read the four case studies in detail</b></summary>

<br>

**Non-trivial interaction effects — synergy.** Training points {1642} and {4864} were analyzed for
test index 3485: baseline accuracy (no points active) is 0.30; point {4864} alone raises it to 0.37
(+0.07), point {1642} alone to 0.57 (+0.27). Under an additive assumption, the combination should
reach 0.30 + 0.07 + 0.27 = **0.64**. The measured accuracy for {1642, 4864} together is **0.75** —
0.11 above this back-of-the-envelope additive expectation, confirmed significant by McNemar's test
(p = 0.0026, χ²(1) = 9.09). Separately, the dashboard's formal Faith-SHAP interaction index (which
uses a different baseline convention, v(∅) = 0, rather than the measured 0.30) quantifies the same
pair's synergy at **+0.058** — a distinct, complementary metric from the +0.11 raw deviation above,
not the same number restated. Both agree on the conclusion: a point that looks weak in isolation
(+0.07) turns out essential in combination — an additive/naive pruning method would have discarded
it.

<p align="center">
  <img src="docs/figures/synergy_case_study.png" alt="Synergy case study: interaction tree with hover tooltip showing accuracy and interaction SHAP value" width="800">
</p>

**Combined improvement across multiple test points.** Training points {115, 1642} jointly raise
accuracy for *two* different test points beyond either point alone: test 3485 goes 0.30→0.67, test
4947 goes 0.38→0.48. Note the dashboard's Faith-SHAP interaction value for this pair (visible in the
figure) is slightly *negative* (−0.007) even though both raw accuracies improve — a reminder that
"jointly better than either alone" and "positive formal interaction index" are related but not
identical: the interaction index isolates the deviation from an additive baseline, while the raw
accuracies here happen to both be high already. The combination is still practically useful (broadly
beneficial across two predictions), just not a textbook synergy by the interaction-index definition.

<p align="center">
  <img src="docs/figures/multi_test_synergy.png" alt="Case study: combination {115, 1642} improving accuracy for two different test points" width="800">
</p>

**Non-monotone subsets — bigger isn't always better.** The pair {1642, 2437} reaches an
Interaction-SHAP value of **+0.058** and 0.68 accuracy for test 3485. Adding *any* further training
point to this already-optimal pair only reduces accuracy (down to 0.60–0.65) — a pruning strategy
that keeps adding "helpful-looking" points would overshoot the optimum found by the tree.

<p align="center">
  <img src="docs/figures/nonmonotone_subset.png" alt="Case study: the pair {1642, 2437} outperforms all larger supersets containing it" width="800">
</p>

**Antagonistic, test-point-dependent effects.** The same pair {1215, 2437} has an Interaction-SHAP
value of **+0.061** and improves test index 4947 (0.22→0.47), while simultaneously *worsening* test
index 1152 (0.38→0.22) — one combination, opposite effects depending on which prediction is being
explained. This is exactly the kind of effect an aggregate, additive attribution score would hide.

<p align="center">
  <img src="docs/figures/antagonistic_case_study.png" alt="Case study: the pair {1215, 2437} helps one test point and hurts another" width="800">
</p>

</details>

<details>
<summary><b>Attribution and influence distribution</b></summary>

<br>

**Attribution: top/bottom influential examples.** For a given test image, the training examples
with the strongest positive and negative influence on its prediction accuracy are visually
inspectable — often correlating with visual similarity or label ambiguity.

<p align="center">
  <img src="docs/figures/top_bottom_influence.png" alt="Top and bottom influential training examples for a test sample" width="800">
</p>

**Influence distribution & clustering.** Aggregated influence scores across all test instances form
a bimodal distribution, separating a majority of mildly-positive, low-impact training points from a
smaller cluster of strongly influential ones — confirmed by k-means clustering into two centers.

<p align="center">
  <img src="docs/figures/influence_distribution.png" alt="Distribution of influence values across all test instances" width="440">
  <img src="docs/figures/cluster_kmeans.png" alt="K-means clustering of influence values" width="400">
</p>

</details>

**Answer to the research question.** The tree structure is a viable way to visualize interaction
effects (practical up to ~5 jointly considered training points / 32 nodes, before visual complexity
becomes limiting). Non-trivial synergistic, antagonistic, and test-dependent interactions were
empirically confirmed to exist and are missed by additive attribution methods. These interactions
translate into concrete pruning recommendations, e.g. keeping low-individual-influence points that
are part of a synergistic pair, or preferring a small optimal subset over a larger superset.

## Method

**1. Model & dataset ([`cnn_model.py`](src/cnn_model.py), [`data_utils.py`](src/data_utils.py)).**
A compact CNN (4 conv blocks, 16→32→64→128 filters, batchnorm + ReLU, max-pooling after the first
three blocks, global average pooling, FC head 128→64→10, dropout 0.3) is trained on
[FashionMNIST](https://github.com/zalandoresearch/fashion-mnist). For tractability, a fixed random
subset of *n* = 10,000 (of the 60,000 training images) is used, and **7,000 independent training
runs** are performed, each on a random subset of 50–1,000 points, evaluated on the full test set.

**2. Data attribution matrix ([`data_attribution.py`](src/data_attribution.py),
[`TRAK_code_.py`](src/TRAK_code_.py)).** From the 7,000 runs, a 10,000×10,000 attribution matrix *A*
is approximated: for each (train index *k*, test index *j*) pair, `A[j,k] ≈ mean_accuracy(j | k
included) − mean_accuracy(j | k excluded)` — a Leave-One-Out-style influence estimate obtained by
averaging over many random contexts instead of exhaustive retraining.

<p align="center">
  <img src="docs/figures/attribution_matrix.png" alt="Attribution matrix heatmap" width="480">
</p>

**3. Heuristic candidate selection ([`top_bottom_analysis.py`](src/top_bottom_analysis.py),
[`cluster_code.py`](src/cluster_code.py)).** A full pairwise interaction analysis over 10,000 points
is infeasible (~50 million pairs). A heuristic instead selects ~10–30 test instances (highest
variance / highest / lowest average influence) and, per test instance, ~20–50 candidate training
points (top/lowest influence, class-based pairs), reducing the search space from `O(n²·m)` to
`O(k²·t)`.

**4. Interaction tree ([`Baumstruktur.py`](src/Baumstruktur.py), [`danilo_baum.py`](src/danilo_baum.py)).**
For *k* = 5 selected training indices, every subset (the full powerset, depth `d_max` = 5, i.e. 31
nodes) is evaluated directly: for each subset, the model is retrained `n_exp` = 60 times on a random
background of 50–1,000 points with the subset forced in/out, and the resulting mean test accuracy is
stored as a tree node — depth = number of jointly considered training points.

**5. Interactive visualization ([`st_app.py`](src/st_app.py),
[`Baumstruktur_visualisierung.py`](src/Baumstruktur_visualisierung.py)).** A Streamlit + Plotly/
NetworkX app renders the tree hierarchically (root = empty set, as a square; all other nodes as
circles). Node **color** encodes accuracy for a primary test index; node **size** can dually encode
accuracy for a second test index. Edges are annotated with McNemar-test significance, and a hover
tooltip shows exact train indices, accuracies, and the computed interaction value.

<p align="center">
  <img src="docs/figures/tree_visualization.png" alt="Tree visualization figure from the thesis showing node color/shape encoding" width="700">
</p>

**6. Interaction quantification & significance
([`interaction_shap_index.py`](src/interaction_shap_index.py),
[`mcnemar_test.py`](src/mcnemar_test.py), [`p_value_calculator.py`](src/p_value_calculator.py)).**
The **Faith-SHAP interaction index** (a Möbius-transform generalization of Shapley values to sets of
points, computed pairwise by default via `max_order=2`, configurable to higher orders) quantifies
genuine synergy on top of the tree. `interaction_shap_index.py` implements two variants: a `'simple'`
pairwise-difference heuristic (the dashboard's default) and `'faith'`, the full Faith-SHAP
computation used to produce the case-study figures above — switch to `'faith'` in the dashboard
sidebar to reproduce those exact values. Each parent→child transition is additionally tested with a
**McNemar test** (paired binary correct/incorrect classifications, continuity-corrected
`χ² = (|b−c|−1)² / (b+c)`, α = 0.05) to check whether an accuracy change is statistically
significant.

## Tech Stack

| Purpose | Library |
|---|---|
| Deep learning | PyTorch, torchvision |
| Data / numerics | NumPy, pandas, SciPy, scikit-learn |
| Graph / tree structures | NetworkX |
| Visualization | Matplotlib, Seaborn, Plotly, streamlit-echarts |
| Dashboard | Streamlit |

## Setup

Requires **Python 3.12**.

```bash
git clone https://github.com/NielsN5/data-pruning-viz.git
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

> [!NOTE]
> The pre-computed trees (`baum_strukturen/`) and the full 10,000 × 10,000 attribution matrix are not part of
> this repository. The tree view needs at least one tree file, which the notebook
> `notebooks/_17_02_2025_Baumstruktur_2.0.ipynb` writes; the distribution and top/bottom pages need the matrix.

**Building an interaction tree from scratch** (retrains the model many times — runs on CPU but is
considerably faster with a CUDA GPU, auto-detected). Run from the repository root so relative data
paths resolve correctly:

```bash
python src/Baumstruktur.py
```

The `__main__` block in `Baumstruktur.py` builds a small demo tree (3 training indices, depth 3 → 7
nodes) for a quick, fast run; the thesis experiments used 5 training indices at depth 5 (31 nodes)
with 60 repetitions per node, which takes substantially longer.

**Data attribution / influence computation** is driven from the corresponding notebooks in
`notebooks/` (e.g. the `_30_01_2025_*` and `_04_02_2025_*` experiments), which call into
`data_attribution.py` / `TRAK_code_.py` and write results to `data_attribution_results/`.

## Comparison to existing approaches

| Method | Interaction effects? | Scope |
|---|---|---|
| Shapley value / Data Shapley | No (additive) | Exponential complexity, exact only for small sets |
| Influence functions | No (local linear approx.) | Efficient, but misses non-linear interactions |
| TRAK | No (pairwise scalar attribution) | Scalable, no higher-order modeling |
| STI-KNN | Pairwise only | Exact, but limited to k-NN models, matrix view |
| SHAPIQ | Yes, any order | Operates on input *features*, not training instances |
| **This work** | **Yes, pairwise by default (Faith-SHAP `max_order` configurable to higher orders)** | Training-instance level, tree visualization + interaction quantification |

## Limitations

- **Combinatorial explosion**: each additional candidate training point doubles the number of tree
  nodes; practical only for ≤5 points per tree.
- **Compute cost**: every node requires 60 retraining runs for statistical robustness.
- **Heuristic-dependent**: interaction discovery is limited to the candidate points selected by the
  heuristic — relevant interactions outside that set are not found.
- **Model-specific**: reported synergies/antagonisms are specific to the CNN architecture used and
  may not generalize to other models.
- **Analysis tool, not an automated pruning algorithm**: the framework informs, but does not by
  itself execute, pruning decisions.

## Project Structure

<details>
<summary><b>Show the folder structure</b></summary>

<br>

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
├── docs/figures/                  # Figures used in this README
├── LICENSE                        # MIT License
└── CITATION.cff                   # Citation metadata
```

All modules in `src/` import each other as flat siblings (no package prefix), so run scripts from
the repository root as shown above — Python resolves both the sibling imports and the relative
`data/` paths correctly that way.

</details>

## Attribution

- **Dataset**: Xiao, Rasul & Vollgraf, [Fashion-MNIST: a novel image dataset for benchmarking machine
  learning algorithms](https://arxiv.org/abs/1708.07747) (2017), Zalando Research.
- **TRAK**: Park, Georgiev, Ilyas, Leclerc & Madry, [TRAK: Attributing Model Behavior at Scale](https://arxiv.org/abs/2303.14186) (2023).
- **Data Shapley**: Ghorbani & Zou, [Data Shapley: Equitable Valuation of Data for Machine Learning](https://arxiv.org/abs/1904.02868) (2019).
- **Faith-SHAP**: Tsai, Yeh & Ravikumar, [Faith-Shap: The Faithful Shapley Interaction Index](https://arxiv.org/abs/2203.00870) (2023).
- **STI-KNN**: Belaid, El Mekki, Rabus & Hüllermeier, [Optimizing Data Shapley Interaction Calculation from O(2ⁿ) to O(tn²) for KNN Models](https://arxiv.org/abs/2304.01224) (2023).
- **SHAPIQ**: Muschalik, Baniecki, Fumagalli, Kolpaczki, Hammer & Hüllermeier, [shapiq: Shapley Interactions for Machine Learning](https://arxiv.org/abs/2410.01649) (2024).
- **McNemar's test**: Fagerland, Lydersen & Laake, [The McNemar test for binary matched-pairs data](https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/1471-2288-13-91) (2013).
- **Author**: Niels Nahrstedt — Forschungsarbeit, Fraunhofer IPA / Institut für Industrielle
  Fertigung und Fabrikbetrieb, Universität Stuttgart. Supervised by Prof. Dr. Marco Huber and
  M.Sc. Danilo Brajovic (Dec 2024 – May 2025).

If you use or reference this work, see [`CITATION.cff`](CITATION.cff) for citation details.

## License

Code in this repository is released under the [MIT License](LICENSE).
