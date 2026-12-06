# SVM from Scratch: Margin, Regularization, and Nonlinear Boundaries

DS623 Math & Statistics for Data Science, City University of Seattle.
**Team:** Nada Feteiha, Cuong Vo

We implement a soft-margin Support Vector Machine from scratch using only NumPy and Pandas, with matplotlib for the
plots. We derive the dual problem and the KKT conditions and train the model with Sequential Minimal Optimization
(SMO). Then we compare two models on the Breast Cancer Wisconsin (Diagnostic) data:

| | Original model | Revised model |
|---|---|---|
| Kernel | linear, K(x, z) = xᵀz | RBF, K(x, z) = exp(−γ‖x − z‖²) |
| Hyperparameters | C | C and γ |
| Solver | SMO (same code) | SMO (same code) |

No machine-learning library is used. Splitting, scaling, cross-validation, kernels, the solver, and the metrics are
all written in this repository.

## Data
- **Breast Cancer Wisconsin (Diagnostic)** from the UCI Machine Learning Repository (Wolberg, Mangasarian, Street &
  Street, 1993, https://doi.org/10.24432/C5DW2B). The file is included as `data/wdbc.data`.
- 569 tumors: 212 malignant and 357 benign. Each tumor has 30 numerical features: the mean, standard error, and
  worst value of 10 measurements of the cell nuclei.
- Labels: malignant = +1 (the positive class), benign = −1.

## Structure
```
svm-from-scratch/
├── data/wdbc.data          the data set
├── src/
│   ├── data_utils.py       loading, stratified train/test split, StandardScaler, stratified k-fold
│   ├── kernels.py          linear and RBF kernels (vectorized Gram matrices)
│   ├── smo.py              SMO solver (Platt's heuristics, error cache, KKT stopping rule)
│   ├── svm.py              SVM class: SVM(kernel="linear" | "rbf", C, gamma), both models
│   ├── metrics.py          confusion matrix, accuracy, precision, recall, F1
│   ├── evaluation.py       cross_validate: stratified k-fold CV, scaler refitted inside each fold
│   ├── _smo.py             second SMO solver (Cuong), used by the two classes below
│   ├── linear_svm.py       LinearSVM (Cuong), independent implementation used as a cross-check
│   └── kernel_svm.py       KernelSVM (Cuong), independent implementation used as a cross-check
├── notebooks/              experiments (run in order, see below)
├── report/                 paper, slides, and figures (git-ignored, figures are written to report/figures)
└── requirements.txt
```

## Notebooks
| Notebook | What it does |
|---|---|
| `01_eda.ipynb` | Data checks, class balance, feature distributions, correlations, and a test of the split and the scaler |
| `02_toy_2d_checks.ipynb` | 2D toy data: the KKT conditions hold, the dual objective never decreases, and plots show the effect of C and γ; on circles the linear SVM fails and the RBF SVM succeeds |
| `03_linear_svm.ipynb` | Original model: sweep of C (margin width, support vectors, train vs CV F1), choice of C, test evaluation, feature weights |
| `04_rbf_svm.ipynb` | Revised model: CV grid over C × γ, why a large γ fails in 30 dimensions, test evaluation, cross-check with `KernelSVM` |
| `05_comparison.ipynb` | Part 1: both models on the same test set. Part 2: the whole pipeline repeated over 10 random splits. Part 3: a 2D PCA view of both boundaries |

## Protocol
- Stratified 80/20 split (seed 42): 456 training and 113 test tumors. The test set is used once, at the end.
- Features are standardized with means and standard deviations from the training data only.
- Hyperparameters are chosen by stratified 5-fold CV, with the scaler refitted inside each fold. The selection rule:
  1. highest mean CV F1, rounded to 3 decimals
  2. then higher CV recall
  3. then the unrounded F1
- Grids:
  - Linear: C ∈ {0.001, 0.01, 0.1, 1, 10, 100}
  - RBF: C ∈ {0.1, 1, 10, 100} × γ ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}

## Results
**Seed-42 test set (113 tumors, 42 malignant)**

| Model | Accuracy | Precision | Recall | F1 | Missed cancers (FN) | False alarms (FP) | Support vectors |
|---|---|---|---|---|---|---|---|
| Linear (C = 1) | 0.965 | 0.952 | 0.952 | 0.952 | 2 | 2 | 35 |
| RBF (C = 10, γ = 0.01) | 0.982 | 1.000 | 0.952 | 0.976 | 2 | 0 | 52 |

**10 random splits, re-tuned each time (mean ± std)**

| Model | Accuracy | Precision | Recall | F1 | Support vectors |
|---|---|---|---|---|---|
| Linear | 0.979 ± 0.013 | 0.983 ± 0.020 | 0.960 ± 0.023 | 0.971 ± 0.017 | 47.4 |
| RBF | 0.972 ± 0.016 | 0.974 ± 0.026 | 0.950 ± 0.031 | 0.961 ± 0.022 | 84.5 |

**Main findings**
- **Seed 42 favored RBF.** On the seed-42 split, RBF looked better, but only because it got two benign tumors right
  that the linear model called malignant. Both models missed the same two cancers.
- **Over 10 splits, RBF never beat the linear model on F1.** The paired F1 difference (RBF − linear) is
  −0.010 ± 0.011: linear better in 7 splits, tied in 3. The linear model is simpler, uses about half as many support
  vectors, and gives interpretable feature weights. Its largest weight is worst texture.
- **Regularization behaves as the theory predicts.** As C grows, the margin shrinks from 6.07 to 0.10, the training
  F1 rises to 1.000, and the CV F1 peaks at C = 0.1–1 and then falls (overfitting).
- **A large γ breaks the RBF model.** At γ = 1 the RBF model predicts every tumor benign. In 30 dimensions the
  median squared distance between tumors is about 39, so all kernel values are close to 0 and f(x) ≈ b < 0.
- **The independent implementations agree.** The second implementations (`LinearSVM`, `KernelSVM`) give the same
  test predictions as `SVM`.

## How to run
Tested with Python 3.12.
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```
Run the notebooks in order, 01 to 05, from the `notebooks/` folder. Each notebook adds the project root to `sys.path`
so `src` can be imported. Figures are saved to `report/figures/`. Notebook 05 takes about 5 minutes because
Part 2 re-tunes both models on 10 splits. The others take less than a minute or two each.

To run everything without opening Jupyter:
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb --ExecutePreprocessor.timeout=1200
```

## Minimal example
```python
from src.data_utils import load_data, train_test_split_stratified, StandardScaler
from src.svm import SVM
from src.metrics import classification_report

X, y = load_data()
X_tr, X_te, y_tr, y_te = train_test_split_stratified(X, y, test_size=0.2, seed=42)
scaler = StandardScaler().fit(X_tr)
model = SVM(kernel="rbf", C=10, gamma=0.01).fit(scaler.transform(X_tr), y_tr)
print(classification_report(y_te, model.predict(scaler.transform(X_te))))
```

## References
- Platt, J. C. (1998). *Sequential minimal optimization: A fast algorithm for training support vector machines*
  (Technical Report MSR-TR-98-14). Microsoft Research.
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- Wolberg, W. H., Mangasarian, O. L., Street, N., & Street, W. N. (1993). *Breast Cancer Wisconsin (Diagnostic)*
  [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
