# SVM from Scratch

DS623 – Mathematics & Statistics for Data Science, City University.

## Project idea
Implement a Support Vector Machine from scratch using only NumPy: first a linear (soft-margin) SVM, then a kernel SVM with the RBF kernel. Compare results and visualize decision boundaries.

## Team
- Nada Feteiha
- _add team members_

## Structure
```
svm-from-scratch/
├── README.md          project idea, team, how to run
├── data/              datasets
├── src/               code: linear SVM, then RBF kernel SVM
├── notebooks/         experiments and plots
├── report/            report and slides
└── requirements.txt   dependencies
```

## How to run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```
