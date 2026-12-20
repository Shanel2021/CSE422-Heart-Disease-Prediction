# Heart Disease Prediction using Machine Learning

CSE422 (Artificial Intelligence) project, BRAC University. Group 18: Syed Sadman Sadat (24341042), Shanel Akhter (24301567).

We predict whether a patient has heart disease using the UCI Heart Disease dataset (920 patients). The data is cleaned and encoded, five classifiers are compared, and K-Means is used for clustering.

## Results

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| KNN | 78.99% | 0.814 | 0.860 |
| Decision Tree | 76.09% | 0.788 | 0.816 |
| Logistic Regression | 82.61% | 0.844 | 0.876 |
| Naive Bayes | 78.26% | 0.797 | 0.878 |
| Neural Network | 79.35% | 0.814 | 0.867 |

Logistic Regression performed best.

![Accuracy comparison](figures/accuracy_comparison.png)

## Files

- `heart_disease_project.ipynb`: the full analysis
- `CSE422_Project_Report.docx`: the project report
- `data/heart_disease.csv`: the dataset
- `figures/`: charts used in the report
- `build_notebook.py`, `build_report.py`: scripts that generate the notebook and report

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_project.ipynb
```
