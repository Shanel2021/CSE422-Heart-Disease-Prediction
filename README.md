# Heart Disease Prediction using Machine Learning

CSE422 (Artificial Intelligence) project, BRAC University.

The project predicts whether a patient has heart disease from routine clinical measurements, using the UCI Heart Disease dataset (920 patients from Cleveland, Hungary, Switzerland and VA Long Beach). Five supervised classifiers are trained and compared, and the data is also clustered with K-Means.

## Dataset

`data/heart_disease.csv`: 920 rows, 16 columns. The label `num` ranges from 0 (no disease) to 4 (most severe). Classes 1-4 are grouped into one class, giving a binary problem: 411 patients without disease and 509 with it.

Pre-processing steps:
- Dropped `id` and 2 duplicate rows.
- Treated impossible zeros as missing: `chol = 0` (172 rows) and `trestbps = 0`.
- Dropped `ca` (66% missing) and `thal` (53% missing).
- Imputed numeric columns with the median and categorical ones with the mode. Missing `slope` became its own `unknown` category.
- Dropped the hospital column (`dataset`), which reflects how each hospital selected patients rather than the patients themselves.
- Label-encoded binary columns and one-hot encoded `cp`, `restecg` and `slope`.
- Stratified 70/30 split, then Min-Max scaling fitted on the training set only.

## Results (test set, 276 patients)

| Model | Accuracy (%) | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| KNN | 78.99 | 0.799 | 0.830 | 0.814 | 0.860 |
| Decision Tree | 76.09 | 0.774 | 0.804 | 0.788 | 0.816 |
| Logistic Regression | 82.61 | 0.839 | 0.850 | 0.844 | 0.876 |
| Naive Bayes | 78.26 | 0.825 | 0.771 | 0.797 | 0.878 |
| Neural Network | 79.35 | 0.812 | 0.817 | 0.814 | 0.867 |

Logistic Regression performed best. K-Means with k = 2 agrees with the true label for 74% of patients (adjusted Rand index 0.23).

![Accuracy comparison](figures/accuracy_comparison.png)
![ROC curves](figures/roc_curves.png)
![Correlation heatmap](figures/correlation_heatmap.png)
![K-Means clusters](figures/kmeans_clusters.png)

## Project structure

```
├── data/heart_disease.csv          # dataset
├── heart_disease_project.ipynb     # full analysis, executed with outputs
├── CSE422_Project_Report.docx      # project report
├── figures/                        # all charts used in the report
├── results.json                    # metrics written by the notebook
├── build_notebook.py               # generates the notebook
├── build_report.py                 # generates the report from results.json and figures/
└── requirements.txt
```

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace heart_disease_project.ipynb
.venv/bin/python build_report.py
```

On Google Colab, upload `data/heart_disease.csv` and open the notebook. The Drive-mount cell near the top is commented out; uncomment it if the CSV is in Drive.
