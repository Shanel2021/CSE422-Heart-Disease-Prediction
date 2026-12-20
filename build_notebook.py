"""Builds heart_disease_project.ipynb (CSE422 project notebook).

Section layout follows the reference CSE422 project notebook
(Read Dataset -> Dataset Analysis -> Dataset Visualization -> Dataset Pre-processing ->
Feature Selection -> Dataset Splitting -> Dataset Training -> Model Comparison),
extended with KNN, Neural Network, ROC/AUC and K-Means as the project brief requires.

Run:  .venv/bin/python build_notebook.py   then execute the notebook (Jupyter / Colab).
"""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# **CSE422 Project: Heart Disease Prediction**
UCI Heart Disease dataset (Cleveland, Hungary, Switzerland, VA Long Beach): 920 patients, 16 columns.
Goal: predict whether a patient has heart disease from routine clinical measurements.
""")

code(r'''
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

SEED = 42
os.makedirs("figures", exist_ok=True)
# Chart colours: fixed categorical order + one-hue blue ramp + blue/red diverging ramp
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUES = sns.blend_palette(["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"], as_cmap=True)
DIVERGE = sns.blend_palette(["#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#b8292a"], as_cmap=True)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})

def save(name):
    plt.savefig(f"figures/{name}.png")
    plt.show()

RESULTS = {}
''')

md("# **Mount Drive** (Colab only)")
code(r'''
# Uncomment when running on Google Colab with the CSV in Drive
# from google.colab import drive
# drive.mount('/content/drive')
# os.chdir("/content/drive/MyDrive/CSE422_Lab/project/")
''')

md("# **Read Dataset: .csv to DataFrame**")
code(r'''
file_name = "data/heart_disease.csv"
dataset = pd.read_csv(file_name)          # Loading the dataset as a csv file dataframe.
dataset
''')

md("""
# **Dataset Analysis**
- shape, columns, head(), sample(), describe(), info()
- finding categorical features
- checking for null/NaN values
- class balance of the label
""")
code(r'''
# showing the dimension of the dataset
RESULTS["shape"] = list(dataset.shape)
dataset.shape
''')
code(r'''
# showing all the columns of the dataset
dataset.columns
''')
code(r'''
# showing the first 5 rows
dataset.head()
''')
code(r'''
# showing a random sample of the data
dataset.sample(5, random_state=SEED)
''')
code(r'''
# statistical summary of the quantitative features
dataset.describe()
''')
code(r'''
# data types: object / bool columns are categorical
dataset.info()
''')
code(r'''
quantitative = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
categorical = ["sex", "dataset", "cp", "fbs", "restecg", "exang", "slope", "thal"]
print("Quantitative features:", quantitative)
print("Categorical features :", categorical)
for c in categorical:
    print(f"{c:9s}", dataset[c].unique())
''')
code(r'''
# the label: num = 0 (no disease) ... 4 (most severe)
dataset["num"].unique(), dataset["num"].value_counts().sort_index()
''')
code(r'''
# checking null / NaN values per column
dataset.isnull().sum()
''')
code(r'''
# filtering on a condition: cholesterol recorded as 0 is not physically possible
print("Rows with chol == 0     :", (dataset.chol == 0).sum())
print("Rows with trestbps == 0 :", (dataset.trestbps == 0).sum())
print("\nchol == 0 by hospital:\n", dataset[dataset.chol == 0]["dataset"].value_counts())
''')

md("""
# **Dataset Visualization**
- Is the dataset biased / imbalanced?
- Correlation heatmap
- Relationships between features and the label
""")
code(r'''
counts = dataset["num"].value_counts().sort_index()
RESULTS["class_counts_5"] = counts.to_dict()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
bars = ax.bar(counts.index.astype(str), counts.values, color=CAT[0], width=0.6)
ax.bar_label(bars, labels=[f"{v} ({v/len(dataset):.0%})" for v in counts.values], padding=3, color=TEXT)
ax.set_xlabel("num (0 = no disease, 4 = most severe)"); ax.set_ylabel("Patients")
ax.set_title("Label 'num': 5 classes, heavily imbalanced", loc="left")
ax.grid(axis="x", visible=False)
save("class_balance_5")
''')
code(r'''
# Binary label used for modelling: 0 = no disease, 1 = disease present (num 1-4)
dataset["target"] = (dataset["num"] > 0).astype(int)
x, y = dataset["target"].value_counts().sort_index()
RESULTS["class_counts_2"] = {"0": int(x), "1": int(y)}
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.pie([x, y], labels=[f"No disease\n{x}", f"Disease\n{y}"], autopct="%0.0f%%", colors=CAT[:2],
       startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"color": TEXT})
ax.set_title("Binary label after grouping num 1-4", loc="left"); ax.axis("equal")
save("pie_chart")
''')
code(r'''
# Correlation of all features (categoricals label-encoded only for this view)
corr_df = dataset.drop(columns=["id"]).copy()
for c in categorical:
    corr_df[c] = corr_df[c].astype("category").cat.codes.replace(-1, np.nan)
corr = corr_df.corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIVERGE, vmin=-1, vmax=1, center=0,
            linewidths=1, linecolor="white", annot_kws={"size": 8}, cbar_kws={"shrink": .7}, ax=ax)
ax.set_title("Correlation of all input and output features", loc="left")
save("correlation_heatmap")
RESULTS["corr_with_target"] = corr["target"].drop(["target", "num"]).round(3).sort_values().to_dict()
corr["target"].drop(["target"]).sort_values()
''')
code(r'''
pp = dataset[["age", "trestbps", "thalch", "oldpeak", "target"]].dropna().copy()
pp["target"] = pp["target"].map({0: "No disease", 1: "Disease"})
g = sns.pairplot(pp, hue="target", palette={"No disease": CAT[0], "Disease": CAT[1]},
                 plot_kws={"s": 14, "alpha": .6, "edgecolor": "white", "linewidth": .4}, height=2.1)
g._legend.set_title("")
plt.savefig("figures/pairplot.png"); plt.show()
''')
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col, label in zip(axes, ["age", "thalch", "oldpeak"],
                          ["Age (years)", "Max heart rate (bpm)", "ST depression (oldpeak)"]):
    for t, name in [(0, "No disease"), (1, "Disease")]:
        sns.kdeplot(dataset.loc[dataset.target == t, col].dropna(), ax=ax, color=CAT[t], lw=2,
                    label=name, fill=True, alpha=.15)
    ax.set_xlabel(label); ax.set_ylabel("Density")
axes[0].legend(frameon=False)
fig.suptitle("Older age, lower max heart rate and higher ST depression go with disease", x=0.01, ha="left")
save("eda_distributions")
''')
code(r'''
fig, axes = plt.subplots(1, 4, figsize=(16, 3.2), gridspec_kw={"wspace": 0.55})
for ax, col in zip(axes, ["cp", "sex", "exang", "dataset"]):
    rate = dataset.groupby(col)["target"].mean().sort_values()
    bars = ax.barh(rate.index.astype(str), rate.values, color=CAT[0], height=0.55)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in rate.values], padding=3, color=TEXT, fontsize=9)
    ax.set_xlim(0, 1.1); ax.set_title(col, loc="left"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share with disease")
fig.suptitle("Disease rate by category", x=0.01, y=1.06, ha="left")
save("eda_disease_rate")
RESULTS["rate_by"] = {c: dataset.groupby(c)["target"].mean().round(3).to_dict() for c in ["cp", "sex", "exang", "dataset"]}
''')

md("""
# **Dataset Pre-processing**
- Null/NaN values handling: a) delete rows, b) delete columns, c) impute values
- Faulty values
- Encoding categorical features
- Feature scaling
""")
code(r'''
# Snapshot before pre-processing (used in the report)
before = dataset.drop(columns=["target"]).head(8)
before.to_csv("figures/before_preprocessing.csv", index=False)
miss = dataset.drop(columns=["target"]).isnull().sum()
miss = miss[miss > 0].sort_values()
RESULTS["missing"] = miss.to_dict()
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.barh(miss.index, miss.values, color=CAT[0], height=0.55)
ax.bar_label(bars, labels=[f"{v} ({v/len(dataset):.0%})" for v in miss.values], padding=3, color=TEXT, fontsize=9)
ax.set_xlabel("Missing values"); ax.set_xlim(0, 720); ax.grid(axis="y", visible=False)
ax.set_title("Missing values per column (of 920 rows)", loc="left")
save("missing_values")
''')
md("**Problem 1:** `id` is only a row number. **Solution:** drop the column.")
code(r'''
dataset = dataset.drop(["id"], axis=1)
''')
md("**Problem 2:** duplicated patient records. **Solution:** delete the duplicate rows.")
code(r'''
RESULTS["duplicates"] = int(dataset.duplicated().sum())
print("Duplicate rows:", RESULTS["duplicates"])
dataset = dataset.drop_duplicates().reset_index(drop=True)
''')
md("**Problem 3:** `chol = 0` and `trestbps = 0` are impossible readings (missing data recorded as 0). **Solution:** mark them as NaN so they are imputed with the other missing values.")
code(r'''
RESULTS["chol_zero"] = int((dataset.chol == 0).sum()); RESULTS["trestbps_zero"] = int((dataset.trestbps == 0).sum())
dataset.loc[dataset.chol == 0, "chol"] = np.nan
dataset.loc[dataset.trestbps == 0, "trestbps"] = np.nan
dataset[["chol", "trestbps"]].isnull().sum()
''')
md("**Problem 4:** `ca` (66% missing) and `thal` (53% missing) are mostly empty. **Solution:** delete these columns; imputing more than half of a column would invent most of its values.")
code(r'''
dataset = dataset.drop(["ca", "thal"], axis=1)
''')
md("**Problem 5:** numeric columns `trestbps, chol, thalch, oldpeak` still have missing values (3-20%). **Solution:** impute with the column median (robust to the skew and outliers seen in `describe()`).")
code(r'''
for c in ["trestbps", "chol", "thalch", "oldpeak"]:
    dataset[c] = dataset[c].fillna(dataset[c].median())
''')
md("**Problem 6:** categorical columns `fbs, exang, restecg, slope` have missing values. **Solution:** `fbs`, `exang`, `restecg` are missing in few rows so they take the mode; `slope` is missing in 34% of rows, so 'unknown' becomes its own category instead of guessing.")
code(r'''
for c in ["fbs", "exang", "restecg"]:
    dataset[c] = dataset[c].fillna(dataset[c].mode()[0])
dataset["slope"] = dataset["slope"].fillna("unknown")
dataset.isnull().sum()
''')
md("**Problem 7:** `dataset` records which hospital the patient came from. It is not a patient measurement and its disease rate (36%-93%) reflects how each hospital selected patients. **Solution:** drop it so the model learns from clinical features only. `num` is replaced by the binary `target`.")
code(r'''
dataset = dataset.drop(["dataset", "num"], axis=1)
''')
md("**Problem 8:** models need numbers but `sex, fbs, exang` are text/boolean and `cp, restecg, slope` are nominal text. **Solution:** label-encode the two-valued columns to 0/1 and one-hot encode the nominal ones (they have no order, so integer codes would invent one).")
code(r'''
from sklearn.preprocessing import LabelEncoder
enc = LabelEncoder()
for c in ["sex", "fbs", "exang"]:
    dataset[c] = enc.fit_transform(dataset[c].astype(str))
    print(c, dict(zip(enc.classes_, enc.transform(enc.classes_))))
dataset = pd.get_dummies(dataset, columns=["cp", "restecg", "slope"], dtype=int)
RESULTS["n_features_final"] = dataset.shape[1] - 1
print("Shape after encoding:", dataset.shape)
dataset.head(8).to_csv("figures/after_preprocessing.csv", index=False)
dataset.head()
''')
md("**Problem 9:** features are on very different ranges (`chol` ~100-600, `oldpeak` ~-2.6-6.2), which biases distance-based (KNN, K-Means) and gradient-based (Logistic Regression, Neural Network) models. **Solution:** Min-Max scaling to [0, 1], fitted on the training set after splitting so no test information leaks in.")

md("# **Feature Selection**")
code(r'''
x_data = dataset.drop(columns=["target"])
y_data = dataset["target"]
print(x_data.shape, y_data.shape)
x_data.columns.tolist()
''')

md("""
# **Dataset Splitting**
- Stratified split (keeps the 45/55 class ratio in both parts)
- Training set 70%, testing set 30%
""")
code(r'''
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.3,
                                                    random_state=SEED, stratify=y_data)
RESULTS["split"] = {"train": len(x_train), "test": len(x_test)}
print("Train:", x_train.shape, " Test:", x_test.shape)
print("Train class share:", y_train.value_counts(normalize=True).round(3).to_dict())
print("Test  class share:", y_test.value_counts(normalize=True).round(3).to_dict())

scaler = MinMaxScaler().fit(x_train)                 # fitted on training data only
x_train = pd.DataFrame(scaler.transform(x_train), columns=x_data.columns)
x_test = pd.DataFrame(scaler.transform(x_test), columns=x_data.columns)
x_train.describe().loc[["min", "max"]].round(2)
''')

md("""
# **Dataset Training**
Classification problem: KNN, Decision Tree, Logistic Regression, Naive Bayes, Neural Network.
Each model reports training accuracy, test accuracy, a confusion matrix and a classification report.
""")
code(r'''
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay, classification_report)
scores, probas, preds, reports = {}, {}, {}, {}

def evaluate(name, model, slug):
    model.fit(x_train, y_train)
    p = model.predict(x_test); pr = model.predict_proba(x_test)[:, 1]
    preds[name], probas[name] = p, pr
    scores[name] = {"train_accuracy": model.score(x_train, y_train), "accuracy": accuracy_score(y_test, p),
                    "precision": precision_score(y_test, p), "recall": recall_score(y_test, p),
                    "f1": f1_score(y_test, p), "auc": roc_auc_score(y_test, pr)}
    reports[name] = classification_report(y_test, p, target_names=["No disease", "Disease"], output_dict=True)
    print(f"Training accuracy: {scores[name]['train_accuracy']:.4f}")
    print(f"Testing accuracy : {scores[name]['accuracy']:.4f}\n")
    print(classification_report(y_test, p, target_names=["No disease", "Disease"]))
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, p), display_labels=["No disease", "Disease"]).plot(
        ax=ax, cmap=BLUES, colorbar=False, im_kw={"vmin": 0, "vmax": 160})
    ax.grid(False); ax.set_title(f"{name}: confusion matrix", loc="left")
    save(f"confusion_matrix_{slug}")
    return model
''')
md("## K-Nearest Neighbours\n`k` is chosen by 5-fold cross-validation on the training data only (the test set is not touched).")
code(r'''
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
ks = list(range(1, 32, 2))
val_acc = [cross_val_score(KNeighborsClassifier(n_neighbors=k), x_train, y_train, cv=5).mean() for k in ks]
best_k = ks[int(np.argmax(val_acc))]; RESULTS["best_k"] = best_k
RESULTS["knn_val"] = dict(zip(ks, [round(v, 4) for v in val_acc]))
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.plot(ks, val_acc, color=CAT[0], lw=2, marker="o", ms=5)
ax.axvline(best_k, color="#9c9c9c", ls="--", lw=1)
ax.set_xlabel("k (neighbours)"); ax.set_ylabel("5-fold CV accuracy")
ax.set_title(f"KNN: best cross-validated accuracy at k = {best_k}", loc="left")
save("knn_k")
knn = evaluate("KNN", KNeighborsClassifier(n_neighbors=best_k), "knn")
''')
md("## Decision Tree Classifier\nEntropy criterion; depth limited to 4 so the tree does not memorise the training set.")
code(r'''
from sklearn.tree import DecisionTreeClassifier
dt = evaluate("Decision Tree", DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=10,
                                                      random_state=SEED), "dt")
''')
md("## Logistic Regression Classifier")
code(r'''
from sklearn.linear_model import LogisticRegression
log = evaluate("Logistic Regression", LogisticRegression(max_iter=1000, random_state=SEED), "lr")
''')
md("## Naive Bayes Classifier")
code(r'''
from sklearn.naive_bayes import GaussianNB
gnb = evaluate("Naive Bayes", GaussianNB(), "nb")
''')
md("## Neural Network (Multi-layer Perceptron)\nTwo hidden layers (32 and 16 ReLU units), Adam optimiser, L2 penalty and early stopping on a 10% validation split.")
code(r'''
from sklearn.neural_network import MLPClassifier
nn = evaluate("Neural Network", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=1000,
                                              early_stopping=True, random_state=SEED), "nn")
RESULTS["nn_epochs"] = int(nn.n_iter_)
fig, ax = plt.subplots(figsize=(6, 3.3))
ax.plot(nn.loss_curve_, color=CAT[0], lw=2, label="Training loss")
ax.plot(1 - np.array(nn.validation_scores_), color=CAT[1], lw=2, label="Validation error (1 - accuracy)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss / error"); ax.legend(frameon=False)
ax.set_title(f"Neural network training (stopped after {nn.n_iter_} epochs)", loc="left")
save("nn_loss")
''')

md("# **Unsupervised Learning: K-Means Clustering**\nThe label is hidden; K-Means groups patients only by their features. The clusters are then compared with the true label.")
code(r'''
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
X_all = scaler.transform(x_data)
inertia, sil = [], []
K = range(2, 9)
for k in K:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_all)
    inertia.append(km.inertia_); sil.append(silhouette_score(X_all, km.labels_))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
axes[0].plot(list(K), inertia, color=CAT[0], lw=2, marker="o"); axes[0].set_title("Elbow method (inertia)", loc="left")
axes[1].plot(list(K), sil, color=CAT[0], lw=2, marker="o"); axes[1].set_title("Silhouette score", loc="left")
for a in axes: a.set_xlabel("Number of clusters k")
save("kmeans_elbow")
RESULTS["kmeans_sil_by_k"] = dict(zip(list(K), [round(s, 4) for s in sil]))

km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_all)
clusters = km.labels_
mapping = {c: int(round(y_data[clusters == c].mean())) for c in np.unique(clusters)}
aligned = np.vectorize(mapping.get)(clusters)
RESULTS["kmeans"] = {"silhouette_k2": round(float(silhouette_score(X_all, clusters)), 4),
                     "ari": round(float(adjusted_rand_score(y_data, clusters)), 4),
                     "agreement_with_labels": round(float((aligned == y_data).mean()), 4),
                     "cluster_sizes": pd.Series(clusters).value_counts().sort_index().to_dict(),
                     "disease_rate_by_cluster": pd.Series(y_data.values).groupby(clusters).mean().round(3).to_dict()}
print(RESULTS["kmeans"])

pca = PCA(n_components=2, random_state=SEED).fit(X_all); P = pca.transform(X_all)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True)
for c in [0, 1]:
    axes[0].scatter(P[clusters == c, 0], P[clusters == c, 1], s=16, color=CAT[c], alpha=.7, edgecolor="white", lw=.5,
                    label=f"Cluster {c} ({RESULTS['kmeans']['disease_rate_by_cluster'][c]:.0%} diseased)")
cen = pca.transform(km.cluster_centers_)
axes[0].scatter(cen[:, 0], cen[:, 1], s=180, marker="X", color=TEXT, edgecolor="white", lw=1.5, label="Centroid")
axes[0].set_title("K-Means clusters (k = 2)", loc="left")
for t, name in [(0, "No disease"), (1, "Disease")]:
    axes[1].scatter(P[y_data == t, 0], P[y_data == t, 1], s=16, color=CAT[t], alpha=.7, edgecolor="white", lw=.5, label=name)
axes[1].set_title("True labels", loc="left")
for a in axes:
    a.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)"); a.legend(frameon=False, fontsize=9)
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} variance)")
save("kmeans_clusters")
''')

md("# **Model Selection / Comparison Analysis**")
code(r'''
score_df = pd.DataFrame(scores).T
score_df["error"] = 1 - score_df["accuracy"]
RESULTS["scores"] = score_df.round(4).to_dict(orient="index")
RESULTS["reports"] = reports
(score_df[["train_accuracy", "accuracy", "error", "precision", "recall", "f1", "auc"]] * 100).round(2)
''')
code(r'''
names = list(scores)
acc = score_df["accuracy"].values
fig, ax = plt.subplots(figsize=(8, 3.8))
bars = ax.bar(names, acc, color=CAT, width=0.6)
ax.bar_label(bars, labels=[f"{v:.2%}" for v in acc], padding=3, color=TEXT)
ax.set_ylim(0, 1); ax.set_ylabel("Test accuracy"); ax.grid(axis="x", visible=False)
ax.set_title("Test accuracy by model", loc="left")
save("accuracy_comparison")
''')
code(r'''
x = np.arange(len(names)); w = 0.26
fig, ax = plt.subplots(figsize=(10, 4))
for i, mtr in enumerate(["precision", "recall", "f1"]):
    vals = score_df[mtr].values
    b = ax.bar(x + (i - 1) * (w + 0.01), vals, w, color=CAT[i], label=mtr.capitalize() if mtr != "f1" else "F1")
    ax.bar_label(b, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=8, color=TEXT)
ax.set_xticks(x, names); ax.set_ylim(0, 1.05); ax.set_ylabel("Score (disease class)")
ax.legend(frameon=False, ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
ax.set_title("Precision, recall and F1 by model", loc="left")
save("precision_recall")
''')
code(r'''
fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), gridspec_kw={"wspace": 0.35, "hspace": 0.45})
axes = axes.ravel(); axes[-1].axis("off")
cms = {}
for ax, name in zip(axes, names):
    cm = confusion_matrix(y_test, preds[name]); cms[name] = cm.tolist()
    ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(ax=ax, cmap=BLUES, colorbar=False,
                                                                 im_kw={"vmin": 0, "vmax": 160})
    ax.set_title(name, loc="left"); ax.grid(False)
RESULTS["confusion"] = cms
fig.suptitle("Confusion matrices on the test set (rows = true, columns = predicted)", x=0.01, y=0.98, ha="left")
save("confusion_matrices")
''')
code(r'''
fig, ax = plt.subplots(figsize=(6.2, 5.2))
for i, name in enumerate(names):
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    ax.plot(fpr, tpr, color=CAT[i], lw=2, label=f"{name} (AUC = {scores[name]['auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="#9c9c9c", lw=1, label="Chance (AUC = 0.5)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(frameon=False, loc="lower right", fontsize=9); ax.set_title("ROC curves", loc="left")
save("roc_curves")
''')
code(r'''
coef = pd.Series(log.coef_[0], index=x_data.columns).sort_values()
RESULTS["lr_coef"] = coef.round(3).to_dict()
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(coef.index, coef.values, color=[CAT[0] if v < 0 else CAT[1] for v in coef.values], height=0.6)
ax.axvline(0, color="#9c9c9c", lw=1); ax.grid(axis="y", visible=False)
ax.set_xlabel("Coefficient (Min-Max scaled features)")
ax.set_title("Logistic regression: towards disease (orange) or away (blue)", loc="left")
save("lr_coefficients")
''')
md("# **Model Testing: single instance**")
code(r'''
sample = x_test.iloc[[0]]
print("True label:", int(y_test.iloc[0]))
for name, m in [("KNN", knn), ("Decision Tree", dt), ("Logistic Regression", log), ("Naive Bayes", gnb), ("Neural Network", nn)]:
    print(f"{name:20s} predicts {int(m.predict(sample)[0])}  (P(disease) = {m.predict_proba(sample)[0, 1]:.2f})")

with open("results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Saved results.json")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "heart_disease_project.ipynb")
print("Wrote heart_disease_project.ipynb with", len(cells), "cells")
