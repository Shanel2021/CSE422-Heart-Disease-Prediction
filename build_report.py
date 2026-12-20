"""Builds CSE422_Project_Report.docx from results.json and figures/ (run the notebook first).

Layout follows the reference CSE422 project report: cover page, table of contents,
Introduction + Motivation, Dataset Description, Pre-processing as Problem/Solution pairs,
Splitting, Model Training/Testing, Comparison, Conclusion, Future Work.
"""
import json
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor, Cm

R = json.load(open("results.json"))
S = R["scores"]
MODELS = ["KNN", "Decision Tree", "Logistic Regression", "Naive Bayes", "Neural Network"]
best = max(MODELS, key=lambda m: S[m]["accuracy"])
pct = lambda v, d=2: f"{v * 100:.{d}f}%"

# ---------------- cover-page details (fill these in) ----------------
GROUP = "Group __"
MEMBERS = [("[Member 1 name]", "[ID]"), ("[Member 2 name]", "[ID]"), ("[Member 3 name]", "[ID]")]
SECTION = "__"
SUBMITTED_TO = ["[Faculty name]", "Lecturer"]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)

INK = RGBColor(0x19, 0x19, 0x19)
ACCENT = RGBColor(0x17, 0x57, 0xAC)
st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size, before, after in [("Heading 1", 17, 18, 8), ("Heading 2", 13.5, 12, 5), ("Heading 3", 11.5, 10, 4)]:
    s = st[name]
    s.font.name = "Calibri"; s.font.size = Pt(size); s.font.bold = True
    s.font.color.rgb = ACCENT if name != "Heading 3" else INK
    rf = s.element.get_or_add_rPr().find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); s.element.get_or_add_rPr().append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    pf = s.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True


def field(paragraph, instr, placeholder=""):
    """Insert a Word field (PAGE, TOC ...)."""
    run = paragraph.add_run()
    for tag, attr in [("w:fldChar", "begin"), ("w:instrText", None), ("w:fldChar", "separate")]:
        el = OxmlElement(tag)
        if attr:
            el.set(qn("w:fldCharType"), attr)
        else:
            el.set(qn("xml:space"), "preserve"); el.text = instr
        run._r.append(el)
    paragraph.add_run(placeholder)
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)


def para(text="", bold_lead=None, size=None, align=None, after=None, italic=False):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
    r = p.add_run(text); r.italic = italic
    if size:
        for run in p.runs:
            run.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True; p.add_run(it[1])
        else:
            p.add_run(it)
        p.paragraph_format.space_after = Pt(3)


def figure(path, caption, width=6.2):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(f"figures/{path}.png", width=Inches(width))
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, widths=None, size=10, bold_first_col=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
        shade(c, "DCE9F9")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            if bold_first_col and i == 0:
                r.bold = True
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# =========================== COVER PAGE ===========================
for _ in range(3):
    doc.add_paragraph()
para("CSE422: Artificial Intelligence", size=22, align=WD_ALIGN_PARAGRAPH.CENTER, after=4).runs[0].bold = True
para("Project Report", size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
p = para("Project Name: ", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=4); p.runs[0].bold = True
p = para("Heart Disease Prediction using Machine Learning", size=18, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
p.runs[0].bold = True; p.runs[0].font.color.rgb = ACCENT
para("Submitted By:", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=2).runs[0].bold = True
para(GROUP, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
t = table(["Name", "ID"], MEMBERS, widths=[8, 4], size=11)
para(f"Section: {SECTION}", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
para("Submitted To:", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=2).runs[0].bold = True
for line in SUBMITTED_TO:
    para(line, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
para("BRAC University", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)

# body section: own footer with page numbers; cover page stays unnumbered
body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False
fp = body.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE", "1")
pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1"); body._sectPr.append(pg)

# =========================== TABLE OF CONTENTS ===========================
h = doc.add_paragraph(); r = h.add_run("Table of Contents"); r.bold = True; r.font.size = Pt(17); r.font.color.rgb = ACCENT
toc = doc.add_paragraph()
field(toc, 'TOC \\o "1-2" \\h \\z \\u',
      "Right-click here and choose Update Field (Word) to build the table of contents with page numbers.")
page_break()

# =========================== 1. INTRODUCTION ===========================
doc.add_heading("1. Introduction", level=1)
para("Heart disease is the leading cause of death worldwide. Many patients are diagnosed only after a heart "
     "attack, even though routine measurements taken at a check-up (age, blood pressure, cholesterol, the type of "
     "chest pain, the result of an exercise stress test) already carry warning signs. Confirming coronary artery "
     "disease needs angiography, which is invasive, costly and not available everywhere.")
para("This project asks whether machine learning can flag patients who are likely to have heart disease using only "
     "those routine clinical measurements. We use the UCI Heart Disease dataset, clean and encode it, train five "
     "supervised classifiers (K-Nearest Neighbours, Decision Tree, Logistic Regression, Naive Bayes and a Neural "
     "Network), compare them on accuracy, precision, recall, F1, confusion matrices and ROC-AUC, and finally treat the "
     "data as an unsupervised problem with K-Means clustering to see whether patients group naturally by disease status.")
doc.add_heading("Motivation", level=2)
bullets([
    ("Early screening: ", "a model that ranks patients by risk could help decide who needs further tests first, "
                          "which matters most where cardiologists and angiography are scarce."),
    ("Data-driven healthcare: ", "hospitals already store these measurements; using them for decision support costs little."),
    ("Learning by doing: ", "the project applies the full machine learning workflow taught in CSE422 (data cleaning, "
                            "encoding, scaling, model training, evaluation and unsupervised learning) to real, messy medical data."),
])

# =========================== 2. DATASET DESCRIPTION ===========================
doc.add_heading("2. Dataset Description", level=1)
doc.add_heading("Dataset description", level=2)
para("Source: UCI Machine Learning Repository, Heart Disease dataset (combined Cleveland, Hungary, Switzerland and "
     "VA Long Beach databases), provided as heart_disease.csv.")
table(["Property", "Value"], [
    ["Data points (rows)", R["shape"][0]],
    ["Columns", R["shape"][1]],
    ["Input features", f"{R['shape'][1] - 2} (excluding id and the label num)"],
    ["Output feature (label)", "num: 0 = no disease, 1-4 = increasing severity"],
    ["Problem type", "Classification"],
], widths=[5, 10])
features = [
    ["age", "Age in years", "Quantitative"], ["sex", "Male / Female", "Categorical (binary)"],
    ["dataset", "Hospital the record came from", "Categorical (nominal)"],
    ["cp", "Chest pain type (typical, atypical, non-anginal, asymptomatic)", "Categorical (nominal)"],
    ["trestbps", "Resting blood pressure (mm Hg)", "Quantitative"], ["chol", "Serum cholesterol (mg/dl)", "Quantitative"],
    ["fbs", "Fasting blood sugar > 120 mg/dl", "Categorical (binary)"],
    ["restecg", "Resting ECG result", "Categorical (nominal)"], ["thalch", "Maximum heart rate achieved", "Quantitative"],
    ["exang", "Exercise-induced angina", "Categorical (binary)"],
    ["oldpeak", "ST depression induced by exercise", "Quantitative"],
    ["slope", "Slope of the peak exercise ST segment", "Categorical (ordinal)"],
    ["ca", "Number of major vessels coloured by fluoroscopy (0-3)", "Quantitative (discrete)"],
    ["thal", "Thalassemia test result", "Categorical (nominal)"],
    ["num", "Diagnosis of heart disease (label)", "Categorical (0-4)"],
]
para("Features", after=2).runs[0].bold = True
table(["Feature", "Meaning", "Type"], features, widths=[2.6, 8.6, 4.6], size=9.5, bold_first_col=True)

doc.add_heading("Classification or regression?", level=2)
para("This is a classification problem. The label num takes a small set of discrete values (0-4) that stand for "
     "diagnostic categories, not a continuous quantity, so predicting it means assigning each patient to a class. "
     "Because classes 3 and 4 are very small (see the imbalance section), and the clinical question is whether disease is "
     "present at all, we group num 1-4 into one class and solve a binary problem: 0 = no heart disease, 1 = heart disease.")

doc.add_heading("Kinds of features and the need for encoding", level=2)
para("The dataset mixes 6 quantitative features (age, trestbps, chol, thalch, oldpeak, ca) and 8 categorical ones "
     "(sex, dataset, cp, fbs, restecg, exang, slope, thal) stored as text or True/False. Encoding is required: every model "
     "we use (KNN distances, logistic regression weights, the neural network, Gaussian Naive Bayes and sklearn's decision tree) "
     "works only on numbers. Binary columns are label-encoded to 0/1; nominal columns with more than two values are "
     "one-hot encoded, because giving chest-pain types the codes 0, 1, 2, 3 would invent an order and distances between them "
     "that do not exist.")

doc.add_heading("Correlation of the features with the label", level=2)
figure("correlation_heatmap", "Figure 1: Correlation heatmap of all input features, num and the binary target "
                              "(categorical columns label-encoded for this view only).", 6.3)
c = R["corr_with_target"]
para("What the correlation test shows:", after=2).runs[0].bold = True
bullets([
    f"No single feature decides the label: the strongest absolute correlations with the target are only about "
    f"{max(abs(v) for v in c.values()):.2f} (exang {c['exang']:+.2f}, ca {c['ca']:+.2f}, oldpeak {c['oldpeak']:+.2f}, "
    f"thalch {c['thalch']:+.2f}). Models must combine several moderate signals.",
    f"Exercise-induced angina (exang) and ST depression (oldpeak) rise with disease; maximum heart rate (thalch) falls with "
    f"disease. This matches cardiology: a diseased heart reaches a lower peak rate and shows ischaemia under stress.",
    f"Cholesterol shows a negative correlation ({c['chol']:+.2f}), which is medically backwards. The cause is a data fault: "
    f"{R['chol_zero']} patients have chol = 0, mostly from the Switzerland database where 93% of patients are diseased. "
    f"This is fixed in pre-processing.",
    f"The hospital column (dataset) correlates with the label ({c['dataset']:+.2f}) because each hospital selected "
    f"patients differently, not because of anything about the patient.",
    "Input features are only weakly correlated with each other (mostly below 0.45 in absolute value), so there is little "
    "redundancy and no feature needs to be removed for multicollinearity.",
    "For label-encoded nominal features such as cp, only the size of the correlation is meaningful; the sign depends on the "
    "alphabetical order of the categories.",
])

doc.add_heading("Imbalanced dataset", level=2)
c5 = R["class_counts_5"]; c2 = R["class_counts_2"]; n = R["shape"][0]
para(f"The five classes of num do not have equal numbers of instances: class 0 has {c5['0']} patients "
     f"({c5['0'] / n:.0%}) while class 4 has only {c5['4']} ({c5['4'] / n:.0%}). A five-class model would hardly ever see "
     f"class 4 and would mostly ignore it.")
figure("class_balance_5", "Figure 2: Instances per class of the original label num (N = 5 classes).", 5.2)
para(f"After grouping num 1-4 into one class, the binary label is close to balanced: {c2['0']} without disease "
     f"({c2['0'] / n:.0%}) and {c2['1']} with disease ({c2['1'] / n:.0%}). The mild skew is handled with a stratified split; "
     f"no over- or under-sampling is needed.")
figure("pie_chart", "Figure 3: Class balance of the binary label used for modelling.", 3.2)

doc.add_heading("Exploratory data analysis", level=2)
rb = R["rate_by"]
figure("eda_distributions", "Figure 4: Distribution of age, maximum heart rate and ST depression by class.", 6.4)
figure("eda_disease_rate", "Figure 5: Share of patients with heart disease in each category.", 6.5)
bullets([
    "Patients with heart disease are older on average, reach a lower maximum heart rate, and show more ST depression.",
    f"Chest pain type is very informative: {rb['cp']['asymptomatic']:.0%} of asymptomatic patients have disease, against "
    f"{rb['cp']['atypical angina']:.0%} of those with atypical angina. Silent (asymptomatic) disease is the most dangerous kind.",
    f"Men have a much higher disease rate ({rb['sex']['Male']:.0%}) than women ({rb['sex']['Female']:.0%}).",
    f"Exercise-induced angina is a strong warning sign: {rb['exang']['true']:.0%} with it have disease, {rb['exang']['false']:.0%} without.",
    f"Disease rate depends heavily on the hospital ({rb['dataset']['Hungary']:.0%} in Hungary vs "
    f"{rb['dataset']['Switzerland']:.0%} in Switzerland), which is why the hospital column is not used as a feature.",
])
figure("pairplot", "Figure 6: Pair plot of the main quantitative features coloured by class.", 5.6)

# =========================== 3. PRE-PROCESSING ===========================
doc.add_heading("3. Dataset Pre-processing", level=1)
para("Each problem found in the data is listed with the solution applied to it, in the order they were handled.")
figure("missing_values", "Figure 7: Missing values per column before pre-processing.", 5.4)
miss = R["missing"]
problems = [
    ("Faulty column: id",
     "id is just a row counter and carries no information about the patient.",
     "Delete the column."),
    ("Duplicate rows",
     f"{R['duplicates']} records are exact duplicates of other rows, which would give those patients double weight.",
     "Delete the duplicate rows."),
    ("Faulty values: impossible zeros",
     f"chol = 0 in {R['chol_zero']} rows and trestbps = 0 in {R['trestbps_zero']} row. A living patient cannot have zero "
     f"cholesterol or zero blood pressure; these are missing values recorded as 0. Left in, they created the false negative "
     f"cholesterol correlation seen in Figure 1.",
     "Replace them with NaN so they are imputed like the other missing values."),
    ("Null values: columns mostly empty",
     f"ca is missing in {miss['ca']} of {n} rows ({miss['ca'] / n:.0%}) and thal in {miss['thal']} ({miss['thal'] / n:.0%}).",
     "Delete both columns. Imputing more than half of a column would invent most of its values, and deleting the rows "
     "instead would throw away two thirds of the dataset."),
    ("Null values: quantitative features",
     f"trestbps ({miss['trestbps']}), thalch ({miss['thalch']}), oldpeak ({miss['oldpeak']}) and chol ({miss['chol']} plus the "
     f"zeros) have a modest share of missing values.",
     "Impute with the column median. The median is not pulled by the outliers and skew seen in these columns, and imputing "
     "keeps all patients."),
    ("Null values: categorical features",
     f"fbs ({miss['fbs']}), exang ({miss['exang']}) and restecg ({miss['restecg']}) have a few missing values; slope is missing "
     f"in {miss['slope']} rows ({miss['slope'] / n:.0%}).",
     "Fill fbs, exang and restecg with their most frequent value (mode). For slope, too many values are missing to guess, so "
     "'unknown' becomes a category of its own; the model can then learn whether a missing slope means something."),
    ("Leaking / non-clinical column: dataset",
     "The hospital a patient came from is not a measurement of the patient, and its disease rate varies from 36% to 93% "
     "because of how each hospital recruited patients. A model using it would learn the hospital, not the disease.",
     "Delete the column. The 5-class num is also replaced by the binary target."),
    ("Categorical values",
     "sex, fbs and exang are text/boolean; cp, restecg and slope are nominal text categories.",
     "Label-encode the binary columns to 0/1 with LabelEncoder (Female = 0, Male = 1; False = 0, True = 1). One-hot encode "
     f"cp, restecg and slope. The final dataset has {R['n_features_final']} input features."),
    ("Feature scaling",
     "Features live on very different ranges (chol about 85-603, oldpeak about -2.6 to 6.2, binary columns 0/1). Distance-based "
     "models (KNN, K-Means) and gradient-trained models (Logistic Regression, Neural Network) would be dominated by the "
     "largest-range features.",
     "Min-Max scaling to [0, 1]. The scaler is fitted on the training set only, after splitting, and then applied to the test "
     "set, so no information from the test data leaks into training."),
]
for i, (title, prob, sol) in enumerate(problems, 1):
    doc.add_heading(f"Problem {i}: {title}", level=3)
    para(prob, bold_lead="Problem: ", after=2)
    para(sol, bold_lead="Solution: ")

doc.add_heading("Before pre-processing", level=2)
before = pd.read_csv("figures/before_preprocessing.csv").head(5)
table(["Column"] + [f"Row {i + 1}" for i in range(5)],
      [[c] + [str(v) for v in before[c]] for c in before.columns], size=8.5, bold_first_col=True)
doc.add_heading("After pre-processing (before scaling)", level=2)
after = pd.read_csv("figures/after_preprocessing.csv").head(5)
table(["Column"] + [f"Row {i + 1}" for i in range(5)],
      [[c] + [f"{v:g}" for v in after[c]] for c in after.columns], size=8.5, bold_first_col=True)

# =========================== 4. SPLITTING ===========================
doc.add_heading("4. Dataset Splitting", level=1)
sp = R["split"]
para(f"The cleaned dataset ({sp['train'] + sp['test']} patients) was split with a stratified random split: 70% for training "
     f"and 30% for testing. Stratification keeps the 45/55 class ratio identical in both parts, so the test set represents "
     f"the population and accuracy is not inflated or deflated by chance class shifts.")
table(["Set", "Share", "Patients"], [["Training set", "70%", sp["train"]], ["Testing set", "30%", sp["test"]]], widths=[5, 3, 3])
para(f"No separate validation set was held out from the data. Where a setting had to be tuned (k in KNN) we used 5-fold "
     f"cross-validation inside the training set, and the neural network's early stopping uses 10% of the training set "
     f"internally. The test set was used only once, for the final evaluation.")

# =========================== 5. MODELS ===========================
doc.add_heading("5. Model Training & Testing", level=1)
para("Five supervised classifiers were trained on the same scaled training set and evaluated on the same test set.")
desc = {
    "KNN": f"K-Nearest Neighbours classifies a patient by majority vote of the k most similar training patients (Euclidean "
           f"distance on scaled features). k was chosen by 5-fold cross-validation on the training set; the best value was "
           f"k = {R['best_k']}.",
    "Decision Tree": "A decision tree splits patients with yes/no questions on one feature at a time, choosing splits by "
                     "information gain (entropy). Depth was limited to 4 and each leaf needs at least 10 patients, so the tree "
                     "stays readable and does not memorise the training set.",
    "Logistic Regression": "Logistic regression learns one weight per feature and passes the weighted sum through the sigmoid "
                           "function to give the probability of disease. It is linear, fast and easy to interpret.",
    "Naive Bayes": "Gaussian Naive Bayes applies Bayes' theorem, assuming every feature is independent of the others given the "
                   "class and normally distributed within each class.",
    "Neural Network": f"A multi-layer perceptron with two hidden layers (32 and 16 ReLU neurons) and a sigmoid output, trained "
                      f"with the Adam optimiser on log-loss, with L2 regularisation (alpha = 0.01) and early stopping. Training "
                      f"stopped after {R['nn_epochs']} epochs when validation accuracy stopped improving.",
}
slug = {"KNN": "knn", "Decision Tree": "dt", "Logistic Regression": "lr", "Naive Bayes": "nb", "Neural Network": "nn"}
for i, m in enumerate(MODELS):
    doc.add_heading(f"5.{i + 1} {m}", level=2)
    para(desc[m])
    if m == "KNN":
        figure("knn_k", "Figure 8: 5-fold cross-validated accuracy for each k (training set only).", 4.6)
    if m == "Neural Network":
        figure("nn_loss", "Figure 9: Neural network training loss and validation error per epoch.", 4.6)
    s = S[m]; rep = R["reports"][m]
    table(["Training accuracy", "Test accuracy", "Precision", "Recall", "F1", "AUC"],
          [[pct(s["train_accuracy"]), pct(s["accuracy"]), f"{s['precision']:.3f}", f"{s['recall']:.3f}",
            f"{s['f1']:.3f}", f"{s['auc']:.3f}"]], size=10)
    cm = R["confusion"][m]
    para(f"On the {sp['test']} test patients it correctly identified {cm[1][1]} of {cm[1][0] + cm[1][1]} patients with disease "
         f"and {cm[0][0]} of {cm[0][0] + cm[0][1]} without. It missed {cm[1][0]} diseased patients (false negatives) and "
         f"raised {cm[0][1]} false alarms (false positives).")
    figure(f"confusion_matrix_{slug[m]}", f"Confusion matrix: {m}", 3.0)

doc.add_heading("5.6 Unsupervised learning: K-Means clustering", level=2)
km = R["kmeans"]; sil = R["kmeans_sil_by_k"]
para("To treat the task as unsupervised, the label was hidden and K-Means was run on the same scaled features. The elbow "
     "plot shows no sharp bend, and the silhouette score stays low for every k "
     f"({min(sil.values()):.2f}-{max(sil.values()):.2f}), meaning patients do not form well-separated natural groups. "
     "We used k = 2 to compare the clusters with the two diagnostic classes.")
figure("kmeans_elbow", "Figure 10: Elbow method and silhouette score for k = 2 to 8.", 6.2)
figure("kmeans_clusters", "Figure 11: K-Means clusters (left) and the true labels (right), projected onto the first two "
                          "principal components.", 6.4)
dr = km["disease_rate_by_cluster"]; cs = km["cluster_sizes"]
para(f"The two clusters are clearly related to disease: cluster 0 ({cs['0']} patients) is {dr['0']:.0%} diseased and "
     f"cluster 1 ({cs['1']} patients) is {dr['1']:.0%} diseased. Labelling each cluster with its majority class agrees with "
     f"the true label for {km['agreement_with_labels']:.0%} of patients (adjusted Rand index {km['ari']:.2f}). Without ever "
     f"seeing a diagnosis, K-Means recovers a large part of the structure, but it is well below the supervised models, and the "
     f"right panel shows why: the two classes overlap heavily in feature space.")

# =========================== 6. COMPARISON ===========================
doc.add_heading("6. Model Selection / Comparison Analysis", level=1)
rows = [[m, pct(S[m]["train_accuracy"]), pct(S[m]["accuracy"]), pct(S[m]["error"]), f"{S[m]['precision']:.3f}",
         f"{S[m]['recall']:.3f}", f"{S[m]['f1']:.3f}", f"{S[m]['auc']:.3f}"] for m in MODELS]
table(["Model", "Train acc.", "Test acc.", "Error", "Precision", "Recall", "F1", "AUC"], rows, size=9.5, bold_first_col=True)
figure("accuracy_comparison", "Figure 12: Test accuracy of all models.", 5.6)
figure("precision_recall", "Figure 13: Precision, recall and F1 (disease class) for each model.", 6.2)
figure("confusion_matrices", "Figure 14: Confusion matrices of all models on the test set.", 6.0)
figure("roc_curves", "Figure 15: ROC curves and AUC of all models.", 4.6)

order = sorted(MODELS, key=lambda m: -S[m]["accuracy"])
auc_best = max(MODELS, key=lambda m: S[m]["auc"])
rec_best = max(MODELS, key=lambda m: S[m]["recall"])
para("Comparison:", after=2).runs[0].bold = True
bullets([
    ("Accuracy: ", f"{best} is the most accurate model ({pct(S[best]['accuracy'])}, error {pct(S[best]['error'])}). The ranking "
                   f"is " + ", ".join(f"{m} ({pct(S[m]['accuracy'])})" for m in order) + ". The spread is about "
                   f"{(S[order[0]]['accuracy'] - S[order[-1]]['accuracy']) * 100:.0f} percentage points, i.e. roughly "
                   f"{round((S[order[0]]['accuracy'] - S[order[-1]]['accuracy']) * sp['test'])} test patients."),
    ("Precision and recall: ", f"{best} has the best balance (precision {S[best]['precision']:.2f}, recall "
                               f"{S[best]['recall']:.2f}). Recall matters most here, because a missed patient with heart "
                               f"disease is worse than a false alarm; {rec_best} has the highest recall "
                               f"({S[rec_best]['recall']:.2f}). Naive Bayes is the most cautious: high precision "
                               f"({S['Naive Bayes']['precision']:.2f}) but it misses the most diseased patients "
                               f"(recall {S['Naive Bayes']['recall']:.2f})."),
    ("Confusion matrices: ", f"{best} has the fewest false negatives ({R['confusion'][best][1][0]}) together with few false "
                             f"positives ({R['confusion'][best][0][1]}). The decision tree makes the most false alarms "
                             f"({R['confusion']['Decision Tree'][0][1]})."),
    ("ROC / AUC: ", f"Four models have very similar AUC between {min(S[m]['auc'] for m in MODELS if m != 'Decision Tree'):.3f} "
                    f"and {S[auc_best]['auc']:.3f} ({auc_best} highest), so their ability to rank patients by risk is almost the "
                    f"same; their accuracy differs mainly in where the 0.5 threshold falls. The decision tree is clearly lower "
                    f"(AUC {S['Decision Tree']['auc']:.3f}) because a depth-4 tree gives only a few distinct probability values."),
    ("Overfitting: ", "training and test accuracy are close for every model (within a few points), so none is badly "
                      "overfitting; the regularisation choices (k by cross-validation, tree depth limit, early stopping) worked."),
])
para(f"Selected model: {best}. It has the highest test accuracy, the best F1 and near-top AUC, and it is the simplest to "
     f"explain to a clinician because each feature has one weight.").runs[0].bold = False
figure("lr_coefficients", "Figure 16: Logistic regression weights. Positive weights push towards disease.", 5.0)
lc = R["lr_coef"]
para(f"The weights agree with medical knowledge: older age, male sex, asymptomatic chest pain, exercise-induced angina, "
     f"higher ST depression and a flat ST slope increase the predicted risk, while a high maximum heart rate (thalch "
     f"{lc['thalch']:+.2f}) and atypical angina lower it. Once the zero values were treated as missing, cholesterol gets a "
     f"positive weight ({lc['chol']:+.2f}), as expected medically, instead of the misleading negative correlation in the raw data.")

# =========================== 7. CONCLUSION ===========================
doc.add_heading("7. Conclusion", level=1)
doc.add_heading("What the results show", level=2)
para(f"Routine clinical measurements predict heart disease reasonably well: all five classifiers reach "
     f"{pct(min(S[m]['accuracy'] for m in MODELS), 0)}-{pct(max(S[m]['accuracy'] for m in MODELS), 0)} test accuracy and AUC "
     f"of {min(S[m]['auc'] for m in MODELS):.2f}-{max(S[m]['auc'] for m in MODELS):.2f}. {best} performed best with "
     f"{pct(S[best]['accuracy'])} accuracy, F1 {S[best]['f1']:.3f} and AUC {S[best]['auc']:.3f}. The strongest predictors are "
     f"chest pain type, exercise-induced angina, ST depression, maximum heart rate, age and sex.")
doc.add_heading("Comments on model performance", level=2)
bullets([
    f"The simple linear model beat the neural network. With only {sp['train']} training patients and {R['n_features_final']} "
    f"features, a flexible network has no extra pattern to find and is harder to train well; the relationships in this data "
    f"are close to linear in the log-odds.",
    "KNN, Naive Bayes and the neural network are within about 1 percentage point of each other, which is less than the "
    "difference that a few test patients make; on a different random split their order could change.",
    "The decision tree is the weakest, as one shallow tree uses only a handful of features and gives coarse probabilities.",
    "As a screening tool, about 1 in 6 diseased patients would still be missed even by the best model, so it should support, "
    "not replace, a clinician's judgement.",
])
doc.add_heading("Why we get these results", level=2)
bullets([
    "The features carry real but moderate signal (no correlation with the label above 0.47), so no model can separate the "
    "classes perfectly; the K-Means plot shows how much the two classes overlap.",
    "Important tests were largely missing: ca (number of blocked vessels) and thal are among the most predictive features in "
    "the Cleveland data but had to be dropped because more than half of the combined dataset lacks them.",
    "The data comes from four hospitals with different equipment and recording habits (e.g. Switzerland recorded no cholesterol "
    "values), so part of the variation is noise from the source, not the patient.",
    "Grouping num 1-4 into one class makes the task easier and balanced, but the model cannot tell mild from severe disease.",
])
doc.add_heading("Challenges faced", level=2)
bullets([
    "Heavy missing data (up to 66% in a column) forced trade-offs between deleting columns, deleting rows and imputing.",
    "Hidden faults: cholesterol stored as 0 looked like valid numbers and was only discovered through the correlation and "
    "distribution analysis.",
    "Deciding whether the hospital column was a legitimate feature or a shortcut that would not generalise.",
    "The 5-class label was too imbalanced for reliable multi-class prediction, so the problem had to be reframed as binary.",
    "Avoiding data leakage: scaling and hyper-parameter tuning had to use the training set only.",
])

doc.add_heading("Future Work", level=1)
bullets([
    "Predict severity (num 0-4) with class weighting or oversampling such as SMOTE for the rare classes.",
    "Impute ca and thal with model-based methods (e.g. KNN or iterative imputation) instead of dropping them, and measure the gain.",
    "Tune all models with cross-validated grid search, and try ensembles such as Random Forest and Gradient Boosting.",
    "Lower the decision threshold to raise recall, since missing a diseased patient costs more than a false alarm.",
    "Validate on data from a different hospital than the training data to test how well the model generalises.",
])

doc.add_heading("References", level=1)
for ref in [
    "Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1988). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
    "Project notebook: heart_disease_project.ipynb (submitted with this report).",
]:
    p = doc.add_paragraph(ref, style="List Number"); p.paragraph_format.space_after = Pt(3)

# Ask Word to refresh fields (TOC, page numbers) when the file is opened
settings = doc.settings.element
uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true"); settings.append(uf)

doc.save("CSE422_Project_Report.docx")
print("Saved CSE422_Project_Report.docx")
