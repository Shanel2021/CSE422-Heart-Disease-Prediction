"""Builds CSE422_Project_Report.docx from results.json and figures/ (run the notebook first)."""
import json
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
pct = lambda v: f"{v * 100:.2f}%"

GROUP = "Group 18"
MEMBERS = [("Syed Sadman Sadat", "24341042"), ("Shanel Akhter", "24301567")]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = sec.bottom_margin = Cm(2.2)

ACCENT = RGBColor(0x17, 0x57, 0xAC)
st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size, before, after in [("Heading 1", 16, 16, 6), ("Heading 2", 12.5, 10, 4)]:
    s = st[name]
    s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = ACCENT
    rf = s.element.get_or_add_rPr().find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); s.element.get_or_add_rPr().append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)
    pf = s.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True


def field(paragraph, instr, placeholder=""):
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


def para(text="", size=None, align=None, after=None, bold=False, lead=None):
    p = doc.add_paragraph()
    if lead:
        p.add_run(lead).bold = True
    r = p.add_run(text); r.bold = bold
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


def figure(path, caption, width=5.8):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(f"figures/{path}.png", width=Inches(width))
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption); r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def table(header, rows, widths=None, size=10):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "DCE9F9")
        c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(size)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
            for row in t.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------- Cover page ----------------
for _ in range(4):
    doc.add_paragraph()
para("CSE422: Artificial Intelligence", size=22, align=WD_ALIGN_PARAGRAPH.CENTER, after=4, bold=True)
para("Project Report", size=15, align=WD_ALIGN_PARAGRAPH.CENTER, after=36)
p = para("Heart Disease Prediction using Machine Learning", size=18, align=WD_ALIGN_PARAGRAPH.CENTER, after=48, bold=True)
p.runs[0].font.color.rgb = ACCENT
para(GROUP, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=8, bold=True)
table(["Name", "ID"], MEMBERS, widths=[7, 4], size=11)

# ---------------- Body: page numbers + TOC ----------------
body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False
fp = body.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE", "1")
pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1"); body._sectPr.append(pg)

h = doc.add_paragraph(); r = h.add_run("Table of Contents"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = ACCENT
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Right-click here and choose Update Field to show the table of contents.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ---------------- 1. Introduction ----------------
doc.add_heading("1. Introduction", level=1)
para("Heart disease is the leading cause of death worldwide, and many patients are diagnosed late. This project uses "
     "routine clinical measurements (age, blood pressure, cholesterol, chest pain type, exercise test results) to "
     "predict whether a patient has heart disease. The motivation is early screening: a simple model could flag "
     "high-risk patients for further tests.")

# ---------------- 2. Dataset ----------------
doc.add_heading("2. Dataset Description", level=1)
n = R["shape"][0]; c5 = R["class_counts_5"]; c2 = R["class_counts_2"]; c = R["corr_with_target"]
para("We use the UCI Heart Disease dataset (Cleveland, Hungary, Switzerland and VA Long Beach).")
bullets([
    ("Data points: ", f"{n}"),
    ("Features: ", f"{R['shape'][1] - 2} input features plus the label num (id is only a row number)."),
    ("Feature types: ", "quantitative (age, trestbps, chol, thalch, oldpeak, ca) and categorical (sex, dataset, cp, fbs, "
                        "restecg, exang, slope, thal)."),
    ("Problem type: ", "classification, because the label num is a set of discrete classes (0 = no disease, 1-4 = disease "
                       "severity), not a continuous value."),
    ("Encoding: ", "needed, because the models only work with numbers. Categorical columns are stored as text or True/False."),
])

doc.add_heading("Correlation", level=2)
figure("correlation_heatmap", "Figure 1: Correlation heatmap of all features and the label.", 5.6)
para(f"No single feature is strongly correlated with the label. The strongest are exercise-induced angina "
     f"({c['exang']:+.2f}), number of vessels ca ({c['ca']:+.2f}), ST depression oldpeak ({c['oldpeak']:+.2f}) and "
     f"maximum heart rate thalch ({c['thalch']:+.2f}), so the models have to combine several features. Cholesterol "
     f"shows a negative correlation, which is caused by faulty zero values (fixed in pre-processing).")

doc.add_heading("Imbalanced dataset", level=2)
para(f"The five classes are not equal: class 0 has {c5['0']} patients but class 4 has only {c5['4']}. Since the rare "
     f"classes are too small to learn, we merged classes 1-4 into one \"disease\" class. The binary label is close to "
     f"balanced: {c2['0']} without disease and {c2['1']} with disease.")
figure("class_balance_5", "Figure 2: Number of patients in each class of num.", 4.8)

doc.add_heading("Exploratory data analysis", level=2)
rb = R["rate_by"]
figure("eda_disease_rate", "Figure 3: Share of patients with heart disease in each category.", 6.3)
bullets([
    f"Asymptomatic chest pain has the highest disease rate ({rb['cp']['asymptomatic']:.0%}).",
    f"Men ({rb['sex']['Male']:.0%}) have disease far more often than women ({rb['sex']['Female']:.0%}).",
    f"Exercise-induced angina is a strong sign ({rb['exang']['true']:.0%} vs {rb['exang']['false']:.0%}).",
    "Patients with disease are older and reach a lower maximum heart rate.",
])

# ---------------- 3. Pre-processing ----------------
doc.add_heading("3. Dataset Pre-processing", level=1)
miss = R["missing"]
steps = [
    ("Faulty values", f"chol = 0 in {R['chol_zero']} rows and trestbps = 0 in {R['trestbps_zero']} row, which are impossible. "
                      f"There were also {R['duplicates']} duplicate rows and a useless id column.",
     "Turned the zeros into missing values, removed the duplicates and dropped id."),
    ("Null / missing values", f"ca ({miss['ca'] / n:.0%} missing) and thal ({miss['thal'] / n:.0%}) are mostly empty. Other "
                              f"columns have smaller gaps, e.g. slope ({miss['slope'] / n:.0%}) and fbs ({miss['fbs'] / n:.0%}).",
     "Dropped ca and thal. Filled numeric columns with the median and categorical ones with the mode. Missing slope "
     "became its own 'unknown' category. We also dropped the hospital column (dataset), since it describes where the "
     "data came from, not the patient."),
    ("Categorical values", "sex, fbs, exang, cp, restecg and slope are text.",
     "Label-encoded the two-valued columns (0/1) and one-hot encoded cp, restecg and slope, since they have no order."),
    ("Feature scaling", "Features have very different ranges (e.g. chol up to 603, oldpeak below 7).",
     "Min-Max scaling to [0, 1], fitted on the training set only."),
]
for title, prob, sol in steps:
    doc.add_heading(title, level=2)
    para(prob, lead="Problem: ", after=2)
    para(sol, lead="Solution: ")

# ---------------- 4. Splitting ----------------
doc.add_heading("4. Dataset Splitting", level=1)
sp = R["split"]
para(f"We used a stratified split so both sets keep the same class ratio: 70% training ({sp['train']} patients) and "
     f"30% testing ({sp['test']} patients).")

# ---------------- 5. Models ----------------
doc.add_heading("5. Model Training & Testing", level=1)
bullets([
    ("KNN: ", f"k = {R['best_k']}, chosen by cross-validation on the training set."),
    ("Decision Tree: ", "entropy criterion, maximum depth 4."),
    ("Logistic Regression: ", "default settings."),
    ("Naive Bayes: ", "Gaussian Naive Bayes."),
    ("Neural Network: ", "two hidden layers (32 and 16 neurons) with early stopping."),
])
km = R["kmeans"]; dr = km["disease_rate_by_cluster"]
doc.add_heading("K-Means clustering (unsupervised)", level=2)
para(f"We also hid the label and grouped patients into 2 clusters with K-Means. One cluster is {dr['0']:.0%} diseased "
     f"and the other {dr['1']:.0%}, so the clusters match the real label for {km['agreement_with_labels']:.0%} of "
     f"patients. The clusters overlap a lot, so supervised models do better.")
figure("kmeans_clusters", "Figure 4: K-Means clusters (left) compared with the true labels (right).", 6.2)

# ---------------- 6. Comparison ----------------
doc.add_heading("6. Model Selection / Comparison Analysis", level=1)
table(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"],
      [[m, pct(S[m]["accuracy"]), f"{S[m]['precision']:.3f}", f"{S[m]['recall']:.3f}", f"{S[m]['f1']:.3f}",
        f"{S[m]['auc']:.3f}"] for m in MODELS], size=10)
figure("accuracy_comparison", "Figure 5: Test accuracy of each model.", 5.2)
figure("precision_recall", "Figure 6: Precision, recall and F1 of each model.", 5.8)
figure("confusion_matrices", "Figure 7: Confusion matrices on the test set.", 5.6)
figure("roc_curves", "Figure 8: ROC curves and AUC.", 4.2)
cm = R["confusion"][best]
para(f"{best} is the best model, with the highest accuracy ({pct(S[best]['accuracy'])}), recall ({S[best]['recall']:.2f}) "
     f"and F1 ({S[best]['f1']:.2f}). It missed {cm[1][0]} of {cm[1][0] + cm[1][1]} diseased patients. KNN, Naive Bayes and "
     f"the Neural Network are close behind, and their AUC values are almost the same. The Decision Tree is the weakest "
     f"(accuracy {pct(S['Decision Tree']['accuracy'])}, AUC {S['Decision Tree']['auc']:.2f}).")

# ---------------- 7. Conclusion ----------------
doc.add_heading("7. Conclusion", level=1)
para(f"Routine clinical data can predict heart disease with about {S[best]['accuracy'] * 100:.0f}% accuracy. The simple "
     f"Logistic Regression beat the Neural Network because the dataset is small and the relationships are mostly linear. "
     f"Results are not higher because the features are only moderately related to the label, and two useful tests (ca, "
     f"thal) had to be dropped because most values were missing.")
para("Challenges we faced:", after=2, bold=True)
bullets([
    "A lot of missing data, including missing values hidden as zeros.",
    "An imbalanced 5-class label, which we turned into a binary problem.",
    "Data from four hospitals that recorded things differently.",
])

doc.settings.element.append(OxmlElement("w:updateFields"))
doc.settings.element[-1].set(qn("w:val"), "true")
doc.save("CSE422_Project_Report.docx")
print("Saved CSE422_Project_Report.docx")
