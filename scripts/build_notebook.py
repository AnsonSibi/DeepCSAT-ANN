"""Builds notebooks/DeepCSAT_ANN_Submission.ipynb in the Almabetter ML template layout.

The feature-engineering / model code cells are copied verbatim from src/deepcsat
so the notebook and the deployed service always share one implementation.
Run:  python scripts/build_notebook.py
"""
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "deepcsat"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def module_source(name):
    """Source of a src module with package-relative imports removed."""
    src = (SRC / name).read_text()
    src = re.sub(r"^from \.\w+ import \([^)]*\)\n", "", src, flags=re.M)
    src = re.sub(r"^from \.\w+ import .*\n", "", src, flags=re.M)
    src = re.sub(r"^from __future__ import annotations\n", "", src, flags=re.M)
    return src.strip()


def chart(n, title, code_text, why, insight, impact):
    md(f"#### Chart - {n} : {title}")
    code(f"# Chart - {n} visualization code\n" + code_text.strip("\n"))
    md("##### 1. Why did you pick the specific chart?")
    md(why)
    md("##### 2. What is/are the insight(s) found from the chart?")
    md(insight)
    md("##### 3. Will the gained insights help creating a positive business impact? \n"
       "Are there any insights that lead to negative growth? Justify with specific reason.")
    md(impact)


# =============================================================================
# Header
# =============================================================================
md("# **Project Name**    -  DeepCSAT: Predicting E-commerce Customer Satisfaction with Deep Learning ANNs")
md("""
##### **Project Type**    - Classification (Deep Learning - Artificial Neural Networks)
##### **Contribution**    - Individual
##### **Team Member 1 -** Anson Sibi
""")
md("# **Project Summary -**")
md("""
Shopzilla's customer-support team only learns how a customer felt *after* the customer fills in a CSAT survey, and most customers never do. The goal of this project was to build a deep learning model that predicts the CSAT score (1-5) of a support interaction from the interaction itself (channel, issue category, timestamps, product and order details, the agent handling it, and the customer's free-text remark).

**Data.** The dataset has {{data.rows|,}} support interactions from August 2023 and 20 columns. I found no duplicate rows or IDs. `connected_handling_time` is 99.7% empty and the order/product fields ~80% empty. The target is heavily imbalanced: **{{data.pct_5|.1f}}% of interactions are rated 5**, while ratings 2 and 3 together make up under 5%. About {{data.pct_dissat|.1f}}% of customers are *detractors* (CSAT 1-2).

**Cleaning and feature engineering.** I dropped identifiers and the nearly empty handling-time column. Every timestamp was parsed, and I engineered **response time** (minutes from report to first response, log-scaled and bucketed, with a flag for the 3.6% of rows where the clock goes backwards), cyclical hour-of-day, day of week, order-to-complaint age, survey lag, log item price, and "is present" flags for the sparse order fields. From the remarks I built a cleaned text field (lower-casing, contraction expansion, punctuation/URL/digit removal, stop-words kept because "not resolved" ≠ "resolved") plus length and "??" (lost-emoji) counts.

**Modelling.** All preprocessing (`StringLookup` one-hot, entity `Embedding`s, `TextVectorization`, `Normalization`) runs *inside* the Keras graph, so one `.keras` file goes from features to prediction. I compared three ANN designs, each followed by hyper-parameter tuning:
1. **Baseline MLP**: one-hot categoricals + scaled numerics → Dense-BatchNorm-ReLU-Dropout blocks → softmax.
2. **Entity-embedding ANN**: high-cardinality fields (agent, city, supervisor, sub-category) get learned embeddings instead of thousands of one-hot columns. Tuned with KerasTuner RandomSearch.
3. **DeepCSAT (final)**: model 2 plus a text branch (word embeddings → average pooling + 1-D convolution + max pooling), tuned with KerasTuner and validated with 5-fold stratified cross-validation.

Training uses tf.data batching, Adam, softened class weights, early stopping and ReduceLROnPlateau. Because CSAT is ordinal, I report **Quadratic Weighted Kappa (QWK)** and **MAE of the expected score** next to accuracy and macro-F1. I also report the **ROC-AUC for detecting detractors**.

**Results.** On the untouched 15% test set the tuned DeepCSAT model reaches **QWK {{models.m3t.qwk|.3f}}**, **detractor ROC-AUC {{models.m3t.dissat_auc|.3f}}** and accuracy {{models.m3t.accuracy|.3f}}. The logistic-regression reference gets QWK {{models.lr.qwk|.3f}} / AUC {{models.lr.dissat_auc|.3f}}, and the baseline MLP gets QWK {{models.m1t.qwk|.3f}} / AUC {{models.m1t.dissat_auc|.3f}}. Five-fold CV gives QWK {{cv.qwk_mean|.3f}} ± {{cv.qwk_std|.3f}}, so the model generalises consistently. With a validation-tuned threshold, the "at-risk" flag catches {{threshold.test_recall|.0%}} of detractors at {{threshold.test_precision|.0%}} precision, against a {{data.pct_dissat|.1f}}% base rate.

**Insights.** Permutation importance shows the customer remark is by far the strongest signal, followed by response time, order/product value and the issue category. When a remark exists the model reaches a detractor AUC of ~0.92. Without one it still gets ~0.70 from operational signals alone. Speed matters most in operational terms: detractor rate climbs from ~9% when an agent responds within 5 minutes to ~36% after a day. A what-if simulation on the model shows that responding to slow tickets within 5 minutes would cut their predicted dissatisfaction risk by {{whatif.relative_drop|.0%}}. Email, on-the-job-training agents, cancellations and high-value Mobile/Furniture/Appliance orders are the riskiest segments.

**Deployment.** The model is served locally with a **FastAPI** REST service (`/predict`, `/predict/batch`) and a **Streamlit** dashboard for single-ticket scoring, batch CSV scoring and agent/category risk views.
""")
md("# **GitHub Link -**")
md("https://github.com/AnsonSibi/DeepCSAT-ANN")
md("# **Problem Statement**\n")
md("""
**Predict the CSAT score (1-5) that a Shopzilla customer will give a support interaction, using only information available about that interaction, so the business can monitor satisfaction in real time and step in before an unhappy customer churns.**

Traditional CSAT relies on post-interaction surveys that are slow, have low response rates and reflect only the customers who bother to answer. A model that estimates satisfaction for *every* ticket lets the support organisation:
* flag likely detractors (CSAT 1-2) for immediate call-backs or escalations,
* track satisfaction per agent, supervisor, channel and category without waiting for surveys,
* quantify which operational levers (response speed, routing, training) actually move satisfaction.

This is framed as a **5-class ordinal classification** problem solved with an Artificial Neural Network. A derived binary **"dissatisfaction risk"** (P(CSAT ≤ 2)) drives the operational alerts.
""")
md("# **General Guidelines** : -  ")
md("""
1.   Well-structured, formatted, and commented code is required.
2.   Exception Handling, Production Grade Code & Deployment Ready Code will be a plus. Those students will be awarded some additional credits.
3.   Each and every logic should have proper comments.
4.   You may add as many number of charts you want. Make Sure for each and every chart the following format should be answered.
5.   You have to create at least 15 logical & meaningful charts having important insights.
6.   You have to create at least 3 machine learning models (here: 3 ANN architectures).
""")
md("# ***Let's Begin !***")

# =============================================================================
# 1. Know your data
# =============================================================================
md("## ***1. Know Your Data***")
md("### Import Libraries")
code("""
# Import Libraries
import os, sys, json, time, re, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report, precision_recall_curve,
                             roc_curve, precision_score, recall_score, f1_score)

# keras-tuner is not pre-installed on Colab
try:
    import keras_tuner as kt
except ImportError:
    !pip install -q keras-tuner
    import keras_tuner as kt

import tensorflow as tf
import keras
from keras import layers, regularizers

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
pd.set_option("display.max_columns", 50)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})

# reproducibility - same seed for numpy, python, tensorflow + deterministic ops
SEED = 42
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| devices:", tf.config.list_physical_devices())
""")
md("### Dataset Loading")
md("The CSV is read from `data/raw/` when the repo is cloned. On Colab it is downloaded straight from the shared Google Drive link.")
code("""
# Load Dataset
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_PATH = ROOT / "data" / "raw" / "eCommerce_Customer_support_data.csv"
DRIVE_ID = "14IJWsaVX8OXW97M1fsYb-m9CyjuhchpJ"
MODEL_DIR, REPORT_DIR = ROOT / "models", ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
for d in (DATA_PATH.parent, MODEL_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

try:
    if not DATA_PATH.exists():
        import gdown  # available on Colab
        gdown.download(id=DRIVE_ID, output=str(DATA_PATH), quiet=False)
    raw_df = pd.read_csv(DATA_PATH)
except Exception as exc:
    raise RuntimeError(f"Could not load the dataset from {DATA_PATH}: {exc}")

def savefig(name):
    \"\"\"Save every chart to reports/figures for the README / presentation.\"\"\"
    plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")

print("Loaded:", DATA_PATH)
""")
md("### Dataset First View")
code("# Dataset First Look\nraw_df.head()")
md("### Dataset Rows & Columns count")
code("""
# Dataset Rows & Columns count
print(f"Rows: {raw_df.shape[0]:,}   Columns: {raw_df.shape[1]}")
""")
md("### Dataset Information")
code("# Dataset Info\nraw_df.info()")
md("#### Duplicate Values")
code("""
# Dataset Duplicate Value Count
print("Fully duplicated rows :", raw_df.duplicated().sum())
print("Duplicated Unique id  :", raw_df["Unique id"].duplicated().sum())
print("Duplicated Order_id   :", raw_df["Order_id"].dropna().duplicated().sum(), "(one order can raise several tickets - expected)")
""")
md("#### Missing Values/Null Values")
code("""
# Missing Values/Null Values Count
missing = pd.DataFrame({"missing": raw_df.isna().sum(), "pct": (raw_df.isna().mean() * 100).round(2)})
missing.sort_values("pct", ascending=False)
""")
code("""
# Visualizing the missing values
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
missing["pct"].sort_values().plot.barh(ax=ax[0], color="#c44e52")
ax[0].set_title("% missing per column"); ax[0].set_xlabel("% missing")
sns.heatmap(raw_df.sample(2000, random_state=SEED).isna(), cbar=False, ax=ax[1], cmap="rocket_r", yticklabels=False)
ax[1].set_title("Missingness pattern (2,000 sampled rows)")
plt.tight_layout(); savefig("00_missing_values"); plt.show()
""")
md("### What did you know about your dataset?")
md("""
* **85,907 interactions × 20 columns**, one month (August 2023) of Shopzilla support tickets. Each row is one interaction with a CSAT survey response.
* **No duplicate rows, no duplicated `Unique id`s and no duplicated `Order_id`s**. Each ticket appears exactly once.
* **Heavy, structured missingness:**
  * `connected_handling_time` is **99.7% empty**, so it is unusable.
  * `order_date_time`, `Customer_City`, `Product_category` and `Item_price` are each ~80% empty, and they go missing *together* (the heatmap shows aligned stripes). They only exist for tickets linked to a catalogue order, so "missing" is itself informative.
  * `Customer Remarks` is 66.5% empty. Most customers leave a score without a comment.
  * `Order_id` is 21% empty.
* The identity and process columns (channel, category, sub-category, timestamps, agent, supervisor, manager, tenure, shift) are 100% complete.
* All timestamps are stored as strings and need parsing.
""")

# =============================================================================
# 2. Understanding variables
# =============================================================================
md("## ***2. Understanding Your Variables***")
code("# Dataset Columns\nlist(raw_df.columns)")
code("# Dataset Describe\nraw_df.describe(include='all').T")
md("### Variables Description ")
md("""
| Variable | Type | Description | How it is used |
|---|---|---|---|
| Unique id | id | Ticket identifier | dropped (identifier) |
| channel_name | categorical (3) | Inbound call / Outcall / Email | one-hot |
| category | categorical (12) | Top-level issue type (Returns, Order Related ...) | one-hot |
| Sub-category | categorical (57) | Detailed issue type | entity embedding |
| Customer Remarks | text | Free-text feedback | text branch + length features |
| Order_id | id | Linked order | only a *has_order_id* flag |
| order_date_time | datetime | When the order was placed | order-to-complaint age |
| Issue_reported at | datetime | Ticket creation | hour, weekday, response time |
| issue_responded | datetime | First agent response | response time |
| Survey_response_Date | date | Date of the CSAT survey | survey lag |
| Customer_City | categorical (1,782) | Customer city | entity embedding |
| Product_category | categorical (9) | Product type | one-hot (+ Unknown) |
| Item_price | numeric | Price of the item | log1p + presence flag |
| connected_handling_time | numeric | Call handling seconds | dropped (99.7% missing) |
| Agent_name | categorical (1,371) | Handling agent | entity embedding |
| Supervisor | categorical (40) | Agent's supervisor | entity embedding |
| Manager | categorical (6) | Agent's manager | one-hot |
| Tenure Bucket | categorical (5) | Agent tenure band | one-hot |
| Agent Shift | categorical (5) | Shift of the agent | one-hot |
| **CSAT Score** | ordinal (1-5) | **Target** | 5-class softmax |
""")
md("### Check Unique Values for each variable.")
code("""
# Check Unique Values for each variable.
uniq = raw_df.nunique().sort_values()
for col in uniq.index:
    sample = raw_df[col].dropna().unique()[:5] if uniq[col] <= 60 else "high cardinality"
    print(f"{col:<26} {uniq[col]:>6}  {sample}")
""")

# =============================================================================
# 3. Data wrangling
# =============================================================================
md("## 3. ***Data Wrangling***")
md("""
### Data Wrangling Code
The cleaning and feature-engineering functions below are the **same module (`src/deepcsat/features.py`) used by the deployed API and Streamlit app**, so training and serving never drift apart.
""")
code("# Column configuration (src/deepcsat/config.py)\n"
     + "\n".join(l for l in module_source("config.py").splitlines()
                 if not l.startswith(("from pathlib", "ROOT", "DATA_", "MODEL_DIR", "REPORT_DIR", "FIG_DIR", "SEED"))))
code("# Write your code to make your dataset analysis ready.\n# Cleaning + feature engineering (src/deepcsat/features.py)\n" + module_source("features.py"))
code("# Model / training / metric utilities (src/deepcsat/model.py + metrics.py) - used from section 6 onwards\n"
     + module_source("model.py") + "\n\n" + module_source("metrics.py"))
code("""
# Apply the pipeline
clean_df = clean_raw(raw_df)
clean_df = clean_df[clean_df["csat_score"].between(1, 5)].reset_index(drop=True)
feats = engineer_features(clean_df)
y = clean_df["csat_score"].astype(int).to_numpy() - 1          # labels 0..4 for the softmax

# analysis frame = clean columns + engineered features + target helpers
eda = pd.concat([clean_df, feats.drop(columns=[c for c in feats.columns if c in clean_df.columns])], axis=1)
eda["csat"] = clean_df["csat_score"].astype(int)
eda["detractor"] = (eda["csat"] <= 2).astype(int)
eda["response_min"] = np.expm1(eda["response_time_log"])
eda["report_ts"] = pd.to_datetime(eda["issue_reported_at"], format=TS_FMT)
eda["report_hour"] = eda["report_ts"].dt.hour

print("Clean rows:", len(clean_df), "| engineered feature frame:", feats.shape)
print("Negative response times (clock errors):", int(feats['response_time_invalid'].sum()))
print("Orders dated after the complaint      :", int((clean_df['order_date_time'].notna() & (feats['has_order_date'] == 0)).sum()))
feats.head()
""")
code("""
# store headline dataset numbers for the summary
SUMMARY = {"data": {
    "rows": int(len(clean_df)),
    "pct_5": float((eda.csat == 5).mean() * 100),
    "pct_dissat": float(eda.detractor.mean() * 100),
}}
SUMMARY
""")
md("### What all manipulations have you done and insights you found?")
md("""
**Manipulations**
1. **Renamed** columns to snake_case and **trimmed** whitespace in every text field. Empty strings become proper NaNs.
2. **Duplicate check** on full rows and on `unique_id` (none were found, but the guard stays in the pipeline for future data).
3. **Timestamp parsing** with explicit formats (`dd/mm/YYYY HH:MM`, `dd-Mon-yy`), with `errors="coerce"` so a malformed value becomes NaN instead of crashing.
4. **Response time** = responded − reported (minutes). **3,128 rows (3.6%) have a negative value**, a clock or data-entry error. I clip these to 0, flag them (`response_time_invalid`) and give them their own bucket instead of dropping a useful 3.6% of the data. Very long waits are capped at 3 days.
5. **Order-to-complaint age** in days. Some orders are dated *after* the complaint (impossible), so those are treated as missing.
6. **Calendar features:** cyclical sin/cos encoding of the report hour (23:00 sits next to 00:00), day of week and a weekend flag.
7. **Survey lag** (days from complaint to survey).
8. **Item price** is log-transformed (it ranges from 0 to 165k), with a `has_item_price` flag.
9. **Missing categoricals** are filled with an explicit `"Unknown"` level, because missingness itself is informative here.
10. **Remarks** are cleaned into a model-ready text field, with character length, word count and "?" count (emojis were lost in the export as "??").
11. **Dropped:** `unique_id`, `order_id` (identifiers, kept only as a presence flag), `connected_handling_time` (99.7% missing) and the raw timestamps (replaced by the derived features).

**First insights**
* Most tickets get a response fast (median 5 minutes), but the tail is long: 10% wait more than 4 hours.
* The ~80% missing order fields are missing *together*, so they describe a ticket type (no catalogue order attached) rather than random gaps.
""")

# =============================================================================
# 4. Charts
# =============================================================================
md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")

chart(1, "CSAT score distribution (target)", """
fig, ax = plt.subplots(figsize=(8, 4))
counts = eda["csat"].value_counts().sort_index()
bars = ax.bar(counts.index.astype(str), counts.values, color=["#c44e52", "#dd8452", "#ccb974", "#64b5cd", "#55a868"])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=9)
ax.set(title="CSAT score distribution", xlabel="CSAT score", ylabel="Interactions", ylim=(0, counts.max() * 1.18))
savefig("01_csat_distribution"); plt.show()
""",
"A bar chart with counts and percentages is the clearest way to show how a discrete, ordinal target is distributed, and the first thing to check before any classification model.",
"""* **69.4% of customers give a 5** and 13.1% give a 4.
* The scale is **polarised**: 13.1% give a 1, while 2 and 3 together are under 5%. Customers are either happy or very unhappy, with little in between.
* This is a **severely imbalanced** 5-class problem. A model that always predicts "5" already scores 69% accuracy, so accuracy alone is a misleading metric.""",
"""Yes. Overall sentiment is good, but **about 1 in 7 customers (14.6%) is a detractor (CSAT 1-2)**. That group drives churn and negative word of mouth, so the model should be judged on how well it finds this minority, not only on overall accuracy. The polarisation suggests that bad experiences tend to be outright failures (an issue left unresolved) rather than mild disappointments.""")

chart(2, "CSAT mix by channel (100% stacked bar)", """
ct = pd.crosstab(eda["channel_name"], eda["csat"], normalize="index")
ax = ct.plot(kind="barh", stacked=True, figsize=(9, 3.6), color=["#c44e52", "#dd8452", "#ccb974", "#64b5cd", "#55a868"])
for i, ch in enumerate(ct.index):
    ax.text(1.01, i, f"n={int((eda.channel_name == ch).sum()):,}", va="center", fontsize=9)
ax.set(title="CSAT mix by support channel", xlabel="Share of interactions", ylabel="")
ax.legend(title="CSAT", bbox_to_anchor=(1.12, 1), loc="upper left")
savefig("02_csat_by_channel"); plt.show()
""",
"A 100% stacked bar compares the *shape* of the CSAT distribution across channels whatever their volume (Inbound has 23× more tickets than Email).",
"""* **Email is clearly the worst channel**: about 23% of email customers are detractors, against ~14% for Inbound and Outcall.
* Inbound and Outcall look almost the same.
* Email is only 3.5% of volume, so on its own it does not drive the overall score, but it is a quality hotspot.""",
"""Positive: moving email users to chat or calls, or setting a tighter SLA on email replies, could cut detractors in that channel. Negative signal: if Shopzilla grows async or email support to save cost without fixing response quality, overall CSAT will fall, because email performs ~60% worse on detractor rate.""")

chart(3, "Volume and mean CSAT by issue category", """
g = eda.groupby("category").agg(volume=("csat", "size"), mean_csat=("csat", "mean"), det=("detractor", "mean")).sort_values("volume")
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.barh(g.index, g["volume"], color="#4c72b0", alpha=.8)
ax1.set_xlabel("Interactions"); ax1.set_xscale("log")
ax2 = ax1.twiny()
ax2.plot(g["det"] * 100, g.index, "o-", color="#c44e52")
ax2.set_xlabel("Detractor rate % (red)")
ax1.set_title("Issue category: volume (bars, log scale) vs detractor rate", pad=30)
savefig("03_category_volume_csat"); plt.show()
""",
"A horizontal bar for volume combined with a dot line for detractor rate shows in one view *where the load is* and *where the pain is*. Category names are long, so horizontal bars keep them readable.",
"""* **Returns (51%) and Order Related (27%)** make up almost 80% of all tickets.
* **Cancellation (21% detractors), Product Queries (18%) and Order Related (18%)** are the most painful high-volume categories. "Others" is worst (33%) but tiny.
* **Returns and Payments** have the lowest detractor rates (~12%), so those processes work well.""",
"""Yes. **Order Related is the biggest lever**: it combines high volume with a high detractor rate, so better order-status visibility (proactive tracking or delay notifications) would remove many unhappy contacts. Cancellations carry the highest risk of losing the customer, so cancellation flows deserve retention offers and the most experienced agents.""")

chart(4, "Response time vs satisfaction", """
order = ["<=5m", "5-30m", "30-60m", "1-4h", "4-24h", ">1d", "invalid"]
g = eda.groupby("response_bucket").agg(volume=("csat", "size"), mean_csat=("csat", "mean"), det=("detractor", "mean")).reindex(order)
fig, ax1 = plt.subplots(figsize=(10, 4.5))
ax1.bar(g.index, g["volume"], color="#8172b3", alpha=.6, label="volume")
ax1.set_ylabel("Interactions")
ax2 = ax1.twinx()
ax2.plot(g.index, g["det"] * 100, "o-", color="#c44e52", lw=2.5, label="detractor %")
for i, v in enumerate(g["det"] * 100):
    ax2.text(i, v + 1, f"{v:.0f}%", ha="center", color="#c44e52", fontweight="bold")
ax2.set_ylabel("Detractor rate %"); ax2.set_ylim(0, 45)
ax1.set_title("Time to first response vs detractor rate")
savefig("04_response_time_csat"); plt.show()
""",
"Response time is a continuous variable with a long tail. Binning it into business-friendly SLA buckets and overlaying the detractor rate on the volume shows a clear dose-response pattern.",
"""* The relationship is **strongly monotonic**: the detractor rate is **9% when the response comes within 5 minutes, 16% at 5-30 min, ~21% at 30 min-4 h, 25% at 4-24 h and 36% after a day**.
* Roughly 4× more detractors when the customer waits more than a day.
* The "invalid" (negative-time) bucket behaves like the fast buckets, which suggests those rows were answered quickly and only have a timestamp glitch.""",
"""**This is the single most actionable finding.** Response speed is fully under Shopzilla's control. A first-response SLA of ≤ 5-30 minutes, with priority queues for tickets that are aging, would directly cut detractors. Negative growth: during peak periods (sales events), queues grow, so without staffing plans CSAT will drop sharply.""")

chart(5, "Customer remark presence vs CSAT", """
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
lab = eda["has_remark"].map({0.0: "No remark", 1.0: "Left a remark"})
pd.crosstab(lab, eda["csat"], normalize="index").plot(kind="bar", stacked=True, ax=ax[0], rot=0,
             color=["#c44e52", "#dd8452", "#ccb974", "#64b5cd", "#55a868"])
ax[0].set(title="CSAT mix: with vs without a remark", ylabel="Share"); ax[0].legend(title="CSAT", bbox_to_anchor=(1, 1))
wc = eda.loc[eda.has_remark == 1].assign(words=lambda d: d.remarks_clean.str.split().str.len().clip(upper=40))
sns.boxplot(data=wc, x="csat", y="words", ax=ax[1], palette="RdYlGn", showfliers=False)
ax[1].set(title="Remark length (words) by CSAT", xlabel="CSAT", ylabel="Words")
plt.tight_layout(); savefig("05_remarks_vs_csat"); plt.show()
""",
"The stacked bar compares the target mix for the two groups, and the box plot shows whether the *length* of the remark carries signal, which justifies the text features.",
"""* Customers who **leave a remark are much more likely to be detractors (20%) than silent ones (12%)**.
* **Unhappy customers write longer remarks.** The median word count for CSAT 1 is clearly higher than for CSAT 5, where remarks are typically "good", "thank you" or "nice".
* So both the presence and the length of a remark predict satisfaction, even before reading the words.""",
"""Yes. Long remarks are a cheap real-time alert signal: a long free-text remark should route the ticket to a supervisor for review. The remark text holds the *reason* for dissatisfaction ("not resolved", "pickup cancelled"), which can feed root-cause analysis. There is no negative-growth implication, but it does mean the 2/3 of customers who stay silent are harder to read.""")

chart(6, "Agent tenure vs detractor rate", """
order = ["On Job Training", "0-30", "31-60", "61-90", ">90"]
g = eda.groupby("tenure_bucket").agg(det=("detractor", "mean"), n=("csat", "size")).reindex(order)
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(g.index, g["det"] * 100, color=["#c44e52"] + ["#4c72b0"] * 4)
for b, (d, n) in zip(bars, g.values):
    ax.text(b.get_x() + b.get_width() / 2, d * 100 + .3, f"{d:.1%}\\nn={int(n):,}", ha="center", fontsize=9)
ax.axhline(eda.detractor.mean() * 100, ls="--", color="grey", label="overall")
ax.set(title="Detractor rate by agent tenure", ylabel="Detractor rate %", ylim=(0, 21)); ax.legend()
savefig("06_tenure_detractors"); plt.show()
""",
"Tenure is an ordered category, so a sorted bar chart against an overall reference line makes the gap between trainees and experienced agents obvious.",
"""* **On-the-job-training agents have the highest detractor rate (16.6%)**, against 12-14% for every tenured band.
* OJT agents handle **30% of all tickets** (25.5k), so the gap matters at scale.
* The 61-90 day band performs best (12.2%). Agents past 90 days are slightly worse again, which could be fatigue or harder escalations.""",
"""Yes. Better OJT coaching, buddy systems, or routing the hardest categories (cancellations) away from trainees should lower detractors. If hiring scales up during a peak season with many OJT agents, CSAT will dip unless trainees get support.""")

chart(7, "Agent shift vs mean CSAT", """
g = eda.groupby("agent_shift").agg(mean_csat=("csat", "mean"), det=("detractor", "mean"), n=("csat", "size")).sort_values("mean_csat")
fig, ax = plt.subplots(figsize=(8, 3.8))
sns.pointplot(data=eda, x="agent_shift", y="csat", order=g.index, ax=ax, color="#4c72b0", errorbar=("ci", 95))
for i, (s, r) in enumerate(g.iterrows()):
    ax.text(i, r.mean_csat - .09, f"n={int(r.n):,}", ha="center", fontsize=8)
ax.set(title="Mean CSAT by agent shift (95% CI)", xlabel="", ylabel="Mean CSAT")
savefig("07_shift_csat"); plt.show()
""",
"A point plot with 95% confidence intervals compares mean CSAT across shifts while showing how certain each estimate is. Split and Night shifts are small groups, so the intervals matter.",
"""* **Morning is the weakest shift (mean 4.19, 15.8% detractors)**, and it is also the busiest (48% of volume).
* **Split shift is the best (4.43)**, followed by Afternoon and Night.
* The Morning dip probably reflects queue build-up (overnight tickets arriving at once).""",
"""Yes. Adding morning staff or a split-shift pattern to absorb the morning backlog could lift CSAT for nearly half of all tickets. Ignoring it means the highest-volume shift keeps pulling the average down.""")

chart(8, "Product category vs detractor rate", """
pc = eda[eda.product_category != "Unknown"]
g = pc.groupby("product_category").agg(det=("detractor", "mean"), n=("csat", "size")).sort_values("det")
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#c44e52" if d > .25 else "#4c72b0" for d in g["det"]]
ax.barh(g.index, g["det"] * 100, color=colors)
for i, (d, n) in enumerate(g.values):
    ax.text(d * 100 + .4, i, f"{d:.0%}  (n={int(n):,})", va="center", fontsize=9)
ax.axvline(pc.detractor.mean() * 100, ls="--", color="grey")
ax.set(title="Detractor rate by product category (tickets with product info)", xlabel="Detractor rate %", xlim=(0, 50))
savefig("08_product_category"); plt.show()
""",
"A sorted horizontal bar ranks product categories by risk, and highlighting categories above 25% points straight at the problem areas.",
"""* Among tickets linked to a product, **GiftCard (42%, small n), Furniture (30%), Mobile (30%) and Home Appliances (29%)** are the riskiest.
* **LifeStyle and Books/General merchandise** are around 18-20%.
* High-value, delivery- and installation-heavy items generate the angriest customers.""",
"""Yes. Mobile, Furniture and Appliance orders need specialised agent queues and proactive delivery/installation updates. These are also high-revenue categories, so dissatisfaction there damages revenue the most, which is a direct negative-growth risk if left alone.""")

chart(9, "Item price vs detractor rate", """
pr = eda[eda.has_item_price == 1].copy()
pr["price"] = np.expm1(pr["item_price_log"])
pr["price_band"] = pd.qcut(pr["price"], 5, labels=["Q1 cheapest", "Q2", "Q3", "Q4", "Q5 priciest"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(pr["price"], bins=60, log_scale=True, ax=ax[0], color="#4c72b0")
ax[0].set(title="Item price distribution (log scale)", xlabel="Item price")
g = pr.groupby("price_band")["detractor"].mean() * 100
ax[1].bar(g.index.astype(str), g.values, color=sns.color_palette("Reds", 5))
for i, v in enumerate(g.values): ax[1].text(i, v + .4, f"{v:.0f}%", ha="center")
ax[1].set(title="Detractor rate by price quintile", ylabel="Detractor rate %")
plt.tight_layout(); savefig("09_price_vs_csat"); plt.show()
""",
"The log-scale histogram shows the very skewed price distribution, which is why I log-transform it. The quintile bar shows the non-linear effect of price on satisfaction.",
"""* Price is **extremely right-skewed** (median ~₹979, max ₹165k). The log transform makes it roughly bell-shaped.
* The detractor rate is flat (~16-19%) for the first four quintiles, then **jumps to 32% for the most expensive fifth**.
* The effect is non-linear, which a neural network can capture without hand-made bins.""",
"""Yes. Tickets about expensive items deserve priority handling (senior agents, callback guarantees). A failed resolution on a high-value item costs the most revenue and loyalty.""")

chart(10, "Hour of day: ticket volume vs detractor rate", """
g = eda.groupby("report_hour").agg(n=("csat", "size"), det=("detractor", "mean"), resp=("response_min", "median"))
fig, ax1 = plt.subplots(figsize=(11, 4.2))
ax1.bar(g.index, g["n"], color="#64b5cd", label="tickets")
ax1.set(xlabel="Hour the issue was reported", ylabel="Tickets", xticks=range(24))
ax2 = ax1.twinx()
ax2.plot(g.index, g["det"] * 100, "o-", color="#c44e52", label="detractor %")
ax2.set_ylabel("Detractor rate %")
ax1.set_title("Hourly volume (bars) and detractor rate (line)")
savefig("10_hourly_pattern"); plt.show()
""",
"A dual-axis chart shows load and quality over the day together, so I can check whether satisfaction drops when the volume peaks.",
"""* Volume builds from 07:00, stays at ~5.5k tickets per hour from 10:00 to 20:00, and almost disappears between 02:00 and 05:00.
* Among the busy hours, the detractor rate is **highest in the late-morning ramp-up (10:00-13:00, ~15.5-16%)** and **lowest late in the evening (22:00-23:00, ~12-13%)**. The spikes at 01:00 and 04:00 rest on very few tickets.
* The hourly effect is modest (a 3-4 point swing) but lines up with the Morning-shift weakness in Chart 7.""",
"""Yes. It supports intraday workforce management: staff the morning ramp-up more heavily and clear the overnight backlog before peak hours. Without this, the peak-hour backlog turns straight into detractors.""")

chart(11, "Supervisor teams ranked by detractor rate", """
g = eda.groupby("supervisor").agg(det=("detractor", "mean"), n=("csat", "size"))
g = g[g.n >= 300].sort_values("det")
sel = pd.concat([g.head(8), g.tail(8)])
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(sel.index, sel["det"] * 100, color=["#55a868"] * 8 + ["#c44e52"] * 8)
ax.axvline(eda.detractor.mean() * 100, ls="--", color="grey", label="overall")
ax.set(title="Best 8 vs worst 8 supervisor teams (>=300 tickets)", xlabel="Detractor rate %"); ax.legend()
savefig("11_supervisor_ranking"); plt.show()
""",
"Ranking teams by detractor rate, best versus worst, shows the spread between teams. Filtering to ≥300 tickets keeps tiny teams from producing noisy extremes.",
"""* Team detractor rates range from **~10% to over 30%**. Supervisor Oliver Nguyen's team (33%) is an outlier, and Landon Tanaka's and Elijah Yamaguchi's teams run at ~10-11%.
* The spread is large compared with the 14.6% average, so team-level coaching and process differences matter.
* This makes supervisor and agent identity worth testing as features (learned as embeddings). Section 7 shows that once the remark, response time and category are known, they add little *extra* predictive power, so much of the team gap is explained by the ticket mix.""",
"""Yes. Best-practice sharing from the top teams and targeted coaching for the bottom teams is a low-cost improvement. Note that some gaps may reflect the *type* of work routed to a team (e.g. escalations), so it should be read together with the category mix before blaming people.""")

chart(12, "Agent-level CSAT spread", """
ag = eda.groupby("agent_name").agg(mean_csat=("csat", "mean"), n=("csat", "size"))
ag = ag[ag.n >= 50]
fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(ag["mean_csat"], bins=40, kde=True, ax=ax, color="#8172b3")
ax.axvline(ag["mean_csat"].median(), color="black", ls="--", label=f"median {ag['mean_csat'].median():.2f}")
ax.set(title=f"Mean CSAT per agent ({len(ag)} agents with >=50 tickets)", xlabel="Agent mean CSAT"); ax.legend()
savefig("12_agent_spread"); plt.show()
""",
"A histogram with a KDE of per-agent mean CSAT shows how much individual agents differ, which decides whether agent identity is worth an entity embedding.",
"""* Agents with ≥50 tickets range from **mean CSAT 3.3 to 4.9** (std 0.28).
* The distribution has a **long left tail** of under-performing agents.
* With 1,371 agents, one-hot encoding would be huge and sparse. **Entity embeddings** let the network place similar agents close together and share strength between them.""",
"""Yes. The model's agent embedding, plus predicted CSAT per agent, can feed a fair coaching dashboard that ranks agents on *expected* satisfaction, adjusted for the tickets they receive. Agents in the left tail are the first coaching candidates.""")

chart(13, "Most frequent words: detractors vs promoters", """
from collections import Counter
STOP = {"the", "a", "is", "to", "and", "i", "my", "for", "of", "it", "in", "you", "me", "was", "this", "am", "have", "your", "are", "be", "on", "with", "but", "so", "that"}
def top_words(texts, k=15):
    c = Counter(w for t in texts for w in t.split() if w not in STOP and len(w) > 1)
    return pd.Series(dict(c.most_common(k)))
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
top_words(eda.loc[(eda.csat <= 2) & (eda.has_remark == 1), "remarks_clean"]).sort_values().plot.barh(ax=ax[0], color="#c44e52")
ax[0].set_title("Detractors (CSAT 1-2): top words")
top_words(eda.loc[(eda.csat == 5) & (eda.has_remark == 1), "remarks_clean"]).sort_values().plot.barh(ax=ax[1], color="#55a868")
ax[1].set_title("Promoters (CSAT 5): top words")
plt.tight_layout(); savefig("13_top_words"); plt.show()
""",
"Side-by-side frequency bars of the cleaned remarks show the vocabulary that separates unhappy from happy customers, which tells me whether a text branch in the network is worthwhile.",
"""* Detractor remarks are dominated by **"not", "bad", "issue", "no", "delivery", "order", "time", "call", "problem"**. They describe delivery and order problems and unanswered calls.
* Promoter remarks are short praise: **"good", "very", "nice", "thank", "thanks", "support", "executive", "care"**.
* **"not" is a top detractor word**, which is why I keep stop-words like *not/no* in the model text. Removing them would turn "not good" into "good".""",
"""Yes. Remark text separates the classes clearly, so the model can flag detractors in real time from what they type. Recurring words ("refund", "pickup", "resolved") point to processes that need fixing.""")

md("#### Chart - 14 - Correlation Heatmap")
code("""
# Correlation Heatmap visualization code
num_view = eda[NUM_COLS + ["csat", "detractor"]]
corr = num_view.corr(method="spearman")
plt.figure(figsize=(13, 10))
mask = np.triu(np.ones_like(corr, dtype=bool), 1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"shrink": .7})
plt.title("Spearman correlation - engineered numeric features vs CSAT")
savefig("14_correlation_heatmap"); plt.show()
""")
md("##### 1. Why did you pick the specific chart?")
md("A correlation heatmap summarises all pairwise relationships between the numeric features and the target in one view. I used **Spearman** (rank) correlation because CSAT is ordinal and many features are skewed or binary.")
md("##### 2. What is/are the insight(s) found from the chart?")
md("""
* **`response_time_log` has the strongest negative correlation with CSAT** (ρ ≈ -0.18): slower response means a lower score. Next is `survey_lag_days` (ρ ≈ -0.11): tickets whose survey comes days later are less happy, probably because they needed follow-ups.
* The remark features (`has_remark`, length, word count) are negatively correlated with CSAT. Length and word count are also highly correlated *with each other* (~0.98), which is expected because they describe the same thing.
* The order block (`has_order_date`, `has_item_price`, `item_price_log`, `order_to_report_days_log`) forms a tightly correlated cluster, because those fields go missing together.
* Individual linear correlations with CSAT are weak (|ρ| < 0.25), so no single numeric feature explains satisfaction. This motivates a non-linear model that combines many weak signals.
""")
md("#### Chart - 15 - Pair Plot ")
code("""
# Pair Plot visualization code
pp = eda.sample(4000, random_state=SEED).assign(
    group=lambda d: np.where(d.csat <= 2, "Detractor (1-2)", np.where(d.csat == 5, "Promoter (5)", "Passive (3-4)")))
g = sns.pairplot(pp, vars=["response_time_log", "item_price_log", "remark_word_count_log", "report_hour_cos"],
                 hue="group", palette={"Detractor (1-2)": "#c44e52", "Passive (3-4)": "#ccb974", "Promoter (5)": "#55a868"},
                 plot_kws={"alpha": .35, "s": 12}, diag_kind="kde", corner=True)
g.fig.suptitle("Pair plot of key numeric features by satisfaction group (4,000 sampled rows)", y=1.02)
savefig("15_pairplot"); plt.show()
""")
md("##### 1. Why did you pick the specific chart?")
md("The pair plot shows each feature's distribution per satisfaction group (diagonal) and every 2-D interaction, so I can check whether the groups separate linearly or only in combination.")
md("##### 2. What is/are the insight(s) found from the chart?")
md("""
* On the diagonals, the **detractor KDE is shifted right for response time and remark length**, the two most discriminative numeric features.
* In the off-diagonal scatter plots the classes **overlap heavily**. No single pair of features separates them with a straight line.
* So satisfaction comes from *interactions* between many features (a slow response on an expensive item with an angry remark), which is exactly what a multi-layer neural network with non-linear activations is designed to model.
""")

# =============================================================================
# 5. Hypothesis testing
# =============================================================================
md("## ***5. Hypothesis Testing***")
md("### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three questions, perform hypothesis testing to obtain final conclusion about the statements through your code and statistical testing.")
md("""
1. **Response time differs between detractors and other customers** (Chart 4).
2. **CSAT distribution depends on the support channel** (Chart 2).
3. **On-the-job-training agents have a higher detractor rate than agents with >90 days tenure** (Chart 6).

Significance level α = 0.05 for all tests.
""")
md("### Hypothetical Statement - 1")
md("#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.")
md("""
* **H₀:** The distribution of response time is the same for detractors (CSAT 1-2) and non-detractors (CSAT 3-5).
* **H₁:** Detractors experience longer response times than non-detractors (one-sided).
""")
md("#### 2. Perform an appropriate statistical test.")
code("""
# Perform Statistical Test to obtain P-Value
valid = eda[eda.response_time_invalid == 0]
det_rt, oth_rt = valid.loc[valid.detractor == 1, "response_min"], valid.loc[valid.detractor == 0, "response_min"]
u, p1 = stats.mannwhitneyu(det_rt, oth_rt, alternative="greater")
print(f"Median response - detractors: {det_rt.median():.0f} min | others: {oth_rt.median():.0f} min")
print(f"Mann-Whitney U = {u:,.0f},  p-value = {p1:.3e}")
print("Reject H0" if p1 < 0.05 else "Fail to reject H0")
""")
md("##### Which statistical test have you done to obtain P-Value?")
md("A one-sided **Mann-Whitney U test** (Wilcoxon rank-sum).")
md("##### Why did you choose the specific statistical test?")
md("Response time is extremely right-skewed and far from normal, so a t-test's normality assumption fails. Mann-Whitney is non-parametric: it compares ranks, so it is robust to the long tail and outliers, and it works on two independent groups of very different sizes.")
md("### Hypothetical Statement - 2")
md("#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.")
md("""
* **H₀:** CSAT score is independent of the support channel.
* **H₁:** CSAT score depends on the channel.
""")
md("#### 2. Perform an appropriate statistical test.")
code("""
# Perform Statistical Test to obtain P-Value
table = pd.crosstab(eda["channel_name"], eda["csat"])
chi2, p2, dof, expected = stats.chi2_contingency(table)
cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
print(table, "\\n")
print(f"Chi2 = {chi2:.1f}, dof = {dof}, p-value = {p2:.3e}, Cramer's V = {cramers_v:.3f}")
print("Reject H0" if p2 < 0.05 else "Fail to reject H0")
""")
md("##### Which statistical test have you done to obtain P-Value?")
md("A **Chi-square test of independence**, with Cramér's V as the effect size.")
md("##### Why did you choose the specific statistical test?")
md("Both variables are categorical (channel × CSAT level), and every expected cell count is well above 5, so the chi-square test is valid. With 85k rows almost any difference becomes 'significant', so I also report **Cramér's V** to show how *big* the association is. It is significant but small, which is consistent with channel being one of many weak signals the ANN has to combine.")
md("### Hypothetical Statement - 3")
md("#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.")
md("""
* **H₀:** The detractor rate of On-Job-Training agents equals that of agents with >90 days tenure.
* **H₁:** OJT agents have a higher detractor rate (one-sided).
""")
md("#### 2. Perform an appropriate statistical test.")
code("""
# Perform Statistical Test to obtain P-Value
from statsmodels.stats.proportion import proportions_ztest
ojt, senior = eda[eda.tenure_bucket == "On Job Training"], eda[eda.tenure_bucket == ">90"]
z, p3 = proportions_ztest([ojt.detractor.sum(), senior.detractor.sum()], [len(ojt), len(senior)], alternative="larger")
print(f"OJT detractor rate: {ojt.detractor.mean():.2%}  vs  >90 days: {senior.detractor.mean():.2%}")
print(f"z = {z:.2f},  p-value = {p3:.3e}")
print("Reject H0" if p3 < 0.05 else "Fail to reject H0")
""")
md("##### Which statistical test have you done to obtain P-Value?")
md("A one-sided **two-proportion z-test**.")
md("##### Why did you choose the specific statistical test?")
md("The outcome (detractor yes/no) is binary, and the two groups are large and independent (25k and 31k tickets), so the normal approximation to the binomial holds. The two-proportion z-test is the standard test for comparing two rates.")

# =============================================================================
# 6. Feature engineering & preprocessing
# =============================================================================
md("## ***6. Feature Engineering & Data Pre-processing***")
md("### 1. Handling Missing Values")
code("""
# Handling Missing Values & Missing Value Imputation
# (implemented inside engineer_features - shown here for transparency)
print("Remaining NaNs in the model feature frame:", int(feats.isna().sum().sum()))
print("\\nShare of 'Unknown' level per categorical:")
print((feats[CAT_COLS] == MISSING).mean().sort_values(ascending=False).round(3).head(6))
""")
md("#### What all missing value imputation techniques have you used and why did you use those techniques?")
md("""
* **Dropped the column**: `connected_handling_time` (99.7% missing). Imputing 99.7% of a column would be inventing data.
* **"Unknown" category + implicit indicator** for categoricals (`Customer_City`, `Product_category`). The missingness is *structural* (no catalogue order attached) and is itself predictive, so a separate level keeps that signal. Mode imputation would hide it.
* **Zero-fill + binary presence flag** for numerics (`item_price` → `has_item_price`, order date → `has_order_date`). Mean or median imputation would invent prices for 80% of rows. With a flag, the network learns separate behaviour for "no order".
* **Empty string** for missing remarks plus `has_remark`. An empty text maps to padding tokens in the text branch.
* After this the model frame has **zero NaNs** and no rows were dropped.
""")
md("### 2. Handling Outliers")
code("""
# Handling Outliers & Outlier treatments
raw_rt = (pd.to_datetime(clean_df.issue_responded, format=TS_FMT) - pd.to_datetime(clean_df.issue_reported_at, format=TS_FMT)).dt.total_seconds() / 60
price = pd.to_numeric(clean_df.item_price, errors="coerce")
fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
sns.boxplot(x=raw_rt, ax=ax[0], color="#c44e52"); ax[0].set_title("Raw response time (min)")
sns.boxplot(x=feats.response_time_log, ax=ax[1], color="#55a868"); ax[1].set_title("log1p(clipped response time)")
sns.boxplot(x=price, ax=ax[2], color="#c44e52"); ax[2].set_title("Raw item price")
sns.boxplot(x=feats.loc[feats.has_item_price == 1, "item_price_log"], ax=ax[3], color="#55a868"); ax[3].set_title("log1p(item price)")
plt.tight_layout(); savefig("16_outlier_treatment"); plt.show()
print(f"Response time: {(raw_rt < 0).sum():,} negative values flagged, {(raw_rt > 3 * 1440).sum():,} values capped at 3 days")
""")
md("##### What all outlier treatment techniques have you used and why did you use those techniques?")
md("""
* **Impossible values → flag + neutral value**: negative response times (3.6%) and orders dated after the complaint are data errors. I set them to 0, add a flag, and keep the row.
* **Capping (winsorising)**: response time above 3 days and order age above 365 days are capped. These are real but extreme values, and capping stops a few points from dominating the gradient.
* **log1p transform** for response time, price, order age and text length compresses the long right tails (box plots after the transform are compact). Neural networks train much better on roughly symmetric, unit-scaled inputs.
* I did **not** delete outlier rows. Long waits are the *most informative* rows for spotting detractors (Chart 4).
""")
md("### 3. Categorical Encoding")
code("""
# Encode your categorical columns
# Encoding happens INSIDE the network (StringLookup / Embedding layers in build_model below).
card = pd.DataFrame({"levels": feats[CAT_COLS].nunique(),
                     "encoding": ["one-hot (StringLookup)" if c in ONEHOT_COLS else "entity embedding" for c in CAT_COLS]})
card
""")
md("#### What all categorical encoding techniques have you used & why did you use those techniques?")
md("""
* **One-hot encoding** (Keras `StringLookup(output_mode="one_hot")`) for low-cardinality nominal fields: channel, category, product category, manager, tenure, shift, weekday, response bucket. They have few levels and no natural order, so one-hot is lossless and easy to interpret.
* **Entity embeddings** (`StringLookup` → `Embedding`) for high-cardinality fields: agent (1,371 levels), city (1,782), supervisor (40) and sub-category (57). One-hot would add ~3,000 sparse columns and overfit. An embedding learns a dense 4-24-dim vector per level, so similar agents or cities end up close together and strength is shared between them. This is the technique from the Kaggle Rossmann "Entity Embeddings of Categorical Variables" paper.
* **Rare-level handling**: levels seen fewer than 15 times in the *training split* go to an out-of-vocabulary bucket. This avoids memorising tiny agents and cities and gracefully handles new agents in production.
* Vocabularies are built on the **training split only**, to avoid leakage.
* Putting the encoders inside the Keras graph means the saved model takes raw strings, so there is no separate encoder pickle to keep in sync at deployment.
""")
md("### 4. Textual Data Preprocessing \n(It's mandatory for textual dataset i.e., NLP, Sentiment Analysis, Text Clustering etc.)")
md("The remarks column is the only text field. I walk through each standard step below and say clearly which ones go into the model text and why.")
code("""
# text preprocessing demo on remarks
import nltk
for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)
remarks = clean_df["customer_remarks"].dropna().astype(str).reset_index(drop=True)
demo = remarks.sample(6, random_state=7).tolist()
demo
""")
md("#### 1. Expand Contraction")
code("""
# Expand Contraction
step1 = [expand_contractions(t.lower().replace("\\u2019", "'")) for t in demo]
step1
""")
md("#### 2. Lower Casing")
code("# Lower Casing\nstep2 = [t.lower() for t in step1]\nstep2")
md("#### 3. Removing Punctuations")
code("""
# Remove Punctuations
import string
step3 = [t.translate(str.maketrans(string.punctuation, " " * len(string.punctuation))) for t in step2]
step3
""")
md("#### 4. Removing URLs & Removing words and digits contain digits.")
code("""
# Remove URLs & Remove words and digits contain digits
step4 = [re.sub(r"\\w*\\d\\w*", " ", re.sub(r"http\\S+|www\\.\\S+", " ", t)) for t in step3]
step4
""")
md("#### 5. Removing Stopwords & Removing White spaces")
code("""
# Remove Stopwords
from nltk.corpus import stopwords
NEGATIONS = {"not", "no", "nor", "never", "don", "didn", "doesn", "isn", "wasn", "won", "cannot"}
stop_words = set(stopwords.words("english")) - NEGATIONS     # keep negations - they carry sentiment
step5 = [" ".join(w for w in t.split() if w not in stop_words) for t in step4]
step5
""")
code("""
# Remove White spaces
step5 = [re.sub(r"\\s+", " ", t).strip() for t in step5]
step5
""")
md("#### 6. Rephrase Text")
code("""
# Rephrase Text - normalise frequent chat-style spellings seen in the remarks
REPHRASE = {"plz": "please", "pls": "please", "thnx": "thanks", "thx": "thanks", "gud": "good", "slove": "solve", "u": "you"}
step6 = [" ".join(REPHRASE.get(w, w) for w in t.split()) for t in step5]
step6
""")
md("#### 7. Tokenization")
code("""
# Tokenization
from nltk.tokenize import word_tokenize
tokens = [word_tokenize(t) for t in step6]
tokens
""")
md("#### 8. Text Normalization")
code("""
# Normalizing Text (i.e., Stemming, Lemmatization etc.)
from nltk.stem import WordNetLemmatizer, PorterStemmer
lem, stem = WordNetLemmatizer(), PorterStemmer()
print("Lemmatized:", [[lem.lemmatize(w, pos="v") for w in t] for t in tokens])
print("Stemmed   :", [[stem.stem(w) for w in t] for t in tokens])
""")
md("##### Which text normalization technique have you used and why?")
md("""
I compared **Porter stemming** and **WordNet lemmatisation**. Lemmatisation returns real words ("resolved" → "resolve") while stemming produces non-words ("servic"), so lemmatisation is the one I would use for classical bag-of-words models.

For the **final neural model I deliberately skip both, and also skip stop-word removal**:
* the network learns a trainable word embedding, so variants like *resolve/resolved* end up with similar vectors on their own;
* remarks are very short (median ~3 words), and removing stop-words would delete *not / no*, which flip the meaning ("not resolved"). Chart 13 shows *not* is the top detractor word.

So the production text cleaner (`clean_text`) does: lower-case → expand contractions → remove URLs, digits and punctuation → collapse whitespace.
""")
md("#### 9. Part of speech tagging")
code("""
# POS Taging
pos = [nltk.pos_tag(t) for t in tokens if t]
pos[:4]
""")
md("#### 10. Text Vectorization")
code("""
# Vectorizing Text
# Final approach: Keras TextVectorization (integer token ids, vocab from TRAIN split only)
#                 -> trainable Embedding inside the network (built in section 7).
sample_vocab = build_text_vocab(feats.loc[feats.has_remark == 1, TEXT_COL])
print("Vocabulary size (min count 3):", len(sample_vocab))
print("Most frequent tokens:", sample_vocab[:25])
lens = feats.loc[feats.has_remark == 1, TEXT_COL].str.split().str.len()
print(f"Remark length - median {lens.median():.0f}, 95th pct {lens.quantile(.95):.0f}, 99th pct {lens.quantile(.99):.0f} words")
""")
md("##### Which text vectorization technique have you used and why?")
md("""
**Keras `TextVectorization` → trainable `Embedding` (32-dim) → average pooling + 1-D convolution (trigrams) + max pooling.**
* Unlike TF-IDF, the embedding is learned *for the CSAT task*, so "worst" and "pathetic" end up close together.
* The 1-D convolution with kernel 3 picks up short phrases such as "not picked up" or "no one called", and max pooling keeps the strongest phrase signal.
* The sequence length is set to 30 tokens, which covers ~95% of remarks in full (median 3 words, 95th percentile 29). The vocabulary is capped at 4,000 tokens with min count 3, so typos and one-off words go to the OOV token.
* Everything sits inside the Keras model, so the deployed model accepts raw cleaned strings.
""")
md("### 4. Feature Manipulation & Selection")
md("#### 1. Feature Manipulation")
code("""
# Manipulate Features to minimize feature correlation and create new features
# All engineered features (created in engineer_features):
groups = {
    "Response / time": ["response_time_log", "response_time_invalid", "response_bucket", "report_hour_sin", "report_hour_cos", "report_dow", "is_weekend", "survey_lag_days"],
    "Order / product": ["order_to_report_days_log", "has_order_date", "item_price_log", "has_item_price", "has_order_id", "product_category", "customer_city"],
    "Issue": ["channel_name", "category", "sub_category"],
    "Agent hierarchy": ["agent_name", "supervisor", "manager", "tenure_bucket", "agent_shift"],
    "Customer remark": ["remarks_clean", "has_remark", "remark_char_len_log", "remark_word_count_log", "remark_qmark_count"],
}
for g, cols in groups.items():
    print(f"{g:<17} ({len(cols)}): {cols}")

# check highly correlated numeric pairs
c = feats[NUM_COLS].corr().abs().where(lambda m: np.triu(np.ones(m.shape, bool), 1)).stack().sort_values(ascending=False)
print("\\nMost correlated numeric pairs:\\n", c.head(5).round(3))
""")
md("""
I kept the highly correlated pairs (remark char vs word length, has_item_price vs has_order_date) on purpose. A neural network with L2 regularisation and dropout is not destabilised by collinearity the way linear coefficients are. Batch-normalised dense layers learn a combined representation, and the redundancy is cheap (one column each).
""")
md("#### 2. Feature Selection")
code("""
# Select your features wisely to avoid overfitting
# Mutual information captures non-linear dependence for both numeric and (label-encoded) categorical features.
mi_frame = feats[CAT_COLS + NUM_COLS].copy()
for col in CAT_COLS:
    mi_frame[col] = mi_frame[col].astype("category").cat.codes
mi_frame["remark_token_signal"] = feats[TEXT_COL].str.contains(r"\\bnot\\b|\\bno\\b|worst|bad|poor").astype(int)
sample = mi_frame.sample(30000, random_state=SEED)
mi = mutual_info_classif(sample, y[sample.index], discrete_features=[c in CAT_COLS or c.startswith(("has_", "is_", "response_time_invalid", "remark_token")) for c in sample.columns], random_state=SEED)
mi = pd.Series(mi, index=sample.columns).sort_values()
plt.figure(figsize=(9, 8)); mi.plot.barh(color=["#4c72b0" if v > 0.002 else "#bbbbbb" for v in mi])
plt.title("Mutual information with CSAT (30k sample)"); plt.xlabel("MI (nats)")
savefig("17_mutual_information"); plt.show()

DROPPED = ["unique_id", "order_id", "connected_handling_time", "order_date_time", "issue_reported_at", "issue_responded", "survey_response_date"]
print("Dropped raw columns:", DROPPED)
""")
md("##### What all feature selection methods have you used  and why?")
md("""
1. **Domain and quality filtering**: removed identifiers (`unique_id`, `order_id`), the 99.7%-empty `connected_handling_time`, and the raw timestamps, which carry no meaning as strings and are replaced by derived features.
2. **Mutual information (filter method)** for a model-agnostic, *non-linear* relevance score per feature. Unlike Pearson correlation it works for categorical features too.
3. **Embedded regularisation**: L2 weight decay, embedding regularisation, dropout and the rare-level OOV bucket stop the network from relying on noisy features.
4. **Ablation / permutation importance after training (section 7)**: I measure how much test performance drops when each feature *group* is shuffled. This is the most reliable check, because it uses the actual model.

I keep the low-MI features (e.g. weekday) because they are cheap, regularised, and can matter in interaction with others. The ablation in section 7 confirms that they do not hurt.
""")
md("##### Which all features you found important and why?")
md("""
* **Customer remark text and its indicators**: an unhappy customer usually *says* so. This is the strongest single signal.
* **Agent identity, sub-category and customer city**: high-cardinality fields with real differences between levels (Charts 11-12). Their high MI is partly an artefact of having many levels. The permutation test in section 7 shows sub-category carries real signal, while agent and city add little once the other features are known.
* **Response time** (log value and bucket): the clearest operational driver (Chart 4).
* **Order/product block** (price, product category, presence flags): high-value Mobile/Appliance orders are riskier (Charts 8-9).
* **Calendar features** carry little signal on their own.
""")
md("### 5. Data Transformation")
md("#### Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?")
md("""
Yes:
* **log1p** on response time, item price, order age and text lengths. These are heavily right-skewed (Chart 9, outlier box plots), and gradient descent converges faster and more stably on roughly symmetric inputs.
* **Cyclical sin/cos** on hour of day, so 23:00 and 00:00 are neighbours.
* **Target shift**: CSAT 1-5 → labels 0-4 for `sparse_categorical_crossentropy`.
""")
code("""
# Transform Your data
skew_before = pd.Series({"response_min": eda.response_min.skew(), "item_price": np.expm1(feats.loc[feats.has_item_price == 1, "item_price_log"]).skew()})
skew_after = pd.Series({"response_min": feats.response_time_log.skew(), "item_price": feats.loc[feats.has_item_price == 1, "item_price_log"].skew()})
pd.DataFrame({"skew before": skew_before, "skew after log1p": skew_after}).round(2)
""")
md("### 6. Data Scaling")
code("""
# Scaling your data
# A Keras Normalization layer (z-score) is placed inside the model; its mean/variance are
# computed on the TRAIN split only (see build_model / num_stats below).
feats[NUM_COLS].describe().T[["mean", "std", "min", "max"]].round(3)
""")
md("##### Which method have you used to scale you data and why?")
md("**Standardisation (z-score)** with a Keras `Normalization` layer fitted on the training split. Neural networks need inputs on a similar scale so that no feature dominates the initial gradients and Adam's learning rate suits all weights. Because the layer lives in the model graph, the saved model scales incoming data by itself at inference time, so training and serving cannot drift apart. One-hot outputs and embeddings are already on a comparable scale, and BatchNormalization after each dense layer keeps the hidden activations well-scaled too.")
md("### 7. Dimesionality Reduction")
md("##### Do you think that dimensionality reduction is needed? Explain Why?")
md("""
Classical dimensionality reduction (PCA) is **not needed**:
* there are only 15 dense numeric features;
* the high-dimensional part (~3,000 agent/city levels, a 4,000-word vocabulary) is reduced *inside* the network with **learned embeddings**, which is a supervised dimensionality reduction tuned for CSAT. PCA on one-hot columns would ignore the target and lose interpretability.
""")
code("""
# DImensionality Reduction (If needed)
# Not applied separately - entity/word embeddings compress the sparse inputs inside the network.
onehot_width = sum(feats[c].nunique() for c in CAT_COLS)
print(f"One-hot width if everything were one-hot: {onehot_width:,} columns -> handled with embeddings instead")
""")
md("##### Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)")
md("**Entity embeddings and word embeddings** inside the ANN (e.g. 1,371 agents → 24-dim vectors). They are trained end-to-end with the CSAT objective, so the compressed space keeps exactly the information that predicts satisfaction.")
md("### 8. Data Splitting")
code("""
# Split your data to train and test. Choose Splitting ratio wisely.
idx = np.arange(len(y))
train_idx, test_idx = train_test_split(idx, test_size=0.15, stratify=y, random_state=SEED)
train_idx, val_idx = train_test_split(train_idx, test_size=0.15 / 0.85, stratify=y[train_idx], random_state=SEED)

f_tr = feats.iloc[train_idx]
X_all = to_model_inputs(feats)
def take(X, rows):
    return {k: v[rows] for k, v in X.items()}
X_tr, X_va, X_te = take(X_all, train_idx), take(X_all, val_idx), take(X_all, test_idx)
y_tr, y_va, y_te = y[train_idx], y[val_idx], y[test_idx]

split = pd.DataFrame({s: pd.Series(lbl + 1).value_counts(normalize=True).sort_index() for s, lbl in [("train", y_tr), ("val", y_va), ("test", y_te)]})
print(f"train {len(y_tr):,} | val {len(y_va):,} | test {len(y_te):,}")
split.round(4)
""")
md("##### What data splitting ratio have you used and why? ")
md("""
**70% train / 15% validation / 15% test, stratified on CSAT.**
* With 86k rows, 15% (~12.9k rows) still gives ~260 examples of the rarest class (CSAT 2) in each of validation and test, enough for stable per-class metrics.
* The **validation** set drives early stopping, learning-rate scheduling, hyper-parameter search and threshold choice. The **test** set is touched only once, for the final comparison, so its numbers are unbiased.
* **Stratification** keeps the class proportions identical in all three splits (table above), which matters a lot with a 69%-majority target.
* On top of this split I run **5-fold stratified cross-validation** for the final architecture to measure variance.
""")
md("### 9. Handling Imbalanced Dataset")
md("##### Do you think the dataset is imbalanced? Explain Why.")
md("Yes, severely. CSAT 5 is 69.4% of the data while CSAT 2 is only 1.5% (a 46:1 ratio). Without correction the network learns to predict 5 almost always: 69% accuracy, but it never finds the detractors the business cares about.")
code("""
# Handling Imbalanced Dataset (If needed)
# class_weights() is defined in the model utilities cell (section 3) - compare weight strengths:
for pw in (0.0, 0.5, 1.0):
    print(f"power={pw}:", {k + 1: round(v, 2) for k, v in class_weights(y_tr, pw).items()})
""")
md("##### What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)")
md("""
**Cost-sensitive learning with softened inverse-frequency class weights** (weight ∝ (1/frequency)^0.5, normalised so the mean weight is 1), passed as per-sample weights in the tf.data pipeline.
* **Why not SMOTE/oversampling?** Synthetic interpolation of one-hot agents, cities and *text* produces unrealistic records. Weighting the loss gives the same effect without inventing data.
* **Why power 0.5 instead of full balancing?** In section 7 I compare power 0 / 0.5 / 1. Full balancing (power 1) makes the network over-predict the rare classes and accuracy collapses to ~42%. Power 0.5 gives the best QWK and macro-F1 while keeping accuracy. Power 0 has a marginally higher AUC but leans even more on the majority class.
* Because the softmax outputs probabilities, I can further **tune the decision threshold** for the "at-risk" flag on validation data. That handles the imbalance at decision time without retraining.
""")

# =============================================================================
# 7. Model implementation
# =============================================================================
md("## ***7. ML Model Implementation***")
md("""
Common set-up for all three ANNs:
* inputs are built on the **training split only** (category vocabularies, text vocabulary, normalisation mean/variance);
* **tf.data** pipeline: batches of 512, shuffling, prefetching;
* **Adam** optimiser, **EarlyStopping** (patience 5, restores the best weights) and **ReduceLROnPlateau** (halves the LR after 2 stale epochs);
* metrics come from one `evaluate_probs` function, so every model is scored the same way.
""")
code("""
vocabs = build_vocabs(f_tr, min_count=15)
text_vocab = build_text_vocab(f_tr[TEXT_COL])
num_mean, num_var = f_tr[NUM_COLS].mean().values, f_tr[NUM_COLS].var().values
CW = class_weights(y_tr, 0.5)
w_tr = sample_weights(y_tr, CW)

RESULTS, HISTORIES = {}, {}
NAMES = {"m0": "Majority baseline", "lr": "Logistic Regression", "m1": "M1 Baseline MLP", "m1t": "M1 Baseline MLP (tuned)",
         "m2": "M2 Embedding ANN", "m2t": "M2 Embedding ANN (tuned)", "m3": "M3 DeepCSAT", "m3t": "M3 DeepCSAT (tuned)", "ens": "M3 5-fold ensemble"}

def fit_model(model, epochs=40, batch_size=512, patience=5, verbose=0, weights=w_tr):
    \"\"\"Train on the train split with early stopping on validation loss; returns history and wall time.\"\"\"
    xtr, xva = subset_inputs(X_tr, model), subset_inputs(X_va, model)
    t0 = time.time()
    hist = model.fit(make_dataset(xtr, y_tr, weights, batch_size=batch_size, shuffle=True),
                     validation_data=make_dataset(xva, y_va, batch_size=2048),
                     epochs=epochs, callbacks=callbacks(patience), verbose=verbose)
    return hist, time.time() - t0

def score(key, model=None, proba=None, X=X_te, y_true=y_te, store=True):
    proba = predict_proba(model, X) if proba is None else proba
    res = evaluate_probs(y_true, proba)
    if store:
        RESULTS[key] = res
    return res, proba

def show(res):
    return pd.DataFrame([res]).round(4)

def plot_history(hist, title):
    h = pd.DataFrame(hist.history)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    h[["loss", "val_loss"]].plot(ax=ax[0], title=f"{title} - loss"); h[["accuracy", "val_accuracy"]].plot(ax=ax[1], title=f"{title} - accuracy")
    for a in ax: a.set_xlabel("epoch")
    plt.tight_layout(); plt.show()

def plot_scores(keys, title):
    df = pd.DataFrame({NAMES[k]: RESULTS[k] for k in keys}).T[["accuracy", "macro_f1", "qwk", "dissat_auc"]]
    ax = df.plot(kind="bar", figsize=(10, 4), rot=0, ylim=(0, 1), color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
    ax.set_title(title); ax.legend(loc="upper left", bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()
""")
md("""
#### Reference points (non-ANN)
Before building ANNs I score two simple references, so I know what "good" looks like:
* **Majority baseline**: always predicts the training class distribution, i.e. no information.
* **Multinomial Logistic Regression** on one-hot + scaled numeric features, a strong linear benchmark.
""")
code("""
# majority / prior baseline
prior = np.bincount(y_tr, minlength=5) / len(y_tr)
score("m0", proba=np.tile(prior, (len(y_te), 1)))

# logistic regression reference
lr_pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=15), CAT_COLS),
    ("num", StandardScaler(), NUM_COLS)])
lr_x_tr = lr_pre.fit_transform(f_tr[CAT_COLS + NUM_COLS])
lr = LogisticRegression(max_iter=400, C=0.5)
t0 = time.time(); lr.fit(lr_x_tr, y_tr, sample_weight=w_tr)
score("lr", proba=lr.predict_proba(lr_pre.transform(feats.iloc[test_idx][CAT_COLS + NUM_COLS])))
print(f"LogReg trained in {time.time() - t0:.0f}s")
pd.DataFrame({NAMES[k]: RESULTS[k] for k in ["m0", "lr"]}).T.round(4)
""")

# ---------------- Model 1
md("### ML Model - 1 : Baseline MLP (one-hot + numeric, no text)")
code("""
# ML Model - 1 Implementation
keras.utils.set_random_seed(SEED)
m1 = build_model(vocabs, num_mean, num_var, text_vocab=None, embed_highcard=False,
                 hidden_units=(256, 128, 64), dropout=0.3, name="m1_baseline_mlp")
print(f"Model 1 trainable params: {m1.count_params():,}")

# Fit the Algorithm
hist1, t1 = fit_model(m1)
HISTORIES["m1"] = hist1
print(f"trained {len(hist1.history['loss'])} epochs in {t1:.0f}s")

# Predict on the model
res1, proba1 = score("m1", m1)
show(res1)
""")
md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
md("""
**Model 1 is a classic multilayer perceptron.** Every categorical, including the 1,371 agents and 1,782 cities (rare levels → OOV), is **one-hot encoded**, concatenated with the 15 z-scored numeric features, and passed through three **Dense → BatchNorm → ReLU → Dropout(0.3)** blocks (256 → 128 → 64 units), ending in a **5-unit softmax**.
* **ReLU** is a cheap non-linearity that does not saturate, so gradients stay healthy.
* **BatchNorm** stabilises and speeds up training. **Dropout** and **L2** fight overfitting on the wide one-hot input.
* **Softmax + sparse categorical cross-entropy** outputs a full probability distribution over the five scores, from which I derive the predicted class, the expected score and the detractor risk.

The model has **no access to the remark text**, so it shows how far the structured, operational data alone can go.
""")
code("""
# Visualizing evaluation Metric Score chart
plot_history(hist1, "Model 1")
plot_scores(["m0", "lr", "m1"], "Model 1 vs references (test set)")
""")
md("#### 2. Cross- Validation & Hyperparameter Tuning")
code("""
# ML Model - 1 Implementation with hyperparameter optimization techniques (i.e., GridSearch CV, RandomSearch CV, Bayesian Optimization etc.)
# Grid search over learning rate x dropout, scored on the VALIDATION set (test stays untouched)
grid = []
for lr_ in (1e-3, 3e-4):
    for dr in (0.2, 0.4):
        keras.utils.set_random_seed(SEED)
        m = build_model(vocabs, num_mean, num_var, embed_highcard=False, dropout=dr, learning_rate=lr_, name="m1_grid")
        h, t = fit_model(m)
        r = evaluate_probs(y_va, predict_proba(m, X_va))
        grid.append({"learning_rate": lr_, "dropout": dr, "epochs": len(h.history["loss"]), "val_loss": min(h.history["val_loss"]), **r, "_model": m, "_hist": h})
grid_df = pd.DataFrame(grid)
display(grid_df.drop(columns=["_model", "_hist"]).round(4))

# Fit the Algorithm - keep the grid point with the lowest validation loss
best1 = grid_df.loc[grid_df.val_loss.idxmin()]
m1t, HISTORIES["m1t"] = best1["_model"], best1["_hist"]
print("Best Model-1 params:", {"learning_rate": best1.learning_rate, "dropout": best1.dropout})

# Predict on the model
res1t, proba1t = score("m1t", m1t)
show(res1t)
""")
md("##### Which hyperparameter optimization technique have you used and why?")
md("**Grid search** over learning rate {1e-3, 3e-4} × dropout {0.2, 0.4}, scored on the validation set by **validation log-loss**. Model 1 only needs these two knobs checked, and a 4-point grid is cheap and exhaustive. Log-loss is the selection criterion because the risk scores built on the probabilities need to be well calibrated, not just correctly ranked.")
md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.")
code("plot_scores([\"m1\", \"m1t\"], \"Model 1: default vs tuned (test set)\")")
md("""
Tuning did **not** improve Model 1 (QWK {{models.m1.qwk|.3f}} → {{models.m1t.qwk|.3f}}, detractor AUC {{models.m1.dissat_auc|.3f}} → {{models.m1t.dissat_auc|.3f}}, changes within noise). The grid picked the lowest validation loss, which favours calibration over ranking. The baseline MLP is limited by its **inputs**, not its hyper-parameters. It cannot read the remark and it handles agents/cities as sparse one-hots. Both limits are what Models 2 and 3 address.
""")

# ---------------- Model 2
md("### ML Model - 2 : Entity-Embedding ANN (no text)")
code("""
# ML Model - 2 Implementation
keras.utils.set_random_seed(SEED)
m2 = build_model(vocabs, num_mean, num_var, text_vocab=None, embed_highcard=True, name="m2_embedding_ann")
print(f"Model 2 trainable params: {m2.count_params():,}  (vs {m1.count_params():,} for Model 1)")
print({l.name: l.output_dim for l in m2.layers if isinstance(l, layers.Embedding)})

# Fit the Algorithm
hist2, t2 = fit_model(m2); HISTORIES["m2"] = hist2
print(f"trained {len(hist2.history['loss'])} epochs in {t2:.0f}s")

# Predict on the model
res2, proba2 = score("m2", m2)
show(res2)
""")
md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
md("""
**Model 2 replaces the sparse one-hot encoding of the four high-cardinality fields with learned entity embeddings.** Agent (24-dim), city, supervisor and sub-category each go through a `StringLookup` → `Embedding` (with L2 regularisation) → `Flatten` path. The low-cardinality fields stay one-hot. The dense trunk is the same as in Model 1, so the comparison isolates the effect of the embeddings.

Why it helps: an embedding gives each agent or city a small dense vector learned from CSAT outcomes, so the network can learn "agents like this one" instead of 1,371 independent switches. It also needs **far fewer parameters**, which reduces overfitting and makes training faster.
""")
code("""
# Visualizing evaluation Metric Score chart
plot_history(hist2, "Model 2")
plot_scores(["m1t", "m2"], "Model 2 vs tuned Model 1 (test set)")
""")
md("#### 2. Cross- Validation & Hyperparameter Tuning")
code("""
# ML Model - 2 Implementation with hyperparameter optimization techniques (i.e., GridSearch CV, RandomSearch CV, Bayesian Optimization etc.)
ARCHS = {"256-128-64": (256, 128, 64), "512-256-128": (512, 256, 128), "256-128": (256, 128), "128-64": (128, 64)}

def hp_common(hp):
    return dict(hidden_units=ARCHS[hp.Choice("arch", list(ARCHS))],
                dropout=hp.Float("dropout", 0.1, 0.5, step=0.1),
                l2=hp.Choice("l2", [1e-6, 1e-5, 1e-4]),
                learning_rate=hp.Choice("learning_rate", [1e-3, 5e-4, 2e-3]),
                emb_scale=hp.Choice("emb_scale", [0.5, 1.0, 1.5]))

def hypermodel_m2(hp):
    return build_model(vocabs, num_mean, num_var, text_vocab=None, embed_highcard=True, name="m2_tuned", **hp_common(hp))

def run_tuner(hypermodel, name, trials):
    tuner = kt.RandomSearch(hypermodel, objective="val_loss", max_trials=trials, seed=SEED,
                            directory=str(ROOT / "tuner"), project_name=name, overwrite=True)
    probe = hypermodel(kt.HyperParameters())
    xtr, xva = subset_inputs(X_tr, probe), subset_inputs(X_va, probe)
    t0 = time.time()
    tuner.search(make_dataset(xtr, y_tr, w_tr, shuffle=True), validation_data=make_dataset(xva, y_va, batch_size=2048),
                 epochs=30, callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=0)
    print(f"{name}: {trials} trials in {time.time() - t0:.0f}s")
    rows = [{**t.hyperparameters.values, "val_loss": t.score} for t in tuner.oracle.get_best_trials(trials)]
    return tuner, pd.DataFrame(rows)

tuner2, trials2 = run_tuner(hypermodel_m2, "m2_random_search", trials=8)
display(trials2.round(4))

# Fit the Algorithm - retrain the best configuration with the full training schedule
best_hp2 = tuner2.get_best_hyperparameters(1)[0]
keras.utils.set_random_seed(SEED)
m2t = hypermodel_m2(best_hp2)
hist2t, _ = fit_model(m2t); HISTORIES["m2t"] = hist2t

# Predict on the model
res2t, proba2t = score("m2t", m2t)
print("Best Model-2 hyper-parameters:", best_hp2.values)
show(res2t)
""")
md("##### Which hyperparameter optimization technique have you used and why?")
md("""
**Random search with KerasTuner** (8 trials, objective = validation log-loss, early stopping inside each trial) over:
* architecture (depth × width): 128-64 … 512-256-128
* dropout 0.1-0.5, L2 1e-6 … 1e-4
* learning rate 5e-4 … 2e-3
* embedding size multiplier 0.5× / 1× / 1.5×

The space is 5-dimensional and mixes discrete and continuous values, so a full grid would need hundreds of runs. Random search covers the important dimensions far more efficiently than a grid (Bergstra & Bengio, 2012), and KerasTuner retrains real Keras models, so dropout, BatchNorm and callbacks behave exactly as in final training.
""")
md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.")
code("plot_scores([\"m1t\", \"m2\", \"m2t\"], \"Model 2: default vs tuned (test set)\")")
md("""
* Entity embeddings reach the same quality as the one-hot MLP (QWK {{models.m2.qwk|.3f}} vs {{models.m1t.qwk|.3f}}, AUC {{models.m2.dissat_auc|.3f}} vs {{models.m1t.dissat_auc|.3f}}) with **4× fewer parameters** (111k vs 468k), so the representation is far more compact.
* After tuning: QWK {{models.m2t.qwk|.3f}}, detractor AUC {{models.m2t.dissat_auc|.3f}}, accuracy {{models.m2t.accuracy|.3f}}.
* Even after tuning, the **structured features alone hit a ceiling around QWK ≈ 0.3**. The next big jump has to come from new information, the customer's words.
""")
md("#### 3. Explain each evaluation metric's indication towards business and the business impact pf the ML model used.")
md("""
| Metric | What it tells the business |
|---|---|
| **Accuracy** | Share of tickets whose exact score is predicted. Easy to communicate but inflated by the 69% majority, so never used alone. |
| **Macro-F1** | Average F1 over the five scores, which treats rare scores 2-3 as equal to 5. Shows whether the model can tell *degrees* of satisfaction apart. |
| **QWK (Quadratic Weighted Kappa)** | Agreement between predicted and true scores *beyond chance*, penalising big misses (predicting 5 for a 1) far more than near-misses (4 vs 5). The best single metric for an ordinal survey score. |
| **MAE of expected score** | Average distance in CSAT points between the predicted expected score and the truth. Useful for forecasting team or agent CSAT averages. |
| **Detractor ROC-AUC** | Probability that a random unhappy customer gets a higher risk score than a random happy one. This is the metric behind the **real-time alerting** use case: it decides how many unhappy customers support can reach for a given call-back capacity. |
""")

# ---------------- Model 3
md("### ML Model - 3 : DeepCSAT - multi-input ANN with entity embeddings + text branch")
code("""
# ML Model - 3 Implementation
keras.utils.set_random_seed(SEED)
m3 = build_model(vocabs, num_mean, num_var, text_vocab=text_vocab, embed_highcard=True, name="m3_deepcsat")
print(f"Model 3 trainable params: {m3.count_params():,}")

# Fit the Algorithm
hist3, t3 = fit_model(m3); HISTORIES["m3"] = hist3
print(f"trained {len(hist3.history['loss'])} epochs in {t3:.0f}s")

# Predict on the model
res3, proba3 = score("m3", m3)
show(res3)
""")
code("""
# compact architecture summary (layers that matter)
rows = [(l.name, type(l).__name__, l.count_params()) for l in m3.layers if l.count_params() > 0 or isinstance(l, (layers.Concatenate,))]
pd.DataFrame(rows, columns=["layer", "type", "params"])
""")
md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
md("""
**DeepCSAT is a multi-input ("wide & deep") network with three kinds of input branch:**
```
categorical (8 low-card)  --StringLookup one-hot------------------------------\\
categorical (4 high-card) --StringLookup -> Embedding (L2) -> Flatten----------+--> Concatenate
numeric (15)              --Normalization (train mean/var)---------------------+        |
remark text               --TextVectorization -> Embedding(32)                 |   Dense-BN-ReLU-Dropout x3
                               |-> GlobalAveragePooling          \\             |        |
                               |-> Conv1D(k=3) -> GlobalMaxPool --+-> Dense(32)/   Softmax(5) -> P(CSAT=1..5)
```
* The **text branch** learns word embeddings for the CSAT task. **Average pooling** captures overall tone ("very good service"), and the **Conv1D with kernel 3 + max pooling** detects key phrases such as "not picked up" anywhere in the remark.
* An empty remark (2/3 of tickets) becomes all-padding, which the network learns to read as "no text". The `has_remark` flag gives it an explicit hint.
* The trunk combines what the customer said with *how* the ticket was handled (speed, agent, category, order value), which lets the model learn interactions such as "neutral remark + 1-day delay → risk".
""")
code("""
# Visualizing evaluation Metric Score chart
plot_history(hist3, "Model 3")
plot_scores(["lr", "m2t", "m3"], "Model 3 vs previous best (test set)")
""")
md("#### 2. Cross- Validation & Hyperparameter Tuning")
md("""
Three steps:
1. **Imbalance strategy experiment**: class-weight power 0 / 0.5 / 1 on the validation set.
2. **Batch-size efficiency experiment**: time per epoch against validation loss.
3. **KerasTuner random search** over the trunk *and* the text branch, then **5-fold stratified CV** of the winning configuration.
""")
code("""
# (a) class-weight strength - validation set
cw_rows = []
for pw in (0.0, 0.5, 1.0):
    keras.utils.set_random_seed(SEED)
    m = build_model(vocabs, num_mean, num_var, text_vocab=text_vocab, name="m3_cw")
    h, t = fit_model(m, weights=sample_weights(y_tr, class_weights(y_tr, pw)))
    cw_rows.append({"class_weight_power": pw, **evaluate_probs(y_va, predict_proba(m, X_va))})
cw_df = pd.DataFrame(cw_rows).set_index("class_weight_power")
cw_df.round(4)
""")
code("""
# (b) batch-size vs speed / quality - validation set
bs_rows = []
for bs in (128, 512, 2048):
    keras.utils.set_random_seed(SEED)
    m = build_model(vocabs, num_mean, num_var, text_vocab=text_vocab, name="m3_bs")
    h, t = fit_model(m, batch_size=bs)
    n_ep = len(h.history["loss"])
    bs_rows.append({"batch_size": bs, "epochs": n_ep, "sec_per_epoch": t / n_ep, "total_sec": t, "best_val_loss": min(h.history["val_loss"]),
                    "val_qwk": evaluate_probs(y_va, predict_proba(m, X_va))["qwk"]})
bs_df = pd.DataFrame(bs_rows).set_index("batch_size")
bs_df.round(4)
""")
code("""
# ML Model - 3 Implementation with hyperparameter optimization techniques (i.e., GridSearch CV, RandomSearch CV, Bayesian Optimization etc.)
def hypermodel_m3(hp):
    return build_model(vocabs, num_mean, num_var, text_vocab=text_vocab, embed_highcard=True,
                       text_embed_dim=hp.Choice("text_embed_dim", [16, 32, 64]),
                       text_seq_len=hp.Choice("text_seq_len", [20, 30, 40]),
                       name="m3_tuned", **hp_common(hp))

tuner3, trials3 = run_tuner(hypermodel_m3, "m3_random_search", trials=10)
display(trials3.round(4))

# Fit the Algorithm
best_hp3 = tuner3.get_best_hyperparameters(1)[0]
keras.utils.set_random_seed(SEED)
m3t = hypermodel_m3(best_hp3)
hist3t, t3t = fit_model(m3t); HISTORIES["m3t"] = hist3t
print("Best DeepCSAT hyper-parameters:", best_hp3.values, f"| retrained in {t3t:.0f}s")

# Predict on the model
res3t, proba3t = score("m3t", m3t)
show(res3t)
""")
code("""
# 5-fold stratified cross-validation of the tuned DeepCSAT on train+val (vocab/scaler re-fit per fold -> no leakage)
dev_idx = np.concatenate([train_idx, val_idx])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows, fold_test_probs = [], []
t0 = time.time()
for fold, (a, b) in enumerate(skf.split(dev_idx, y[dev_idx]), 1):
    tr_i, va_i = dev_idx[a], dev_idx[b]
    f_fold = feats.iloc[tr_i]
    voc_f, txt_f = build_vocabs(f_fold), build_text_vocab(f_fold[TEXT_COL])
    mu_f, var_f = f_fold[NUM_COLS].mean().values, f_fold[NUM_COLS].var().values
    keras.utils.set_random_seed(SEED + fold)
    hpv = best_hp3.values
    mf = build_model(voc_f, mu_f, var_f, text_vocab=txt_f, hidden_units=ARCHS[hpv["arch"]], dropout=hpv["dropout"], l2=hpv["l2"],
                     learning_rate=hpv["learning_rate"], emb_scale=hpv["emb_scale"], text_embed_dim=hpv["text_embed_dim"],
                     text_seq_len=hpv["text_seq_len"], name=f"cv_fold{fold}")
    xa, xb = subset_inputs(take(X_all, tr_i), mf), subset_inputs(take(X_all, va_i), mf)
    mf.fit(make_dataset(xa, y[tr_i], sample_weights(y[tr_i], class_weights(y[tr_i], 0.5)), shuffle=True),
           validation_data=make_dataset(xb, y[va_i], batch_size=2048), epochs=40, callbacks=callbacks(5), verbose=0)
    cv_rows.append({"fold": fold, **evaluate_probs(y[va_i], predict_proba(mf, xb))})
    fold_test_probs.append(predict_proba(mf, X_te))
cv_df = pd.DataFrame(cv_rows).set_index("fold")
print(f"5-fold CV finished in {time.time() - t0:.0f}s")
cv_summary = cv_df.agg(["mean", "std"])
display(pd.concat([cv_df, cv_summary]).round(4))

# bonus: averaging the 5 fold models = a cheap deep ensemble, evaluated on the untouched test set
res_ens, proba_ens = score("ens", proba=np.mean(fold_test_probs, axis=0))
show(res_ens)
""")
md("##### Which hyperparameter optimization technique have you used and why?")
md("""
* **KerasTuner RandomSearch** (10 trials, objective = validation log-loss) over the same trunk space as Model 2 **plus the text branch**: text embedding size {16, 32, 64} and sequence length {20, 30, 40}. That makes a 7-dimensional mixed space, where random search beats grid search for a fixed budget.
* **Class-weight power** and **batch size** were tested as separate controlled experiments, because they affect the training procedure rather than the architecture. The batch-size table shows the speed/quality trade-off: batch 512 is ~1.8× faster per epoch than 128 and reached the lowest validation loss. Batch 2048 is faster still per epoch but needs more epochs and converges to a worse loss, so 512 is the efficient choice.
* **5-fold stratified cross-validation** (vocabularies and scalers re-fitted inside each fold to avoid leakage) gives the mean ± std of every metric, which shows the result is stable and not a lucky split.
""")
md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.")
code("""
plot_scores(["m3", "m3t", "ens"], "Model 3: default vs tuned vs 5-fold ensemble (test set)")
fig, ax = plt.subplots(figsize=(9, 3.2))
cv_df[["accuracy", "macro_f1", "qwk", "dissat_auc"]].plot(kind="box", ax=ax, vert=False)
ax.set_title("5-fold CV metric spread - tuned DeepCSAT"); plt.show()
""")
md("""
* **Adding the text branch is the biggest jump in the project.** Compared with the tuned embedding model, QWK goes from {{models.m2t.qwk|.3f}} to {{models.m3.qwk|.3f}} and detractor AUC from {{models.m2t.dissat_auc|.3f}} to {{models.m3.dissat_auc|.3f}}.
* **Tuning** (selected purely on validation loss) gives a small AUC gain ({{models.m3.dissat_auc|.3f}} → {{models.m3t.dissat_auc|.3f}}) and accuracy {{models.m3t.accuracy|.3f}}. QWK is unchanged within noise ({{models.m3.qwk|.3f}} vs {{models.m3t.qwk|.3f}}, a gap much smaller than the CV std). The default architecture was already close to optimal, and the tuner mainly confirmed it (best: 256-128-64, dropout 0.3, LR 2e-3, larger embeddings).
* **Cross-validation** gives QWK {{cv.qwk_mean|.3f}} ± {{cv.qwk_std|.3f}} and AUC {{cv.dissat_auc_mean|.3f}} ± {{cv.dissat_auc_std|.3f}}. The fold-to-fold variation is tiny, so the model generalises consistently.
* The **5-fold ensemble** (average of the fold models) reaches QWK {{models.ens.qwk|.3f}} / AUC {{models.ens.dissat_auc|.3f}}, a small extra gain from model averaging.
* Class-weight experiment: power 0.5 gives the best validation QWK and macro-F1. Power 1.0 (fully balanced) drops accuracy to ~42%, and power 0 is slightly better on AUC/MAE but leans harder on the majority class.
""")

# ---------------- Comparison & final model
md("### Model comparison (test set)")
code("""
comp = pd.DataFrame({NAMES[k]: v for k, v in RESULTS.items()}).T
comp = comp[["accuracy", "macro_f1", "weighted_f1", "qwk", "mae_expected", "dissat_auc"]]
comp.to_csv(REPORT_DIR / "model_comparison.csv")
display(comp.round(4).style.highlight_max(subset=["accuracy", "macro_f1", "weighted_f1", "qwk", "dissat_auc"], color="#d4edda")
        .highlight_min(subset=["mae_expected"], color="#d4edda"))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
comp[["qwk", "dissat_auc"]].plot.barh(ax=ax[0], color=["#55a868", "#c44e52"]); ax[0].set_title("QWK & detractor AUC")
comp[["accuracy", "macro_f1"]].plot.barh(ax=ax[1], color=["#4c72b0", "#dd8452"]); ax[1].set_title("Accuracy & macro-F1")
plt.tight_layout(); savefig("19_model_comparison"); plt.show()
""")
md("### 1. Which Evaluation metrics did you consider for a positive business impact and why?")
md("""
1. **Detractor ROC-AUC (primary operational metric).** The deployed system turns predictions into an "at-risk" alert queue, and AUC measures how well the risk score ranks unhappy customers above happy ones at *any* call-back capacity. I then pick a threshold on validation and report precision and recall, which translate directly into "how many alerts are real" and "how many unhappy customers we catch".
2. **Quadratic Weighted Kappa (primary model-selection metric).** CSAT is ordinal, and predicting 5 for a 1 is far worse than predicting 4 for a 5. QWK captures this and corrects for chance, so the 69% majority cannot game it.
3. **MAE of the expected score**, for forecasting CSAT averages per agent, team or category in dashboards.
4. **Accuracy and macro-F1** as supporting metrics. Accuracy is easy to communicate but misleading under imbalance, and macro-F1 checks that rare scores are not ignored.
""")
md("### 2. Which ML model did you choose from the above created models as your final prediction model and why?")
code("""
# threshold for the 'at-risk' alert, tuned on VALIDATION (maximise F1 for detractors)
FINAL = m3t
p_va = predict_proba(FINAL, X_va)[:, :2].sum(1)
prec, rec, thr = precision_recall_curve((y_va <= 1).astype(int), p_va)
f1s = 2 * prec * rec / (prec + rec + 1e-9)
best_t = float(thr[np.argmax(f1s[:-1])])

p_te = proba3t[:, :2].sum(1)
flag, truth = p_te >= best_t, (y_te <= 1)
THRESH = {"threshold": best_t, "test_precision": float(precision_score(truth, flag)), "test_recall": float(recall_score(truth, flag)),
          "test_f1": float(f1_score(truth, flag)), "alert_rate": float(flag.mean()), "base_rate": float(truth.mean())}
print(json.dumps(THRESH, indent=2))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
cm = confusion_matrix(y_te, proba3t.argmax(1), normalize="true")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0])
ax[0].set(title="Confusion matrix (row-normalised) - test", xlabel="Predicted CSAT", ylabel="Actual CSAT")
fpr, tpr, _ = roc_curve(truth, p_te)
ax[1].plot(fpr, tpr, lw=2, label=f"DeepCSAT AUC={RESULTS['m3t']['dissat_auc']:.3f}")
ax[1].plot([0, 1], [0, 1], "--", color="grey"); ax[1].set(title="Detractor ROC - test", xlabel="FPR", ylabel="TPR"); ax[1].legend()
pt, rt, tt = precision_recall_curve(truth, p_te)
ax[2].plot(rt, pt, lw=2); ax[2].axhline(truth.mean(), ls="--", color="grey", label="base rate")
ax[2].scatter(THRESH["test_recall"], THRESH["test_precision"], color="#c44e52", zorder=5, s=60, label=f"chosen threshold {best_t:.2f}")
ax[2].set(title="Detractor precision-recall - test", xlabel="Recall", ylabel="Precision"); ax[2].legend()
plt.tight_layout(); savefig("20_final_model_evaluation"); plt.show()
print(classification_report(y_te, proba3t.argmax(1), target_names=[f"CSAT {c}" for c in CLASSES], digits=3))
""")
md("""
**Final model: M3 DeepCSAT (tuned).**
* It has the highest detractor AUC of all single models, and its QWK is tied with the untuned DeepCSAT. Both are far ahead of the linear and structured-only networks (QWK ~0.31). I chose the tuned version by *validation* loss, so the test set never influenced the choice.
* Its 5-fold CV variance is low, so its performance is reliable.
* It is a single self-contained `.keras` file with preprocessing built in, so it is easy to deploy and fast at inference (milliseconds per ticket).
* The 5-fold ensemble is marginally better, but it costs 5× the inference compute and five artefacts to manage. For a live service the single tuned model is the better trade-off, and the ensemble is kept as a possible upgrade.

**Reading the confusion matrix (error patterns):**
* The **argmax prediction is always CSAT 1 or 5**. 95% of fives and 44% of ones are recognised exactly, but the middle scores 2, 3 and 4 are never the single most likely class. The ratings are so polarised that even a CSAT-4 customer is, in the model's view, most likely a 5 (94% of 4s land there), and many 2s fall to 1.
* So the *hard label* is a coarse "happy / unhappy" call, and per-class F1 for 2-4 is 0. That is a direct result of the data (lukewarm customers rarely leave a remark and look like happy ones), not a training bug. Full class balancing does predict mid classes, but accuracy collapses (section 7).
* The useful outputs are the **probabilities**: the **expected score** (which does move between 1 and 5) and the **dissatisfaction risk P(CSAT ≤ 2)**. These drive the alerts and dashboards.
* Most mistakes are **4 → 5 near-misses**, which QWK penalises little.
* The at-risk flag (threshold tuned on validation) catches **{{threshold.test_recall|.0%}} of detractors with {{threshold.test_precision|.0%}} precision**, while flagging {{threshold.alert_rate|.0%}} of tickets. A random flag at the same rate would only be {{threshold.base_rate|.0%}} precise.
""")
code("""
# error analysis - where does the model struggle?
te = eda.iloc[test_idx].assign(pred=proba3t.argmax(1) + 1, risk=p_te, correct=lambda d: d.pred == d.csat)
seg = pd.concat({
    "has remark": te.groupby(te.has_remark.map({0.0: "no remark", 1.0: "remark"})).apply(lambda d: pd.Series(evaluate_probs(d.csat.values - 1, proba3t[te.index.get_indexer(d.index)]))),
    "channel": te.groupby("channel_name").apply(lambda d: pd.Series(evaluate_probs(d.csat.values - 1, proba3t[te.index.get_indexer(d.index)]))),
})
seg[["accuracy", "qwk", "dissat_auc", "mae_expected"]].round(3)
""")
md("""
**Error analysis:** the model is **far stronger on tickets that have a remark** (QWK ≈ 0.63, detractor AUC ≈ 0.92), where the text branch can read the customer's sentiment. On silent tickets (2/3 of volume) it falls back on operational signals (response time, category, order value) and reaches AUC ≈ 0.70 with QWK ≈ 0.09. That is useful for ranking risk, but it cannot place exact scores. Email tickets have the lowest accuracy but the highest QWK, because more of them are genuinely unhappy and leave longer complaints. **Practical takeaway:** collecting a short free-text comment (even in chat) is the single best way to make satisfaction predictable.
""")
md("### 3. Explain the model which you have used and the feature importance using any model explainability tool?")
code("""
# Permutation importance by feature GROUP on the test set (model-agnostic explainability)
def perm_importance(model, frame, y_true, groups, repeats=3):
    base = evaluate_probs(y_true, predict_proba(model, to_model_inputs(frame)))
    rng = np.random.default_rng(SEED)
    rows = []
    for g, cols in groups.items():
        drops_q, drops_a = [], []
        for _ in range(repeats):
            shuffled = frame.copy()
            perm = rng.permutation(len(frame))
            for c in cols:                                          # same permutation for the whole group
                shuffled[c] = frame[c].to_numpy()[perm]
            r = evaluate_probs(y_true, predict_proba(model, to_model_inputs(shuffled)))
            drops_q.append(base["qwk"] - r["qwk"]); drops_a.append(base["dissat_auc"] - r["dissat_auc"])
        rows.append({"group": g, "qwk_drop": np.mean(drops_q), "auc_drop": np.mean(drops_a)})
    return pd.DataFrame(rows).set_index("group").sort_values("qwk_drop")

fine_groups = {
    "Remark text + length": groups["Customer remark"],
    "Response time": ["response_time_log", "response_time_invalid", "response_bucket"],
    "Calendar (hour/day/survey lag)": ["report_hour_sin", "report_hour_cos", "report_dow", "is_weekend", "survey_lag_days"],
    "Issue category / sub-category": ["category", "sub_category"],
    "Channel": ["channel_name"],
    "Agent identity": ["agent_name"],
    "Supervisor / manager": ["supervisor", "manager"],
    "Tenure / shift": ["tenure_bucket", "agent_shift"],
    "Order / product / price": ["order_to_report_days_log", "has_order_date", "item_price_log", "has_item_price", "has_order_id", "product_category"],
    "Customer city": ["customer_city"],
}
imp = perm_importance(FINAL, feats.iloc[test_idx].reset_index(drop=True), y_te, fine_groups)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
imp["qwk_drop"].plot.barh(ax=ax[0], color="#55a868"); ax[0].set_title("Drop in QWK when shuffled")
imp["auc_drop"].plot.barh(ax=ax[1], color="#c44e52"); ax[1].set_title("Drop in detractor AUC when shuffled")
plt.tight_layout(); savefig("21_permutation_importance"); plt.show()
imp.sort_values("qwk_drop", ascending=False).round(4)
""")
code("""
# What the text branch learned: words with the highest / lowest predicted CSAT when used as a one-word remark
probe_words = [w for w in text_vocab[:600] if len(w) > 2]
probe = feats.iloc[test_idx[:1]].loc[feats.index[test_idx[:1]].repeat(len(probe_words))].reset_index(drop=True)
probe[TEXT_COL] = probe_words
probe["has_remark"] = 1.0
probe["remark_char_len_log"] = np.log1p(probe[TEXT_COL].str.len()); probe["remark_word_count_log"] = np.log1p(1.0)
word_risk = pd.Series(predict_proba(FINAL, to_model_inputs(probe))[:, :2].sum(1), index=probe_words).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
word_risk.head(15).plot.barh(ax=ax[0], color="#55a868"); ax[0].set_title("Words -> lowest detractor risk")
word_risk.tail(15).plot.barh(ax=ax[1], color="#c44e52"); ax[1].set_title("Words -> highest detractor risk")
plt.tight_layout(); savefig("22_word_risk"); plt.show()
""")
md("""
**Explainability approach:** I used **grouped permutation importance**, a model-agnostic method (the same family as SHAP's model-agnostic explainers). Each feature group is shuffled across the test set to break its link with the target, and I measure how much QWK and detractor AUC fall. Shuffling a group jointly (e.g. response time value + bucket + flag) avoids under-counting correlated features. I also **probed the text branch** with single-word remarks to see which words it associates with risk.

**What drives CSAT according to the model:**
1. **Customer remark text and its indicators** has by far the largest importance (shuffling it drops QWK by ~0.34). The word probe shows the network learned meaningful sentiment, including typos and Hinglish: *worst, poor, bad, "bed", pathetic, waste, useless, disconnected, fraud, "nahi"* → high risk; *awesome, excellent, thank, polite, love, great, nice* → low risk.
2. **Response time** is the most important *operational* driver (QWK drop ~0.026) and is fully under the company's control.
3. **Order / product / price** (~0.019) and **issue category / sub-category** (~0.013) come next. *What* went wrong, and on how expensive an item, matters.
4. **Agent identity, supervisor/manager, tenure/shift, channel, calendar and city add almost nothing** once the features above are known (drops ≈ 0). The raw team and agent gaps in Charts 6, 11 and 12 are therefore mostly explained by *which tickets* reach them, not by the person. That is an important fairness point for performance reviews.
""")

# =============================================================================
# Insights from predictions
# =============================================================================
md("### Business insights from the model's predictions")
code("""
# What-if simulation: if every slow ticket (>60 min) had been answered within 5 minutes, how much would predicted risk drop?
slow = clean_df.iloc[test_idx].copy()
slow_mask = (eda.iloc[test_idx]["response_min"] > 60).to_numpy()
slow = slow[slow_mask]
before = predict_proba(FINAL, to_model_inputs(engineer_features(slow)))[:, :2].sum(1)
fast = slow.copy()
fast["issue_responded"] = (pd.to_datetime(fast["issue_reported_at"], format=TS_FMT) + pd.Timedelta(minutes=5)).dt.strftime(TS_FMT)
after = predict_proba(FINAL, to_model_inputs(engineer_features(fast)))[:, :2].sum(1)
WHATIF = {"n_slow_tickets": int(len(slow)), "risk_before": float(before.mean()), "risk_after": float(after.mean()),
          "relative_drop": float(1 - after.mean() / before.mean())}
print(json.dumps(WHATIF, indent=2))

# risk by segment on the test set
te_seg = te.assign(risk=p_te)
fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
te_seg.groupby("response_bucket")["risk"].mean().reindex(["<=5m", "5-30m", "30-60m", "1-4h", "4-24h", ">1d", "invalid"]).plot.bar(ax=ax[0], color="#c44e52", rot=0)
ax[0].set_title("Mean predicted risk by response time")
te_seg.groupby("category")["risk"].mean().sort_values().plot.barh(ax=ax[1], color="#dd8452"); ax[1].set_title("Mean predicted risk by category")
ax[2].bar(["before (actual delay)", "after (5-min response)"], [WHATIF["risk_before"], WHATIF["risk_after"]], color=["#c44e52", "#55a868"])
ax[2].set_title(f"What-if for {WHATIF['n_slow_tickets']:,} slow test tickets"); ax[2].set_ylabel("mean P(CSAT<=2)")
plt.tight_layout(); savefig("23_business_insights"); plt.show()
""")
code("""
# Agent coaching view: agents whose ACTUAL detractor rate is far above what the model expects for their ticket mix
agent_view = te_seg.groupby("agent_name").agg(tickets=("csat", "size"), actual_det=("detractor", "mean"), expected_det=("risk", "mean"))
agent_view = agent_view[agent_view.tickets >= 15]
agent_view["gap"] = agent_view.actual_det - agent_view.expected_det
agent_view.sort_values("expected_det", ascending=False).head(10).round(3)
""")
md("""
**Insights for the support organisation**
1. **Speed is the cheapest lever.** In the what-if simulation, answering the slow (>60 min) tickets within 5 minutes cuts their predicted dissatisfaction risk by **{{whatif.relative_drop|.0%}}** (mean P(CSAT ≤ 2) {{whatif.risk_before|.3f}} → {{whatif.risk_after|.3f}}). A first-response SLA plus aging-ticket alerts is the highest-ROI action.
2. **Route by risk.** Scoring every ticket and sending the top ~{{threshold.alert_rate|.0%}} by risk to a recovery team reaches {{threshold.test_recall|.0%}} of all detractors before they churn.
3. **Focus categories:** Cancellation, Order Related and Product Queries carry the highest predicted risk. These need better process (order-status transparency, cancellation-retention scripts).
4. **High-value Mobile, Furniture and Appliance orders**, plus Email-channel tickets, need specialised queues and tighter SLAs.
5. **Fair coaching:** the model gives each agent an *expected* detractor rate for the tickets they actually handled. Comparing it with their actual rate (the `gap` column) shows who under-performs *for their workload*. This is fairer than raw CSAT rankings, which punish agents who get the hard tickets, and the permutation test shows that ticket mix explains most raw differences. OJT agents and the Morning shift still deserve extra support, because they take on more queue pressure.
""")

# =============================================================================
# 8. Save & load
# =============================================================================
md("## ***8.*** ***Future Work (Optional)***")
md("### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.\n")
code("""
# Save the File
# Keras models are saved in the native .keras format (architecture + weights + StringLookup/TextVectorization
# vocabularies + normalisation stats) - the deep-learning equivalent of a pickle, and safe to load.
model_path = MODEL_DIR / "deepcsat_model.keras"
FINAL.save(model_path)

meta = {
    "model_name": "DeepCSAT (tuned)", "framework": f"tensorflow {tf.__version__} / keras {keras.__version__}",
    "trained_at": time.strftime("%Y-%m-%d %H:%M"), "classes": CLASSES,
    "dissat_threshold": THRESH["threshold"], "hyperparameters": best_hp3.values,
    "test_metrics": RESULTS["m3t"], "cv_metrics": cv_summary.to_dict(),
    "categorical_features": CAT_COLS, "numeric_features": NUM_COLS, "text_feature": TEXT_COL,
    "train_rows": int(len(y_tr)),
}
(MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float))

SUMMARY.update({"models": RESULTS, "threshold": THRESH, "whatif": WHATIF,
                "cv": {f"{k}_{s}": float(cv_summary.loc[s, k]) for k in cv_summary.columns for s in ("mean", "std")},
                "best_hp": best_hp3.values, "class_weight_experiment": cw_df.to_dict(), "batch_experiment": bs_df.to_dict(),
                "permutation_importance": imp.to_dict()})
(REPORT_DIR / "metrics.json").write_text(json.dumps(SUMMARY, indent=2, default=float))
print("saved:", model_path, f"({model_path.stat().st_size / 1e6:.1f} MB)")
""")
md("### 2. Again Load the saved model file and try to predict unseen data for a sanity check.\n")
code("""
# Load the File and predict unseen data.
loaded = keras.models.load_model(model_path)

# sanity check 1 - identical predictions on the test set
same = np.allclose(predict_proba(loaded, X_te), proba3t, atol=1e-5)
print("Reloaded model reproduces test predictions:", same)

# sanity check 2 - brand-new, hand-written tickets in the RAW export format
unseen = pd.DataFrame([
    {"channel_name": "Inbound", "category": "Returns", "Sub-category": "Reverse Pickup Enquiry",
     "Customer Remarks": "Very good service, issue solved quickly. Thank you",
     "Issue_reported at": "15/08/2023 10:00", "issue_responded": "15/08/2023 10:02", "Survey_response_Date": "15-Aug-23",
     "Agent_name": "Unknown agent", "Supervisor": "Mason Gupta", "Manager": "John Smith", "Tenure Bucket": ">90", "Agent Shift": "Morning"},
    {"channel_name": "Email", "category": "Order Related", "Sub-category": "Delayed",
     "Customer Remarks": "Worst experience. Product not delivered and nobody called back",
     "Issue_reported at": "15/08/2023 09:00", "issue_responded": "16/08/2023 15:30", "Survey_response_Date": "16-Aug-23",
     "Product_category": "Mobile", "Item_price": 24999, "order_date_time": "01/08/2023 12:00",
     "Agent_name": "New Joiner", "Supervisor": "Dylan Kim", "Manager": "William Kim", "Tenure Bucket": "On Job Training", "Agent Shift": "Morning"},
])
p = predict_proba(loaded, to_model_inputs(engineer_features(clean_raw(unseen.rename(columns=RENAME)))))
out = pd.DataFrame(p.round(3), columns=[f"P(CSAT={c})" for c in CLASSES])
out.insert(0, "predicted_csat", p.argmax(1) + 1)
out.insert(1, "dissatisfaction_risk", p[:, :2].sum(1).round(3))
out.insert(2, "at_risk", out["dissatisfaction_risk"] >= THRESH["threshold"])
out
""")
md("""
### 3. Local deployment
The saved model is served by two local apps in the GitHub repo (demonstrated in the video):

| Component | File | Run |
|---|---|---|
| Shared inference code | `src/deepcsat/predict.py` (`CSATPredictor`) | – |
| REST API (FastAPI + Uvicorn) | `app/api.py` (`/health`, `/predict`, `/predict/batch`, Swagger UI at `/docs`) | `make api` → http://localhost:8000/docs |
| Dashboard (Streamlit) | `app/streamlit_app.py` (single-ticket scoring, batch CSV upload + risk dashboard, model card) | `make app` → http://localhost:8501 |
| Re-training CLI | `src/deepcsat/train.py` | `make train` |
| Tests | `tests/` (feature pipeline, model I/O, API contract) | `make test` |

The API takes either the raw Shopzilla export columns or snake_case names, and missing fields are allowed (they fall back to "Unknown"/0 with presence flags). So a ticket can be scored *as soon as it is responded to*, long before any survey comes back.
""")
md("### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***")
md("# **Conclusion**")
md("""
1. **The problem is solvable, and the minority is what matters.** CSAT is very polarised (69% fives, 13% ones), so I judged the models on ordinal agreement (QWK) and on how well they find detractors (AUC), not on accuracy alone.
2. **Data work mattered as much as the network.** Turning timestamps into response-time features, treating structural missingness as information, flagging impossible values instead of dropping them, and cleaning text while *keeping negations* all fed the final result.
3. **Architecture choices were justified step by step.** One-hot MLP → entity embeddings (more compact, generalises better) → multi-input network with a text branch (the biggest gain). The final **tuned DeepCSAT reaches test QWK {{models.m3t.qwk|.3f}} and detractor AUC {{models.m3t.dissat_auc|.3f}}**, well ahead of logistic regression (QWK {{models.lr.qwk|.3f}}) and the structured-only ANN (QWK {{models.m2t.qwk|.3f}}), and stable across 5 CV folds (QWK {{cv.qwk_mean|.3f}} ± {{cv.qwk_std|.3f}}).
4. **Training best practices** included tf.data batching and prefetching, Adam, early stopping with best-weight restore, LR-on-plateau, softened class weights, BatchNorm, dropout, L2, KerasTuner random search, a batch-size efficiency study and deterministic seeds.
5. **Business value.** Every ticket can now get a satisfaction estimate in real time. The at-risk flag catches {{threshold.test_recall|.0%}} of detractors, response speed is the clearest controllable driver (a 5-minute response would cut predicted risk on slow tickets by {{whatif.relative_drop|.0%}}), and cancellations, order issues, email, OJT agents and high-value Mobile/Appliance orders are the priority areas.
6. **Limitations and next steps.** Mid-scale ratings (2-3) remain hard to tell apart. Next steps: pretrained multilingual sentence embeddings (the remarks mix English and Hinglish), an ordinal loss (CORN/CORAL), adding handling time once it is logged reliably, drift monitoring, and a real-time dashboard on the live ticket stream.
""")
md("### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
    "accelerator": "GPU",
}
out = ROOT / "notebooks" / "DeepCSAT_ANN_Submission.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
