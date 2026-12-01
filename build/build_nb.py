"""Builds ICU_Fairness_Audit.ipynb. Run: python build_nb.py <out.ipynb>"""
import json, sys
from pathlib import Path

OUT = Path(sys.argv[1])
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Unknown Ethnicity, Hidden Mortality Risk: Prediction Models Underestimate Risk of Death When Ethnicity Is Missing (MIMIC-IV)

**Question.** Models that predict in-hospital death from the first 24 h of an ICU stay reach an overall AUROC around 0.90.
Does that hold for every patient group (race/ethnicity, sex, insurance, language, age)? And where a group differs, can SHAP explain why?

**What this notebook does**
1. Builds the ICU cohort and features (first ICU stay, adults, first 24 h of 22 vitals/labs) and adds race, sex, insurance, language and age group.
2. Predicts every stay with 5-fold cross-fitting (logistic regression, XGBoost, GRU), so small groups have enough patients.
3. Checks each group: AUROC with bootstrap CIs, whether predicted risk matches observed deaths (O/E), and how many deaths are caught at one shared threshold.
4. Uses SHAP to explain why predicted risk differs between groups.
5. Tries a simple fix: adding race and insurance as model inputs.
6. **Main finding, section 10:** why patients with unknown ethnicity die more often than predicted, with a check in MIMIC-III.

Additional checks (sections 6, 8, 9): measurement intensity by group, agreement between models, reweighing and group thresholds.

Only aggregate results are shown.
""")

md("## 1. Setup")
code("""
import warnings
warnings.filterwarnings("ignore")
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
import shap
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(8)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

MIMIC = Path("../Dataset/mimic-iv-3.1/mimic-iv-3.1")   # folder with hosp/ and icu/
CACHE, FIG = Path("cache"), Path("figs")
CACHE.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
MODEL_COLORS = {"Logistic regression": "#9AA3AD", "XGBoost": "#2463A6", "GRU": "#C56A2D"}

def src(name, types=None):
    t = f", types={types}" if types else ""
    return f"read_csv('{(MIMIC / name).as_posix()}.csv.gz'{t})"
""")

md("""
## 2. Cohort and demographics
First ICU stay per patient, age ≥ 18, ICU stay ≥ 24 h, alive at 24 h. Label = in-hospital death.
Demographic groups (used for the audit only, never as model inputs except in the "aware" experiment):

* **Race/ethnicity**: White, Black, Hispanic, Asian, Other, Unknown (unknown / unable to obtain / declined)
* **Sex**, **insurance** (Medicare, Medicaid, Private, Other), **language** (English vs not English), **age group**
""")
code("""
con = duckdb.connect()
con.execute(f'''
CREATE TABLE cohort AS
WITH s AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime) AS rn FROM {src("icu/icustays")})
SELECT s.subject_id, s.hadm_id, s.stay_id, s.intime, s.first_careunit,
       a.hospital_expire_flag AS died, a.admission_type, a.race, a.insurance, a.language,
       a.admission_location, a.marital_status,
       CASE WHEN p.gender = 'F' THEN 1 ELSE 0 END AS female,
       p.anchor_age + (YEAR(s.intime) - p.anchor_year) AS age
FROM s
JOIN {src("hosp/admissions")} a ON a.hadm_id = s.hadm_id
JOIN {src("hosp/patients")} p   ON p.subject_id = s.subject_id
WHERE s.rn = 1 AND s.los >= 1 AND p.anchor_age >= 18
  AND (a.deathtime IS NULL OR a.deathtime >= s.intime + INTERVAL 24 HOUR)
ORDER BY s.stay_id
''')
cohort = con.execute("SELECT * FROM cohort").df()

def race_group(r):
    r = str(r)
    if r.startswith("WHITE") or r == "PORTUGUESE": return "White"
    if r.startswith("BLACK"): return "Black"
    if r.startswith("HISPANIC") or r == "SOUTH AMERICAN": return "Hispanic"
    if r.startswith("ASIAN"): return "Asian"
    if r in ("UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", "nan", "None"): return "Unknown"
    return "Other"

demo = pd.DataFrame(index=cohort.stay_id)
demo["Race"] = cohort.race.map(race_group).values
demo["Sex"] = np.where(cohort.female.values == 1, "Female", "Male")
demo["Insurance"] = cohort.insurance.where(cohort.insurance.isin(["Medicare", "Medicaid", "Private"]), "Other").values
demo["Language"] = np.where(cohort.language.fillna("").values == "English", "English", "Not English")
demo["Age"] = pd.cut(cohort.age.values, [17, 44, 64, 79, 200], labels=["18-44", "45-64", "65-79", "80+"]).astype(str)
ATTRS = {"Race": ["White", "Black", "Hispanic", "Asian", "Other", "Unknown"], "Sex": ["Male", "Female"],
         "Insurance": ["Medicare", "Medicaid", "Private", "Other"], "Language": ["English", "Not English"],
         "Age": ["18-44", "45-64", "65-79", "80+"]}

died = cohort.set_index("stay_id").died
table1 = pd.concat([
    pd.DataFrame({"attribute": a, "group": g, "n": (demo[a] == g).sum(),
                  "% of cohort": 100 * (demo[a] == g).mean(),
                  "mortality %": 100 * died[demo[a] == g].mean(),
                  "median age": cohort.set_index("stay_id").age[demo[a] == g].median()}, index=[0])
    for a, gs in ATTRS.items() for g in gs], ignore_index=True).round(1)
table1.to_csv(FIG / "table1_groups.csv", index=False)
print(f"{len(cohort):,} ICU stays | in-hospital mortality {cohort.died.mean():.1%}")
table1
""")

md("""
## 3. Features
Hourly values for 22 variables from `chartevents`/`labevents` (cached parquet). Two views:
summary features (mean/min/max/last/number of measured hours per variable + age, sex, emergency admission, care unit)
for logistic regression and XGBoost, and a 24 × 22 sequence with a 0/1 measured-mask for the GRU.
""")
code("""
VARS = pd.DataFrame([
    ("heart_rate", "chart", [220045], 20, 250), ("sbp", "chart", [220179, 220050], 40, 250),
    ("dbp", "chart", [220180, 220051], 10, 200), ("mbp", "chart", [220181, 220052], 20, 200),
    ("resp_rate", "chart", [220210], 3, 60), ("spo2", "chart", [220277], 50, 100),
    ("temp_c", "chart", [223761, 223762], 30, 43), ("gcs_eye", "chart", [220739], 1, 4),
    ("gcs_verbal", "chart", [223900], 1, 5), ("gcs_motor", "chart", [223901], 1, 6),
    ("glucose_poc", "chart", [225664, 220621], 20, 1500),
    ("creatinine", "lab", [50912], 0.1, 20), ("bun", "lab", [51006], 1, 200), ("sodium", "lab", [50983], 100, 180),
    ("potassium", "lab", [50971], 1.5, 9), ("chloride", "lab", [50902], 60, 150), ("bicarbonate", "lab", [50882], 5, 50),
    ("glucose", "lab", [50931], 20, 1500), ("wbc", "lab", [51301], 0.1, 200), ("hemoglobin", "lab", [51222], 3, 20),
    ("platelets", "lab", [51265], 5, 1500), ("lactate", "lab", [50813], 0.3, 30),
], columns=["var", "source", "itemids", "low", "high"])
ITEM2VAR = {i: r.var for r in VARS.itertuples() for i in r.itemids}
con.register("item_map", pd.DataFrame({"itemid": list(ITEM2VAR), "var": list(ITEM2VAR.values())}))
con.register("ranges", VARS[["var", "low", "high"]])
chart_ids = ",".join(str(i) for r in VARS[VARS.source == "chart"].itertuples() for i in r.itemids)
lab_ids = ",".join(str(i) for r in VARS[VARS.source == "lab"].itertuples() for i in r.itemids)

cache_file = CACHE / "hourly_24h.parquet"
if not cache_file.exists():   # one 3.5 GB scan, ~10 min
    con.execute(f'''
    COPY (
      WITH raw AS (
        SELECT c.stay_id, c.itemid, DATE_DIFF('minute', co.intime, c.charttime) / 60 AS hr,
               CASE WHEN c.itemid = 223761 THEN (c.valuenum - 32) * 5 / 9 ELSE c.valuenum END AS value
        FROM {src("icu/chartevents", {"value": "VARCHAR", "valueuom": "VARCHAR", "warning": "VARCHAR"})} c
        JOIN cohort co ON co.stay_id = c.stay_id
        WHERE c.itemid IN ({chart_ids}) AND c.valuenum IS NOT NULL
          AND c.charttime >= co.intime AND c.charttime < co.intime + INTERVAL 24 HOUR
        UNION ALL
        SELECT co.stay_id, l.itemid, GREATEST(DATE_DIFF('minute', co.intime, l.charttime), 0) / 60 AS hr, l.valuenum
        FROM {src("hosp/labevents", {"value": "VARCHAR", "valueuom": "VARCHAR", "flag": "VARCHAR", "priority": "VARCHAR",
                                     "comments": "VARCHAR", "ref_range_lower": "DOUBLE", "ref_range_upper": "DOUBLE"})} l
        JOIN cohort co ON co.hadm_id = l.hadm_id
        WHERE l.itemid IN ({lab_ids}) AND l.valuenum IS NOT NULL
          AND l.charttime >= co.intime - INTERVAL 6 HOUR AND l.charttime < co.intime + INTERVAL 24 HOUR
      )
      SELECT r.stay_id, m.var, CAST(FLOOR(r.hr) AS INTEGER) AS hr, AVG(r.value) AS value
      FROM raw r JOIN item_map m USING (itemid) JOIN ranges g ON g.var = m.var
      WHERE r.value BETWEEN g.low AND g.high
      GROUP BY ALL
    ) TO '{cache_file.as_posix()}' (FORMAT parquet)
    ''')

hourly = con.execute(f"SELECT * FROM read_parquet('{cache_file.as_posix()}') ORDER BY stay_id, var, hr").df()
hourly = hourly[hourly.stay_id.isin(cohort.stay_id)]
VAR_NAMES = sorted(hourly["var"].unique())

g = hourly.sort_values("hr").groupby(["stay_id", "var"]).value
summary = pd.concat({"mean": g.mean(), "min": g.min(), "max": g.max(), "last": g.last(), "n": g.size()}, axis=1).unstack("var")
summary.columns = [f"{v}_{s}" for s, v in summary.columns]
c = cohort.set_index("stay_id")
static = c[["age", "female"]].copy()
static["emergency"] = c.admission_type.isin(["EW EMER.", "DIRECT EMER.", "URGENT"]).astype(int)
static = static.join(pd.get_dummies(c.first_careunit.str.extract(r"\\((.*)\\)")[0].fillna("Other"), prefix="unit", dtype=int))

X = static.join(summary).loc[cohort.stay_id]
COUNT_COLS = [col for col in X if col.endswith("_n")]
X[COUNT_COLS] = X[COUNT_COLS].fillna(0)
y = c.died.loc[X.index].values
demo = demo.loc[X.index]

idx = {s: i for i, s in enumerate(X.index)}
vidx = {v: j for j, v in enumerate(VAR_NAMES)}
seq = np.full((len(X), 24, len(VAR_NAMES)), np.nan, dtype=np.float32)
h = hourly[hourly.hr.between(0, 23)]
seq[h.stay_id.map(idx).values, h.hr.values, h["var"].map(vidx).values] = h.value.values
mask = (~np.isnan(seq)).astype(np.float32)
ffilled = pd.DataFrame(seq.reshape(-1, seq.shape[2])).groupby(np.repeat(np.arange(len(seq)), 24)).ffill().values.reshape(seq.shape)
print(f"{X.shape[1]} summary features | sequence {seq.shape} | {mask.mean():.1%} of hourly cells measured")
""")

md("""
## 4. Out-of-fold predictions for every stay (5-fold cross-fitting)
A single 15% test set leaves only a few hundred Asian or "Other insurance" patients. Instead, every stay is predicted by a model
that never saw it: 5 stratified folds, train on 4, predict the 5th. The GRU uses 15% of the training folds for early stopping.
Besides the three main models, four variants are fitted for later sections:
*XGBoost without measurement counts*, *XGBoost + race & insurance as inputs*, *XGBoost with reweighing*, and *GRU without the mask*.
""")
code("""
folds = np.zeros(len(X), dtype=int)
for k, (_, te_k) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    folds[te_k] = k

XGB_PARAMS = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  eval_metric="logloss", n_jobs=8, random_state=SEED)
X_aware = X.join(pd.get_dummies(demo[["Race", "Insurance"]], dtype=int))

def reweigh(tr):
    # Kamiran & Calders: weight = P(group) P(label) / P(group, label), so race and outcome look independent in training
    d = pd.DataFrame({"g": demo.Race.values[tr], "y": y[tr]})
    pg, py, pgy = d.g.value_counts(normalize=True), d.y.value_counts(normalize=True), d.value_counts(normalize=True)
    return np.array([pg[a] * py[b] / pgy[(a, b)] for a, b in zip(d.g, d.y)])

class RecurrentNet(nn.Module):
    def __init__(self, n_in, n_static, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(n_in, hidden, batch_first=True)
        self.static = nn.Sequential(nn.Linear(n_static, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + 16, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x, s):
        out, _ = self.rnn(x)
        return self.head(torch.cat([out[:, -1], self.static(s)], dim=1)).squeeze(1)

def gru_fold(tr, te, use_mask=True, epochs=40, patience=6, batch=256):
    V = seq.shape[2]
    med = np.nanmedian(ffilled[tr].reshape(-1, V), axis=0)
    f = np.where(np.isnan(ffilled), med, ffilled)
    mu, sd = f[tr].reshape(-1, V).mean(0), f[tr].reshape(-1, V).std(0) + 1e-6
    xs = np.concatenate([(f - mu) / sd, mask] if use_mask else [(f - mu) / sd], axis=2).astype(np.float32)
    st = static.loc[X.index].values.astype(np.float32)
    st = (st - st[tr].mean(0)) / (st[tr].std(0) + 1e-6)
    xs, st = torch.tensor(xs), torch.tensor(st)
    yt = torch.tensor(y, dtype=torch.float32)
    tr_in, va_in = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=SEED)

    def predict(net, i):
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(xs[i], st[i])).numpy()

    torch.manual_seed(SEED)
    net = RecurrentNet(xs.shape[2], st.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait = 0, None, 0
    for ep in range(epochs):
        net.train()
        perm = tr_in[torch.randperm(len(tr_in), generator=torch.Generator().manual_seed(SEED + ep)).numpy()]
        for b in range(0, len(perm), batch):
            j = perm[b:b + batch]
            opt.zero_grad(); loss_fn(net(xs[j], st[j]), yt[j]).backward(); opt.step()
        auc = roc_auc_score(y[va_in], predict(net, va_in))
        if auc > best:
            best, best_state, wait = auc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    net.load_state_dict(best_state)
    return predict(net, te)

oof = {name: np.zeros(len(X)) for name in ["Logistic regression", "XGBoost", "GRU", "XGBoost (no counts)",
                                           "XGBoost (+race, insurance)", "XGBoost (reweighed)", "GRU (no mask)"]}
xgb_fold_models = {}
t0 = time.time()
for k in range(5):
    tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    oof["Logistic regression"][te] = lr.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    xgb_fold_models[k] = XGBClassifier(**XGB_PARAMS).fit(X.iloc[tr], y[tr])
    oof["XGBoost"][te] = xgb_fold_models[k].predict_proba(X.iloc[te])[:, 1]
    Xn = X.drop(columns=COUNT_COLS)
    oof["XGBoost (no counts)"][te] = XGBClassifier(**XGB_PARAMS).fit(Xn.iloc[tr], y[tr]).predict_proba(Xn.iloc[te])[:, 1]
    oof["XGBoost (+race, insurance)"][te] = XGBClassifier(**XGB_PARAMS).fit(X_aware.iloc[tr], y[tr]).predict_proba(X_aware.iloc[te])[:, 1]
    oof["XGBoost (reweighed)"][te] = XGBClassifier(**XGB_PARAMS).fit(X.iloc[tr], y[tr], sample_weight=reweigh(tr)).predict_proba(X.iloc[te])[:, 1]
    oof["GRU"][te] = gru_fold(tr, te)
    oof["GRU (no mask)"][te] = gru_fold(tr, te, use_mask=False)
    print(f"fold {k}: XGBoost {roc_auc_score(y[te], oof['XGBoost'][te]):.3f} | GRU {roc_auc_score(y[te], oof['GRU'][te]):.3f} "
          f"({(time.time() - t0) / 60:.1f} min)")

overall = pd.DataFrame([{"model": m, "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
                         "Brier": brier_score_loss(y, p)} for m, p in oof.items()]).round(3)
overall.to_csv(FIG / "overall_oof.csv", index=False)
overall
""")

md("""
## 5. Subgroup audit
For each group and model:
* **Discrimination**: AUROC and AUPRC with 95% bootstrap CIs (500 resamples within the group).
* **Calibration**: observed/expected deaths (O/E, 1 = perfect), calibration slope (1 = perfect; < 1 means risks are too extreme), ECE.
* **Error rates at one shared threshold**: each model's threshold is set to flag patients at 80% overall specificity
  (the same rule for everyone, as a hospital would deploy it). Then TPR (deaths caught), FPR (survivors flagged) and flag rate per group.
""")
code("""
MAIN = ["Logistic regression", "XGBoost", "GRU"]
rng = np.random.default_rng(SEED)

def threshold_at_spec(p, spec=0.80):
    return np.quantile(p[y == 0], spec)
THR = {m: threshold_at_spec(p) for m, p in oof.items()}

def calib(yt, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(lp, yt).coef_[0, 0]
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    ece = sum((bins == b).mean() * abs(yt[bins == b].mean() - p[bins == b].mean()) for b in np.unique(bins))
    return yt.sum() / p.sum(), slope, ece

def boot(yt, p, fn, B=500):
    vals = []
    for _ in range(B):
        b = rng.integers(0, len(yt), len(yt))
        if 0 < yt[b].sum() < len(b): vals.append(fn(yt[b], p[b]))
    return np.percentile(vals, [2.5, 97.5])

rows = []
for m, p in oof.items():
    for a, groups in ATTRS.items():
        for gname in groups:
            i = np.where(demo[a].values == gname)[0]
            yt, pg = y[i], p[i]
            flag = pg >= THR[m]
            oe, slope, ece = calib(yt, pg)
            r = {"model": m, "attribute": a, "group": gname, "n": len(i), "deaths": int(yt.sum()),
                 "AUROC": roc_auc_score(yt, pg), "AUPRC": average_precision_score(yt, pg),
                 "O/E": oe, "cal slope": slope, "ECE": ece, "mean risk": pg.mean(), "mortality": yt.mean(),
                 "TPR": flag[yt == 1].mean(), "FPR": flag[yt == 0].mean(), "flag rate": flag.mean()}
            if m in MAIN:
                r["AUROC lo"], r["AUROC hi"] = boot(yt, pg, roc_auc_score)
                r["TPR lo"], r["TPR hi"] = boot(yt, flag.astype(float), lambda a_, b_: b_[a_ == 1].mean())
            rows.append(r)
sub = pd.DataFrame(rows)
sub.round(4).to_csv(FIG / "subgroup_metrics.csv", index=False)

gaps = (sub.groupby(["model", "attribute"])
           .agg(AUROC_gap=("AUROC", lambda s: s.max() - s.min()), TPR_gap=("TPR", lambda s: s.max() - s.min()),
                FPR_gap=("FPR", lambda s: s.max() - s.min()), OE_min=("O/E", "min"), OE_max=("O/E", "max"))
           .reset_index().round(3))
gaps.to_csv(FIG / "gap_summary.csv", index=False)
sub[sub.model.isin(MAIN)][["model", "attribute", "group", "n", "mortality", "AUROC", "AUROC lo", "AUROC hi",
                           "O/E", "cal slope", "TPR", "FPR"]].round(3)
""")
code("""
# forest plot: AUROC by group for the three main models
order = [(a, gname) for a, gs in ATTRS.items() for gname in gs]
fig, axes = plt.subplots(1, 3, figsize=(15, 7.5), sharey=True)
ypos = np.arange(len(order))[::-1]
for ax, (metric, lo, hi, ref_label) in zip(axes, [("AUROC", "AUROC lo", "AUROC hi", "AUROC"),
                                                 ("TPR", "TPR lo", "TPR hi", "deaths caught (TPR)"),
                                                 ("O/E", None, None, "observed / expected deaths")]):
    for k, m in enumerate(MAIN):
        d = sub[sub.model == m].set_index(["attribute", "group"]).loc[order]
        yy = ypos + (k - 1) * 0.25
        if lo:
            ax.errorbar(d[metric], yy, xerr=[d[metric] - d[lo], d[hi] - d[metric]], fmt="o", ms=4, lw=1,
                        color=MODEL_COLORS[m], label=m)
        else:
            ax.plot(d[metric], yy, "o", ms=4, color=MODEL_COLORS[m], label=m)
    overall_ref = {"AUROC": roc_auc_score(y, oof["XGBoost"]), "TPR": (oof["XGBoost"] >= THR["XGBoost"])[y == 1].mean(), "O/E": 1}[metric]
    ax.axvline(overall_ref, color="k", ls="--", lw=0.8)
    ax.set_xlabel(ref_label)
    for b in np.cumsum([len(gs) for gs in ATTRS.values()])[:-1]:
        ax.axhline(len(order) - b - 0.5, color="#DDDDDD", lw=0.8)
axes[0].set_yticks(ypos); axes[0].set_yticklabels([f"{a}: {gname}" for a, gname in order])
axes[0].legend(frameon=False, loc="lower left", fontsize=8)
axes[0].set_title("Discrimination"); axes[1].set_title("Sensitivity at 80% overall specificity"); axes[2].set_title("Calibration-in-the-large")
fig.tight_layout(); fig.savefig(FIG / "fig_subgroup_forest.png", bbox_inches="tight"); plt.show()
""")

md("""
## 6. Who gets measured? Measurement intensity by group
The models see *how often* something was measured (counts in XGBoost, the mask in the GRU). If care teams measure some groups less,
the models can learn the care process, not just the patient. Measured hours are averaged per stay.
""")
code("""
lab_vars = VARS[VARS.source == "lab"]["var"].tolist()
vital_vars = [v for v in VAR_NAMES if v not in lab_vars]
meas = pd.DataFrame({"lab hours": mask[:, :, [vidx[v] for v in lab_vars]].sum((1, 2)) / len(lab_vars),
                     "vital hours": mask[:, :, [vidx[v] for v in vital_vars]].sum((1, 2)) / len(vital_vars),
                     "lactate measured": mask[:, :, vidx["lactate"]].max(1)}, index=X.index)
mrows = []
for a, groups in ATTRS.items():
    for gname in groups:
        i = demo[a].values == gname
        for outcome, sel in [("survived", y == 0), ("died", y == 1)]:
            mrows.append({"attribute": a, "group": gname, "outcome": outcome, "n": int((i & sel).sum()),
                          **meas[i & sel].mean().to_dict()})
meas_tab = pd.DataFrame(mrows).round(3)
meas_tab.to_csv(FIG / "measurement_by_group.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["lab hours", "vital hours", "lactate measured"]):
    d = meas_tab[meas_tab.attribute.isin(["Race", "Insurance", "Language"])]
    labels = [f"{r.group}" for r in d[d.outcome == "survived"].itertuples()]
    xx = np.arange(len(labels))
    ax.bar(xx - 0.2, d[d.outcome == "survived"][col], 0.4, color="#9AA3AD", label="survived")
    ax.bar(xx + 0.2, d[d.outcome == "died"][col], 0.4, color="#C56A2D", label="died")
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_title({"lab hours": "Mean hours with a lab value (per lab)", "vital hours": "Mean hours with a vital sign (per vital)",
                  "lactate measured": "Share with any lactate in 24 h"}[col])
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_measurement.png", bbox_inches="tight"); plt.show()
meas_tab[meas_tab.attribute.isin(["Race", "Insurance", "Language"])]
""")

md("""
## 7. Why does predicted risk differ between groups? SHAP gap decomposition
SHAP values (log-odds) from each fold's XGBoost model on the stays it did not train on. Because SHAP values add up to the model output,
the difference in mean predicted log-odds between two groups splits exactly into feature contributions.
I sum them into clinical families, so each bar answers: *how much of the predicted-risk gap comes from neurological status, age, kidney function, ...?*
The observed gap (log-odds of the groups' actual mortality) is shown for comparison.
""")
code("""
phi = np.zeros(X.shape, dtype=np.float32)
base = np.zeros(len(X))
for k in range(5):
    te = np.where(folds == k)[0]
    ex = shap.TreeExplainer(xgb_fold_models[k])
    phi[te] = ex.shap_values(X.iloc[te])
    base[te] = ex.expected_value
phi = pd.DataFrame(phi, index=X.index, columns=X.columns)

def family(col):
    if col.endswith("_n"): return "Measurement intensity"
    if col.startswith("gcs"): return "Neurological (GCS)"
    if col == "age": return "Age"
    if col.startswith(("creatinine", "bun")): return "Renal"
    if col.startswith(("resp_rate", "spo2")): return "Respiratory"
    if col.startswith(("heart_rate", "sbp", "dbp", "mbp")): return "Hemodynamic"
    if col.startswith("lactate"): return "Lactate"
    if col.startswith(("unit_", "emergency")): return "Care unit / admission"
    if col == "female": return "Sex"
    return "Other labs & temperature"
fam = phi.T.groupby(X.columns.map(family)).sum().T

def logit(q): return np.log(q / (1 - q))
COMPARE = [("Race", "Black", "White"), ("Race", "Hispanic", "White"), ("Race", "Asian", "White"), ("Race", "Unknown", "White"),
           ("Insurance", "Medicaid", "Private"), ("Language", "Not English", "English"), ("Sex", "Female", "Male")]
dec = []
for a, g1, g0 in COMPARE:
    i1, i0 = demo[a].values == g1, demo[a].values == g0
    contrib = fam[i1].mean() - fam[i0].mean()
    dec.append({"comparison": f"{g1} vs {g0}", **contrib.to_dict(),
                "fold baseline": base[i1].mean() - base[i0].mean(),
                "log-odds gap (SHAP sum)": (fam[i1].sum(1) + base[i1]).mean() - (fam[i0].sum(1) + base[i0]).mean(),
                "predicted mortality gap (pp)": 100 * (oof["XGBoost"][i1].mean() - oof["XGBoost"][i0].mean()),
                "observed mortality gap (pp)": 100 * (y[i1].mean() - y[i0].mean())})
dec = pd.DataFrame(dec).set_index("comparison")
dec.round(3).to_csv(FIG / "shap_gap_decomposition.csv")

fams = [f for f in fam.columns]
cols = dict(zip(fams, plt.cm.tab10(np.linspace(0, 1, len(fams)))))
fig, ax = plt.subplots(figsize=(11, 5))
yy = np.arange(len(dec))[::-1]
for r, (name, row) in zip(yy, dec.iterrows()):
    pos, neg = 0.0, 0.0
    for f in fams:
        v = row[f]
        ax.barh(r, v, left=pos if v >= 0 else neg, color=cols[f], height=0.6, label=f if r == yy[0] else None)
        if v >= 0: pos += v
        else: neg += v
    ax.plot(row["log-odds gap (SHAP sum)"], r, "k|", ms=18, mew=2)
    ax.text(1.02, r, f"predicted {row['predicted mortality gap (pp)']:+.1f} pp | observed {row['observed mortality gap (pp)']:+.1f} pp",
            transform=ax.get_yaxis_transform(), va="center", fontsize=8)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(dec.index)
ax.set_xlabel("difference in mean predicted log-odds of death (group minus reference)")
ax.plot([], [], "k|", ms=12, mew=2, label="total gap (sum of bars)")
ax.legend(frameon=False, fontsize=8, ncol=4, bbox_to_anchor=(0.5, -0.18), loc="upper center")
ax.set_title("Where the gap in predicted risk comes from (XGBoost, SHAP)")
fig.tight_layout(); fig.savefig(FIG / "fig_shap_gap.png", bbox_inches="tight"); plt.show()
dec.round(3)
""")

md("""
## 8. Predictive multiplicity: do equally accurate models flag the same patients?
Each model flags patients above its own 80%-specificity threshold. A patient is *ambiguous* if the three models do not all agree.
If ambiguity is higher in some groups, then which model the hospital happens to pick decides who gets flagged for those patients.
""")
code("""
flags = pd.DataFrame({m: oof[m] >= THR[m] for m in MAIN}, index=X.index)
ambiguous = flags.nunique(axis=1).values > 1
xg_vs_gru = flags["XGBoost"].values != flags["GRU"].values
mult = []
for a, groups in ATTRS.items():
    for gname in groups:
        i = demo[a].values == gname
        mult.append({"attribute": a, "group": gname, "n": int(i.sum()),
                     "ambiguous (any of 3)": ambiguous[i].mean(), "XGBoost vs GRU disagree": xg_vs_gru[i].mean(),
                     "ambiguous among deaths": ambiguous[i & (y == 1)].mean(),
                     "rank corr XGB-GRU": pd.Series(oof["XGBoost"][i]).corr(pd.Series(oof["GRU"][i]), method="spearman")})
mult = pd.DataFrame(mult).round(3)
mult.to_csv(FIG / "multiplicity.csv", index=False)
print(f"overall: {ambiguous.mean():.1%} of patients ambiguous, XGBoost vs GRU disagree on {xg_vs_gru.mean():.1%}; "
      f"among deaths {ambiguous[y == 1].mean():.1%} ambiguous")

fig, ax = plt.subplots(figsize=(11, 3.8))
xx = np.arange(len(mult))
ax.bar(xx - 0.2, 100 * mult["ambiguous (any of 3)"], 0.4, color="#2463A6", label="all patients")
ax.bar(xx + 0.2, 100 * mult["ambiguous among deaths"], 0.4, color="#C56A2D", label="patients who died")
ax.axhline(100 * ambiguous.mean(), color="#2463A6", ls="--", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels([f"{r.group}" for r in mult.itertuples()], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("% where the 3 models disagree"); ax.legend(frameon=False)
ax.set_title("Predictive multiplicity: same accuracy, different flagged patients")
fig.tight_layout(); fig.savefig(FIG / "fig_multiplicity.png", bbox_inches="tight"); plt.show()
mult
""")

md("""
## 9. Can the gaps be reduced?
Four attempts, all compared on the race attribute (largest groups, clearest policy question):
1. **Group-specific thresholds** (post-processing, equal opportunity): pick a threshold per race group so each catches the same share of deaths.
   Thresholds are fitted on one random half of the stays and evaluated on the other half, so the result is not optimistic.
2. **Reweighing** the XGBoost training data so race and outcome are independent (Kamiran & Calders).
3. **Adding race and insurance as inputs** ("fairness through awareness").
4. **Measurement-blind models**: XGBoost without counts, GRU without the mask.
""")
code("""
half_a, half_b = train_test_split(np.arange(len(X)), test_size=0.5, stratify=y, random_state=SEED)
p = oof["XGBoost"]
target_tpr = (p[half_a] >= THR["XGBoost"])[y[half_a] == 1].mean()
group_thr = {}
for gname in ATTRS["Race"]:
    ia = half_a[demo.Race.values[half_a] == gname]
    group_thr[gname] = np.quantile(p[ia][y[ia] == 1], 1 - target_tpr)
post = []
for gname in ATTRS["Race"]:
    ib = half_b[demo.Race.values[half_b] == gname]
    for rule, t in [("shared threshold", THR["XGBoost"]), ("group threshold", group_thr[gname])]:
        f = p[ib] >= t
        post.append({"group": gname, "rule": rule, "TPR": f[y[ib] == 1].mean(), "FPR": f[y[ib] == 0].mean(), "flag rate": f.mean()})
post = pd.DataFrame(post).round(3)
post.to_csv(FIG / "mitigation_thresholds.csv", index=False)

variants = ["XGBoost", "XGBoost (reweighed)", "XGBoost (+race, insurance)", "XGBoost (no counts)", "GRU", "GRU (no mask)", "Logistic regression"]
mit = []
for m in variants:
    d = sub[(sub.model == m) & (sub.attribute == "Race")]
    mit.append({"model": m, "overall AUROC": roc_auc_score(y, oof[m]),
                "race AUROC gap": d.AUROC.max() - d.AUROC.min(), "race TPR gap": d.TPR.max() - d.TPR.min(),
                "race FPR gap": d.FPR.max() - d.FPR.min(), "race O/E range": f"{d['O/E'].min():.2f}-{d['O/E'].max():.2f}",
                "worst-group AUROC": d.AUROC.min()})
mit = pd.DataFrame(mit).round(3)
mit.to_csv(FIG / "mitigation_models.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
pv = post.pivot(index="group", columns="rule").loc[ATTRS["Race"]]
xx = np.arange(len(ATTRS["Race"]))
for k, (rule, col) in enumerate([("shared threshold", "#9AA3AD"), ("group threshold", "#2463A6")]):
    axes[0].bar(xx + (k - 0.5) * 0.38, pv[("TPR", rule)], 0.38, color=col, label=f"TPR, {rule}")
    axes[0].plot(xx + (k - 0.5) * 0.38, pv[("FPR", rule)], "v", color="#C56A2D", ms=7, label="FPR" if k == 0 else None)
axes[0].set_xticks(xx); axes[0].set_xticklabels(ATTRS["Race"])
axes[0].set_ylim(0, 1.15); axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
axes[0].set_title("Per-group thresholds: fitted on one half, tested on the other")
for _, r in mit.iterrows():
    xg, ya = r["race TPR gap"], r["overall AUROC"]
    axes[1].scatter(xg, ya, s=60, color="#2463A6" if "XGB" in r.model else ("#C56A2D" if "GRU" in r.model else "#9AA3AD"))
    axes[1].annotate(r.model, (xg, ya), fontsize=8, xytext=(4, 3), textcoords="offset points")
axes[1].set_xlabel("TPR gap across race groups (max - min)"); axes[1].set_ylabel("overall AUROC")
axes[1].set_title("Accuracy vs. fairness of model variants")
fig.tight_layout(); fig.savefig(FIG / "fig_mitigation.png", bbox_inches="tight"); plt.show()
display(post)
mit
""")

md("""
## 10. Why do patients with unknown ethnicity die more often?
Sections 5 and 7 showed that patients whose ethnicity is unknown die more often than every model predicts (17.6% vs 9.2% for White, O/E 1.24),
and that SHAP puts most of their higher predicted risk on the coma scale (GCS). Here I look at who these patients are:
* the three "unknown" labels separately: *unknown*, *unable to obtain*, *declined to answer*;
* how they arrived (transfer from another hospital, emergency department), whether other registration fields are also blank,
  ventilation in the first 24 h (`procedureevents` 225792), and whether their ethnicity was recorded at a different admission;
* whether the excess remains within transfer and ventilation strata;
* whether telling the model *how the patient arrived* (no race input) fixes the under-prediction;
* whether the same pattern shows up in a second dataset: MIMIC-III, CareVue years only (2001-2008), which do not overlap MIMIC-IV.
""")
code("""
UNK_LABELS = ("UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER")
vent = con.execute(f\'\'\'
SELECT DISTINCT c.stay_id FROM cohort c JOIN {src("icu/procedureevents")} pe ON pe.stay_id = c.stay_id
WHERE pe.itemid = 225792 AND pe.starttime < c.intime + INTERVAL 24 HOUR AND pe.endtime > c.intime
\'\'\').df().stay_id
other = con.execute(f\'\'\'
SELECT c.stay_id, COUNT(*) AS other_adm,
       MAX(CASE WHEN a.race IS NOT NULL AND a.race NOT IN {UNK_LABELS} THEN 1 ELSE 0 END) AS known_elsewhere
FROM cohort c JOIN {src("hosp/admissions")} a ON a.subject_id = c.subject_id AND a.hadm_id <> c.hadm_id
GROUP BY 1
\'\'\').df().set_index("stay_id")

u = cohort.set_index("stay_id").loc[X.index]
info = pd.DataFrame(index=X.index)
info["label"] = np.select([u.race == "UNKNOWN", u.race == "UNABLE TO OBTAIN", u.race == "PATIENT DECLINED TO ANSWER"],
                          ["Unknown", "Unable to obtain", "Declined to answer"], "Known ethnicity")
info["transfer"] = u.admission_location.isin(["TRANSFER FROM HOSPITAL", "TRANSFER FROM SKILLED NURSING FACILITY"]).astype(int).values
info["via_ed"] = u.admission_location.eq("EMERGENCY ROOM").astype(int).values
info["registration_incomplete"] = u.marital_status.isna().astype(int).values
info["ventilated_24h"] = X.index.isin(vent).astype(int)
info["other_adm"] = other.other_adm.reindex(X.index).fillna(0).values
info["known_elsewhere"] = other.known_elsewhere.reindex(X.index).values

def profile(i):
    has_other = i & (info.other_adm.values > 0)
    return {"n": int(i.sum()), "mortality %": 100 * y[i].mean(), "predicted %": 100 * oof["XGBoost"][i].mean(),
            "O/E": y[i].sum() / oof["XGBoost"][i].sum(),
            "transferred in %": 100 * info.transfer.values[i].mean(), "via ED %": 100 * info.via_ed.values[i].mean(),
            "marital status also blank %": 100 * info.registration_incomplete.values[i].mean(),
            "ventilated in first 24 h %": 100 * info.ventilated_24h.values[i].mean(),
            "ethnicity recorded at another admission %": 100 * info.known_elsewhere.values[has_other].mean()}
labels = ["Known ethnicity", "Unknown", "Unable to obtain", "Declined to answer"]
who = pd.DataFrame({lab: profile((info.label == lab).values) for lab in labels}).T.round(2)
who.to_csv(FIG / "unknown_profile.csv")
who
""")
code("""
# does the excess remain within strata? (observed mortality and XGBoost O/E)
strata = []
for col, names in [("transfer", ["not transferred", "transferred in"]), ("ventilated_24h", ["not ventilated", "ventilated"])]:
    for v, nm in enumerate(names):
        for grp, sel in [("known", info.label.eq("Known ethnicity")), ("unknown", info.label.isin(["Unknown", "Unable to obtain"]))]:
            i = (sel & info[col].eq(v)).values
            strata.append({"stratum": nm, "group": grp, "n": int(i.sum()), "mortality %": 100 * y[i].mean(),
                           "O/E XGBoost": y[i].sum() / oof["XGBoost"][i].sum()})
strata = pd.DataFrame(strata).round(2)
strata.to_csv(FIG / "unknown_strata.csv", index=False)
strata
""")
code("""
# can the model fix it without race? add how the patient arrived + whether registration is incomplete
X_arrival = X.join(info[["transfer", "via_ed", "registration_incomplete"]])
oof["XGBoost (+arrival info)"] = np.zeros(len(X))
for k in range(5):
    tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
    oof["XGBoost (+arrival info)"][te] = XGBClassifier(**XGB_PARAMS).fit(X_arrival.iloc[tr], y[tr]).predict_proba(X_arrival.iloc[te])[:, 1]

unk = info.label.isin(["Unknown", "Unable to obtain"]).values
fixes = pd.DataFrame([{"model": m, "overall AUROC": roc_auc_score(y, oof[m]),
                       "AUROC, unknown ethnicity": roc_auc_score(y[unk], oof[m][unk]),
                       "O/E, unknown ethnicity": y[unk].sum() / oof[m][unk].sum(),
                       "O/E, known ethnicity": y[~unk].sum() / oof[m][~unk].sum()}
                      for m in ["Logistic regression", "XGBoost", "GRU", "XGBoost (+race, insurance)", "XGBoost (+arrival info)"]]).round(3)
fixes.to_csv(FIG / "unknown_model_fixes.csv", index=False)
fixes
""")
code("""
# second dataset: MIMIC-III, CareVue years only (2001-2008), same cohort rules
MIMIC3 = Path("../Dataset/mimic-iii-clinical-database-1.4/mimic-iii-clinical-database-1.4")
def src3(name): return f"read_csv('{(MIMIC3 / name).as_posix()}.csv.gz')"
m3 = con.execute(f\'\'\'
WITH s AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY SUBJECT_ID ORDER BY INTIME) AS rn FROM {src3("ICUSTAYS")})
SELECT a.HOSPITAL_EXPIRE_FLAG AS died, a.ETHNICITY AS eth, a.ADMISSION_LOCATION AS loc, a.MARITAL_STATUS AS marital
FROM s JOIN {src3("ADMISSIONS")} a ON a.HADM_ID = s.HADM_ID JOIN {src3("PATIENTS")} p ON p.SUBJECT_ID = s.SUBJECT_ID
WHERE s.rn = 1 AND s.DBSOURCE = 'carevue' AND s.LOS >= 1 AND DATE_DIFF('year', p.DOB, s.INTIME) >= 18
  AND (a.DEATHTIME IS NULL OR a.DEATHTIME >= s.INTIME + INTERVAL 24 HOUR)
ORDER BY s.ICUSTAY_ID
\'\'\').df()
m3["label"] = np.select([m3.eth == "UNKNOWN/NOT SPECIFIED", m3.eth == "UNABLE TO OBTAIN", m3.eth == "PATIENT DECLINED TO ANSWER"],
                        ["Unknown", "Unable to obtain", "Declined to answer"], "Known ethnicity")
m3["transfer"] = m3["loc"].str.contains("TRANSFER FROM HOSP", na=False)
m3["blank"] = m3.marital.isna() | m3.marital.eq("UNKNOWN (DEFAULT)")
rep = m3.groupby("label").agg(n=("died", "size"), mortality=("died", "mean"), transferred=("transfer", "mean"),
                              marital_blank=("blank", "mean")).loc[labels]
rep[["mortality", "transferred", "marital_blank"]] *= 100
rep = rep.rename(columns={"mortality": "mortality %", "transferred": "transferred in %",
                          "marital_blank": "marital status also blank %"}).round(1)
rep.to_csv(FIG / "unknown_mimic3_replication.csv")
rep
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
xx = np.arange(len(labels))
axes[0].bar(xx - 0.2, who["mortality %"], 0.4, color="#2463A6", label="MIMIC-IV (2008-2019)")
axes[0].bar(xx + 0.2, rep["mortality %"], 0.4, color="#9AA3AD", label="MIMIC-III CareVue (2001-2008)")
for x0, v in zip(xx - 0.2, who["mortality %"]): axes[0].text(x0, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
for x0, v in zip(xx + 0.2, rep["mortality %"]): axes[0].text(x0, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
axes[0].set_xticks(xx); axes[0].set_xticklabels(labels, fontsize=9); axes[0].set_ylabel("in-hospital mortality %")
axes[0].legend(frameon=False, fontsize=8); axes[0].set_title("Same pattern in two datasets")

prof_cols = ["transferred in %", "marital status also blank %", "ventilated in first 24 h %"]
for k, col in enumerate(prof_cols):
    axes[1].bar(xx + (k - 1) * 0.27, who[col], 0.27, label=col.replace(" %", ""), color=["#2463A6", "#C56A2D", "#9AA3AD"][k])
axes[1].set_xticks(xx); axes[1].set_xticklabels(labels, fontsize=9); axes[1].set_ylabel("% of patients")
axes[1].legend(frameon=False, fontsize=8); axes[1].set_title("Who they are (MIMIC-IV)")

f = fixes.set_index("model")
names = ["Logistic regression", "XGBoost", "GRU", "XGBoost (+arrival info)", "XGBoost (+race, insurance)"]
ypos = np.arange(len(names))[::-1]
axes[2].barh(ypos, f.loc[names, "O/E, unknown ethnicity"], color=["#9AA3AD", "#2463A6", "#C56A2D", "#168A86", "#8E6BB8"])
for r, v in zip(ypos, f.loc[names, "O/E, unknown ethnicity"]): axes[2].text(v + 0.005, r, f"{v:.2f}", va="center", fontsize=9)
axes[2].axvline(1, color="k", ls="--", lw=0.8); axes[2].set_xlim(0.9, 1.32)
axes[2].set_yticks(ypos); axes[2].set_yticklabels(names, fontsize=9)
axes[2].set_xlabel("observed / predicted deaths, unknown ethnicity"); axes[2].set_title("Under-prediction by model")
fig.tight_layout(); fig.savefig(FIG / "fig_unknown.png", bbox_inches="tight"); plt.show()
""")

code("""
# 95% confidence intervals for every number used in the report and slides
# proportions: Wilson interval; O/E, AUROC and SHAP differences: 1,000 bootstrap resamples of stays
rng_ci = np.random.default_rng(SEED)
B = 1000
known = ~unk   # known ethnicity + declined, as in the model table above

def wilson(k, n, z=1.96):
    q = k / n; d = 1 + z ** 2 / n
    c = (q + z ** 2 / (2 * n)) / d; h = z * np.sqrt(q * (1 - q) / n + z ** 2 / (4 * n ** 2)) / d
    return 100 * (c - h), 100 * (c + h)

def boot(sel, fn):
    idx = np.where(sel)[0]
    return np.percentile([fn(idx[rng_ci.integers(0, len(idx), len(idx))]) for _ in range(B)], [2.5, 97.5])

ci = []
def add(section, item, est, lo, hi):
    ci.append({"section": section, "item": item, "estimate": est, "CI low": lo, "CI high": hi})

for lab in labels:
    i = (info.label == lab).values
    for name, v in [("mortality %", y[i]), ("transferred in %", info.transfer.values[i]),
                    ("marital status also blank %", info.registration_incomplete.values[i]),
                    ("ventilated in first 24 h %", info.ventilated_24h.values[i])]:
        add("MIMIC-IV profile", f"{lab} | {name}", 100 * v.mean(), *wilson(v.sum(), len(v)))
for lab in labels:
    d = m3[m3.label == lab]
    add("MIMIC-III CareVue", f"{lab} | mortality %", 100 * d.died.mean(), *wilson(d.died.sum(), len(d)))
    add("MIMIC-III CareVue", f"{lab} | transferred in %", 100 * d.transfer.mean(), *wilson(d.transfer.sum(), len(d)))

for m in ["Logistic regression", "XGBoost", "GRU", "XGBoost (+arrival info)", "XGBoost (+race, insurance)"]:
    p_m = oof[m]
    oe = lambda b, p_m=p_m: y[b].sum() / p_m[b].sum()
    auc = lambda b, p_m=p_m: roc_auc_score(y[b], p_m[b])
    add("observed/predicted deaths", f"{m} | unknown", oe(np.where(unk)[0]), *boot(unk, oe))
    add("observed/predicted deaths", f"{m} | known", oe(np.where(known)[0]), *boot(known, oe))
    add("AUROC", f"{m} | unknown", auc(np.where(unk)[0]), *boot(unk, auc))
    add("AUROC", f"{m} | overall", auc(np.arange(len(y))), *boot(np.ones(len(y), bool), auc))

p_x = oof["XGBoost"]
oe_x = lambda b: y[b].sum() / p_x[b].sum()
for col, names in [("transfer", ["not transferred", "transferred in"]), ("ventilated_24h", ["not ventilated", "ventilated"])]:
    for v, nm in enumerate(names):
        for grp, sel in [("known", info.label.eq("Known ethnicity")), ("unknown", info.label.isin(["Unknown", "Unable to obtain"]))]:
            i = (sel & info[col].eq(v)).values
            add("strata (XGBoost)", f"{nm} | {grp} | mortality %", 100 * y[i].mean(), *wilson(y[i].sum(), i.sum()))
            add("strata (XGBoost)", f"{nm} | {grp} | observed/predicted", oe_x(np.where(i)[0]), *boot(i, oe_x))

# SHAP gap, Unknown vs White (same groups as section 7)
i1, i0 = (demo.Race == "Unknown").values, (demo.Race == "White").values
def gap_ci(vals):
    a, b = vals[i1], vals[i0]
    return np.percentile([rng_ci.choice(a, len(a)).mean() - rng_ci.choice(b, len(b)).mean() for _ in range(B)], [2.5, 97.5])
for fam_name in ["Neurological (GCS)", "Age", "Measurement intensity", "Care unit / admission"]:
    v = fam[fam_name].values
    add("SHAP gap, Unknown vs White (log-odds)", fam_name, v[i1].mean() - v[i0].mean(), *gap_ci(v))
tot = fam.sum(1).values + base
add("SHAP gap, Unknown vs White (log-odds)", "total predicted gap", tot[i1].mean() - tot[i0].mean(), *gap_ci(tot))

ci = pd.DataFrame(ci)
ci["estimate"] = ci.estimate.round(3); ci["CI low"] = ci["CI low"].round(3); ci["CI high"] = ci["CI high"].round(3)
ci.to_csv(FIG / "unknown_ci.csv", index=False)
pd.set_option("display.max_rows", 200)
ci
""")

md("## 11. Workflow figure")
code("""
fig, ax = plt.subplots(figsize=(15, 2.8)); ax.axis("off")
boxes = [
    "MIMIC-IV v3.1\\nicustays, chartevents,\\nlabevents, admissions",
    "Cohort\\n51,667 first ICU stays\\nadults, alive at 24 h",
    "Features (first 24 h)\\n122 summary features\\n24 x 22 sequence + mask",
    "5-fold cross-fitting\\nLR, XGBoost, GRU\\n+ 4 variants",
    "Subgroup audit\\nrace, sex, insurance,\\nlanguage, age",
    "Explain & fix\\nmeasurement, SHAP gap,\\nmultiplicity, mitigation",
]
w, gap = 0.145, 0.026
for k, txt in enumerate(boxes):
    x0 = k * (w + gap)
    ax.add_patch(FancyBboxPatch((x0, 0.15), w, 0.62, boxstyle="round,pad=0.008",
                                fc="#EEF3F9" if k < 3 else "#FBEFE6", ec="#2463A6" if k < 3 else "#C56A2D", lw=1.5))
    ax.text(x0 + w / 2, 0.46, txt, ha="center", va="center", fontsize=9.5)
    if k < len(boxes) - 1:
        ax.annotate("", xy=(x0 + w + gap - 0.003, 0.46), xytext=(x0 + w + 0.004, 0.46), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(1.5 * (w + gap) - gap / 2, 0.9, "prediction pipeline", ha="center", color="#2463A6", fontsize=10)
ax.text(4.5 * (w + gap) - gap / 2, 0.9, "fairness and multiplicity audit", ha="center", color="#C56A2D", fontsize=10)
ax.set_xlim(-0.01, 6 * (w + gap)); ax.set_ylim(0, 1)
fig.savefig(FIG / "fig_workflow.png", bbox_inches="tight", dpi=200); plt.show()
""")

md("## 12. Key numbers")
code("""
key = {}
for m in MAIN:
    for a in ATTRS:
        d = sub[(sub.model == m) & (sub.attribute == a)]
        lo, hi = d.loc[d.AUROC.idxmin()], d.loc[d.AUROC.idxmax()]
        key[f"{m} | {a}"] = (f"AUROC {lo.group} {lo.AUROC:.3f} -> {hi.group} {hi.AUROC:.3f}; "
                            f"TPR {d.TPR.min():.2f}-{d.TPR.max():.2f}; O/E {d['O/E'].min():.2f}-{d['O/E'].max():.2f}")
pd.Series(key, name="range across groups").to_frame()
""")

md("""
## 13. Takeaways

**Main finding: patients with unknown ethnicity die more often than any of the three models predicts.**
- 7,305 stays (14%) have ethnicity "unknown" or "unable to obtain". 18.4% / 17.3% of them die, vs 9.1% of patients with known ethnicity.
- All three models under-predict them by about a quarter: observed/predicted deaths of 1.22 for logistic regression, 1.25 for XGBoost and 1.25 for the GRU. The models still *rank* these patients well (AUROC 0.90-0.91), but they put the whole group's risk too low.

**Why? It looks like a registration gap, not a choice.**
- Patients who *declined* to answer are not sicker (6.4% died). The excess belongs to patients whose ethnicity was never collected.
- More than half of them were transferred in from another hospital (52-59% vs 26%). Most also have a blank marital status (53-58% vs 3%), so the whole registration is incomplete, not just ethnicity.
- More of the "unknown" group was on a ventilator in the first 24 h (57% vs 37%), and SHAP puts their higher predicted risk on the coma scale (GCS). They're sick, sedated or unable to speak when they're registered.
- The excess survives stratification: within transfer and ventilation strata, unknown-ethnicity mortality is still about double and O/E stays at 1.19-1.32. The 22 vitals and labs from the first 24 h don't capture everything about these patients.

**Can the model fix it?** Adding how the patient arrived (transfer, ED, registration incomplete) lowers O/E from 1.25 to 1.14 without using race. Adding race directly brings it to 1.07.

**Does it hold elsewhere?** In MIMIC-III CareVue (2001-2008, no overlap with MIMIC-IV), unknown ethnicity again means more deaths (16.0% vs 10.3%) and more transfers (53% vs 16%). The "declined" group differs (12.5%, n = 168).

**Practice implications:** (1) don't drop or merge "unknown/unobtainable" ethnicity when cleaning data; treat it as its own high-risk group and check calibration there before deploying a model; (2) record how the patient arrived as a model input; (3) complete registration after ICU admission (family, referring hospital), because a blank registration marks a sicker patient.

**Limitations:** one hospital system (BIDMC); MIMIC-III is the same hospital, so it's a temporal check, not true external validation; administrative ethnicity fields; associations, not causes.
**Next step:** external validation in eICU-CRD (200+ US hospitals): is "unknown ethnicity" a risk marker there too, and do the models under-predict it?
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} ({len(cells)} cells)")
