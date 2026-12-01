# Unknown Ethnicity, Hidden Mortality Risk: Prediction Models Underestimate Risk of Death When Ethnicity Is Missing

Final project for *AI in Healthcare* (UT Austin MSDS, Fall 2026).

About 1 in 7 ICU stays in MIMIC-IV (7,305 of 51,667) has ethnicity recorded as "unknown" or "unable to obtain". These rows are often
dropped or merged into "other" during data cleaning. I trained three mortality models (logistic regression, XGBoost and a GRU recurrent
network) on the first 24 hours of each ICU stay. I then asked three questions: do the models under-predict deaths for this group, what
is different about these patients, and do extra model inputs help?

## What's here
| File | What it is |
|---|---|
| `ICU_Unknown_Ethnicity_Mortality.ipynb` | Executed notebook. Section 10 and its 95% CI cell hold the main analysis of the unknown-ethnicity group; sections 4-9 are the per-group evaluation it builds on |
| `build/build_nb.py` | Generates the notebook |
| `build/run_nb.py` | Executes it in place |
| `figs/` | All figures and **aggregate** result tables (`unknown_*.csv` for the main results). No patient-level data |

## Main findings (95% CIs: Wilson for proportions, 1,000-resample bootstrap otherwise)
- **The models under-predict this group.** All three models see 22-25% more deaths than they predict: observed/predicted deaths of
  1.22 (1.17-1.26) for logistic regression, 1.25 (1.20-1.29) for XGBoost and 1.25 (1.21-1.30) for the GRU. They still rank these
  patients well (AUROC 0.90-0.91).
- **They die about twice as often.** In-hospital death was 18.4% (17.4-19.4) for "unknown", 17.3% (15.4-19.4) for "unable to obtain",
  and 9.1% (8.8-9.4) for known ethnicity.
- **It looks like a registration gap, not a refusal.** Patients who *declined* to answer were not at higher risk (6.4%, 4.3-9.3).
  Those whose ethnicity was never collected were often transferred in (52-59% vs 26%), and the rest of their registration was blank too.
- **The model leans on the coma scale.** SHAP puts most of their higher predicted risk on the coma scale (GCS): +0.44 (0.42-0.47) of a
  +0.42 log-odds gap. This explains the model, not the cause.
- **Model inputs help only partly.** Adding arrival information (transfer, ED, blank registration) lowers observed/predicted from 1.25 to
  1.14 (1.10-1.19) without using race. Adding race and insurance lowers it to 1.07 (1.03-1.11).
- **The same pattern appears in older data.** In MIMIC-III CareVue (2001-2008, same hospital, no overlap in years), "unknown" patients
  also died more often: 16.0% (14.7-17.4) vs 10.3% (9.8-10.8). Of the "unknown" patients, 53% were transferred in.

**Practice:** keep "unknown" as its own group and check calibration for it before deploying a model; record how patients arrive;
finish registration after ICU admission. **Next step:** external validation in eICU-CRD (208 US hospitals).

## Data access
The code uses **MIMIC-IV v3.1** and **MIMIC-III v1.4**. Both require credentialed access on PhysioNet and a signed data use agreement.
This repository contains no MIMIC data. To reproduce:
1. Get access at https://physionet.org/content/mimiciv/3.1/ and https://physionet.org/content/mimiciii/1.4/.
2. Set `MIMIC` (and `MIMIC3` in section 10) to the folders that contain the data.
3. Run the notebook. The first run scans `chartevents`/`labevents` (about 10 min) and writes a local, git-ignored `cache/`.
   Never share that cache: it holds patient-level data.

## Environment
Python 3.12 on CPU; see `requirements.txt`. With the cached extract, the whole notebook runs in about 8 minutes.

## How AI tools were used
Claude Opus 5.5 helped write and debug the analysis code and format figures. I designed the study, selected the research questions,
ran and checked the analysis, and wrote all wordings. No patient-level MIMIC data was shared with the AI tool; it only saw code and
aggregate results.

## References
- Johnson A, Bulgarelli L, Pollard T, et al. MIMIC-IV (version 3.1). PhysioNet, 2024. https://doi.org/10.13026/kpb9-mt58
- Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data* 10, 1 (2023).
- Johnson AEW, Pollard TJ, Shen L, et al. MIMIC-III, a freely accessible critical care database. *Scientific Data* 3, 160035 (2016).
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215-e220 (2000).
- Polubriaginof FCG, et al. Challenges with quality of race and ethnicity data in observational databases. *JAMIA* 26(8-9):730-736 (2019).
- Rosenberg AL, et al. Accepting critically ill transfer patients: adverse effect on a referral center's outcome and benchmark measures. *Ann Intern Med* 138(11):882-890 (2003).
- Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system. *BMJ* 361:k1479 (2018).
- Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. NeurIPS 2017.
- Pollard TJ, et al. The eICU Collaborative Research Database. *Scientific Data* 5, 180178 (2018).
- Ding Y. *AI in Healthcare* course lectures, The University of Texas at Austin, 2026.
