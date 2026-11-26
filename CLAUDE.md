# CLAUDE.md: Project brief for the AI assistant

Read this whole file before doing anything. It explains what the project is, what the
grader rewards, what has been decided, and how to work in this folder.

## 1. The assignment (ISOM3360 Data Mining, group of 4)

Apply data mining techniques in **Python** to a business problem, evaluate the models, and
submit a **10-page report** (references and appendix not counted) plus data and code.

**Grading is on effort, not model performance.** The grader wants to see:
- a step-by-step record of progress, starting from a very simple model and improving it;
- effort on data cleaning, missing-data handling, feature engineering/selection,
  algorithm selection and hyperparameter tuning, each with a stated reason;
- the final model being the best performer among the trials;
- a proper evaluation scheme;
- clear explanation of why the problem matters and why each technique was used.

Every member submits a confidential peer evaluation at the end.

### Deadlines

| Date | Deliverable |
|---|---|
| Nov 5, 11:59pm | Progress materials (needed for the optional Nov 10 feedback meeting) |
| Nov 10 | Feedback meeting in class |
| Nov 26, 11:59pm | Final report + data + code |

### Required final report structure

1. **Introduction**: the problem, its wider context, why it matters.
2. **Data Understanding and Preparation**: data source link; number of records and
   attributes; attribute meanings and types; range, mean, skewness; missing values;
   outliers; class imbalance; preprocessing (normalisation, discretisation, etc.).
3. **Model Building**: multiple techniques, one subsection each. Each subsection starts
   with the technique's main idea in our own words, then parameter values and conclusions.
   Also cover improvement efforts (feature selection, tuning) and the reasoning behind them.
4. **Performance Evaluation**: chosen measures, how they were estimated (separate test
   set / cross-validation), and a comparison table of all models.
5. **Conclusion**: how the results address the business problem; limitations; future work.
6. References. 7. Appendix.

## 2. Our project

**Business question:** When oil prices spike, which countries' economies are likely to
come under stress, and can we flag them a year in advance? We then apply the model to the
2026 Iran-related oil shock (Brent jumped from about $63 in Dec 2025 to $117 in Apr 2026)
to rank vulnerable countries.

**Stakeholders:** multinationals (market and supply-chain exposure), banks and investors
(sovereign and FX risk), governments and aid agencies.

**Data:** [Iran Oil Shock 2026: Global Economy | ML Ready (Kaggle)](https://www.kaggle.com/datasets/tejal5kunjir/iran-oil-shock-2026-global-economic-exposure),
compiled from EIA, World Bank, UN Comtrade, Our World in Data / Energy Institute.
8 CSVs in `data/raw/`:

| File | Content | Grain |
|---|---|---|
| 01_country_master | iso3, name, region, income group | 150 countries |
| 02_energy_monthly_master | oil production (thousand bbl/day) | country-month, 2010-01 to 2026-05 |
| 03_global_market_monthly_master | Brent and WTI prices | month, 2010-01 to 2026-05 |
| 04_macro_annual_master | GDP, GDP per capita, GDP growth, inflation, trade % GDP | country-year to 2025 |
| 05_oil_trade_master | crude imports/exports, USD (HS 2709) | country-year 2010-2025 |
| 06_oil_consumption_master | oil consumption, TWh | country-year 2010-2025 |
| 07_fx_annual_master_historical | local currency per USD | country-year 2010-2025 |
| 08_energy_shock_scores | latest-year exposure snapshot | 150 countries (not used for modelling) |

## 3. Decisions already made

- **Unit of analysis:** country-year, 150 countries x 2010-2025 = 2,400 rows.
  Built by `src/build_panel.py` (monthly files are averaged to annual).
- **Main task: binary classification.** `stress_next` = 1 if the country's **next-year
  inflation is above 10%**. Threshold lives in `src/config.py`.
  2,105 rows have a target; 12.4% are positive (imbalanced).
- **Second technique: clustering** of countries by oil-exposure profile (k-means);
  cluster labels may then be used as a feature.
- **Evaluation:** time-based split, train 2010-2021, test 2022-2024 (2025 rows have no
  next-year label). **Never shuffle randomly across years.** For tuning, use time-ordered
  folds inside the training years only, **split at year boundaries** (plain row-based
  `TimeSeriesSplit` cuts years in half).
- **Second test (added Nov 4):** train on rows up to 2020, test on the 2021 rows. The main
  test's labels are 2023-25, so it never covers the start of a shock; 36 of the 50 stress
  cases in the 2021 rows are new-onset, against 6 of 58 in the main test.
- **Model selection:** choose the model and threshold on training-year cross-validation; the
  test set only reports the result.
- **Metrics:** ROC-AUC, recall, precision, F1. Accuracy alone is misleading: always
  predicting "no stress" scores 86%.
- **Random seed:** 42.

### Baseline results (logged Nov 4)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.856 | 0.00 | 0.00 | 0.00 | – |
| Persistence rule (flag if inflation > 10% now) | 0.884 | 0.559 | 0.897 | 0.689 | 0.951 |
| Logistic regression, 6 features, median impute + scaling | 0.921 | 0.686 | 0.828 | 0.750 | 0.948 |

### Open issues to resolve

1. **Persistence effect.** Current inflation strongly predicts next-year inflation, which
   inflates scores. Core storyline: compare a model with only lagged macro variables
   (inflation, GDP growth) against one that adds oil-exposure features, and show whether
   oil adds predictive value.
2. **2022 shock in training.** Training rows from 2021 use 2022 inflation as the label, so
   the 2022 shock is in training. This is not strict leakage (2022 inflation is known when
   2022 rows are scored); the question is how the model copes with a shock it hasn't seen.
   Test training on 2010-2020 as a variant. Dropping 2021 removes 50 of 204 training stress cases.
3. **Missing values.** Crude trade columns are 28-41% missing. Missing does not mean zero;
   never `fillna(0)` on trade columns. Compare drop / median impute / impute + missing
   indicator flags.
4. **Skew.** USD columns are heavily right-skewed; try log transforms.
5. **2026 scoring is a forecast.** 2026 outcomes aren't observed, so it can't be validated.

## 4. Folder layout

```
data/raw/            original CSVs. NEVER edit.
data/processed/      generated outputs (panel.csv, clusters.csv)
notebooks/           01_data_preparation, 02_eda, 03_clustering,
                     04_baseline_models, 05_advanced_models
src/config.py        paths, seed, split years, target threshold
src/build_panel.py   merges the 8 CSVs into data/processed/panel.csv
src/features.py      cleaning and Phase 2 features; load_features()
src/utils.py         load_panel(), time_split(), evaluate(), log_result(), year_folds(),
                     cv_scores(), run_experiment(), run_shock_test()
results/model_log.csv  one row per experiment (our evidence of effort)
results/figures/     report charts (descriptive file names)
results/tables/      report tables
reports/             progress and final report drafts/PDFs
```

Setup: `pip install -r requirements.txt`, then `python src/build_panel.py`.
Notebooks import shared code with `sys.path.append('../src')`.

## 5. Rules for the assistant

1. **Use the shared helpers** (`load_panel`, `time_split`, `evaluate`) for every model so
   results are comparable.
2. **Log every experiment** with `log_result(model_name, params, metrics, notes)`,
   including ones that perform worse. Notes should say what changed and why.
3. **Put preprocessing inside a scikit-learn `Pipeline`** (imputer, scaler, model) so
   nothing is fitted on test data.
4. **Don't change `src/config.py` or `data/raw/` without asking me first.**
5. **Explain as you go.** For each step, briefly say what you're doing and why, in plain
   English. I studied finance, not computer science, so define data-science terms the first
   time they appear. I need to write these reasons into the report.
6. **Keep notebooks report-ready:** a markdown cell before each step explaining it, and a
   short "Takeaway" markdown cell after key outputs.
7. **Save figures** used in the report to `results/figures/` at 150 dpi.
8. Prefer simple, readable code over clever code; teammates must be able to follow it.
9. After finishing a task, update section 7 (Status) of this file.

## 6. Work plan

Team roles (used for report sections and peer evaluation):
A = data lead, B = EDA + clustering, C = baseline models + evaluation,
D = advanced models + coordination.

### Phase 1: progress materials (due Nov 5)
- [x] Run `build_panel.py`; produce a missing-value table by column and by income group.
- [x] EDA: summary stats with skewness; Brent price chart marking 2014-16, 2020, 2022 and
      2026; target rate by year and income group; correlation heatmap.
- [x] Baselines logged: majority class, persistence rule, logistic regression.
- [x] Draft progress report (`reports/progress_report/`), sections: project recap, problem
      formulation, data preparation done, EDA findings (2-4 charts), preliminary results
      table, challenges and questions for the professor, next steps, division of labour.

### Phase 2: modelling (Nov 6-17)
- [x] Missing-value strategy comparison (logged).
- [x] Feature engineering: log transforms, lags, year-on-year changes, interaction
      `brent_yoy_pct x import_burden_pct_gdp`, cluster label.
- [x] "Macro-only vs macro + oil" comparison (open issue 1).
- [x] Train-end 2020 vs 2021 comparison (open issue 2), plus the second test on 2021 rows.
- [x] Models: logistic regression (with `class_weight='balanced'`), decision tree (vary
      `max_depth`), k-NN (vary `n_neighbors`), random forest, gradient boosting.
- [x] Clustering: choose k via elbow + silhouette; name and profile clusters. Use data up
      to 2021 only.
- [x] Tuning with `GridSearchCV` and 4 year-boundary folds on training years.
- [x] Threshold tuning for the imbalanced class (precision-recall trade-off), on training years.

### Phase 3: final results (Nov 18-21)
- [x] Freeze data and features on Nov 18.
- [x] Final comparison table of all models on the test set; select the best.
- [x] Feature importance / coefficients of the best model; interpret in business terms.
- [x] Apply the best model to 2025 rows to rank countries' stress risk under the 2026 shock.

### Phase 4: report (Nov 22-26)
- [x] Draft each section following the required structure (section 1 above).
- [x] Check the 10-page limit, references, appendix, and that every number in the report
      matches `results/`.
- [x] Rerun the pipeline from raw data and package report, data and code.
- [ ] Upload the submission to the course portal.

## 7. Status (update after each task)

- 2026-11-02: Folder structure, merge pipeline and helper functions built and tested.
  Starter notebooks created. First baseline and logistic regression run (section 3).
- 2026-11-03: Set up `.venv` (pandas 3.1, scikit-learn 1.9.1). Rebuilt panel (matches
  2,400 rows / 2,105 labelled / 12.4% stress). Missing-value analysis done in
  `01_data_preparation.ipynb`; tables in `results/tables/missing_*.csv` and
  `stress_rate_by_missingness.csv`; figure `missing_values_by_year_heatmap.png`.
  Findings: gaps concentrate in low-income countries (trade 62-80% missing) and grow after
  2020 (imports 52% missing in 2025); missing exports line up with sanctions/conflict
  (VEN, IRN, RUS, LBY), so missing != zero; missing imports double the stress rate
  (21% vs 10%), which supports missing-indicator flags.
- 2026-11-04: Phase 1 finished. Removed `author` from `log_result` at the team's request.
  `01`, `02` and `04` all run cleanly from the top. `results/model_log.csv` created with 3
  baselines (note: rerunning `04` appends duplicate rows). Best so far: logistic regression
  (F1 0.750), but neither it nor the persistence rule catches any of the 6 new-onset test cases.
  EDA: income confounds the oil relationship; crude-only data misses refined-fuel importers.
  Progress report draft: `reports/progress_report/progress_report_draft.docx`; group number
  and member names still need filling in, then export to PDF.
- 2026-11-05: Phase 2 steps all run; `03`, `04`, `05` run cleanly in that order (`03` writes
  `clusters.csv`, `04` writes `selected_features.csv`, `05` reads it). 85 log rows, no
  duplicates: `log_result` now replaces a repeated experiment, so reruns are safe.
  Decisions: median imputation (a judgement call: drop-rows had higher CV F1 but equal AUC and
  loses 47% of training rows); log features; k=4 clusters; `brent_max`/`brent_std` excluded after
  `brent_max` took an implausible negative weight. Selected LR features: `slog_inflation`,
  `slog_fx_change`, `shock_x_log_intensity`, `cluster_importer`, `import_burden_change`.
  Core finding: oil adds little reliable predictive value beyond macro (same test F1 0.778;
  inflation alone ranks best on the shock test, AUC 0.840).
  CV winner: tuned LR (stress weight 3x, cut-off 0.50), CV F1 0.730, but test F1 0.560 (recall
  0.931, precision 0.400); 58 of its 81 false alarms are 2022 rows. Default-weight LR: CV 0.681,
  test F1 0.778. Benchmark persistence rule: test F1 0.689.
- 2026-11-26: Phase 3 complete in `notebooks/06_final_results.ipynb`.
  Frozen inputs and settings are recorded in `results/tables/phase3_freeze.json`.
  Selected tuned logistic regression under the training-window CV rule (F1 0.730).
  Reproduced main-test F1 0.560, ROC-AUC 0.951, precision 0.400 and recall 0.931.
  The default-weight model reached main-test F1 0.778. No professor feedback on
  model selection was found in the workspace.
  Exported both historical comparison tables and the selected feature coefficients.
  Ranked 150 countries using 2025 inputs and the April 2026 Brent price as a
  full-year scenario. Outputs include a flat-price reference and missing-input counts.
- 2026-11-26: Phase 4 report and submission package prepared.
  `reports/final_report/final_report.pdf` has 8 main-text pages plus references and
  appendices. The editable Word copy is in the same folder. A clean build from raw
  data executed all six notebooks and reproduced 41 CSV files, 15 figures and
  the Phase 3 freeze. The package `reports/final_report/ISOM3360_submission.zip`
  contains the report PDF, raw and processed data, notebooks, source and results.
  Course portal upload is pending.
