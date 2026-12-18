# VMan ML 1.0 — Verbal Autopsy Cause-of-Death Prediction

VMan ML is the machine-learning module for [VMan3](https://github.com/vman-tool/vman3). It uses an XGBoost classifier to assign a cause of death from WHO Verbal Autopsy (VA) interview data, supporting both the **2016** and **2022** WHO VA instrument versions.

---
All edits for the "Apply Recommendations" request are now complete and verified end-to-end (syntax check, full regeneration, and docx text/table extraction all passed).

Summary of what's been applied across the whole request:

A — Civil-registration contradiction: Section 2.5 rewritten with the verified id10023_a/id10023_b/id10069_a breakdown and the imbalance mechanism (58/38/4%); new Section 2.5.1 adds the Cramér's V vs. NMI companion check; Section 2.8 now explicitly ties the SHAP-suppression list to defense-in-depth for union-mode training.

B — Country-specific signal audit: Section 2.4 corrected (narrative presence is actually 99.5–100% in all three datasets, not absent) and now reports the major new finding — narrative content predicts dataset origin at 96.9% CV accuracy vs. 57.9% baseline; new Appendix Table A2 breaks down all 157 dropped columns by cause (133 instrument-version-driven, 15 Nigeria-specific, 9 Eswatini-specific); Section 2.5.1 pairs NMI with Cramér's V, showing a real divergence for id10023.

C — Evaluation under imbalance: new Section 3.5.1 reports the country-stratified hold-out reconstruction (Nigeria/Tanzania/Eswatini accuracy & macro-F1) with honest caveats about model-version and reconstruction fidelity; Section 4.4 (Limitations) gets a new eighth item quantifying the 14.4:1 Nigeria:Eswatini ratio and its dual effect on pooled evaluation vs. intersection-based feature selection.

Two items remain not executed (compute-heavy, need your go-ahead): the narrative ablation (with/without embeddings, ~2 retrains, ~44 min) and the LODO cross-country generalization check (~44–66+ min). Given the new 96.9% narrative-content-leakage finding, the ablation is now fairly strongly motivated.

Also, none of the generate_proposal.py manuscript edits from this session (civil-registration fix or this full "Apply Recommendations" batch) have been committed yet — want me to commit them to vman_ml now, and/or launch the narrative ablation and LODO retrains?
## Model Performance (v1.2.0)

| Metric | Value |
|---|---|
| Algorithm | XGBoost |
| Hold-out accuracy | **90.7%** |
| Hold-out F1 macro | **84.7%** |
| Hold-out F1 weighted | **89.9%** |
| Cross-validation F1 macro | **85.4%** (5-fold) |
| Training samples | 9,095 |
| Hold-out test samples | 2,274 |
| Cause classes | 32 |

Training data covers three countries: Tanzania (2016 instrument), Eswatini (2022), Nigeria (2022, two independently-coded source files). See [Training Data & Quality Filters](#training-data--quality-filters) below for how records are vetted before training.

See `reports/v1.2.0/` for the full classification report, holdout results, and training audit trail.

Earlier versions:

| Version | Hold-out accuracy | Training samples | Notes |
|---|---|---|---|
| v1.0.0 | 93.8% | 6,656 | Tanzania + Nigeria + Eswatini, no data-quality filters |
| v1.2.0 | 90.7% | 9,095 | Adds demographic-plausibility + vman_dq filters; fixes a causelist-mapping bug that had been silently dropping ~83% of one Nigeria source file. Accuracy reads lower mainly because the class count nearly doubled (23 → 32) once that file's causes were correctly recovered — several previously-clustered maternal/neonatal causes (e.g. "Obstetric haemorrhage", "Pregnancy-induced hypertension", "Neonatal sepsis") now have enough volume to stand as their own classes, which is a harder, more granular, more clinically useful problem. |

---

## Training Data & Quality Filters

Training data currently comes from three files in `vman_ml/resources/` (gitignored — not distributed with the package, despite otherwise living alongside the packaged lookup files in that folder). Each filename is `train<version><country>.csv`: the numeric prefix is the WHO VA instrument version (`16` = 2016, `22` = 2022) and the suffix is the ISO-ish country code (`tz` = Tanzania, `es` = Eswatini, `ng` = Nigeria).

| File | Rows | Instrument | Cause coding |
|---|---|---|---|
| `train16_tz.csv` | 3,601 | 2016 (ICD-10) | ICD-10 code (`pcva_ucod_icd`) |
| `train22_es.csv` | 380 | 2022 (ICD-11) | Free text (`pcva_ucod`) |
| `train22_ng.csv` | 5,474 | 2022 (ICD-11) | ICD-11 code (`pcva_icd10`, aliased to `pcva_ucod_icd`) |

(Row counts above are a current snapshot — these files are working data, not version-pinned, so they can drift. `train22_ng.csv` is the renamed former `train_2022_ng-1.csv`; the separate free-text-coded `train_2022_ng-2.csv` from the v1.2.0 run below is not part of the current fileset. The quality-filter counts below are frozen to that specific v1.2.0 run.)

Before a record is used for training, `DataPreprocessor._prepare_training_data()` runs it through several checks (all counts below are from the actual v1.2.0 run, see `reports/v1.2.0/training_audit_report.json`):

1. **Missing/unknown cause label** — blank, `"unknown"`, `"unspecified"`, etc. → **287** dropped.
2. **WHO causelist mapping failure** — the raw ICD code or free-text cause couldn't be matched to a WHO standardised cause (`pcva_who_cod` stays null) → **364** dropped. This step used to discard **4,903** rows (41% of the dataset) because `train_2022_ng-1.csv`'s ICD column (`pcva_icd10`) wasn't aliased to the name the pipeline looks for, so it silently fell back to free-text matching on granular clinical labels ("Other severe and complicated plasmodium falciparum malaria") that the WHO causelist matcher can't resolve. Fixed by adding the alias in `instrument_dictionary.py`'s `TARGET_ALIASES`.
3. **Demographic-cause plausibility filter** (new) — drops records where the assigned cause is biologically implausible for the decedent's recorded sex, e.g. a maternal/pregnancy cause on a male decedent, or "Male reproductive neoplasms" on a female decedent → **23** dropped.
4. **vman_dq data-quality filter** (new) — calls [`vman_dq.compute_ici()`](https://github.com/vman-tool/vman3_dq) directly (not reimplemented) to drop records where the raw interview data itself is contradictory on a pregnancy/maternal-vs-sex question (rule `C5`), plus any record in vman_dq's own "Critical" ICI tier (< 70%) → **1** dropped.
   - vman_dq's ICI rule set was redesigned after this integration was first built: `id10109`/`id10110` (whether a delivered baby moved/breathed after birth - stillbirth/live-birth questions) were originally mischecked against sex under the old rule "C7", producing ~400 false violations per ~12k rows (virtually all genuine male neonatal deaths). ICI's rules are now C1-C9 with different definitions - `C5` is the current pregnancy/maternal-vs-sex check (5 hand-verified fields), and the old id10109/id10110 mischeck is fixed by checking them against neonatal status instead, as part of the new `C4` (neonate-only questions). See `vman_dq`'s own README/docstring for the current rule definitions.
5. **Rare-cause clustering** — causes with fewer than `--min_vc` (default 130) records are grouped into WHO-hierarchy clusters (e.g. `cluster_neonatal_causes_of_death`) rather than dropped, so rare causes still contribute training signal → 42 causes clustered into 12 cluster groups.

Net: **12,044** input rows → **11,369** used for training (94.4%).

---

## Project Structure

```
vman_ml/              ← repo root
  setup.py            ← pip packaging (install with: pip install .)
  train.py            ← model training script
  predict.py          ← standalone prediction script
  vman_ml/            ← Python package (imported by VMan3 backend)
    __init__.py
    processing.py     ← VA data preprocessor + training data-quality filters
    prediction.py     ← CCVAPredictor class
    instrument_dictionary.py  ← detects WHO instrument version (2016/2022)
    mapcauselist.py   ← ICD/text → WHO cause label mapping
    label_audit.py    ← cause label QC
    narrative.py      ← narrative-text embeddings (id10476/id10477/id10479/id10436) -
                         narrative-less records get an all-zero vector + a 0/1
                         presence flag, not the model's own encoding of "" (see
                         module docstring: keeps narrative a pure supplement -
                         harmless when absent, informative when present)
    shap_report.py    ← global SHAP figures saved after training (see Training below)
    training.py       ← training utilities
    resources/        ← lookup files (packaged with pip install) PLUS the
                         gitignored training CSVs (not packaged) — see
                         "Training Data & Quality Filters" above
      va_instr_2016.xlsx
      va_instr_2022.xlsx
      who_target_list.py   ← WHO PCVA causelist (Python module, not JSON/CSV —
                              see comment in the file for why)
      dictionaries/         ← cached per-version instrument dictionaries
      train16_tz.csv        ← training data, gitignored (2016 instrument, Tanzania)
      train22_es.csv        ← training data, gitignored (2022 instrument, Eswatini)
      train22_ng.csv        ← training data, gitignored (2022 instrument, Nigeria)
  reports/
    v1.2.0/           ← EVERYTHING one training run produces, gitignored,
                         regenerate locally via the Training command below -
                         one self-contained folder per --report-version,
                         including the model file itself (no separate
                         top-level models/ directory)
      vman_ccva.pkl             ← combined 2016+2022 model (standard name -
                                    this is the one deployed into VMan3, see
                                    "Deployment in VMan3" below)
      holdout_test_results.json
      training_audit_report.json
      cv_results.json
      who_mapping.xlsx          ← only with -e/--export-mapping
      training_summary.md       ← human-readable Markdown digest of the three
                                   JSON files above (tables, not raw JSON)
      shap_feature_importance.png, shap_narrative_contribution.png, ...
    v1.3.6/
      v1.3.6-lodo-es/   ← a --lodo-holdout or --no-narrative-embedding
      v1.3.6-no-narrative/  validation run, nested under its base version
                              via a --report-version containing '/' - each
                              is itself a complete, self-contained folder
                              with the same contents as above
```

---

## Training

```bash
python3 train.py \
    --input vman_ml/resources/train16_tz.csv vman_ml/resources/train22_es.csv \
            vman_ml/resources/train22_ng.csv \
    --report-version v1.2.0 \
    --export-mapping \
    --verbose
```

This saves *everything* the run produces — `cv_results.json`, `training_audit_report.json`, `holdout_test_results.json`, `training_summary.md`, the SHAP figures, the `who_mapping.xlsx` audit workbook (with `-e`/`--export-mapping`), and the trained model file itself (`vman_ccva.pkl` / `ccva_model*.pkl`) — to one self-contained folder, `reports/v1.2.0/`. There is no separate `models/` output directory to manage; `--export-mapping` no longer takes a path either, since it always lands in this same folder. Omit `--report-version` and everything goes to `reports/` directly.

A `training_summary.md` is also written alongside them — a single Markdown file with the same information as those three JSON files, as tables: the data-pipeline/drop-reason counts, the model comparison (CV/validation scores per candidate model), validation and hold-out metrics, and a per-cause precision/recall/F1/AUROC table on the hold-out set (worst 15 shown, rest collapsed). Easier to read than the raw JSON when you just want to check how a run went.

Validation and hold-out metrics also include a macro-AUROC headline number (`auroc_macro` in `cv_results.json`/`holdout_test_results.json`) and a per-cause AUROC column (`auroc_per_class`), both one-vs-rest. Per-class AUROC is computed per class independently (not via a single `multi_class='ovr'` call) so one cause with too few hold-out records to define an ROC curve (no positive, or no negative, examples in that split - genuinely possible given some clusters have single-digit support) is just excluded from that cause's row (shown as `n/a` in the table) rather than failing the whole metric.

### Generating a report without retraining

`training_summary.md` can be (re)generated on its own from an existing report directory, without re-running `train.py`:
```bash
python3 -m vman_ml.report reports/v1.2.0
```
This is useful after manually editing a JSON report, or if `training_summary.md` predates a change to how it's rendered. `reports/v1.2.0` can be any directory containing `training_audit_report.json`, `cv_results.json`, and/or `holdout_test_results.json` — missing files are skipped rather than erroring.

Additional options:
```bash
python3 train.py \
    --input vman_ml/resources/train16_tz.csv vman_ml/resources/train22_es.csv \
            vman_ml/resources/train22_ng.csv \
    --report-version v1.2.0 \
    --verbose \
    --min_vc 50
```

The target column can be `pcva_ucod` (raw text) or `pcva_who_cod` (default — WHO standardised cause; requires an ICD or free-text cause column so `map_causelist`/`map_ucod_text_to_who` can populate it). After training, the model is saved alongside the rest of this run's output in its `reports/<version>/` folder (see `--report-version` above) — not a separate `models/` directory.

### Short flags

Every frequently-used option also has a short form (both work identically):

| Short | Long |
|---|---|
| `-i` | `--input` |
| `-v` | `--verbose` |
| `-e` | `--export-mapping` |
| `-r` | `--report-version` |
| `-a` | `--audit_report` |
| `-t` | `--target` |
| `-V` | `--version` |
| `-l` | `--label-audit` |

The example above, written with short flags:
```bash
python3 train.py -i vman_ml/resources/train16_tz.csv vman_ml/resources/train22_es.csv \
                     vman_ml/resources/train22_ng.csv \
    -r v1.2.0 -e -v
```

The remaining options (`--min_vc`, `--na_threshold`, `--taxonomy_file`, `--llm-review`, `--audit-top-n`, `--audit-cv-folds`, `--no-confirmation-weights`, `--no-narrative-embedding`, `--lodo-holdout`, `--ood-entropy-threshold`) are long-form only — see `train.py --help` for the full list.

### A generic run vs. a validation run

The command above — all `--input` datasets combined, narrative embeddings on, a random 80/20 stratified hold-out — is the **generic run**: it is what produces the model actually deployed into VMan3 (see "Deployment in VMan3" below), and what the headline numbers at the top of this README describe.

`--no-narrative-embedding` and `--lodo-holdout` below do not change that generic run; they add two **separate, additional validation runs** you can launch against the same `--input` set to stress-test a specific concern (does the narrative block carry real signal or mostly dataset-identity leakage? does the model generalise to a country left out of training entirely?). Give a validation run a `--report-version` *nested* under the base version it is validating, by including a `/` — e.g. `v1.3.6/v1.3.6-no-narrative` — so it lands in its own folder alongside, not inside, the generic run's own output, and is unambiguous about which base version it is a check against.

#### Narrative Ablation

`--no-narrative-embedding` trains with the narrative-embedding block (Section 2.4 of the manuscript; `vman_ml/narrative.py`) skipped entirely, producing a structured-features-only model. Run it once with the flag and compare against a generic run's hold-out metrics on the same `--input` set:

```bash
python3 train.py \
    --input vman_ml/resources/train16_tz.csv vman_ml/resources/train22_es.csv \
            vman_ml/resources/train22_ng.csv \
    --no-narrative-embedding \
    --report-version v1.3.6/v1.3.6-no-narrative \
    --verbose
```

This saves to `reports/v1.3.6/v1.3.6-no-narrative/`, alongside the generic `reports/v1.3.6/` run it is validating. A large hold-out accuracy/macro-F1 drop without the narrative block suggests it carries real clinical signal; a small drop (or one concentrated in classes where narrative-embedding content was separately found to predict source dataset rather than cause of death — see the manuscript's Section 2.4) is a flag that some of its apparent contribution is a dataset-identity shortcut rather than something that would generalise to a new deployment.

#### Leave-One-Dataset-Out (LODO) Validation

`--lodo-holdout PATH` excludes one `--input` dataset from training entirely and evaluates on *all* of its rows (not a random 20% slice of it) — the closest proxy this pipeline has for "how would this model do in a country it has never seen," without actually having a fourth country's data available. `PATH` must be one of the paths also given to `--input`; training uses only the remaining dataset(s).

```bash
# Train on Tanzania + Nigeria, test on all of Eswatini
python3 train.py \
    --input vman_ml/resources/train16_tz.csv vman_ml/resources/train22_es.csv \
            vman_ml/resources/train22_ng.csv \
    --lodo-holdout vman_ml/resources/train22_es.csv \
    --report-version v1.3.6/v1.3.6-lodo-es \
    --verbose
```

Run it once per country (swap `--lodo-holdout` to each of the three paths in turn, with its own nested `--report-version`, e.g. `v1.3.6/v1.3.6-lodo-ng`, `v1.3.6/v1.3.6-lodo-tz`) to get a full cross-country generalisation picture rather than a single data point. Expect LODO hold-out metrics to run meaningfully below a generic run's pooled figures — that gap is the honest cost of the dataset-identity shortcuts the leakage mitigation (Section 2.5 of the manuscript) is specifically trying to prevent the model from relying on; a LODO run with metrics close to the pooled hold-out's would be the stronger, more reassuring result.

Internally, `--lodo-holdout` reuses the exact feature-selection and preprocessing path a generic run takes, with one adjustment: the held-out dataset's feature columns are forced to match training's own final column list exactly (`_prepare_training_data(..., skip_na_column_drop=True)` in `vman_ml/processing.py`) rather than being independently re-derived from the held-out set's own per-cause missingness. Without that, a held-out country's much smaller per-cause sample sizes trigger `_dropcols_by_threshold`'s NA-ratio column drop differently than training did, producing a silently different — and silently misleading — feature set between the two.

### OOD Entropy Threshold: Default and Manual Override

Every run computes a normalised-Shannon-entropy out-of-distribution threshold from its own internal validation split (the 97th percentile of per-record entropy — see `ModelTrainer.train()` in `vman_ml/training.py`). This is the **primary OOD signal** the saved model ships with, and it has a known, confirmed problem: that validation split comes from quality-filtered training data, which is far cleaner (lower-entropy) than real field submissions. On v1.3.5 this auto-computed basis gave **0.398**, and in production that produced a **44.5% OOD rate on live field data**, against a design target of about 3%. Recalibrating directly against 4,589 real field submissions (not training data) gave **0.629**, which matched the design target.

Because of that confirmed gap, **`train.py` defaults `--ood-entropy-threshold` to 0.629**, not the pipeline's own auto-computed figure:

```bash
python3 train.py --input ... --report-version v1.3.7   # uses 0.629 unless overridden
```

- `--ood-entropy-threshold <float>` sets the value saved into the model artifact directly — no more manually patching a saved `.pkl`'s `ood_entropy_threshold` field by hand, which is how 0.629 was first applied to v1.3.5.
- Pass `--ood-entropy-threshold -1` to fall back to this run's own auto-computed (validation-split) figure instead — the pre-v1.3.6 behaviour, useful if you have a specific reason to trust this run's own split over the 0.629 baseline (e.g. after collecting a fresh, larger field-data recalibration sample).
- Whichever value is in effect, the run's own auto-computed figure is **always** also computed and saved — as `ood_entropy_threshold_auto_computed` in both `training_audit_report.json` and the model artifact itself — purely so you can see, at a glance, how far apart the two are for *this* retrain. A wide gap is a signal worth another field-data recalibration pass, the same way the original 0.398 → 0.629 gap was found.
- **0.629 is a starting point informed by one calibration sample against one model version, not a permanently-correct constant.** It is expected to need periodic re-validation against fresh field data as the model, training data, or deployment population changes — the override flag exists specifically so that's a one-line training-time change instead of another manual `.pkl` patch.

**RandomForest** searches hyperparameters with `HalvingRandomSearchCV` (5-fold CV, 10 initial candidates by default, successive-halving — see [scikit-learn's docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.HalvingRandomSearchCV.html)): weaker candidates are eliminated early on a small sample of the training data, and only survivors are refit on progressively larger samples, substantially cheaper than giving every candidate a full 5-fold fit on the whole set.

**XGBoost** uses plain `RandomizedSearchCV` instead (`_SEARCH_CLASS` in `vman_ml/training.py`) - *not* an oversight, a deliberate exception. XGBoost's sklearn wrapper hard-errors ("Invalid classes inferred from unique values of `y`") when it sees a different class set across fits on the same estimator instance, and with this project's long-tailed multiclass target (some causes have single-digit training support even after clustering), different small halving sub-samples/CV folds easily end up missing different rare classes - XGBoost then crashes on every fit while RandomForest sails through, silently disqualifying XGBoost from the model comparison entirely rather than losing it fairly. (This is exactly what happened in one real run: `comparison_report_` came back with only `RandomForest` in it, with noticeably worse metrics than XGBoost normally gets - confirmed by reproducing the crash directly, then confirming XGBoost wins again, by a wide margin, once given a plain `RandomizedSearchCV`.)

Training prints a live progress line per model — fit count and elapsed time, so a multi-minute search doesn't look hung. RandomForest's line has no percentage (successive halving's real fit count isn't known upfront); XGBoost's does, since `RandomizedSearchCV`'s fit count is a fixed `candidates × folds`.

Timing is also recorded: per-model fit time in `cv_results.json`/`holdout_test_results.json` (`comparison.<model>.fit_seconds`), and in `training_audit_report.json`, `training_seconds` (hyperparameter search only) and `total_run_seconds` (the whole run — data loading, preprocessing, narrative embeddings, search, evaluation). `training_summary.md` renders both under a "Timing" section.

After training, two global SHAP figures are saved to the report directory and embedded in `training_summary.md`: `shap_feature_importance.png` (top 20 features by mean |SHAP value|, computed with `shap.TreeExplainer` on a sample of up to 500 hold-out records) and `shap_narrative_contribution.png` (the narrative-embedding block's combined contribution vs. everything else — see `vman_ml/shap_report.py`). This needs `matplotlib`, now a regular dependency; it's a reporting extra and never fails the training run itself if `shap`/`matplotlib` are unavailable.

Global feature importance averages over every record, which hides real differences — verbal autopsy predictors genuinely vary by who died of what (a neonate's prediction leans on prematurity/birth-complication fields, an adult's on chronic-disease history, an injury death on external-cause narrative). So three more figures are generated per sub-group, stratified by:
- **age group** — Adult / Child / Neonate (from the `isadult`/`ischild`/`isneonatal` feature flags)
- **sex** — Male / Female (from `id10019`)
- **cause group** — each WHO major cause category present with enough support (`pcva_who_major`, e.g. "Infectious and parasitic diseases," "External causes of death," "Neonatal causes of death" — only available on multi-dataset/combined runs, since only `combine_datasets()` computes it before the hold-out split)

This deliberately stops at these groupings rather than going per individual cause class (31+ classes, many with single-digit hold-out support — too sparse for a stable SHAP estimate, same concern as the per-class AUROC exclusion above). Any group with fewer than 20 hold-out records is skipped outright rather than plotted misleadingly. These are saved as `shap_<axis>_<group>.png` and embedded in `training_summary.md` under a collapsible "Stratified SHAP Feature Importance" section, one `<details>` block per axis (collapsed by default — a full run can produce a dozen cause-group panels).

---

## Standalone Prediction

`--model` accepts either a specific `.pkl` file or a directory (it auto-discovers the right file inside) — point it at a run's `reports/<version>/` folder:
```bash
python3 predict.py --model reports/v1.3.6/vman_ccva.pkl --input va_test.csv --output results.csv --verbose
```

Relax the Don't-Know (DK) threshold:
```bash
python3 predict.py --model reports/v1.3.6/ --input va_test.csv --dk-threshold 1.0
```

Relax both DK and out-of-distribution (OOD) thresholds:
```bash
python3 predict.py --model reports/v1.3.6/ --input va_test.csv --dk-threshold 1.0 --ood-threshold 0.05
```

---

## Deployment in VMan3

The Python package (code + data files) is installed in the VMan3 backend via pip:

```
git+https://github.com/vman-tool/vman3_ml.git@v1.0.0
```

The **model file (`.pkl`) is NOT distributed through pip** — it is maintained separately in the VMan3 backend under `backend/app/ccva/ml_models/ccva_model_combined.pkl`. This allows the model to be updated independently of the code without rebuilding the Docker image. (That backend-side filename is the backend's own internal convention, unrelated to this repo's output name below — the admin panel upload endpoint saves whatever `.pkl` you upload to that fixed internal path regardless of what it was named when you uploaded it, so renaming this repo's output requires no backend change.)

### Model update workflow

1. Retrain: `python3 train.py ... --report-version vX.Y.Z` → new `reports/vX.Y.Z/vman_ccva.pkl`
2. Upload the new `.pkl` via the VMan3 admin panel (Settings → Configurations → VMan ML) — the upload form asks for Version, Notes, Accuracy, F1 macro, F1 weighted, CV F1 macro, Training samples, and Test samples. All of these are collected in one place at the top of `training_summary.md`, under **"Model Upload Info"**, ready to copy into the form (Notes is a short auto-drafted summary — edit it before uploading, it's not meant to be pasted verbatim).
3. The admin panel archives the old model and updates `model_registry.json` automatically
4. **Restart the backend (and any Celery workers)** — the backend caches the loaded model in memory per worker process, keyed by file path, and the upload only overwrites the file on disk. A worker that already loaded a model for that path keeps serving the *old* one in memory until it restarts; there's no live-reload.

The same six numeric fields (accuracy, f1_macro, f1_weighted, auroc_macro, cv_f1_macro, n_training_samples, n_test_samples) are also embedded directly in the saved `.pkl` itself, under `artifacts['metrics']` (see `ModelTrainer.save_model()`) — so if the backend's upload endpoint is ever changed to read them from the file instead of trusting the manually-typed form, that data is already there and won't drift from what's actually in the file. Not implemented backend-side yet.

### Code update workflow

1. Update code in this repo and push a new tag (e.g. `v1.2.0`)
2. Update the tag in `backend/requirements.txt`
3. Rebuild the Docker image

---

## Fine-Tuning Considerations (LoRA / QLoRA)

LoRA/QLoRA adapt a pretrained *neural network's* weight matrices cheaply (low-rank
adapters, optionally over a 4-bit-quantized base) instead of updating all its
weights. They don't apply uniformly across this pipeline — the two trained
components are architecturally different:

- **XGBoost / RandomForest (the actual cause-of-death classifier)** — trees,
  no weight matrices, nothing for LoRA to attach to. The nearest equivalent
  goal (cheap adaptation to new data without refitting from scratch) is
  XGBoost's own warm-start (`xgb_model=`, continuing to boost an existing
  model on new rows) — same goal, unrelated mechanism. Relevant once a 4th
  country's data arrives and a full `RandomizedSearchCV` refit feels wasteful.
- **The narrative embedder** (`paraphrase-multilingual-MiniLM-L12-v2` in
  `vman_ml/narrative.py`) — this *is* a transformer, currently used entirely
  frozen as a generic multilingual sentence encoder. This is the one place
  LoRA is actually relevant: the model has no notion of "cause of death", it
  just measures generic paraphrase similarity. Fine-tuning it on this
  project's own (narrative text, WHO cause label) pairs — already available
  in the training data — could produce embeddings that cluster by clinical
  similarity instead of surface wording.

  LoRA is arguably a *better* fit here than full fine-tuning precisely
  because the labeled-narrative set is small relative to the model's original
  pretraining corpus (measured: only ~7,100 unique non-empty narratives
  across the full TZ+ES+NG set) — full fine-tuning on that little data risks
  catastrophic forgetting of the base model's general multilingual knowledge,
  while LoRA's constrained low-rank updates are specifically suited to narrow
  domain adaptation without damaging it. QLoRA's quantization benefit doesn't
  matter here — MiniLM-L12 is only ~118M params, already cheap to run at full
  precision on CPU.

  Not yet implemented — would need a training objective (classification or
  contrastive loss on cause labels), a split for the embedder's own
  training/validation that doesn't leak into the downstream XGBoost
  evaluation, and a controlled comparison against the frozen-embedding
  baseline (e.g. via `shap_narrative_contribution.png`, see Training below)
  to confirm it actually improves downstream macro-F1 before adopting it.

---

## Installation (development)

This repo has its own virtual environment, separate from the VMan3 backend's.
Always activate `vman_ml/.venv` (not the backend's) before running `train.py`
or `predict.py` — check with `which python3` if unsure.

```bash
cd /path/to/vman3_ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pinned third-party deps
pip install -e .                  # installs this package itself, editable
```

`requirements.txt` pins the exact versions known to work (including
`vman_dq`, pulled from its git tag). Reinstalling from it should reproduce
the environment exactly, without re-resolving newer releases.

If you add or upgrade a dependency, update `pyproject.toml`'s `dependencies`
list first, then regenerate the pin file from the active venv:

```bash
pip freeze | grep -v '^-e ' > requirements.txt
```

(the `-e git+...#egg=vman_ml` self-reference that `pip freeze` adds for the
editable install should be dropped — the package is installed separately via
`pip install -e .` above, not from `requirements.txt`).
