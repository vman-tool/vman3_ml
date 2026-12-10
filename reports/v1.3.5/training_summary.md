# Training Summary — v1.3.5

## Model Upload Info

For reference - the admin panel reads all of this (including Notes) directly from the uploaded .pkl's own embedded metadata; nothing here needs to be retyped.

| Field | Value |
|---|---|
| Version | v1.3.5 |
| Notes | Combined model trained on 3 input file(s) (2016_tz, 2022_es, 2022_tz); 9227 rows after quality filtering; best model: XGBoost. |
| Accuracy | 0.8564 |
| F1 macro | 0.8141 |
| F1 weighted | 0.8529 |
| CV F1 macro | 0.8206 |
| Training samples | 7381 |
| Test samples | 1846 |

## Inputs
- Input files: vman_ml/resources/train16_tz.csv, vman_ml/resources/train22_es.csv, vman_ml/resources/train22_ng.csv
- Target column: `pcva_who_cod`
- Instrument version(s): 2016_tz, 2022_es, 2022_tz
- Feature count: 339

## Data Pipeline
| Stage | Rows |
|---|---|
| Input rows | 9455 |
| After quality filter | 9402 |
| After rare-cause clustering | 9402 |
| Final rows used for training | 9227 |

### Rows dropped, by reason
| Reason | Rows dropped |
|---|---|
| Missing/unknown cause label | 0 |
| WHO causelist mapping failure | 175 |
| Demographic-cause implausibility | 52 |
| vman_dq pregnancy/sex contradiction | 1 |
| vman_dq low ICI (< 70%) | 0 |

Kept as a genuine 'Unknown and ill-defined cause of death' training example (no longer dropped - see processing.py's quality filter): 287 rows.

vman_dq ICI: 9403 rows scored, mean ICI 99.87%, rules applied: C2, C3, C4, C5

**Rare-cause clustering:** 42 causes grouped into 13 cluster group(s) (causes below `--min_vc` records).

## Model Comparison (internal validation split)
| Model | CV Macro-F1 | Val Accuracy | Val Macro-F1 | Fit Time (s) |
|---|---|---|---|---|
| XGBoost | 0.8206 | 0.8795 | 0.8539 | 1273.7 |
| RandomForest | 0.6874 | 0.7657 | 0.7491 | 30.9 |

**Selected model:** XGBoost

## Timing
| Phase | Duration |
|---|---|
| Hyperparameter search (model fitting only) | 21m44s |
| Total run (data load, preprocessing, embeddings, search, eval) | 22m09s |

## Validation Results
| Metric | Value |
|---|---|
| Records | 1477 |
| Accuracy | 0.8795 |
| Macro-F1 | 0.8539 |
| Weighted-F1 | 0.8772 |
| Macro-AUROC | 0.9946 |

## Hold-out Test Results (20%, never seen during training)
| Metric | Value |
|---|---|
| Records | 1846 |
| Accuracy | 0.8564 |
| Macro-F1 | 0.8141 |
| Weighted-F1 | 0.8529 |
| Macro-AUROC | 0.9942 |

### Per-cause performance on hold-out (worst 15 by F1)
| Cause | Precision | Recall | F1 | AUROC | Support |
|---|---|---|---|---|---|
| cluster_nutritional_and_endocrine_disorders | 0.000 | 0.000 | 0.000 | 0.979 | 5 |
| cluster_mental_and_nervous_system_disorders | 0.889 | 0.471 | 0.615 | 0.987 | 17 |
| cluster_diseases_of_the_circulatory_system | 0.615 | 0.727 | 0.667 | 0.995 | 22 |
| Acute respiratory infection, including pneumonia | 0.778 | 0.598 | 0.676 | 0.964 | 82 |
| Pregnancy-induced hypertension | 0.806 | 0.625 | 0.704 | 0.994 | 40 |
| Diabetes mellitus | 0.950 | 0.633 | 0.760 | 0.998 | 30 |
| Unknown and ill-defined cause of death | 0.680 | 0.879 | 0.767 | 0.994 | 58 |
| cluster_renal_disorders | 0.833 | 0.714 | 0.769 | 0.999 | 14 |
| cluster_infectious_and_parasitic_diseases | 0.846 | 0.710 | 0.772 | 0.982 | 31 |
| cluster_gastrointestinal_disorders | 0.842 | 0.727 | 0.780 | 0.992 | 22 |
| Other and unspecified maternal cause | 0.756 | 0.810 | 0.782 | 0.996 | 42 |
| Sepsis | 0.917 | 0.688 | 0.786 | 0.995 | 32 |
| Measles | 0.857 | 0.738 | 0.793 | 0.984 | 65 |
| Sickle cell with crisis | 0.864 | 0.760 | 0.809 | 0.997 | 25 |
| cluster_neoplasms | 0.900 | 0.750 | 0.818 | 0.997 | 48 |

<details><summary>All causes</summary>

| Cause | Precision | Recall | F1 | AUROC | Support |
|---|---|---|---|---|---|
| cluster_nutritional_and_endocrine_disorders | 0.000 | 0.000 | 0.000 | 0.979 | 5 |
| cluster_mental_and_nervous_system_disorders | 0.889 | 0.471 | 0.615 | 0.987 | 17 |
| cluster_diseases_of_the_circulatory_system | 0.615 | 0.727 | 0.667 | 0.995 | 22 |
| Acute respiratory infection, including pneumonia | 0.778 | 0.598 | 0.676 | 0.964 | 82 |
| Pregnancy-induced hypertension | 0.806 | 0.625 | 0.704 | 0.994 | 40 |
| Diabetes mellitus | 0.950 | 0.633 | 0.760 | 0.998 | 30 |
| Unknown and ill-defined cause of death | 0.680 | 0.879 | 0.767 | 0.994 | 58 |
| cluster_renal_disorders | 0.833 | 0.714 | 0.769 | 0.999 | 14 |
| cluster_infectious_and_parasitic_diseases | 0.846 | 0.710 | 0.772 | 0.982 | 31 |
| cluster_gastrointestinal_disorders | 0.842 | 0.727 | 0.780 | 0.992 | 22 |
| Other and unspecified maternal cause | 0.756 | 0.810 | 0.782 | 0.996 | 42 |
| Sepsis | 0.917 | 0.688 | 0.786 | 0.995 | 32 |
| Measles | 0.857 | 0.738 | 0.793 | 0.984 | 65 |
| Sickle cell with crisis | 0.864 | 0.760 | 0.809 | 0.997 | 25 |
| cluster_neoplasms | 0.900 | 0.750 | 0.818 | 0.997 | 48 |
| Severe malnutrition | 0.913 | 0.750 | 0.824 | 0.998 | 28 |
| Birth asphyxia | 0.842 | 0.828 | 0.835 | 0.997 | 58 |
| Neonatal sepsis | 0.885 | 0.818 | 0.850 | 0.998 | 66 |
| Obstetric haemorrhage | 0.806 | 0.912 | 0.856 | 0.996 | 91 |
| cluster_pregnancy_childbirth_and_puerperium_related_disorders | 0.897 | 0.839 | 0.867 | 0.999 | 31 |
| Other and unspecified cardiac disease | 0.811 | 0.935 | 0.869 | 0.995 | 124 |
| Malaria | 0.821 | 0.960 | 0.885 | 0.989 | 348 |
| cluster_non_communicable_diseases | 0.818 | 1.000 | 0.900 | 1.000 | 9 |
| cluster_respiratory_disorders | 1.000 | 0.842 | 0.914 | 0.993 | 19 |
| Diarrheal diseases | 0.926 | 0.904 | 0.915 | 0.996 | 167 |
| Pregnancy-related sepsis | 1.000 | 0.862 | 0.926 | 0.998 | 29 |
| Pulmonary tuberculosis | 0.982 | 0.885 | 0.931 | 0.998 | 61 |
| cluster_neonatal_causes_of_death | 0.909 | 0.962 | 0.935 | 1.000 | 52 |
| HIV/AIDS related death | 0.953 | 0.931 | 0.942 | 0.999 | 130 |
| cluster_external_causes_of_death | 0.913 | 0.977 | 0.944 | 1.000 | 43 |
| Road traffic accident | 0.977 | 0.977 | 0.977 | 1.000 | 43 |
| Assault | 1.000 | 1.000 | 1.000 | 1.000 | 10 |
| cluster_stillbirths | 1.000 | 1.000 | 1.000 | 1.000 | 4 |

</details>

## SHAP Feature Importance

**Global feature importance**

![Global feature importance](shap_feature_importance.png)

**Narrative embeddings vs. other features**

![Narrative embeddings vs. other features](shap_narrative_contribution.png)

## Stratified SHAP Feature Importance

Feature importance split by sub-group — verbal autopsy predictors genuinely differ by who died of what (e.g. neonates vs. adults, or infectious vs. external-cause deaths). Collapsed by default; expand an axis to see its per-group panels.

<details><summary>Age Group</summary>

**Adult**

![Adult — Age Group](shap_age_group_adult.png)

**Child**

![Child — Age Group](shap_age_group_child.png)

**Neonate**

![Neonate — Age Group](shap_age_group_neonate.png)

</details>

<details><summary>Sex</summary>

**Male**

![Male — Sex](shap_sex_male.png)

**Female**

![Female — Sex](shap_sex_female.png)

</details>

<details><summary>Cause Group</summary>

**Pregnancy-, childbirth- and puerperium-related disorders**

![Pregnancy-, childbirth- and puerperium-related disorders — Cause Group](shap_cause_group_pregnancy_childbirth_and_puerperium_related_disorders.png)

**Infectious and parasitic diseases**

![Infectious and parasitic diseases — Cause Group](shap_cause_group_infectious_and_parasitic_diseases.png)

**Neoplasms**

![Neoplasms — Cause Group](shap_cause_group_neoplasms.png)

**Diseases of the circulatory system**

![Diseases of the circulatory system — Cause Group](shap_cause_group_diseases_of_the_circulatory_system.png)

**Neonatal causes of death**

![Neonatal causes of death — Cause Group](shap_cause_group_neonatal_causes_of_death.png)

**External causes of death**

![External causes of death — Cause Group](shap_cause_group_external_causes_of_death.png)

**Unknown and ill-defined**

![Unknown and ill-defined — Cause Group](shap_cause_group_unknown_and_ill_defined.png)

**Nutritional and endocrine disorders**

![Nutritional and endocrine disorders — Cause Group](shap_cause_group_nutritional_and_endocrine_disorders.png)

**Gastrointestinal disorders**

![Gastrointestinal disorders — Cause Group](shap_cause_group_gastrointestinal_disorders.png)

</details>
