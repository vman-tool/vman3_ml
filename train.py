#!/usr/bin/env python3
# vman3_ml/train.py
# sentence_transformers/PyTorch and XGBoost both ship libomp; on macOS,
# merely *importing* torch (whether or not it's ever used) loads its bundled
# OpenMP runtime, and that alone is enough to crash a later multi-threaded
# XGBoost .fit() with "OMP: Error #179: Function pthread_mutex_init failed" -
# confirmed directly. This process now never imports torch at all: narrative
# embedding runs in an isolated spawned subprocess (see
# NarrativeEmbedder.embed_isolated()), so OMP_NUM_THREADS no longer needs to
# be pinned to 1 here - XGBoost's own nthread=4 (vman_ml/training.py,
# benchmarked directly on this project's data: faster than both 1 and
# 8/14 threads) is what actually governs its thread count.
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('HF_HUB_VERBOSITY', 'error')

from vman_ml.processing import DataPreprocessor
from vman_ml.training import ModelTrainer
from vman_ml.mapcauselist import export_mapping_excel
from vman_ml.label_audit import LabelAuditor, build_feature_labels
from vman_ml.report import generate_markdown_summary, build_notes
from vman_ml.shap_report import generate_shap_figures, generate_stratified_shap_figures
import argparse
import pandas as pd
import numpy as np
import sys
import os
import json
import time
from pathlib import Path
from sklearn.model_selection import train_test_split as _holdout_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(
        description='CCVA Model Training — supports single or multiple input datasets.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single dataset (version auto-detected from filename)
  python train.py --input data/va_2016_tz.csv

  # Multiple datasets — trains one unified model across versions
  python train.py --input data/va_2016_tz.csv data/va_2022_ng.csv data/va_2022_es.csv

  # Override version for a single dataset
  python train.py --input data/va_2016_tz.csv --version 2016
""",
    )
    parser.add_argument('-i', '--input', required=True, nargs='+',
                        help='Path(s) to training CSV file(s). When multiple paths are '
                             'given a single unified model is trained on the combined data.')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    parser.add_argument('--min_vc', type=int, default=130,
                        help='Minimum value counts for the target value')
    parser.add_argument('--na_threshold', type=float, default=0.7,
                        help='Threshold for dropping NA columns per cause group')
    parser.add_argument('--taxonomy_file',
                        help='Path to an explicit cause taxonomy JSON file')
    parser.add_argument('-a', '--audit_report', default='reports/training_audit_report.json',
                        help='Advanced override for where the pre-training audit report '
                             'JSON is written. Normally left alone - use --report-version '
                             'instead, which derives this (and the model file and every '
                             'other report output) automatically.')
    parser.add_argument('-r', '--report-version',
                        help='Version tag for this run, e.g. v1.3.6. Everything this run '
                             'produces - training_audit_report.json, cv_results.json, '
                             'holdout_test_results.json, training_summary.md, the SHAP '
                             'figures, who_mapping.xlsx (with -e), and the trained model '
                             'file itself (vman_ccva.pkl / ccva_model*.pkl) - is saved to '
                             'reports/{version}/, a single self-contained folder. Pass a '
                             "path containing '/' to nest a --no-narrative-embedding or "
                             '--lodo-holdout validation run under its base version\'s '
                             'folder, e.g. "-r v1.3.6/v1.3.6-lodo-es" saves to '
                             'reports/v1.3.6/v1.3.6-lodo-es/ rather than its own top-level '
                             'reports/ entry. Omit this and everything goes to reports/ '
                             'directly.')
    parser.add_argument('-V', '--version', choices=['2016', '2022'],
                        help='Override instrument version (only used for single-input training)')
    parser.add_argument('-t', '--target', default='pcva_who_cod',
                        help='Target column. Default: pcva_who_cod (WHO standardised cause). '
                             'Pass pcva_ucod to use raw cause labels.')
    parser.add_argument('-e', '--export-mapping', action='store_true',
                        help='Also export a WHO cause-mapping audit workbook before '
                             'training, as who_mapping.xlsx in this run\'s report folder '
                             '(see --report-version).')
    parser.add_argument('-l', '--label-audit', action='store_true',
                        help='Run cleanlab label quality audit after training and write '
                             'results to --audit-report directory.')
    parser.add_argument('--llm-review', action='store_true',
                        help='Send top-N cleanlab-flagged records to Claude API for a '
                             'second-opinion review (requires ANTHROPIC_API_KEY env var). '
                             'Only active when --label-audit is also set.')
    parser.add_argument('--audit-top-n', type=int, default=50,
                        help='Number of flagged records to send for LLM review (default 50).')
    parser.add_argument('--audit-cv-folds', type=int, default=5,
                        help='Cross-validation folds for cleanlab (default 5).')
    parser.add_argument('--no-confirmation-weights', action='store_true',
                        help='Disable sample-weight boosting for rows with a direct '
                             'professional-confirmation answer matching their label '
                             '(see DataPreprocessor.DEFAULT_CONFIRMATION_MAP). On by default.')
    parser.add_argument('--ood-entropy-threshold', type=float, default=0.629,
                        help="OOD entropy threshold saved into the model artifact. "
                             "Defaults to 0.629 - a value calibrated against 4,589 real "
                             "field submissions, not the training pipeline's own "
                             "97th-percentile-of-validation-split computation (which "
                             "gave 0.398 for v1.3.5 and produced a 44.5%% real-world OOD "
                             "rate against a ~3%% design target - see README 'OOD Entropy "
                             "Threshold'). The validation-split figure is still computed "
                             "every run and saved alongside it as "
                             "ood_entropy_threshold_auto_computed, for comparison. Pass "
                             "-1 to use that auto-computed figure instead (restores the "
                             "pre-v1.3.6 behaviour) once you have a reason to trust this "
                             "run's own validation split over the 0.629 baseline.")
    parser.add_argument('--no-narrative-embedding', action='store_true',
                        help='Narrative ablation: skip narrative-embedding features '
                             'entirely, producing a structured-features-only model. Run '
                             'once with this flag and once without it, on the same '
                             '--input set, with a nested --report-version (e.g. '
                             '"-r v1.3.6/v1.3.6-no-narrative"), to measure how much of '
                             'the model\'s performance (and of any dataset-identity '
                             'leakage) rides on the narrative block. See README '
                             '"Narrative Ablation".')
    parser.add_argument('--lodo-holdout', metavar='PATH',
                        help='Leave-One-Dataset-Out (LODO) mode: PATH must be one of the '
                             'paths also given to --input. That dataset is excluded from '
                             'training entirely and evaluated on in full as the hold-out '
                             'set (replacing the usual random 20%% stratified split) - '
                             'training uses only the remaining --input dataset(s). Use a '
                             'nested --report-version for each LODO run (e.g. '
                             '"-r v1.3.6/v1.3.6-lodo-es") so it lands in its own folder '
                             'under the base version rather than overwriting another '
                             'run\'s report directory. See README "Leave-One-Dataset-Out '
                             '(LODO) Validation".')

    args = parser.parse_args()

    run_start = time.time()

    # LODO mode trains on --input minus the held-out path, which is then used
    # as the entire hold-out set below instead of a random split of it.
    lodo_holdout_path = args.lodo_holdout
    if lodo_holdout_path:
        if lodo_holdout_path not in args.input:
            parser.error(
                f"--lodo-holdout {lodo_holdout_path!r} must be one of the --input paths: {args.input}"
            )
        if len(args.input) < 2:
            parser.error(
                "--lodo-holdout requires at least 2 --input datasets "
                "(one held out, one or more left to train on)"
            )
    training_input_paths = [p for p in args.input if p != lodo_holdout_path]

    if args.report_version and args.audit_report == 'reports/training_audit_report.json':
        args.audit_report = f'reports/{args.report_version}/training_audit_report.json'

    # Single output folder for everything this run produces (report JSONs,
    # training_summary.md, SHAP figures, who_mapping.xlsx, and the model
    # file itself) - computed up front, before data loading, so the
    # who_mapping.xlsx export below can use it too.
    audit_report_path = Path(args.audit_report)
    audit_report_path.parent.mkdir(parents=True, exist_ok=True)

    preprocessor = DataPreprocessor(
        verbose=args.verbose,
        min_vc=args.min_vc,
        na_threshold=args.na_threshold,
        taxonomy_path=args.taxonomy_file,
        instrument_version=args.version if len(training_input_paths) == 1 else None,
    )
    if args.no_narrative_embedding:
        # Reuses the existing "preprocessor.narrative_embedder is not None"
        # check below rather than duplicating the embedding logic.
        preprocessor.narrative_embedder = None

    # ------------------------------------------------------------------ #
    # Load and prepare data                                                #
    # ------------------------------------------------------------------ #
    if len(training_input_paths) > 1:
        # Multi-dataset: combine into one aligned DataFrame
        print(f"Multi-dataset training: {len(training_input_paths)} input files"
              + (f" (LODO holdout: {lodo_holdout_path})" if lodo_holdout_path else ""))
        combined_df, versions_used, union_feature_columns = preprocessor.combine_datasets(training_input_paths)

        if args.export_mapping:
            export_mapping_excel(combined_df, output_path=str(audit_report_path.parent / 'who_mapping.xlsx'))

        X, y = preprocessor._prepare_training_data(
            combined_df,
            target_col=args.target,
            instrument_version='combined',
            preselected_feature_columns=union_feature_columns,
        )
        preprocessor.training_instrument_versions_ = versions_used
        preprocessor.union_feature_columns_        = union_feature_columns
        _source_df = combined_df   # kept for narrative embedding below

    else:
        # Single dataset
        df = preprocessor.load_data(training_input_paths[0])
        df = preprocessor._preprocess_data(df)

        if args.export_mapping:
            export_mapping_excel(df, output_path=str(audit_report_path.parent / 'who_mapping.xlsx'))

        X, y = preprocessor._prepare_training_data(
            df,
            target_col=args.target,
            source_path=training_input_paths[0],
            instrument_version=args.version,
        )
        preprocessor.training_instrument_versions_ = [preprocessor.instrument_version]
        preprocessor.union_feature_columns_        = preprocessor.final_training_columns
        _source_df = df   # kept for narrative embedding below

    # ------------------------------------------------------------------ #
    # Narrative embeddings                                                 #
    # ------------------------------------------------------------------ #
    if preprocessor.narrative_embedder is not None:
        # Isolated (spawned subprocess), not in-process embed() - keeps
        # torch/sentence-transformers out of this process entirely, which is
        # what lets the XGBoost search below use nthread>1 safely. See
        # NarrativeEmbedder.embed_isolated()'s docstring for why that matters.
        emb_df = preprocessor.narrative_embedder.embed_isolated(_source_df)
        if emb_df is not None:
            # Align to rows that survived quality-filtering / clustering
            emb_aligned = emb_df.reindex(X.index).fillna(0.0)
            X = pd.concat([X, emb_aligned], axis=1)
            preprocessor.narrative_dims_       = emb_df.shape[1]
            preprocessor.final_training_columns = list(X.columns)
            print(f"Narrative embeddings added: {emb_df.shape[1]} dims")
        else:
            print("Narrative embedding skipped (no columns found or encoder unavailable).")
    else:
        print("Narrative embedding disabled (sentence-transformers not installed).")

    # ------------------------------------------------------------------ #
    # Audit report                                                         #
    # ------------------------------------------------------------------ #
    audit_report = {
        'input_files':                 training_input_paths,
        'lodo_holdout_file':           lodo_holdout_path,
        'narrative_embedding_enabled': preprocessor.narrative_embedder is not None,
        'target_column':               args.target,
        'instrument_versions':         preprocessor.training_instrument_versions_,
        'union_feature_count':         len(preprocessor.union_feature_columns_ or []),
        'taxonomy_file':               str(Path(preprocessor.taxonomy_path).resolve()) if preprocessor.taxonomy_path else None,
        'quality_report':              preprocessor.training_quality_report_,
        'training_audit_report':       preprocessor.training_audit_report_,
        'rare_label_mapping':          preprocessor.rare_label_mapping_,
    }
    with open(audit_report_path, 'w', encoding='utf-8') as handle:
        json.dump(audit_report, handle, indent=2, ensure_ascii=False)
    if args.verbose:
        print(f"Audit report saved to {audit_report_path}")

    # ------------------------------------------------------------------ #
    # Sample weights — boost rows with a direct professional-confirmation #
    # answer matching their own label (see compute_confirmation_sample_   #
    # weights). Computed here, on X, while it still has the raw           #
    # confirmation columns (id10142 etc.) - narrative embedding above     #
    # only adds columns, so this is unaffected either way.                #
    # ------------------------------------------------------------------ #
    sample_weight = (
        None if args.no_confirmation_weights
        else preprocessor.compute_confirmation_sample_weights(X, y)
    )

    # ------------------------------------------------------------------ #
    # Holdout split — 20% stratified, never seen during training — OR, in #
    # LODO mode, the entire dataset named by --lodo-holdout (never part   #
    # of training at all), evaluated on in full rather than split 80/20. #
    # ------------------------------------------------------------------ #
    if isinstance(y, pd.DataFrame):
        y = y.squeeze()
    y = np.array(y).ravel()

    _lodo_holdout_df = None   # kept for stratified-SHAP meta below

    if lodo_holdout_path:
        print(f"LODO mode: {lodo_holdout_path} held out entirely from training; "
              "evaluating on all of its rows instead of a random 20% split.", flush=True)
        _lodo_holdout_df, _, _ = preprocessor.combine_datasets([lodo_holdout_path])
        X_holdout_raw, y_holdout_raw = preprocessor._prepare_training_data(
            _lodo_holdout_df,
            target_col=args.target,
            # Force the exact post-drop structured feature set training ended
            # up with (final_training_columns, captured before narrative
            # embedding was concatenated into X above) - not
            # union_feature_columns_, which is pre-NA-threshold-drop and
            # would let skip_na_column_drop=False re-derive a different
            # column set from the held-out set's own (much smaller, one-
            # country) per-cause NA profile. self.instrument_version is only
            # overwritten when this arg is truthy, so passing None here
            # leaves it at whatever the training load above already set it to.
            preselected_feature_columns=preprocessor.final_training_columns,
            skip_na_column_drop=True,
            # Reuse training's own rare-cause relabeling rather than letting
            # _cluster_rare_causes recompute it from this held-out set alone
            # - with one country's ~300-400 records split across 30+ causes,
            # nearly every cause falls under min_vc, which would relabel
            # almost all of them into broad WHO buckets that don't match
            # what the trained model's label space actually is.
            fixed_rare_label_mapping=preprocessor.rare_label_mapping_,
        )
        if isinstance(y_holdout_raw, pd.DataFrame):
            y_holdout_raw = y_holdout_raw.squeeze()
        y_holdout_raw = np.array(y_holdout_raw).ravel()

        if preprocessor.narrative_embedder is not None:
            holdout_emb_df = preprocessor.narrative_embedder.embed_isolated(_lodo_holdout_df)
            if holdout_emb_df is not None:
                holdout_emb_aligned = holdout_emb_df.reindex(X_holdout_raw.index).fillna(0.0)
                X_holdout_raw = pd.concat([X_holdout_raw, holdout_emb_aligned], axis=1)

        X_train_raw, y_train_raw = X, y
        w_train_raw = sample_weight
        print(
            f"LODO split: {len(X_train_raw):,} train (all non-held-out data) / "
            f"{len(X_holdout_raw):,} test (all of {lodo_holdout_path})",
            flush=True,
        )
    elif sample_weight is not None:
        X_train_raw, X_holdout_raw, y_train_raw, y_holdout_raw, w_train_raw, _w_holdout_raw = _holdout_split(
            X, y, sample_weight, test_size=0.2, stratify=y, random_state=0,
        )
    else:
        X_train_raw, X_holdout_raw, y_train_raw, y_holdout_raw = _holdout_split(
            X, y, test_size=0.2, stratify=y, random_state=0,
        )
        w_train_raw = None
    if not lodo_holdout_path:
        print(
            f"Hold-out split: {len(X_train_raw):,} train / "
            f"{len(X_holdout_raw):,} test ({100 * len(X_holdout_raw) / len(y):.0f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # Train                                                                #
    # ------------------------------------------------------------------ #
    # -1 is the escape hatch back to the auto-computed (validation-split)
    # figure - see --ood-entropy-threshold's help text for why 0.629 is the
    # real default instead of None/auto here.
    ood_entropy_override = None if args.ood_entropy_threshold < 0 else args.ood_entropy_threshold
    trainer = ModelTrainer(verbose=args.verbose, ood_entropy_threshold_override=ood_entropy_override)
    trainer.train(X_train_raw, y_train_raw, sample_weight=w_train_raw)
    if trainer.ood_entropy_threshold_auto_computed is not None:
        print(
            f"OOD entropy threshold: {trainer.ood_entropy_threshold:.4f} in effect "
            f"({'override' if ood_entropy_override is not None else 'auto-computed'}) | "
            f"this run's own auto-computed (validation-split) figure: "
            f"{trainer.ood_entropy_threshold_auto_computed:.4f}",
            flush=True,
        )

    # Internal val results (used for model selection during training)
    trainer.evaluate(trainer._X_test, trainer._y_test,
                     save_path=str(audit_report_path.parent / 'cv_results.json'), label='Val')
    print()

    # ------------------------------------------------------------------ #
    # Final hold-out evaluation — 20% never touched during training       #
    # ------------------------------------------------------------------ #
    print('═' * 62, flush=True)
    print('  HOLD-OUT TEST RESULTS  (20% — never seen during training)', flush=True)
    print('═' * 62, flush=True)

    # Filter out any classes the trainer dropped (tiny classes in training set).
    # Use list (not set) for np.isin — numpy silently fails when test_elements is a set.
    known_classes = list(trainer.label_encoder.classes_)
    ho_mask = np.isin(y_holdout_raw, known_classes)
    if not ho_mask.all():
        n_excl = int((~ho_mask).sum())
        print(f"  Note: {n_excl} holdout record(s) excluded — class not in training set.")
        X_holdout_raw = X_holdout_raw.iloc[ho_mask] if hasattr(X_holdout_raw, 'iloc') else X_holdout_raw[ho_mask]
        y_holdout_raw = y_holdout_raw[ho_mask]

    X_holdout_scaled  = trainer.transform_features(X_holdout_raw)
    y_holdout_encoded = trainer.label_encoder.transform(y_holdout_raw)

    holdout_path = str(audit_report_path.parent / 'holdout_test_results.json')
    holdout_metrics = trainer.evaluate(X_holdout_scaled, y_holdout_encoded,
                                       save_path=holdout_path, label='Hold-out')

    # Saved now (not right after train()) so the embedded metrics are complete -
    # see ModelTrainer.save_model()'s docstring for what reads this.
    cv_f1_macro = (trainer.comparison_report_.get(trainer.best_model_name_) or {}).get('cv_f1_macro')
    # Model file lives alongside the rest of this run's report outputs - no
    # separate "models/" directory. A nested --report-version (e.g.
    # "v1.3.6/v1.3.6-lodo-es") keeps the leaf name as the metrics' version
    # tag rather than embedding the full nested path.
    version_tag = Path(args.report_version).name if args.report_version else preprocessor.instrument_version
    trainer.save_model(
        path=str(audit_report_path.parent),
        preprocessor=preprocessor,
        version=preprocessor.instrument_version,
        metrics={
            'version':            version_tag,
            # Auto-generated, not hand-typed - the admin uploading this model
            # has no basis to describe a run they didn't do (see build_notes).
            'notes':              build_notes(audit_report, trainer.best_model_name_),
            'accuracy':           holdout_metrics['accuracy'],
            'f1_macro':           holdout_metrics['f1_macro'],
            'f1_weighted':        holdout_metrics['f1_weighted'],
            'auroc_macro':        holdout_metrics['auroc_macro'],
            'cv_f1_macro':        cv_f1_macro,
            'n_training_samples': int(len(X_train_raw)),
            'n_test_samples':     int(len(X_holdout_raw)),
        },
    )

    # ------------------------------------------------------------------ #
    # Timing — hyperparameter-search time (model fitting only) vs total   #
    # run time (data loading, preprocessing, narrative embedding, etc.    #
    # included). Appended to the audit report written above now that     #
    # both figures are known.                                             #
    # ------------------------------------------------------------------ #
    total_seconds = round(time.time() - run_start, 1)
    audit_report['training_seconds']    = trainer.training_seconds_
    audit_report['total_run_seconds']   = total_seconds
    # Final deployed model's train/test split sizes - not the same as cv_
    # results.json's n_records (that's the internal val split used only for
    # picking a model between candidates). Needed for the VMan3 admin panel's
    # model-upload form (n_training_samples/n_test_samples) - see
    # report.py's "Model Upload Info" section.
    audit_report['n_training_samples']  = int(len(X_train_raw))
    audit_report['n_test_samples']      = int(len(X_holdout_raw))
    audit_report['ood_entropy_threshold']              = trainer.ood_entropy_threshold
    audit_report['ood_entropy_threshold_auto_computed'] = trainer.ood_entropy_threshold_auto_computed
    audit_report['ood_entropy_threshold_overridden']   = ood_entropy_override is not None
    with open(audit_report_path, 'w', encoding='utf-8') as handle:
        json.dump(audit_report, handle, indent=2, ensure_ascii=False)

    def _fmt_duration(seconds):
        mins, secs = divmod(int(seconds), 60)
        return f"{mins}m{secs:02d}s"

    print(
        f"Training time: {_fmt_duration(trainer.training_seconds_)}  "
        f"(hyperparameter search only)   "
        f"Total run time: {_fmt_duration(total_seconds)}",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # Global SHAP feature-importance figures, on the hold-out set.        #
    # Reporting extra only — never fails the run (see generate_shap_      #
    # figures' own try/except for shap/matplotlib being unavailable).     #
    # ------------------------------------------------------------------ #
    shap_paths = generate_shap_figures(
        trainer.best_model,
        X_holdout_scaled,
        feature_names=trainer._encoded_feature_columns,
        output_dir=audit_report_path.parent,
    )
    if shap_paths:
        print(f"SHAP figures saved: {', '.join(str(p) for p in shap_paths.values())}")

    # ------------------------------------------------------------------ #
    # Stratified SHAP — age group / sex / cause group. Verbal autopsy     #
    # feature importance genuinely differs across these (neonates lean on #
    # prematurity/birth-complication fields, adults on chronic-disease    #
    # history, injury deaths on external-cause narrative) - see           #
    # shap_report.generate_stratified_shap_figures' docstring for why     #
    # this stops at these groupings rather than going per individual      #
    # cause class. meta columns come from _source_df (the pre-quality-    #
    # filter frame — only the multi-dataset path carries pcva_who_major,  #
    # since only combine_datasets() runs WHO-cause mapping before it's    #
    # captured; single-dataset runs just skip that one axis). In LODO     #
    # mode X_holdout_raw's index belongs to _lodo_holdout_df, not         #
    # _source_df (the training-only frame), so pull meta from there.      #
    # ------------------------------------------------------------------ #
    meta   = (_lodo_holdout_df if lodo_holdout_path else _source_df).reindex(X_holdout_raw.index)
    strata = {}

    if {'isadult', 'ischild', 'isneonatal'}.issubset(meta.columns):
        strata['age_group'] = {
            'Adult':   (meta['isadult'] == 1).to_numpy(),
            'Child':   (meta['ischild'] == 1).to_numpy(),
            'Neonate': (meta['isneonatal'] == 1).to_numpy(),
        }

    if 'id10019' in meta.columns:
        sex_norm = meta['id10019'].astype(str).str.strip().str.lower()
        strata['sex'] = {
            'Male':   (sex_norm == 'male').to_numpy(),
            'Female': (sex_norm == 'female').to_numpy(),
        }

    if 'pcva_who_major' in meta.columns:
        strata['cause_group'] = {
            group: (meta['pcva_who_major'] == group).to_numpy()
            for group in meta['pcva_who_major'].dropna().unique() if group
        }

    stratified_paths = generate_stratified_shap_figures(
        trainer.best_model,
        X_holdout_scaled,
        feature_names=trainer._encoded_feature_columns,
        strata=strata,
        output_dir=audit_report_path.parent,
    )
    if stratified_paths:
        print(f"Stratified SHAP figures saved: {len(stratified_paths)} "
              f"(axes: {', '.join(sorted(strata.keys()))})")

        # Record {axis: {group_label: filename}} so report.py can embed these
        # with their real labels - matching back from the slugified filenames
        # alone would be lossy (e.g. which capitalisation/punctuation a label
        # had originally).
        stratified_figures_map = {}
        for (axis, label), path in stratified_paths.items():
            stratified_figures_map.setdefault(axis, {})[label] = path.name
        audit_report['stratified_shap_figures'] = stratified_figures_map
        with open(audit_report_path, 'w', encoding='utf-8') as handle:
            json.dump(audit_report, handle, indent=2, ensure_ascii=False)

    print('Training completed.')

    summary_path = generate_markdown_summary(audit_report_path.parent)
    print(f"Markdown summary saved to {summary_path}")

    # ------------------------------------------------------------------ #
    # Label quality audit                                                  #
    # ------------------------------------------------------------------ #
    if args.label_audit:
        feature_labels = build_feature_labels(preprocessor)
        auditor = LabelAuditor(
            cv_folds  = args.audit_cv_folds,
            top_n_llm = args.audit_top_n,
            verbose   = args.verbose,
        )
        auditor.run(
            X_scaled           = trainer._X_all_scaled,
            y_encoded          = trainer._y_all,
            model              = trainer.best_model,
            label_encoder      = trainer.label_encoder,
            source_df          = _source_df,
            audit_source_index = trainer._audit_source_index,
            feature_labels     = feature_labels,
            output_dir         = str(audit_report_path.parent),
            run_llm            = args.llm_review,
            top_n_llm          = args.audit_top_n,
        )


if __name__ == '__main__':
    main()
