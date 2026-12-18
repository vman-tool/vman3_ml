# vman3_ml/vman3_ml/processing.py
import pandas as pd
import numpy as np
from vman_dq import change_null_toskipped
from sklearn.preprocessing import StandardScaler, LabelEncoder
import chardet
import re
import json
from pathlib import Path

from .instrument_dictionary import (
    detect_instrument_version,
    load_instrument_dictionary,
    load_instrument_dictionaries,
    normalize_column_name,
    normalize_target_aliases,
    select_feature_columns,
)
from .mapcauselist import map_causelist, map_ucod_text_to_who
from .narrative import NARRATIVE_COLS, NarrativeEmbedder, HAS_SENTENCE_TRANSFORMERS


def normalize_categorical_series(series: pd.Series) -> pd.Series:
    """Case-fold and standardise missing-value tokens for one categorical
    column.

    There are three independent places a categorical column gets encoded or
    decoded against a fitted LabelEncoder: here at training-fit time
    (DataPreprocessor._encode_features), at real inference time
    (CCVAPredictor._apply_encoders in prediction.py), and when scoring the
    external holdout split (ModelTrainer.transform_features in training.py).
    All three need to treat e.g. 'High' and 'high' as the same category, or
    a value's real casing - which can differ between source datasets/
    instrument exports, and between training data and whatever a live
    deployment happens to store - determines whether it's recognised at all.
    These already drifted out of sync once (two of the three sites got a
    case-fold added, the third didn't, and every holdout value whose casing
    disagreed with the now-lowercase-only encoder vocabulary silently
    became "unseen" and fell back to an arbitrary class - collapsing
    holdout accuracy from ~80% to ~14% with no exception raised anywhere).
    Centralising it here is specifically to stop that happening a second
    time by making a fourth copy impossible rather than just unlikely.
    """
    return series.astype(str).str.strip().str.lower().replace(['nan', ''], 'dk')


# Causes that get a real hard-coded confirmation question in the instrument
# (e.g. "was there a diagnosis by a health professional of X") - clinically
# important enough that being folded into a WHO-major cluster label at the
# default min_vc=130 loses information a coder could otherwise rely on
# directly. Protected from clustering as long as they clear their own floor
# (well above the hard CV-fold minimum of 7 enforced later in training.py,
# but well below the global min_vc) - a cause with too few examples even for
# this lower floor still gets clustered, since a handful of rows can't
# support a stable decision boundary regardless of how clinically important
# the cause is.
#
# 'Unknown and ill-defined cause of death' (WHO causelist vas_id VAs-99) is
# protected for a different reason: it's the model's only way to ever say
# "I don't know" (see _apply_training_quality_filter, which used to drop
# these rows entirely rather than train on them). Letting it be clustered
# into cluster_other alongside unrelated rare causes would just recreate
# the original problem - a vague catch-all with no real abstention signal.
#
# Override per-run via DataPreprocessor(protected_causes={...}) or
# train.py's --protect-causes; this is just the default set.
#
# 'Assault' is protected for the same reason as Sickle cell: it carries its
# own direct confirmation questions in the instrument (id10090/92/93/100,
# see DEFAULT_CONFIRMATION_MAP below) and is clinically distinct from the
# other causes a WHO-major "external causes" cluster would otherwise lump it
# in with (road traffic accidents, falls, drowning, etc.) - it's also the
# rarest cause in every training source checked so far (47/3601 in the 2016
# TZ set, 1/380 in 2022 ES, 1/5474 in 2022 NG - ~0.5% combined, well under
# the default min_vc=130), so without this it is clustered away in most
# training configurations and the model has no standalone way to say
# "Assault" at all, regardless of how clear-cut the confirmation questions
# are for a given row.
DEFAULT_PROTECTED_CAUSES = {
    'Sickle cell with crisis': 20,
    'Unknown and ill-defined cause of death': 20,
    'Assault': 20,
    # Same rationale and evidence shape as Assault above: 54 combined
    # examples (48/3601 TZ, 1/380 ES, 5/5474 NG) with its own direct
    # confirmation question (id10085, "did she die of drowning?"). Without
    # this it gets folded into cluster_external_causes_of_death, which is
    # how VA uuid:03973adc-... (id10085=yes, id10079=no) ended up predicted
    # as 'Road traffic accident' at 88% instead - no standalone drowning
    # class existed for the model to say instead.
    'Accidental drowning and submersion': 20,
}

# cause -> (confirmation question column(s), sample_weight multiplier).
# id10142/id10127/id10128/id10129 are 2016WHOv151_to_InterVA5.csv's own
# names for "diagnosis by a health professional of sickle cell / HIV /
# malaria (test result)" - see compute_confirmation_sample_weights(). Malaria
# and HIV/AIDS are already standalone (non-clustered) classes in the current
# model, so this only changes how hard training penalises getting an
# already-confirmed row wrong, not whether the class exists at all.
#
# Assault's columns are the injury module's direct violence/intent questions
# - id10090 (violence: suicide/homicide/abuse), id10092 (stabbed/cut/
# pierced), id10093 (strangled), id10100 (intentionally inflicted by someone
# else). Deliberately excludes id10099 (self-inflicted), which would also
# fire for 'Intentional self-harm' rows - this only ever boosts rows whose
# label is already 'Assault' (see the `y_arr == cause` check below), but
# keeping the column set specific to this cause avoids any confusion reading
# it back later.
DEFAULT_CONFIRMATION_MAP = {
    'Sickle cell with crisis':  ('id10142', 3.0),
    'Malaria':                  (('id10128', 'id10129'), 3.0),
    'HIV/AIDS related death':   ('id10127', 3.0),
    'Assault':                  (('id10090', 'id10092', 'id10093', 'id10100'), 3.0),
    'Accidental drowning and submersion': ('id10085', 3.0),
}

# Cause-of-death classes that, by WHO taxonomy definition, apply only to an
# adult female who could plausibly be pregnant or post-partum - never a male,
# child or neonate decedent. The single canonical copy: prediction.py's
# CCVAPredictor imports these same names rather than keeping its own parallel
# list, specifically so the two can't drift out of sync the way
# normalize_categorical_series's casing fix had to independently land in three
# separate places before someone noticed the third copy (see that function's
# docstring). This list is retrain-dependent - which causes end up as real
# standalone classes versus folded into a WHO cluster depends on min_vc and
# how many examples of each this specific training run had - a class named
# here is only useful if the *current* model actually has it; see
# CCVAPredictor.__init__'s keyword-based load-time check, which warns when a
# class looks age/sex-restricted by name but isn't in either guard list.
MATERNAL_ONLY_CAUSE_TITLES = frozenset({
    'Pregnancy-related sepsis',
    'cluster_pregnancy_childbirth_and_puerperium_related_disorders',
    'Obstetric haemorrhage',
    'Other and unspecified maternal cause',
    'Pregnancy-induced hypertension',
})

# Cause-of-death classes that, by WHO taxonomy definition, only apply to a
# neonate (death within the first 28 days of life) or a stillbirth - not
# merely rare in an older child or adult, but definitionally out of scope for
# them. Same canonical-copy rationale and retrain-dependence note as
# MATERNAL_ONLY_CAUSE_TITLES above.
NEONATE_ONLY_CAUSE_TITLES = frozenset({
    'Neonatal sepsis',
    'cluster_neonatal_causes_of_death',
    'cluster_stillbirths',
    'Birth asphyxia',
})

# WHO's standard definition of "women of reproductive age" is 15-49; a
# maternal-cause prediction above this age is exactly as implausible as one
# for a male decedent.
MATERNAL_MAX_AGE_YEARS = 49

# Feature columns that correlate with which dataset a record came from for a
# confirmed DATA-QUALITY reason, not a real demographic/clinical one -
# columns combine_datasets' feature_mode='intersection' can't catch on its
# own because they're nominally present in every dataset, just
# inconsistently or incorrectly formatted:
#
# id10023 (date of death): 2016_tz stores it as MM/DD/YY text, 2022_es mixes
# DD/MM/YYYY and M/D/YY, and the 2022 Nigeria export is broken outright -
# 24.6% of its rows hold the literal Excel overflow placeholder "########",
# and most of the rest are raw Excel serial-date integers never converted to
# a date at all. That format signature is a near-perfect "which dataset is
# this" flag (confirmed: normalized mutual information against dataset-of-
# origin far exceeds the true label's own), not a clinical signal - a model
# trained on it is learning the three source files' export quirks, not when
# people tend to die of what.
#
# Override per-run via DataPreprocessor(excluded_features={...}); this is
# just the default set, and separate from protected_causes/min_vc above
# (those govern which *target labels* survive clustering, not which *raw
# survey columns* become model features).
DEFAULT_EXCLUDED_FEATURES = frozenset({
    'id10023', 'id10023_a', 'id10023_b',
    # id10069_a ("Do you have a Death Certificate from the Civil Registry?")
    # is id10069's own follow-up - same civil-registration administrative
    # topic, not a symptom. id10069 itself is already excluded automatically
    # by feature_mode='intersection' (it's 2016_tz-only), but id10069_a
    # exists in more than one dataset and still showed real leak-risk NMI
    # against dataset-of-origin, so it needs the explicit exclusion too.
    'id10069_a',
})


class DataPreprocessor:
    def __init__(self, verbose=False, min_vc=130, na_threshold=0.7, use_quality_filter=True, taxonomy_path=None, instrument_version=None, protected_causes=None, excluded_features=None):
        self.verbose = verbose
        self.min_vc = min_vc
        self.excluded_features = set(DEFAULT_EXCLUDED_FEATURES if excluded_features is None else excluded_features)
        self.protected_causes = dict(DEFAULT_PROTECTED_CAUSES if protected_causes is None else protected_causes)
        self.na_threshold = na_threshold
        self.use_quality_filter = use_quality_filter
        self.taxonomy_path = Path(taxonomy_path) if taxonomy_path else Path(__file__).resolve().parent / 'data' / 'cause_taxonomy.json'
        self.taxonomy = self._load_cause_taxonomy(self.taxonomy_path)
        self.instrument_version = instrument_version
        self.instrument_dictionary = None
        self.instrument_detection_ = {}
        self.final_training_columns = None  # To store the final columns used in training
        self.training_quality_report_ = {}
        self.training_audit_report_ = {}
        self.rare_label_mapping_ = {}
        self.label_family_mapping_ = {}
        self.source_path = None
        self.training_instrument_versions_ = []
        self.union_feature_columns_ = None
        self.narrative_dims_ = 0
        self.narrative_embedder = (
            NarrativeEmbedder(verbose=verbose) if HAS_SENTENCE_TRANSFORMERS else None
        )

    def load_data(self, file_path):
        """Load and preprocess raw data"""
        self.source_path = str(file_path)
        with open(file_path, 'rb') as file:
            encoding = chardet.detect(file.read())['encoding']
        df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
        #return self._preprocess_data(df)
        return df
    
    def _preprocess_data(self, df, progress_callback=None):
        """Internal preprocessing steps"""
        if self.verbose:
            print("Starting data preprocessing")

        # Drop unnecessary columns
        df = df.drop(columns=[col for col in df.columns if "_check" in col])

        # Clean data using vman_dq
        df = change_null_toskipped(df, verbose=self.verbose, progress_callback=progress_callback)

        # Standardize column names
        df.columns = (
            df.columns
            .str.strip()  # First remove any whitespace
            .str.lower()  # Convert to lowercase
            .str.replace(r'[\s/]+', '_', regex=True)  # Replace spaces and slashes with underscore
            .str.replace(r'_+', '_', regex=True)  # Replace multiple underscores with single
            .str.replace(r'[^\w_]', '', regex=True)  # Remove any other special chars
            .str.strip('_')  # Remove leading/trailing underscores
        )
       
        clean_df = self._merge_duplicate_columns(df)
        clean_df = normalize_target_aliases(clean_df)
        clean_df = self._merge_duplicate_columns(clean_df)
        return clean_df

    def _load_instrument_context(self, df, source_path=None, instrument_version=None):
        """Detect and load the version-specific WHO VA instrument dictionary."""
        if instrument_version:
            detection = {"version": str(instrument_version), "scores": {}, "reason": "explicit"}
        else:
            detection = detect_instrument_version(
                df,
                source_path=source_path or self.source_path,
                dictionaries=load_instrument_dictionaries(),
            )

        version = str(detection["version"])
        self.instrument_version = version
        self.instrument_detection_ = detection
        self.instrument_dictionary = load_instrument_dictionary(version)
        return detection, self.instrument_dictionary

    def _get_feature_columns(self, df, instrument_dictionary=None):
        """Return the feature columns that are present in the dataframe for
        the detected instrument, minus self.excluded_features (see
        DEFAULT_EXCLUDED_FEATURES - columns known to leak dataset-of-origin
        through a data-quality defect rather than carry real clinical
        signal). Applied here, the single place both combine_datasets' and
        _prepare_training_data's single-dataset path call through, so a
        single-file training run gets the same exclusion a combined run does.
        """
        if instrument_dictionary:
            selected, missing = select_feature_columns(df, instrument_dictionary)
            if selected:
                selected = [c for c in selected if c not in self.excluded_features]
                if self.verbose and missing:
                    print(f"Instrument dictionary missing {len(missing)} feature columns in the input data")
                return selected, missing

        legacy_sets = self._get_feature_sets()
        selected = []
        for _, columns in legacy_sets.items():
            for column in columns:
                if column in df.columns and column not in selected and column not in self.excluded_features:
                    selected.append(column)
        return selected, []
    
    def _apply_who_causelist_mapping(self, df):
        """Add WHO standardised cause columns, choosing the right mapping path.

        Priority:
          1. pcva_who_cod already present (e.g. NG pre-mapped data) → skip.
          2. pcva_ucod_icd present → ICD-based mapping via map_causelist().
          3. pcva_ucod present → text-label matching via map_ucod_text_to_who().
        """
        if 'pcva_who_cod' in df.columns:
            return df
        if 'pcva_ucod_icd' in df.columns:
            return map_causelist(df, icd_col='pcva_ucod_icd', verbose=self.verbose)
        if 'pcva_ucod' in df.columns:
            return map_ucod_text_to_who(df, ucod_col='pcva_ucod', verbose=self.verbose)
        if self.verbose:
            print("Warning: no ICD or ucod column found — skipping WHO cause mapping.")
        return df

    def align_to_version(self, df, source_version, target_version):
        """Project a DataFrame from source_version feature space into target_version feature space.

        - Drops columns that exist only in source_version (not in target)
        - Fills columns that exist only in target_version with 'dk' (string) or -999 (numeric)

        This does NOT harmonise cause labels — it only aligns predictor features.
        Use this for prediction robustness or cross-version experiments, not for
        mixing training labels across versions (their label schemas are incompatible).

        Returns the aligned DataFrame.
        """
        src_dict = load_instrument_dictionary(str(source_version))
        tgt_dict = load_instrument_dictionary(str(target_version))

        src_features = set(src_dict.get('feature_columns', []))
        tgt_features = set(tgt_dict.get('feature_columns', []))

        src_only = src_features - tgt_features
        tgt_only = tgt_features - src_features

        aligned = df.copy()

        # Drop source-only columns
        cols_to_drop = [c for c in aligned.columns if c in src_only]
        aligned = aligned.drop(columns=cols_to_drop)

        # Fill target-only columns with appropriate sentinel
        for col in sorted(tgt_only):
            if col not in aligned.columns:
                tgt_col_info = next(
                    (s for s in tgt_dict.get('survey', []) if s.get('name') == col), {}
                )
                col_type = tgt_col_info.get('type', 'select_one')
                if col_type in ('integer', 'decimal'):
                    aligned[col] = -999
                else:
                    aligned[col] = 'dk'

        if self.verbose:
            print(
                f"align_to_version {source_version}→{target_version}: "
                f"dropped {len(cols_to_drop)} source-only cols, "
                f"filled {len(tgt_only)} target-only cols with sentinels"
            )
        return aligned

    def combine_datasets(
        self,
        dataset_specs,
        feature_mode: str = 'intersection',
    ) -> tuple[pd.DataFrame, list[str], list[str]]:
        """Load, preprocess, WHO-map and feature-align multiple datasets.

        Each dataset is processed with its own instrument version
        (auto-detected from filename / column overlap).

        feature_mode:
          'intersection' (default) - only keep feature columns present as a
              real surveyed field in EVERY dataset being combined. A column
              that exists in only one or two of the source instrument
              versions is, by construction, 'dk' for every record of
              whichever dataset(s) lack it - making "is this dk or not" a
              perfect, deterministic proxy for which dataset/instrument
              version a record came from, not a clinical signal.

              Confirmed on this project's own 3-dataset training mix
              (2016_tz/2022_es/2022_tz): 157 of 499 raw survey feature
              columns (31%) exist in only one or two of the three - the
              worst single offender, id10069 (civil registration consent,
              2016_tz-only), kept showing up as a top "explainer" for
              completely unrelated causes in the single-record ML analysis
              panel. A systematic check (normalized mutual information
              against dataset-of-origin, all 499 raw feature columns) found
              dozens more with far higher predictability-from-source than
              the true label has: up to 0.94, vs. 0.235 for the actual
              physician-assigned cause itself. That gap is the signature of
              a spurious shortcut, not genuine signal - it inflates apparent
              accuracy on this fixed combination of datasets without
              generalising to a new deployment that wasn't part of training.
          'union' - the old behaviour: every dataset's own feature columns,
              'dk'-filled where a dataset lacks them. Kept only for
              comparison/debugging against the above - not recommended for
              a model meant to generalise beyond these exact datasets.

        Args:
            dataset_specs: iterable of paths (str/Path) OR dicts with keys
                           'path' (required) and 'version' (optional override).
            feature_mode: 'intersection' (default) or 'union' - see above.

        Returns:
            combined_df:           All records stacked with the selected feature set.
            versions_used:         Deduplicated ordered list of detected versions.
            union_feature_columns: Ordered selected feature columns (name kept for
                                    backward compatibility with existing callers;
                                    this is the intersection, not the union, under
                                    the default feature_mode).
        """
        if feature_mode not in ('intersection', 'union'):
            raise ValueError(f"feature_mode must be 'intersection' or 'union', got {feature_mode!r}")

        records: list[tuple[pd.DataFrame, str, list[str]]] = []
        versions_seen: list[str] = []

        for spec in dataset_specs:
            if isinstance(spec, (str, Path)):
                path, version_hint = str(spec), None
            else:
                path = str(spec['path'])
                version_hint = spec.get('version')

            df = self.load_data(path)
            df = self._preprocess_data(df)

            detection, instrument_dictionary = self._load_instrument_context(
                df, source_path=path, instrument_version=version_hint,
            )
            version = detection['version']
            versions_seen.append(version)

            # WHO target mapping — handles ICD (TZ/NG), text labels (ES), pre-mapped (NG)
            df = self._apply_who_causelist_mapping(df)

            feature_columns, _ = self._get_feature_columns(df, instrument_dictionary)

            # Carry feature columns + WHO passthrough + narrative text side-by-side.
            # isadult/ischild/isneonatal are 'calculate' type in the xForm so
            # _get_feature_columns excludes them as training features, but
            # vman_dq's ICI rules C2-C4 (age-restricted questions) need them -
            # carry them through too.
            passthrough = [
                c for c in ['pcva_who_cod', 'pcva_ucod_icd',
                             'pcva_who_major', 'pcva_who_broad', 'pcva_who_id',
                             'isadult', 'ischild', 'isneonatal']
                            + NARRATIVE_COLS
                if c in df.columns
            ]
            keep = list(dict.fromkeys(feature_columns + passthrough))
            records.append((df[keep].copy(), version, feature_columns))

            if self.verbose:
                print(f"  Loaded {path}: version={version}, "
                      f"{len(df)} rows, {len(feature_columns)} features")

        # Ordered union of feature columns (first-seen version comes first)
        union_features: list[str] = []
        seen_cols: set[str] = set()
        for _, _, feat_cols in records:
            for col in feat_cols:
                if col not in seen_cols:
                    seen_cols.add(col)
                    union_features.append(col)

        if feature_mode == 'intersection' and len(records) > 1:
            per_dataset_cols = [set(feat_cols) for _, _, feat_cols in records]
            intersection_cols = set.intersection(*per_dataset_cols)
            selected_features = [c for c in union_features if c in intersection_cols]
            if self.verbose:
                dropped = [c for c in union_features if c not in intersection_cols]
                print(f"combine_datasets (intersection mode): keeping {len(selected_features)} "
                      f"of {len(union_features)} feature columns present in every dataset; "
                      f"dropping {len(dropped)} dataset-identity-leak risk column(s) found in "
                      f"only some of them: {dropped[:20]}{'...' if len(dropped) > 20 else ''}")
        else:
            selected_features = union_features

        # Align each dataset to the selected feature set (fill any still-
        # absent column with 'dk' - only possible in 'union' mode, since an
        # intersection column is present in every dataset by construction).
        # Non-feature passthrough columns (target, WHO metadata, narrative
        # text) ride along unfiltered regardless of feature_mode - the
        # intersection restriction only ever applies to model features.
        aligned: list[pd.DataFrame] = []
        for df_slice, _, _ in records:
            non_feature_cols = [c for c in df_slice.columns if c not in union_features]
            missing = [c for c in selected_features if c not in df_slice.columns]
            if missing:
                df_slice = df_slice.copy()
                for col in missing:
                    df_slice[col] = 'dk'
            keep_cols = list(dict.fromkeys(selected_features + non_feature_cols))
            aligned.append(df_slice[keep_cols])

        combined_df   = pd.concat(aligned, axis=0, ignore_index=True)
        versions_used = list(dict.fromkeys(versions_seen))

        if self.verbose:
            print(f"combine_datasets: {len(records)} datasets "
                  f"({', '.join(versions_used)}) → "
                  f"{len(combined_df)} rows, {len(selected_features)} feature columns "
                  f"({feature_mode} mode)")

        return combined_df, versions_used, selected_features

    def _prepare_training_data(self, df, target_col='pcva_who_cod', source_path=None, instrument_version=None,
                               preselected_feature_columns=None, skip_na_column_drop=False,
                               fixed_rare_label_mapping=None):
        """Prepare features and optionally target for training/prediction.

        Args:
            df:                          Input DataFrame.
            target_col:                  Target column name. Default 'pcva_who_cod'.
                                         Pass None for prediction mode.
            source_path:                 Path hint used for instrument version detection.
            instrument_version:          Override instrument version ('2016_tz', '2022_tz',
                                         '2022_es', or 'combined' when multi-dataset
                                         training).
            preselected_feature_columns: When provided (multi-dataset mode), skip
                                         instrument detection and feature selection and
                                         use this list directly.  combine_datasets()
                                         passes the union feature set here.
            skip_na_column_drop:        When True, skip _dropcols_by_threshold's
                                         per-cause-group NA-ratio column drop (rows with
                                         an unmapped/NaN target are still dropped). That
                                         drop is computed independently from whatever
                                         dataframe it is given, so calling it separately
                                         on a held-out dataset can "drop" a different
                                         column set than training did, purely from the
                                         held-out set's own smaller per-cause sample
                                         sizes - not a real feature-availability
                                         difference. train.py's --lodo-holdout path sets
                                         this so the held-out set's columns are
                                         determined only by preselected_feature_columns
                                         (training's own final column list), matching
                                         training exactly rather than being re-derived.
            fixed_rare_label_mapping:   When provided (a dict, training's own
                                         preprocessor.rare_label_mapping_), apply this
                                         exact cause->cluster-label mapping to the
                                         target column instead of calling
                                         _cluster_rare_causes, which independently
                                         re-derives which causes are "rare" from
                                         whatever dataframe it is given - on a small,
                                         single-country held-out set, nearly every
                                         cause falls under min_vc, so it would
                                         relabel almost everything into broad WHO
                                         buckets training's label space never agreed
                                         to use for records that *are* well-supported
                                         pooled across the full training set. Also
                                         used by train.py's --lodo-holdout path.

        Returns:
            (X, y) in training mode; (X, None) in prediction mode.
        """
        df = normalize_target_aliases(df.copy())
        target_col = normalize_column_name(target_col) if target_col else None

        if preselected_feature_columns is not None:
            # Multi-dataset combined mode — features already aligned by combine_datasets()
            feature_columns          = [c for c in preselected_feature_columns if c in df.columns]
            missing_dictionary_columns = []
            instrument_dictionary    = None
            if instrument_version:
                self.instrument_version = str(instrument_version)
            self.instrument_detection_ = {
                'version': self.instrument_version or 'combined',
                'reason':  'preselected_combined',
                'scores':  {},
            }
            detection = self.instrument_detection_
        else:
            detection, instrument_dictionary = self._load_instrument_context(
                df,
                source_path=source_path,
                instrument_version=instrument_version,
            )
            feature_columns, missing_dictionary_columns = self._get_feature_columns(df, instrument_dictionary)
            if not feature_columns:
                raise ValueError("No usable feature columns found for the detected instrument")

        # In training mode, map ICD codes to WHO standardised causes before anything else.
        # _apply_who_causelist_mapping is a no-op when pcva_who_cod already exists (combined mode).
        if target_col is not None:
            df = self._apply_who_causelist_mapping(df)

        dfs = [df[feature_columns]]

        # Non-feature columns carried through the pipeline for QC and audit
        # (dropped from X before returning). isadult/ischild/isneonatal are
        # 'calculate' type in the xForm so not real training features, but
        # vman_dq's ICI rules C2-C4 need them - see combine_datasets().
        _NON_FEATURE = ['pcva_ucod_icd', 'pcva_who_major', 'pcva_who_broad', 'pcva_who_id',
                         'isadult', 'ischild', 'isneonatal']
        passthrough_cols = [
            col for col in _NON_FEATURE
            if col in df.columns and col != target_col
        ]
        # Keep pcva_ucod_icd as quality_col for the ICD-consistency check
        quality_columns = [col for col in ['pcva_ucod_icd'] if col in passthrough_cols]

        if target_col is not None:
            if target_col not in df.columns:
                raise ValueError(
                    f"Target column '{target_col}' not found in data. "
                    "If training with WHO standardised causes, ensure pcva_ucod_icd is present "
                    "so map_causelist() can create 'pcva_who_cod' automatically."
                )
            full_df = pd.concat(dfs + [df[[target_col]]], axis=1)
            if passthrough_cols:
                full_df = pd.concat([full_df, df[passthrough_cols]], axis=1)
        else:
            full_df = pd.concat(dfs, axis=1)

        if target_col is not None:
            clean_df, quality_report = self._apply_training_quality_filter(
                full_df,
                target_col=target_col,
                quality_col=quality_columns[0] if quality_columns else None,
            )
            self.training_quality_report_ = quality_report

            if fixed_rare_label_mapping is not None:
                clean_df = clean_df.copy()
                clean_df[target_col] = clean_df[target_col].apply(
                    lambda v: fixed_rare_label_mapping.get(str(v), v) if pd.notna(v) else v
                )
                cluster_report = {
                    'note': "held-out evaluation: reused training's own rare_label_mapping_ "
                            "rather than independently reclustering this dataframe's own "
                            "(much smaller) rare-cause distribution.",
                    'clustered_label_count': len(fixed_rare_label_mapping),
                }
                # self.rare_label_mapping_ intentionally left untouched here - it
                # still holds training's own mapping, not this call's.
            else:
                clean_df, rare_mapping, cluster_report = self._cluster_rare_causes(clean_df, target_col=target_col)
                self.rare_label_mapping_ = rare_mapping

            # _dropcols_by_threshold groups rows by target_col value and drops
            # NaN-target rows entirely (df[target_col].dropna().unique() skips
            # them) - i.e. records whose cause never mapped to a WHO
            # standardised label via _apply_who_causelist_mapping. This is a
            # real, often large, additional drop that happened silently
            # (final_rows used to be measured BEFORE this call, so the audit
            # report understated attrition - e.g. 11,754 reported vs 6,851
            # actually used on the 2026 combined TZ/ES/NG training set).
            unmapped_who_cause_rows = int(clean_df[target_col].isna().sum())
            if skip_na_column_drop:
                clean_df = clean_df[clean_df[target_col].notna()].copy()
            else:
                clean_df = self._dropcols_by_threshold(clean_df, self.na_threshold, target_col=target_col)

            quality_report['dropped_unmapped_who_cause'] = unmapped_who_cause_rows
            self.training_audit_report_ = self._build_training_audit_report(
                initial_rows=len(full_df),
                quality_report=quality_report,
                quality_details=self.training_quality_report_.get('details', {}),
                cluster_report=cluster_report,
                final_rows=len(clean_df),
                instrument_report={
                    'detected_version': detection.get('version'),
                    'detection_reason': detection.get('reason'),
                    'version_scores': detection.get('scores', {}),
                    'survey_columns': len(instrument_dictionary.get('survey', [])) if instrument_dictionary else 0,
                    'feature_columns_used': feature_columns,
                    'missing_dictionary_columns': missing_dictionary_columns,
                    'source_file': instrument_dictionary.get('source_file') if instrument_dictionary else None,
                },
            )

            if self.verbose:
                print(f"Before dropping NA\n{clean_df[target_col].value_counts()}") 
        else:
            clean_df = full_df.copy()

        # Handle missing values
        for col in clean_df.columns:
            if pd.api.types.is_string_dtype(clean_df[col]):
                clean_df[col] = clean_df[col].fillna('dk').replace({'':'dk'})
            else:
                clean_df[col] = clean_df[col].fillna(-999)
        
        if target_col is not None and self.verbose:
            print(f"Training dataset contains the following causes\n{clean_df[target_col].value_counts()}") 

        # check for duplicates
        duplicates = clean_df.columns.duplicated()
        if duplicates.any():
                print(f"Warning: Found {duplicates.sum()} duplicates while preparing training data:")
                print(clean_df.columns[duplicates].tolist())
                # Remove duplicates while preserving order
                clean_df = clean_df.loc[:, ~duplicates]


        if target_col is not None:
            # Drop target, ICD quality col, and all WHO meta cols — none are features
            drop_columns = [
                col for col in [target_col] + passthrough_cols
                if col in clean_df.columns
            ]
            self.final_training_columns = list(dict.fromkeys(clean_df.drop(columns=drop_columns).columns))
            y = clean_df[target_col].copy()
            X = clean_df.drop(columns=drop_columns)
        else:
            self.final_training_columns = list(dict.fromkeys(clean_df.columns))
            X = clean_df.copy()
            y = None

        return X, y

    def _load_cause_taxonomy(self, taxonomy_path):
        """Load the explicit cause-family taxonomy from disk."""
        default_taxonomy = {
            'default_cluster': 'cluster_other',
            'unknown_patterns': ['unknown', 'unspecified', 'indeterminate', 'ill-defined', 'ill defined', 'symptom', 'signs and symptoms', 'cause of death unknown', 'not stated'],
            'families': []
        }

        if taxonomy_path and Path(taxonomy_path).exists():
            with open(taxonomy_path, 'r', encoding='utf-8') as handle:
                taxonomy = json.load(handle)
            taxonomy.setdefault('default_cluster', 'cluster_other')
            taxonomy.setdefault('unknown_patterns', [])
            taxonomy.setdefault('families', [])
            return taxonomy

        return default_taxonomy

    @staticmethod
    def _col(df, name: str):
        """Case-insensitive column lookup. Returns the actual column name, or None."""
        name_l = name.lower()
        for c in df.columns:
            if c.lower() == name_l:
                return c
        return None

    def _apply_training_quality_filter(self, df, target_col='pcva_ucod', quality_col=None):
        """Filter obvious low-quality labels and flag inconsistencies against ICD chapter knowledge."""
        working = df.copy()
        report = {
            'dropped_missing_or_unknown': 0,
            'dropped_implausible_demographics': 0,
            'dropped_vman_dq_pregnancy_male_contradiction': 0,
            'dropped_vman_dq_low_ici': 0,
            'vman_dq_ici_summary': {},
            'qc_comparable_rows': 0,
            'qc_agree_rows': 0,
            'qc_mismatch_rows': 0,
            'qc_kept_rows': 0,
            'qc_dropped_rows': 0,
            'details': {},
        }

        # Persist the stripped label back onto the working column (not just
        # this local copy) - otherwise "pneumonia" and "pneumonia " (trailing
        # whitespace) survive as two distinct labels through value_counts()
        # and rare-cause clustering downstream, silently fragmenting one
        # cause into two different training targets.
        working[target_col] = working[target_col].astype(str).str.strip()
        label_series = working[target_col]
        unknown_patterns = self.taxonomy.get('unknown_patterns', [])

        # 'unknown' / 'unspecified' / 'not stated' genuinely mean "no
        # information" only when they make up the ENTIRE label. Embedded in a
        # longer label - e.g. "Other and unspecified cardiac disease" - they
        # name a real WHO broad-category cause (disease system known, subtype
        # unspecified), not a missing cause. Substring-matching these words
        # against the whole taxonomy was dropping ~28% of one training set
        # (mostly "Other and unspecified <system> disease" rows) as if they
        # were undetermined causes. Only more specific multi-word phrases
        # ("cause of death unknown", "ill-defined", etc.) are safe to match
        # as a substring anywhere in the label.
        _WHOLE_VALUE_ONLY = {'unknown', 'unspecified', 'not stated', 'indeterminate'}
        whole_value_patterns = [p for p in unknown_patterns if p in _WHOLE_VALUE_ONLY]
        substring_patterns   = [p for p in unknown_patterns if p not in _WHOLE_VALUE_ONLY]

        norm_lower = label_series.str.lower()

        # Truly blank/missing - no label was ever assigned, not even an
        # "indeterminate" conclusion - there's nothing to learn from these,
        # so they stay dropped.
        blank_mask = label_series.eq('') | norm_lower.isin({'nan', 'none'})

        # A genuine "indeterminate" conclusion (the WHO causelist's own
        # 'Unknown and ill-defined cause of death' entry - vas_id VAs-99 -
        # or any other text matching these patterns) used to be dropped
        # here too, denying the model any way to ever output "I don't
        # know": every record was forced into one of the remaining specific
        # causes, including records with no real evidence for any of them.
        # (Root cause of a real misclassification: VA uuid:006f9dde-...
        # was called "External Causes of Death" at 98% confidence despite
        # every injury-mechanism answer being "no" - the model had never
        # seen an indeterminate example to recognise this pattern as one.)
        # These rows are now kept as training examples instead of
        # discarded, so the model has a real class to fall back to instead
        # of always being confidently wrong on genuinely ambiguous cases.
        pattern_mask = norm_lower.isin(whole_value_patterns)
        if substring_patterns:
            pattern_mask = pattern_mask | norm_lower.str.contains(
                '|'.join(re.escape(pattern) for pattern in substring_patterns), na=False
            )
        indeterminate_mask = pattern_mask & ~blank_mask

        report['dropped_missing_or_unknown'] = int(blank_mask.sum())
        report['kept_as_indeterminate'] = int(indeterminate_mask.sum())
        if blank_mask.any():
            report['details']['filtered_missing_or_unknown'] = (
                working.loc[blank_mask, target_col]
                .value_counts()
                .rename_axis('cause')
                .reset_index(name='count')
                .to_dict('records')
            )
        if indeterminate_mask.any():
            report['details']['kept_as_indeterminate'] = (
                working.loc[indeterminate_mask, target_col]
                .value_counts()
                .rename_axis('cause')
                .reset_index(name='count')
                .to_dict('records')
            )
        working = working.loc[~blank_mask].copy()

        working, report = self._flag_implausible_cause_demographics(
            working, target_col=target_col, report=report,
        )
        working, report = self._apply_vman_dq_quality_filter(working, report=report)

        if quality_col and quality_col in working.columns:
            icd_version = self._detect_icd_version(working[quality_col])
            if self.verbose:
                print(f"Detected ICD version for quality filter: ICD-{icd_version}")
            label_family = working[target_col].apply(self._infer_cause_family_from_label)
            icd_family = working[quality_col].apply(
                lambda c: self._infer_icd_family(c, icd_version=icd_version)
            )
            self.label_family_mapping_ = pd.DataFrame({
                target_col: working[target_col],
                'label_family': label_family,
                'icd_family': icd_family,
            }, index=working.index).to_dict('index')

            comparable = (
                label_family.notna() &
                icd_family.notna() &
                ~label_family.isin({'other', 'review'}) &
                ~icd_family.isin({'other', 'unknown'})
            )
            matched = comparable & (label_family == icd_family)
            mismatched = comparable & ~matched

            report['qc_comparable_rows'] = int(comparable.sum())
            report['qc_agree_rows'] = int(matched.sum())
            report['qc_mismatch_rows'] = int(mismatched.sum())

            if mismatched.any():
                mismatch_details = (
                    working.loc[mismatched, [target_col, quality_col]]
                    .assign(label_family=label_family[mismatched], icd_family=icd_family[mismatched])
                    .groupby([target_col, 'label_family', 'icd_family'], dropna=False)
                    .size()
                    .reset_index(name='count')
                    .sort_values('count', ascending=False)
                )
                report['details']['inconsistent_causes'] = mismatch_details.to_dict('records')

            if self.use_quality_filter and mismatched.any():
                working = working.loc[~mismatched].copy()

            report['qc_kept_rows'] = int(len(working))
            report['qc_dropped_rows'] = int(len(df) - len(working))

        return working, report

    # Cause titles that are anatomically restricted to one sex. Checked
    # against the physician-assigned target label itself, independent of
    # pcva_who_major, since not every sex-restricted cause falls under the
    # maternal major group (e.g. male reproductive neoplasms).
    _FEMALE_ONLY_CAUSE_TITLES = frozenset({
        'female breast neoplasms',
        'ruptured uterus',
    })
    _MALE_ONLY_CAUSE_TITLES = frozenset({
        'male reproductive neoplasms',
    })

    def _flag_implausible_cause_demographics(self, df, target_col, report):
        """Drop training rows where the physician-assigned cause of death is
        biologically/demographically implausible for the decedent - e.g. a
        pregnancy/childbirth-related cause assigned to a male, child or
        neonate decedent, a male-only cause assigned to a female decedent, or
        a neonate/stillbirth-only cause assigned to a child or adult
        decedent. Since cause assignment here is done by physicians (or
        derived from a possibly-inconsistent age_group field), human entry/
        transcription error is possible ("maternal on man", a stillbirth
        recorded under age_group=child) and should not be allowed to teach
        the model a biologically impossible association.

        This is the training-time mirror of CCVAPredictor's
        _apply_plausibility_constraints, which guards the same classes at
        inference time regardless of what the training data says - but a
        contradictory training row still teaches the model from a confusing
        signal even when the inference-time guard masks its output, so both
        sides matter. Real counts on the 2016_tz/2022_es/2022_ng training
        set: 20 maternal-cause-on-male rows (sex-based, always checked), plus
        4 maternal-cause-on-child, 28 neonate-only-cause-on-child and 4
        neonate-only-cause-on-adult rows (age_group-based, checked below).
        """
        sex_col = self._col(df, 'id10019')
        major_col = self._col(df, 'pcva_who_major')
        age_group_col = self._col(df, 'age_group')
        if (sex_col is None and age_group_col is None) or target_col not in df.columns:
            return df, report

        label_lower = df[target_col].astype(str).str.strip().str.lower()
        major = df[major_col].astype(str).str.strip().str.lower() if major_col else pd.Series('', index=df.index)
        is_maternal_label = major.str.startswith('pregnancy') | label_lower.isin(
            {c.lower() for c in MATERNAL_ONLY_CAUSE_TITLES}
        )
        is_neonate_label = label_lower.isin({c.lower() for c in NEONATE_ONLY_CAUSE_TITLES})

        if sex_col is not None:
            sex = df[sex_col].astype(str).str.strip().str.lower()
            maternal_on_male = (sex == 'male') & (
                is_maternal_label | label_lower.isin({c.lower() for c in self._FEMALE_ONLY_CAUSE_TITLES})
            )
            male_only_on_female = (sex == 'female') & label_lower.isin(
                {c.lower() for c in self._MALE_ONLY_CAUSE_TITLES}
            )
        else:
            maternal_on_male = pd.Series(False, index=df.index)
            male_only_on_female = pd.Series(False, index=df.index)

        if age_group_col is not None:
            age_group = df[age_group_col].astype(str).str.strip().str.lower()
            maternal_on_child_or_neonate = is_maternal_label & age_group.isin({'child', 'neonate'})
            neonate_on_child_or_adult = is_neonate_label & age_group.isin({'child', 'adult'})
        else:
            maternal_on_child_or_neonate = pd.Series(False, index=df.index)
            neonate_on_child_or_adult = pd.Series(False, index=df.index)

        implausible = (
            maternal_on_male | male_only_on_female
            | maternal_on_child_or_neonate | neonate_on_child_or_adult
        )

        n = int(implausible.sum())
        report['dropped_implausible_demographics'] = n
        if n:
            detail_cols = [c for c in (sex_col, age_group_col, target_col) if c]
            report['details']['implausible_demographics'] = (
                df.loc[implausible, detail_cols]
                .value_counts()
                .reset_index(name='count')
                .to_dict('records')
            )
            if self.verbose:
                print(f"Demographic plausibility filter: dropping {n} record(s) with a "
                      f"sex- or age-implausible cause of death (e.g. maternal cause on a "
                      f"male/child decedent, neonatal cause on a child/adult decedent).")

        return df.loc[~implausible].copy(), report

    def _apply_vman_dq_quality_filter(self, df, report, min_ici: float = 70.0):
        """Drop training rows using vman_dq's Internal Consistency Index (ICI):

        1. Any row where vman_dq's own C5 rule finds the RAW symptom data
           itself contradictory on a pregnancy/maternal-vs-sex question
           (a female-only pregnancy/maternal-health question answered for a
           male decedent) is dropped outright, regardless of overall ICI
           score - this is the same class of "maternal on man"
           physician/data-entry error targeted above, but caught from the
           underlying interview data rather than the label.

           vman_dq's rule IDs were renumbered when its ICI indicator was
           redesigned (see vman_dq/dqa.py's module docstring): C5 is now
           the comprehensive pregnancy/maternal-vs-sex check (5
           hand-verified fields including id10305), replacing what used to
           be split across two narrower rules also then called C1 and C8.
           Update this reference if vman_dq's rule IDs change again.
        2. Any row whose overall ICI falls in vman_dq's published "Critical"
           tier (< 70%, per the manuscript's own tier boundaries) is dropped
           as having too many internal contradictions elsewhere to trust as
           a clean training example.

        Uses vman_dq's compute_ici() directly rather than reimplementing
        similar checks, so this stays in lockstep with the indicator package.
        """
        try:
            from vman_dq import compute_ici
        except ImportError:
            if self.verbose:
                print("WARNING: vman_dq.compute_ici unavailable - skipping "
                      "vman_dq-based training quality filter.")
            return df, report

        ici, flags, _ = compute_ici(df)

        pregnancy_rules = [r for r in ('C5',) if r in flags.columns]
        pregnancy_violation = (
            flags[pregnancy_rules].any(axis=1) if pregnancy_rules
            else pd.Series(False, index=df.index)
        )

        valid_ici = ici.dropna()
        report['vman_dq_ici_summary'] = {
            'n_scored': int(valid_ici.shape[0]),
            'mean_ici': float(valid_ici.mean()) if not valid_ici.empty else None,
            'rules_applied': list(flags.columns),
        }

        low_ici = ici.notna() & (ici < min_ici) & ~pregnancy_violation
        drop_mask = pregnancy_violation | low_ici

        report['dropped_vman_dq_pregnancy_male_contradiction'] = int(pregnancy_violation.sum())
        report['dropped_vman_dq_low_ici'] = int(low_ici.sum())

        if self.verbose and drop_mask.any():
            print(f"vman_dq quality filter: dropping {int(pregnancy_violation.sum())} record(s) with "
                  f"pregnancy/maternal-vs-sex contradictions in the raw interview data (C5), "
                  f"and {int(low_ici.sum())} further record(s) in the ICI Critical tier (<{min_ici}%).")

        return df.loc[~drop_mask].copy(), report

    def _build_training_audit_report(self, initial_rows, quality_report, quality_details, cluster_report, final_rows, instrument_report=None):
        """Build a pre-training audit report that explains how records were filtered or clustered."""
        report = {
            'input_rows': int(initial_rows),
            'rows_after_quality_filter': int(quality_report.get('qc_kept_rows', 0)),
            'rows_after_clustering': int(cluster_report.get('rows_after_clustering', 0)),
            'rows_final_for_training': int(final_rows),
            'missing_or_unknown_labels': int(quality_report.get('dropped_missing_or_unknown', 0)),
            'kept_as_indeterminate_labels': int(quality_report.get('kept_as_indeterminate', 0)),
            'unmapped_who_cause_labels': int(quality_report.get('dropped_unmapped_who_cause', 0)),
            'implausible_demographic_labels': int(quality_report.get('dropped_implausible_demographics', 0)),
            'vman_dq_pregnancy_male_contradictions': int(quality_report.get('dropped_vman_dq_pregnancy_male_contradiction', 0)),
            'vman_dq_low_ici_rows': int(quality_report.get('dropped_vman_dq_low_ici', 0)),
            'vman_dq_ici_summary': quality_report.get('vman_dq_ici_summary', {}),
            'quality_mismatch_rows': int(quality_report.get('qc_mismatch_rows', 0)),
            'quality_agree_rows': int(quality_report.get('qc_agree_rows', 0)),
            'clustered_rare_labels': int(cluster_report.get('clustered_label_count', 0)),
            'filtered_causes': quality_details.get('filtered_missing_or_unknown', []),
            'kept_as_indeterminate_causes': quality_details.get('kept_as_indeterminate', []),
            'implausible_demographic_causes': quality_details.get('implausible_demographics', []),
            'inconsistent_causes': quality_details.get('inconsistent_causes', []),
            'clustered_causes': cluster_report.get('clustered_causes', []),
        }

        if instrument_report:
            report['instrument_context'] = instrument_report

        return report

    @staticmethod
    def _detect_icd_version(icd_series):
        """Return '10' or '11' based on the dominant coding pattern in the series."""
        sample = icd_series.dropna().astype(str).head(50)
        icd10_matches = sample.str.match(r'^[A-Z]\d{2}').sum()
        return '10' if icd10_matches / max(len(sample), 1) > 0.5 else '11'

    def _infer_icd_family(self, icd_code, icd_version=None):
        """Map an ICD code to a broad disease family.

        Accepts ICD-10 (e.g. 'A09', 'I50') and ICD-11 (e.g. '1F40.Y', 'KB21.0').
        icd_version is inferred from the code format when not supplied.
        """
        if pd.isna(icd_code):
            return None
        code = str(icd_code).strip().upper()
        if not code or code in {'NAN', 'NONE'}:
            return None

        # Auto-detect if not provided
        if icd_version is None:
            icd_version = '10' if re.match(r'^[A-Z]\d{2}', code) else '11'

        if icd_version == '10':
            return self._infer_icd10_family(code)
        return self._infer_icd11_family(code)

    def _infer_icd10_family(self, code):
        """Map an ICD-10 code to a broad disease family."""
        match = re.match(r'^([A-Z])(\d{2})', code)
        if not match:
            return None
        letter = match.group(1)
        chapter_number = int(match.group(2))

        if letter in {'A', 'B'}:
            return 'infectious'
        if letter == 'C' or (letter == 'D' and chapter_number <= 48):
            return 'neoplasms'
        if letter == 'D' and chapter_number >= 50:
            return 'blood'
        if letter == 'E':
            return 'endocrine'
        if letter == 'F':
            return 'mental'
        if letter == 'G':
            return 'neurological'
        if letter == 'H':
            return 'sensory'
        if letter == 'I':
            return 'cardiovascular'
        if letter == 'J':
            return 'respiratory'
        if letter == 'K':
            return 'digestive'
        if letter == 'L':
            return 'skin'
        if letter == 'M':
            return 'musculoskeletal'
        if letter == 'N':
            return 'genitourinary'
        if letter == 'O':
            return 'maternal'
        if letter == 'P':
            return 'perinatal'
        if letter == 'Q':
            return 'congenital'
        if letter == 'R':
            return 'symptoms'
        if letter in {'S', 'T', 'V', 'W', 'X', 'Y'}:
            return 'injury'
        if letter == 'U':
            return 'other'
        return None

    def _infer_icd11_family(self, code):
        """Map an ICD-11 code to a broad disease family.

        ICD-11 chapter prefixes (first character):
          1-9  → chapters 1-9 (infectious, neoplasms, blood, immune, endocrine,
                                mental, sleep, neurological, visual)
          A    → ear/mastoid
          B    → cardiovascular
          C    → respiratory
          D    → digestive
          E    → skin
          F    → musculoskeletal
          G    → genitourinary
          H    → sexual health
          J    → maternal/obstetric
          K    → perinatal
          L    → congenital/developmental
          M    → symptoms/signs
          N    → injury
          P    → external causes
        """
        _ICD11_MAP = {
            '1': 'infectious',   '2': 'neoplasms',      '3': 'blood',
            '4': 'immune',       '5': 'endocrine',       '6': 'mental',
            '7': 'other',        '8': 'neurological',    '9': 'sensory',
            'A': 'sensory',      'B': 'cardiovascular',  'C': 'respiratory',
            'D': 'digestive',    'E': 'skin',             'F': 'musculoskeletal',
            'G': 'genitourinary','H': 'other',            'J': 'maternal',
            'K': 'perinatal',    'L': 'congenital',       'M': 'symptoms',
            'N': 'injury',       'P': 'injury',           'Q': 'other',
            'X': 'other',
        }
        if not code:
            return None
        return _ICD11_MAP.get(code[0])

    def _infer_cause_family_from_label(self, label):
        """Map a verbal autopsy cause label to a broad training family."""
        text = str(label).strip().lower()
        if not text or text in {'nan', 'none'}:
            return None

        if any(pattern in text for pattern in self.taxonomy.get('unknown_patterns', [])):
            return 'review'

        for family_rule in self.taxonomy.get('families', []):
            family = family_rule.get('name')
            keywords = family_rule.get('keywords', [])
            if any(keyword in text for keyword in keywords):
                return family

        return 'other'

    def _who_cluster_label(self, cause_label: str, who_meta: dict) -> str:
        """Derive a cluster label for a rare cause using the WHO hierarchy.

        Priority:
          1. pcva_who_major  (e.g. "Infectious and parasitic diseases" → cluster_infectious_and_parasitic_diseases)
          2. pcva_who_broad  (e.g. "Communicable" → cluster_communicable)
          3. Text-keyword fallback via _infer_cause_family_from_label
        """
        meta = who_meta.get(cause_label, {})
        for key in ('pcva_who_major', 'pcva_who_broad'):
            val = str(meta.get(key, '') or '').strip()
            if val and val.lower() not in ('nan', 'none', ''):
                slug = re.sub(r'[^a-z0-9]+', '_', val.lower()).strip('_')
                return f'cluster_{slug}'

        family = self._infer_cause_family_from_label(cause_label)
        if family in {None, 'review'}:
            family = 'other'
        return f'cluster_{family}'

    def _cluster_rare_causes(self, df, target_col='pcva_who_cod'):
        """Collapse sparse causes into WHO-hierarchy cluster groups before training.

        Uses pcva_who_major / pcva_who_broad (if present in df) to derive cluster
        labels, so clusters align with the same WHO cause hierarchy used for mapping.
        Falls back to text-keyword inference when WHO metadata is not available.
        """
        if target_col not in df.columns:
            return df.copy(), {}, {'clustered_label_count': 0, 'clustered_causes': [], 'rows_after_clustering': len(df)}

        working = df.copy()
        counts = working[target_col].value_counts(dropna=False)

        def _is_protected(label) -> bool:
            floor = self.protected_causes.get(str(label))
            return floor is not None and counts.get(label, 0) >= floor

        rare_labels = [
            label for label in counts[counts < self.min_vc].index
            if pd.notna(label) and not _is_protected(label)
        ]
        protected_kept = [
            str(label) for label in counts.index
            if pd.notna(label) and counts[label] < self.min_vc and _is_protected(label)
        ]
        if self.verbose and protected_kept:
            print(f"Protected causes kept standalone despite being under min_vc={self.min_vc}: "
                  f"{protected_kept}")

        if not rare_labels:
            return working, {}, {'clustered_label_count': 0, 'clustered_causes': [], 'rows_after_clustering': len(working)}

        # Build a per-cause WHO metadata lookup (one row per unique cause label)
        who_meta_cols = [c for c in ('pcva_who_major', 'pcva_who_broad') if c in working.columns]
        if who_meta_cols:
            who_meta = (
                working[[target_col] + who_meta_cols]
                .dropna(subset=[target_col])
                .drop_duplicates(subset=[target_col])
                .set_index(target_col)
                .to_dict('index')
            )
        else:
            who_meta = {}

        cluster_map = {}
        cluster_summary = []
        for label in sorted(rare_labels):
            cluster_label = self._who_cluster_label(str(label), who_meta)
            cluster_map[str(label)] = cluster_label
            cluster_summary.append({
                'cause': str(label),
                'count': int(counts.get(label, 0)),
                'cluster': cluster_label,
            })
            working.loc[working[target_col] == label, target_col] = cluster_label

        # Second sweep: any label that still has < 2 records after clustering
        # (e.g. a cluster that received only one rare cause with one record)
        # cannot be used in a stratified split — merge into cluster_other.
        post_counts = working[target_col].value_counts(dropna=False)
        tiny_labels = [label for label in post_counts[post_counts < 2].index if pd.notna(label)]
        for label in tiny_labels:
            cluster_map[str(label)] = 'cluster_other'
            working.loc[working[target_col] == label, target_col] = 'cluster_other'
            cluster_summary.append({
                'cause': str(label),
                'count': int(post_counts.get(label, 0)),
                'cluster': 'cluster_other',
                'reason': 'post-cluster singleton',
            })

        if self.verbose:
            print("Rare cause clustering applied (WHO hierarchy):")
            for original, cluster_label in list(cluster_map.items())[:20]:
                print(f"  {original!r} → {cluster_label}")
            print(f"  Classes after clustering: {working[target_col].nunique()}")

        return working, cluster_map, {
            'clustered_label_count': len(cluster_map),
            'clustered_causes': cluster_summary,
            'rows_after_clustering': len(working),
        }

    def compute_confirmation_sample_weights(self, X, y, confirmation_map=None) -> np.ndarray:
        """Per-row training weights: 1.0 by default, boosted for rows where a
        direct professional-confirmation question (e.g. id10142, "was there a
        diagnosis by a health professional of sickle cell disease?") matches
        the row's own label.

        This is the closest available lever to InterVA5's hand-set Bayesian
        likelihood weights - XGBoost has no mechanism to hard-assign "this
        feature matters a lot for this class" the way InterVA5's probbase
        does, but sample_weight raises the loss penalty for misclassifying
        these specific, well-evidenced rows, which pushes training in the
        same direction.

        X must still contain the raw confirmation columns - call this before
        any column dropping that might remove them (i.e. before
        _encode_features). y is the raw (un-encoded) label series/array,
        same row order and length as X.
        """
        cmap = DEFAULT_CONFIRMATION_MAP if confirmation_map is None else confirmation_map
        weights = np.ones(len(X), dtype=float)
        y_arr = np.asarray(y)
        for cause, (cols, multiplier) in cmap.items():
            cols = (cols,) if isinstance(cols, str) else tuple(cols)
            available = [c for c in cols if c in X.columns]
            if not available:
                continue
            confirmed = np.zeros(len(X), dtype=bool)
            for col in available:
                confirmed |= X[col].astype(str).str.strip().str.lower().isin(
                    ['1', 'yes', 'true']
                ).to_numpy()
            boost = confirmed & (y_arr == cause)
            if boost.any():
                weights[boost] = multiplier
                if self.verbose:
                    print(f"Sample weight: {int(boost.sum())} {cause!r} row(s) confirmed via "
                          f"{available} - weighted x{multiplier}")
        return weights
    
    
        # 'Malaria': ['id10077','id10126','id10127','id10128','id10130','id10131','id10133','id10134','id10135','id10136','id10137',
        #         'id10142','id10143','id10144','id10148','id10149','id10152','id10153','id10159','id10166','id10168','id10173',
        #         'id10174','id10181','id10186','id10188','id10189','id10193','id10194','id10200','id10204','id10207','id10208',
        #         'id10210','id10214','id10219','id10223','id10227','id10230','id10233','id10238','id10241','id10243','id10244',
        #         'id10245','id10246','id10247','id10249','id10252','id10253','id10258','id10261','id10264','id10265','id10267',
        #         'id10268','id10270']

        # 'HIV/AIDS' : ['id10126','id10127','id10128','id10129','id10130','id10131','id10132','id10133','id10134','id10135','id10136',
        #               'id10137','id10138','id10139','id10140','id10141','id10142','id10143','id10144','id10152','id10153','id10159',
        #               'id10166','id10168','id10173','id10174','id10181','id10186','id10188','id10189','id10193','id10194','id10200',
        #               'id10204','id10207','id10208','id10210','id10212','id10214','id10219','id10223','id10227','id10228','id10230',
        #               'id10233','id10237','id10238','id10241','id10243','id10244','id10245','id10246','id10249','id10252','id10253',
        #               'id10258','id10261','id10264','id10265','id10267','id10268','id10270']

    def _get_feature_sets(self):
        """Define feature groupings"""
        return {
            'demographic': ['id10019','id10059','id10063','id10064','id10065','ageinyears', 'age_group', 'isneonatal','ischild', 'isadult'],
            'accident_injuries': ['id10077', 'id10079', 'id10080', 'id10081','id10082', 'id10083', 'id10084', 'id10085', 'id10086', 
                                  'id10087', 'id10088', 'id10089', 'id10090','id10091', 'id10092', 'id10093', 'id10094', 'id10095', 
                                  'id10096', 'id10097', 'id10098', 'id10099','id10100'],
            'medical_history': ['id10123','id10125', 'id10126', 'id10127', 'id10128','id10129', 'id10130', 'id10131', 'id10132', 'id10133',
                                'id10134', 'id10135', 'id10136', 'id10137','id10138', 'id10139', 'id10140', 'id10141', 'id10142',
                                'id10143', 'id10144','id10148','id10149'],
            'general_symptoms': ['id10147', 'id10148_a','id10173_a', 'id10173', 'id10174','id10181', 'id10186', 'id10188', 'id10189', 'id10193',
                                 'id10194', 'id10195','id10200', 'id10204', 'id10207','id10208', 'id10210', 'id10212', 'id10214', 'id10219',
                                 'id10223', 'id10227', 'id10228', 'id10230','id10233', 'id10237', 'id10238', 'id10241', 'id10243',
                                 'id10244', 'id10245', 'id10246','id10247', 'id10249', 'id10252', 'id10253', 'id10258', 'id10261',
                                 'id10264', 'id10265','id10267', 'id10268', 'id10270', 'id10295', 'id10296', 'id10304', 'id10305',
                                 'id10306','id10307', 'id10310','id10152','id10153','id10158','id10159','id10162','id10163','id10161',
                                 'id10166','id10168','id10182','id10183','id10185','id10187','id10191','id10192','id10199','id10201','id10202'],
            'risk_factors': ['id10411', 'id10412', 'id10413','id10414','id10415','id10416'],
            'hs_utilization': ['id10418', 'id10419', 'id10420', 'id10421', 'id10422', 'id10423', 'id10424','id10425','id10426', 'id10427',
                               'id10428','id10429','id10430','id10431','id10432','id10433','id10435','id10437','id10438','id10445','id10446'],
            'background_context':['id10450','id10451','id10452','id10453','id10454', 'id10455', 'id10456', 'id10457', 'id10458', 'id10459']
        }
    
    def _droprows_by_value_counts(self, df, column, threshold):
        """Filter dataframe by value counts in specified column"""
        vc = df[column].value_counts()
        return df[df[column].isin(vc[vc > threshold].index)] 
    

    def _drop_na_columns(self, dataframe:pd.DataFrame, th:float=0.7):
        return dataframe.dropna(thresh = th * len(dataframe), axis=1)  # Drop columns with more than 70% NA values

    def _dropcols_by_threshold(self, df, th:float=0.7, target_col='pcva_ucod'):
        cod_dfs = {cod: df[df[target_col] == cod] for cod in df[target_col].dropna().unique()}

        temp_df = []
        for cod in cod_dfs:
            cod_na_dropped = self._drop_na_columns(cod_dfs[cod], th)
            if self.verbose:
                print(f"Dataframe: {cod}, Shape before dropping NA: {cod_dfs[cod].shape}, Shape after dropping NA: {cod_na_dropped.shape}")
            temp_df.append(cod_na_dropped)
        return pd.concat(temp_df, axis=0)
    
    def _encode_features(self, X):
        """Encode categorical features with robust 1D handling"""
        # Store original index to ensure consistent length
        original_index = X.index if hasattr(X, 'index') else pd.RangeIndex(len(X))
        
        # Ensure we're working with a DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        
        # Make a copy to avoid modifying original data
        X = X.copy()
        
        # Process each categorical column
        encoders = {}
        encoded_dfs = []
        
        for col in X.select_dtypes(include=['object']).columns:
            try:
                # Convert column to 1D Series
                col_data = X[col]
                if isinstance(col_data, pd.DataFrame):  # Handle case where column is 2D
                    col_data = col_data.iloc[:, 0]  # Take first column
                
                col_data = normalize_categorical_series(col_data)

                # Get unique values safely
                unique_vals = pd.Series(col_data).unique()
                
                # Handle yes/no/dk columns specially
                if set(unique_vals).issubset({'yes', 'no', 'dk'}):
                    mapping = {'yes': 1, 'no': 0, 'dk': -1}
                    encoded = col_data.map(mapping)
                    encoders[col] = mapping
                else:
                    le = LabelEncoder()
                    encoded = le.fit_transform(col_data)
                    encoders[col] = le
                    
                encoded_dfs.append(pd.DataFrame({col: encoded}, index=original_index))
                
            except Exception as e:
                if self.verbose:
                    print(f"Error encoding column {col}: {str(e)}")
                # Fallback to simple numeric encoding
                col_data = X[col].iloc[:, 0] if isinstance(X[col], pd.DataFrame) else X[col]
                encoded = pd.factorize(col_data.astype(str))[0]
                encoders[col] = None
                encoded_dfs.append(pd.DataFrame({col: encoded}, index=original_index))
        
        # Combine features while preserving original index
        numeric_df = X.select_dtypes(exclude=['object'])
        full_df = pd.concat([numeric_df] + encoded_dfs, axis=1)
        
        # Verify we maintained the same number of samples
        if len(full_df) != len(original_index):
            raise ValueError(
                f"Encoding changed number of samples from {len(original_index)} to {len(full_df)}"
            )
        
        return full_df, encoders
    
    def _scale_features(self, X, fit=True):
        """Scale features while preserving column names.

        fit=True (default) for training; fit=False to transform with an already-fitted scaler.
        """
        if not hasattr(self, 'scaler'):
            self.scaler = StandardScaler()

        if isinstance(X, np.ndarray):
            if not hasattr(self, 'feature_names_in_'):
                raise ValueError("Can't scale numpy array without feature names")
            X = pd.DataFrame(X, columns=self.feature_names_in_)

        X_scaled = self.scaler.fit_transform(X) if fit else self.scaler.transform(X)

        scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
        duplicates = scaled_df.columns.duplicated()
        if duplicates.any():
            print(f"Warning: The following columns were found/created and removed while preparing the training dataset: {scaled_df.columns[duplicates].tolist()}")
            scaled_df = scaled_df.loc[:, ~duplicates]

        return scaled_df, self.scaler
    
    def _encode_target(self, y):
        """Encode target variable"""
        if len(y.shape) > 1:
            raise ValueError("Target variable y must be 1-dimensional. Got shape {}".format(y.shape))
    
        le = LabelEncoder()
        try:
            y_encoded = le.fit_transform(y)
            self.classes_ = le.classes_  # Store the original class labels
            self.class_mapping = dict(zip(y_encoded, y))
            return y_encoded, le
        except Exception as e:
            raise ValueError(f"Error encoding target variable: {str(e)}")
        
    def _validate_input_data(self, df):
        """Comprehensive data quality checks before prediction"""
        errors = []
        warnings = []
        
        # 1. Check column presence
        missing_cols = set(self.final_training_columns) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")
        
        # 2. Check data types
        for col in self.feature_encoders.keys():
            if col in df.columns:
                if not pd.api.types.is_string_dtype(df[col]) and not pd.api.types.is_numeric_dtype(df[col]):
                    warnings.append(f"Column {col} has unexpected dtype: {df[col].dtype}")
        
        # 3. Check for empty/NA columns
        empty_cols = []
        for col in self.feature_encoders.keys():
            if col in df.columns:
                if df[col].isna().all() or df[col].eq('').all():
                    empty_cols.append(col)
        if empty_cols:
            warnings.append(f"Completely empty columns: {empty_cols}")
        
        # 4. Check for problematic values
        problematic_records = {}
        for col in self.feature_encoders.keys():
            if col in df.columns:
                # Check for non-string values in categorical columns
                if col in self.feature_encoders and not pd.api.types.is_string_dtype(df[col]):
                    problematic_records[col] = df[~df[col].astype(str).str.isalnum()].index.tolist()
        
        if problematic_records:
            warnings.append(f"Potential problematic values in columns: {problematic_records}")
        
        # Return or raise errors
        if errors:
            raise ValueError("\n".join(errors))
        
        if warnings and self.verbose:
            print("\nData Quality Warnings:")
            print("\n".join(warnings))
        
        return True

    def _merge_duplicate_columns(self, df):
        """
        Merge duplicate columns in a DataFrame by column name, keeping non-empty content,
        and return a DataFrame with unique column names.
        
        Returns:
            DataFrame with duplicates merged
            Dictionary of merge operations performed
        """
        # Make a copy to avoid changing the original
        df_clean = df.copy()
        duplicates_report = {}
        
        # Find duplicate columns (case-sensitive)
        col_counts = df_clean.columns.value_counts()
        duplicate_cols = col_counts[col_counts > 1].index.tolist()
        
        for col in duplicate_cols:
            # Find all columns with this duplicate name
            matching_cols = [c for c in df_clean.columns if c == col]
            
            if len(matching_cols) > 1:
                # Create merged column (first non-null value across duplicates)
                merged = (
                    df_clean[matching_cols]
                    .astype(str)
                    .replace({'nan': None, '': None})
                    .bfill(axis=1)
                    .iloc[:, 0]
                )
                
                # Record merge operation
                duplicates_report[col] = {
                    'kept': col,
                    'dropped': matching_cols[1:],
                    'action': 'merged with first non-empty value kept'
                }
                
                # Remove all duplicates and add merged column
                df_clean = df_clean.drop(columns=matching_cols)
                df_clean[col] = merged
        
        # Optional verbose reporting
        if self.verbose and duplicates_report:
            print(f"Merged {len(duplicates_report)} duplicate column groups")
            for col, info in duplicates_report.items():
                print(f"- Kept '{info['kept']}', dropped {info['dropped']}")
        
        return df_clean

        
    