import joblib
import os
import threading
import time
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, Optional
from .instrument_dictionary import detect_instrument_version
from .narrative import NarrativeEmbedder, NARRATIVE_COLS
from .processing import (
    normalize_categorical_series,
    MATERNAL_ONLY_CAUSE_TITLES,
    NEONATE_ONLY_CAUSE_TITLES,
    MATERNAL_MAX_AGE_YEARS,
    DEFAULT_CONFIRMATION_MAP,
)

try:
    import shap as _shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False


def _set_model_threads(model, n: int) -> dict:
    """Set internal thread-count on XGBoost / sklearn models. Returns original values."""
    saved = {}
    for attr in ('nthread', 'n_jobs', 'num_threads'):
        if hasattr(model, attr):
            try:
                saved[attr] = getattr(model, attr)
                setattr(model, attr, n)
            except Exception:
                pass
    return saved


def _restore_model_threads(model, saved: dict) -> None:
    for attr, val in saved.items():
        try:
            setattr(model, attr, val)
        except Exception:
            pass


class CCVAPredictor:
    def __init__(self, model_path='models/ccva_model.pkl', verbose=False):
        """Load trained model and all preprocessing objects from a saved artifact."""
        artifacts = joblib.load(model_path)
        self.model = artifacts['model']
        self.scaler = artifacts['scaler']
        self.label_encoder = artifacts['label_encoder']
        self.feature_encoders = artifacts['feature_encoders']
        self.preprocessor = artifacts['preprocessor']
        self.original_classes = set(artifacts['original_classes'])
        self.ood_threshold         = artifacts.get('ood_threshold')
        self.ood_entropy_threshold = artifacts.get('ood_entropy_threshold')
        # DK threshold: enforce a minimum of 0.60.
        # Old artifacts were calibrated on quality-filtered training data, giving
        # unrealistically tight thresholds (~0.15) that over-flag prediction data.
        # 0.60 means ">60 % of feature columns are missing" — genuinely unusable.
        raw_dk = artifacts.get('dk_threshold', 0.60)
        self.dk_threshold = max(raw_dk, 0.60)
        # cluster_* classes (processing.py's _cluster_rare_causes) are
        # heterogeneous grab-bags by construction - the loosest decision
        # boundary of any class in the model, and the real root cause behind
        # a confirmed misclassification (VA uuid:006f9dde-... called
        # "External Causes of Death" at 98% confidence despite zero injury
        # evidence in the record). A record with no clear evidence for
        # anything specific can still produce a very peaked softmax onto the
        # nearest grab-bag, which plain entropy/confidence OOD doesn't catch
        # since the distribution genuinely IS peaked - just onto the wrong
        # kind of class. 0.90 is a heuristic default (most genuinely
        # well-evidenced predictions clear it easily; this specific bug's
        # softmax didn't), not yet backed by a proper per-cluster-class
        # calibration study - override via artifacts['cluster_confidence_threshold']
        # or by setting the attribute directly once there's real validation
        # data to tune it against.
        self.cluster_confidence_threshold = artifacts.get('cluster_confidence_threshold', 0.90)
        self.instrument_version          = artifacts.get('instrument_version')
        self.training_instrument_versions = artifacts.get('training_instrument_versions',
                                                          [self.instrument_version])
        self.verbose          = verbose
        self.expected_columns = list(self.preprocessor.final_training_columns)
        self.union_feature_columns = list(
            artifacts.get('union_feature_columns') or self.expected_columns
        )
        # Per-class training counts for Wilson confidence intervals
        self.training_class_counts = artifacts.get('training_class_counts', {})

        # Narrative embedding metadata
        self.narrative_dims       = int(artifacts.get('narrative_dims', 0) or 0)
        narrative_model_name      = artifacts.get('narrative_model_name')
        self._narrative_embedder  = (
            NarrativeEmbedder(model_name=narrative_model_name, verbose=verbose)
            if self.narrative_dims > 0 and narrative_model_name
            else None
        )

        if self.ood_threshold is not None and not (0 < self.ood_threshold < 1):
            print(f"WARNING: Unusual OOD threshold {self.ood_threshold:.4f} — disabling OOD filter.")
            self.ood_threshold = None

        label_classes = set(self.label_encoder.classes_)
        if self.original_classes != label_classes:
            print("WARNING: original_classes don't match label encoder classes")

        # Catch a class this model has that *looks* age/sex-restricted (see
        # _PLAUSIBILITY_KEYWORDS) but isn't in either guard list - printed at
        # load time, every time, specifically so it can't ship unnoticed the
        # way "Birth asphyxia" did on the first retrain that produced it as a
        # standalone class instead of a WHO cluster.
        guarded = (
            self._MATERNAL_ONLY_CLASSES | self._NEONATE_ONLY_CLASSES
            | self._EXTERNAL_CAUSE_CLASSES | frozenset(self._MECHANISM_SPECIFIC_CLASSES)
        )
        unguarded_suspects = sorted(
            c for c in self.original_classes
            if c not in guarded and any(k in c.lower() for k in self._PLAUSIBILITY_KEYWORDS)
        )
        if unguarded_suspects:
            print(f"WARNING: class(es) {unguarded_suspects} look age/sex-restricted by name "
                  f"but aren't in _MATERNAL_ONLY_CLASSES or _NEONATE_ONLY_CLASSES - "
                  f"add them if they should be plausibility-constrained.")

        if self.verbose:
            versions_str = ', '.join(str(v) for v in self.training_instrument_versions if v)
            model_name   = artifacts.get('model_name', type(self.model).__name__)
            ood_str = (
                f"entropy>{self.ood_entropy_threshold:.3f}"
                if self.ood_entropy_threshold is not None
                else f"conf<{self.ood_threshold}"
            )
            print(f"Model loaded: {model_name} | instrument={versions_str or self.instrument_version}, "
                  f"{len(self.union_feature_columns)} union features, "
                  f"{len(self.original_classes)} classes, "
                  f"narrative_dims={self.narrative_dims}, "
                  f"OOD={ood_str}, DK threshold={self.dk_threshold:.0%}")

        # Column order the scaler was fit on — used for reindexing before transform.
        # New artifacts store this explicitly; old ones require reconstruction.
        _stored_cols = artifacts.get('scaler_feature_columns')
        if _stored_cols:
            self.scaler_feature_columns = list(_stored_cols)
        else:
            # Old artifact: _encode_features puts numeric cols first then categorical.
            # Reconstruct that order: anything NOT in feature_encoders is numeric.
            _enc_keys = set(self.feature_encoders.keys())
            _all = list(self.preprocessor.final_training_columns)
            _numeric = [c for c in _all if c not in _enc_keys]
            _categ   = [c for c in _all if c in _enc_keys]
            self.scaler_feature_columns = _numeric + _categ

        # Feature-label lookup and SHAP explainer (lazy-init on first predict_detailed call)
        self._feature_labels: dict = {}
        self._shap_explainer = None

    # ---------------------------------------------------------------------- #
    #  Internal helpers                                                        #
    # ---------------------------------------------------------------------- #

    def _build_feature_labels(self):
        """Build {column_name_lower → English question label} from instrument dictionaries."""
        labels: dict = {}
        instr_dict = getattr(self.preprocessor, 'instrument_dictionary', None)
        if not isinstance(instr_dict, dict):
            return labels
        # Flat dict with a top-level 'survey' key (most common case)
        if 'survey' in instr_dict:
            survey_lists = [instr_dict['survey']]
        else:
            # Nested {version: sub_dict} mapping — collect survey from each sub-dict
            survey_lists = [v['survey'] for v in instr_dict.values()
                            if isinstance(v, dict) and 'survey' in v]
        for survey in survey_lists:
            for q in (survey if isinstance(survey, list) else []):
                name = q.get('name') or q.get('normalized_name') or ''
                label = (q.get('label_en') or q.get('label') or '').strip()
                if name and label:
                    labels[name.lower()] = label
        return labels

    def _get_shap_explainer(self):
        if self._shap_explainer is None and _HAS_SHAP:
            self._shap_explainer = _shap.TreeExplainer(self.model)
        return self._shap_explainer

    # Minimum fraction of total |SHAP| that the narrative block must contribute
    # before it appears in the notes.  0.15 = 15 %.
    _NARRATIVE_NOTE_THRESHOLD = 0.15

    # Values that carry no interpretive meaning for a human reader.
    _UNINFORMATIVE_VALUES = frozenset({'nan', 'none', 'skipped', '?', '', 'null', 'na', 'n/a', '########'})

    # Feature columns that are administrative/metadata, not clinical signals:
    # id10010* is the VA interviewer's own name/age/sex/ID (who conducted the
    # interview, not who died); id10020-id10023* is the date-of-birth/
    # date-of-death family (both the "is it known?" completeness flags and
    # the recorded dates themselves); id10069* is whether/whether-there-is-a-
    # certificate for civil registration. None of these describe the
    # decedent's symptoms, yet several showed up as top "explainer"
    # contributors on real records (date of death "pushing towards" Diabetes
    # mellitus and, on another record, towards Malaria; the civil-
    # registration question doing the same on two unrelated records) -
    # confirmed these are genuinely in the trained feature set with real,
    # non-trivial global importance (id10023_a ranked #57 of 742 features, on
    # par with an actual diabetes-diagnosis question), almost certainly
    # because date/administrative fields proxy for which source dataset or
    # time period a record came from rather than anything clinical - a
    # confound, not a cause. id10020-id10022 were added alongside id10023 for
    # the same reason even though they hadn't individually surfaced yet: a
    # "was this date known?" flag has the identical dataset-proxy risk as the
    # date value it accompanies. Suppressing them here stops them being
    # shown as if they explained a decision; it does not stop the model
    # using them, which argues for excluding them from the feature set
    # itself on the next retrain (vman_ml/instrument_dictionary.py's
    # feature-column selection), not just here.
    _SUPPRESSED_FEATURES = frozenset({
        'id10010', 'id10010a', 'id10010b', 'id10010c',
        'id10020', 'id10021',
        'id10022', 'id10023', 'id10023_a', 'id10023_b',
        'id10069', 'id10069_a',
    })

    # Cause-of-death classes that require the decedent to be an adult female
    # who could plausibly be pregnant or post-partum. Never valid for a male
    # decedent, or for a child/neonate decedent. Mirrors vman_dq's ICI C5
    # biological-plausibility rule (pregnancy/maternal responses for a male
    # decedent), applied here to the model's output rather than input data.
    #
    # This list (and _NEONATE_ONLY_CLASSES below) is retrain-dependent: which
    # causes end up as real standalone classes versus folded into a WHO
    # cluster depends on min_vc and how many examples of each this specific
    # training run had - a class named here is only useful if the *current*
    # model actually has it (see _class_columns, which silently no-ops on a
    # class this model doesn't have). A retrain that promotes a previously-
    # clustered maternal/neonatal cause to standalone status needs an entry
    # added here too, or that new class goes unguarded - see the
    # keyword-based load-time check in __init__ below, which exists
    # specifically to catch that before it ships silently again.
    #
    # Imported from processing.py (single canonical copy) rather than
    # redefined here - processing.py's DataPreprocessor._flag_implausible_cause_demographics
    # enforces the training-time mirror of this same rule, and two
    # independent copies of "which classes are maternal/neonate-only" is
    # exactly the kind of drift that already bit this codebase once (see
    # normalize_categorical_series's docstring).
    _MATERNAL_ONLY_CLASSES = MATERNAL_ONLY_CAUSE_TITLES

    # Cause-of-death classes that, by WHO taxonomy definition, only apply to
    # a neonate (death within the first 28 days of life) or a stillbirth -
    # not merely rare in an older child or adult, but definitionally out of
    # scope for them. Same kind of near-tautological implausibility as
    # _MATERNAL_ONLY_CLASSES, just gated on the opposite direction (must be
    # neonate, rather than must not be). See the retrain-dependence and
    # canonical-copy notes on _MATERNAL_ONLY_CLASSES above - both apply here.
    _NEONATE_ONLY_CLASSES = NEONATE_ONLY_CAUSE_TITLES

    # WHO's standard definition of "women of reproductive age" is 15-49;
    # only the upper bound matters here since is_child/isneonatal already
    # rule out anyone too young. A maternal-cause prediction above this age
    # is exactly as implausible as one for a male decedent - being female
    # and nominally "adult" isn't on its own enough to make Pregnancy-related
    # sepsis etc. a plausible cause of death.
    _MATERNAL_MAX_AGE_YEARS = MATERNAL_MAX_AGE_YEARS

    # External-cause classes - standalone ("Road traffic accident") or the
    # catch-all cluster that absorbs every other rare external-cause subtype
    # (drowning, poisoning, burns, assault, firearm, animal bite,
    # electrocution, falls, etc. - see processing.py's _cluster_rare_causes).
    # That catch-all is a real root cause behind a confirmed misclassification:
    # VA uuid:006f9dde-... was assigned "External Causes of Death" at 98%
    # confidence despite every injury-mechanism answer in the record being
    # "no" - a heterogeneous grab-bag class has the loosest decision
    # boundary of any class in the model, making it an easy default basin
    # for an ambiguous record with no real external-cause evidence at all.
    # Same retrain-dependence note as _MATERNAL_ONLY_CLASSES above applies.
    _EXTERNAL_CAUSE_CLASSES = frozenset({
        'Road traffic accident',
        'cluster_external_causes_of_death',
    })

    # Standalone external-cause-*mechanism* classes each require their OWN
    # direct confirming question(s), not just "some injury happened" (the
    # looser _EXTERNAL_CAUSE_CLASSES rule above, which only requires Id10077
    # or any mechanism question at all - lenient enough to let a record
    # through with the wrong specific mechanism, or none). Two confirmed
    # misclassifications of this exact shape so far:
    #   - 'Assault' at 99.9% on VA uuid:00d60eb8-... where Id10077 was "yes"
    #     but every single mechanism/intent question was "no" (InterVA5:
    #     Acute respiratory infection, 100%). TreeSHAP showed the model's
    #     rule was essentially "an injury was confirmed and nothing more
    #     specific was recorded" - a fingerprint that occurs once among the
    #     47 genuine Assault rows checked in train16_tz.csv, versus 20 times
    #     among unrelated causes (HIV, TB, diabetes, other accidents).
    #   - 'Road traffic accident' at 88.06% on VA uuid:03973adc-... where
    #     Id10079 ("was it a road traffic accident?") is explicitly "no" and
    #     Id10085 ("did she die of drowning?") is "yes" instead (InterVA5:
    #     Accidental drowning and submersion, 100%). This model has no
    #     standalone drowning class at all - it's below min_vc, folded into
    #     cluster_external_causes_of_death - so the taxonomically correct
    #     output here is that cluster, not a specific mechanism the record
    #     actively denies.
    # 'Assault' reuses DEFAULT_CONFIRMATION_MAP['Assault'] (the single
    # canonical copy - see that dict's own docstring) rather than duplicating
    # its columns here. Extend this dict, not a second copy of this rule, if
    # a future retrain promotes another mechanism (e.g. Accidental drowning
    # and submersion) to a standalone class.
    _MECHANISM_SPECIFIC_CLASSES: Dict[str, tuple] = {
        'Assault': (
            DEFAULT_CONFIRMATION_MAP['Assault'][0]
            if 'Assault' in DEFAULT_CONFIRMATION_MAP else ()
        ),
        'Road traffic accident': ('id10079',),
        # Not yet a standalone class in any model trained before this fix -
        # added here ready for when processing.py's newly-added protection
        # (DEFAULT_PROTECTED_CAUSES) lets a retrain produce one.
        'Accidental drowning and submersion': ('id10085',),
    }

    # Id10077 is the instrument's own injury/accident gate question ("Did
    # (s)he suffer from any injury or accident that led to death?"); the
    # rest are its specific-mechanism follow-ups (road traffic/transport,
    # fall, poisoning, drowning, animal bite/sting, burns/fire, violence,
    # firearm, stabbing, strangulation, blunt force, force of nature,
    # electrocution, other). Deliberately excludes id10080/id10081 (role in
    # a road accident / what was hit), id10088 (which animal/insect) and
    # id10098/id10099 (accidental vs. self-inflicted) - those are detail
    # follow-ups conditional on one of the mechanism questions already being
    # "yes", not themselves evidence that an injury occurred. Column names
    # are identical across the 2016_tz/2022_tz/2022_es instrument versions.
    _INJURY_GATE_COLUMN = 'id10077'
    _INJURY_MECHANISM_COLUMNS = (
        'id10079', 'id10082', 'id10083', 'id10084', 'id10085', 'id10086',
        'id10087', 'id10089', 'id10090', 'id10091', 'id10092', 'id10093',
        'id10094', 'id10095', 'id10096', 'id10097',
    )

    # Keywords suggestive of an age/sex-restricted cause. Used only to WARN
    # at load time when a model has a class matching one of these but absent
    # from both guard lists above - not to auto-add it, since a keyword match
    # isn't reliable enough to silently change what gets constrained. This is
    # exactly the gap that let a retrain's new "Birth asphyxia" class predict
    # for a 73-year-old unnoticed until it reached production.
    _PLAUSIBILITY_KEYWORDS = ('neonat', 'stillbirth', 'birth asphyxia', 'pregnan', 'maternal', 'obstetric', 'puerperium',
                              'external cause', 'road traffic', 'road transport', 'injur',
                              'assault', 'homicide', 'intentional')

    @classmethod
    def _is_informative(cls, val) -> bool:
        """True when val adds something a human reader can act on."""
        if val is None:
            return False
        s = str(val).strip().lower()
        return s not in cls._UNINFORMATIVE_VALUES

    @staticmethod
    def _ascii_notes(text: str) -> str:
        """Replace non-ASCII punctuation with plain ASCII equivalents."""
        return (text
                .replace('…', '...')   # … ellipsis
                .replace('↑', '(+)')   # ↑ up arrow
                .replace('↓', '(-)')   # ↓ down arrow
                )

    def _narrative_text(self, df_row) -> str:
        """Concatenate non-empty narrative fields for a single record row."""
        parts = []
        for col in NARRATIVE_COLS:
            val = df_row.get(col, '') if hasattr(df_row, 'get') else ''
            val = str(val).strip()
            if val and val.lower() not in ('nan', 'none', 'skipped', ''):
                parts.append(val)
        return ' '.join(parts)

    def _generate_notes(self, X_scaled, predictions, cleaned_df, top_n=5):
        """Return an array of human-readable notes, one per record.

        Each note lists the top contributing structured features (by SHAP
        magnitude for the predicted class) with their raw values and direction.
        When the narrative embedding block contributes ≥ _NARRATIVE_NOTE_THRESHOLD
        of the total |SHAP| for a record, a narrative note is prepended showing
        the raw narrative text and the narrative's aggregate direction/percentage.
        """
        feature_names = list(self.scaler_feature_columns)
        is_narrative   = np.array([n.startswith('narr_emb_') for n in feature_names])

        if not _HAS_SHAP:
            return np.array(['shap not installed'] * len(predictions), dtype=object)

        explainer = self._get_shap_explainer()
        if explainer is None:
            return np.array([''] * len(predictions), dtype=object)

        try:
            raw = explainer.shap_values(X_scaled)
            # Normalise to a 3-D array (N, F, C) regardless of shap/model version
            if isinstance(raw, list):
                # list of C arrays each (N, F)  →  (N, F, C)
                shap_3d = np.stack(raw, axis=-1)
            elif isinstance(raw, np.ndarray) and raw.ndim == 2:
                # Single-output model: (N, F) → treat as (N, F, 1)
                shap_3d = raw[:, :, np.newaxis]
            else:
                shap_3d = raw  # already (N, F, C)
        except Exception as exc:
            if self.verbose:
                print(f"[notes] SHAP failed: {exc}")
            return np.array([''] * len(predictions), dtype=object)

        if not self._feature_labels:
            self._feature_labels = self._build_feature_labels()

        has_df = hasattr(cleaned_df, 'iloc')

        notes = []
        for i, pred_class_idx in enumerate(predictions):
            c = int(pred_class_idx) if shap_3d.shape[2] > 1 else 0
            c = min(c, shap_3d.shape[2] - 1)
            sv = shap_3d[i, :, c].copy()

            # ── Narrative contribution ─────────────────────────────────────
            narr_abs_total = float(np.sum(np.abs(sv[is_narrative])))
            total_abs      = float(np.sum(np.abs(sv)))
            narr_frac      = narr_abs_total / total_abs if total_abs > 1e-6 else 0.0
            narr_signed    = float(np.sum(sv[is_narrative]))

            sv[is_narrative] = 0.0          # blank out uninterpretable dims

            # ── Top structured features ────────────────────────────────────
            # Rank all features by |SHAP| descending; search through the top
            # candidates to collect top_n whose raw values are interpretable.
            # Uninformative values (skipped, nan, none, ?) are skipped.
            abs_sv     = np.abs(sv)
            candidates = np.argsort(abs_sv)[::-1]
            candidates = [j for j in candidates if abs_sv[j] > 1e-6]

            parts = []

            # Narrative entry (prepended when it carries meaningful weight)
            if narr_frac >= self._NARRATIVE_NOTE_THRESHOLD:
                arrow    = '↑' if narr_signed > 0 else '↓'
                pct      = int(round(narr_frac * 100))
                row      = cleaned_df.iloc[i] if has_df else {}
                text     = self._narrative_text(row)
                if text:
                    snippet = text if len(text) <= 80 else text[:77] + '...'
                    parts.append(f'Narrative ({pct}%): {snippet} {arrow}')
                else:
                    parts.append(f'Narrative ({pct}%): (no text) {arrow}')

            for j in candidates:
                if len(parts) - int(narr_frac >= self._NARRATIVE_NOTE_THRESHOLD) >= top_n:
                    break
                fname  = feature_names[j]
                if fname.lower() in self._SUPPRESSED_FEATURES:
                    continue
                raw_val = (cleaned_df.iloc[i].get(fname, '?')
                           if has_df and fname in cleaned_df.columns
                           else '?')
                if isinstance(raw_val, float):
                    raw_val = '?' if pd.isna(raw_val) else f'{raw_val:.2g}'
                if not self._is_informative(raw_val):
                    continue
                label = self._feature_labels.get(fname.lower(), fname)
                label = label if len(label) <= 45 else label[:42] + '...'
                arrow = '(+)' if sv[j] > 0 else '(-)'
                parts.append(f'{label}: {raw_val} {arrow}')

            notes.append(self._ascii_notes('; '.join(parts)))

        return np.array(notes, dtype=object)

    def _validate_columns(self, df):
        """Check if all expected columns are present."""
        missing = [col for col in self.expected_columns if col not in df.columns]
        extra   = [col for col in df.columns if col not in self.expected_columns]
        if missing:
            print(f"WARNING: Missing {len(missing)} columns used in training: {missing[:10]}")
        if extra and self.verbose:
            print(f"Note: {len(extra)} additional columns not used in training")
        return len(missing) == 0

    def _apply_encoders(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the saved training-time encoders to a feature DataFrame."""
        X = X.copy()
        for col, encoder in self.feature_encoders.items():
            if col not in X.columns:
                continue
            col_data = normalize_categorical_series(X[col])
            if isinstance(encoder, dict):
                X[col] = col_data.map(encoder).fillna(-1).astype(float)
            else:
                known = set(encoder.classes_)
                unseen_mask = ~col_data.isin(known)
                if unseen_mask.any():
                    # Prefer an explicit unknown/missing bucket over an arbitrary
                    # real category. Silently mapping e.g. an unrecognised sex
                    # value to encoder.classes_[0] ('female', alphabetically
                    # first) would misrepresent the record's actual demographics
                    # rather than just losing one feature's signal.
                    fallback = next(
                        (c for c in ('dk', 'unknown', 'other') if c in known),
                        encoder.classes_[0],
                    )
                    n = int(unseen_mask.sum())
                    examples = col_data[unseen_mask].unique()[:5].tolist()
                    print(f"WARNING: {n} unseen value(s) in '{col}' "
                          f"(e.g. {examples}) mapped to fallback '{fallback}' — "
                          f"check for a train/predict value-format mismatch.")
                    col_data = col_data.where(~unseen_mask, fallback)
                X[col] = encoder.transform(col_data)
        for col in X.select_dtypes(include=['object']).columns:
            X[col] = pd.factorize(X[col])[0]
        return X

    def _prepare_features(self, cleaned_df):
        """Encode and scale input features; return (scaled_array, dk_ood_mask)."""
        cleaned_df = cleaned_df.copy()

        for col in self.feature_encoders:
            if col in cleaned_df.columns:
                if pd.api.types.is_string_dtype(cleaned_df[col]):
                    cleaned_df[col] = cleaned_df[col].fillna('dk').replace({'': 'dk'})
                else:
                    cleaned_df[col] = cleaned_df[col].fillna(-999)

        dk_ratios   = (cleaned_df == 'dk').mean(axis=1)
        dk_ood_mask = dk_ratios > self.dk_threshold
        if self.verbose and dk_ood_mask.any():
            print(f"DK-OOD: {dk_ood_mask.sum()} records exceed "
                  f"DK threshold ({self.dk_threshold:.0%})")

        pred_detection = detect_instrument_version(cleaned_df)
        pred_version   = pred_detection['version']
        if self.verbose:
            print(f"Prediction: detected instrument version {pred_version} "
                  f"(model trained on: {', '.join(str(v) for v in self.training_instrument_versions if v)})")

        X_raw, _ = self.preprocessor._prepare_training_data(
            cleaned_df,
            target_col=None,
            instrument_version=pred_version,
        )

        missing_union = [c for c in self.union_feature_columns if c not in X_raw.columns]
        if missing_union:
            if self.verbose:
                print(f"Filling {len(missing_union)} missing union features with 'dk'")
            for col in missing_union:
                X_raw[col] = 'dk'

        if self.narrative_dims > 0:
            if self._narrative_embedder is not None:
                emb_df = self._narrative_embedder.embed(cleaned_df)
            else:
                emb_df = None

            if emb_df is not None:
                emb_aligned = emb_df.reindex(X_raw.index).fillna(0.0)
                X_raw = pd.concat([X_raw, emb_aligned], axis=1)
            else:
                if self.verbose:
                    print(f"WARNING: narrative embedder unavailable; "
                          f"filling {self.narrative_dims} narr_emb_* cols with zeros.")
                for i in range(self.narrative_dims):
                    X_raw[f'narr_emb_{i}'] = 0.0

        encoded = self._apply_encoders(X_raw)
        encoded = encoded.reindex(columns=self.scaler_feature_columns, fill_value=0)
        scaled  = self.scaler.transform(encoded)
        return scaled, dk_ood_mask

    def _class_columns(self, class_names: frozenset) -> np.ndarray:
        """Column indices into predict_proba's output for the given class
        names, resolved through the label encoder. Returns an empty array
        if none of those classes exist in this model.
        """
        known = set(self.label_encoder.classes_)
        present = [c for c in class_names if c in known]
        if not present:
            return np.array([], dtype=int)
        encoded = set(self.label_encoder.transform(present))
        class_list = list(self.model.classes_)
        return np.array(
            [i for i, c in enumerate(class_list) if c in encoded],
            dtype=int,
        )

    @staticmethod
    def _col(df, name: str):
        """Case-insensitive column lookup. Returns the Series, or None."""
        for c in df.columns:
            if c.lower() == name:
                return df[c]
        return None

    def _apply_plausibility_constraints(self, probs: np.ndarray, cleaned_df) -> np.ndarray:
        """Zero out probability mass for biologically implausible (record, class)
        combinations, then renormalise so each row still sums to 1.

        Enforces two rules:
        - Maternal/pregnancy-related causes (_MATERNAL_ONLY_CLASSES) cannot be
          the cause of death for a male decedent, for a child/neonate
          decedent, or for a decedent recorded as older than
          _MATERNAL_MAX_AGE_YEARS - being an adult female isn't sufficient
          on its own; WHO defines "women of reproductive age" as 15-49, and
          a maternal-cause prediction for, say, a 73-year-old is exactly as
          implausible as one for a male or a child, just gated on a
          different field (ageinyears rather than sex/ischild/isneonatal).
          Also disqualified when Id10310 ("confirm she was NEITHER pregnant
          NOR...") is "yes" - a direct clinical disqualifier, independent of
          demographics, for a decedent the respondent actively confirmed was
          not pregnant/recently pregnant.
        - Neonate/stillbirth-only causes (_NEONATE_ONLY_CLASSES) cannot be the
          cause of death for a decedent flagged as a child or an adult - they
          are only defined for a death in the first 28 days of life.
        - External-cause classes (_EXTERNAL_CAUSE_CLASSES) cannot be the
          cause of death unless the record actually has some injury
          evidence: the injury/accident gate question (Id10077) or at least
          one specific injury-mechanism question answered "yes". A record
          where every one of those is "no"/"dk" has no positive evidence of
          an external cause at all, regardless of how confident the model's
          raw softmax output looks - see _EXTERNAL_CAUSE_CLASSES above for
          the real misclassification this is fixing.
        - Each class in _MECHANISM_SPECIFIC_CLASSES additionally requires at
          least one of its own direct confirming question(s) answered "yes"
          - Id10077 (or any mechanism at all) is not specific enough: an
          injury can be confirmed with the wrong mechanism, or no further
          detail, recorded. See that dict's own comment for the two real
          misclassifications this is fixing (Assault, Road traffic accident).
        All rules mirror vman_dq's ICI biological-plausibility rules (the
        first two) or InterVA5's own reasoning (the rest), applied here to
        the model's output rather than to input data quality.

        Silently leaves a rule's classes untouched if the demographic flag(s)
        it depends on aren't present in cleaned_df, or if none of that rule's
        classes exist in this model - and returns probs unchanged if neither
        rule ends up applying to any row.
        """
        def _flag(name):
            # Tries the exact column name, then a "<name>1" variant - at
            # least one live instrument version (Ethiopia 2022) suffixes
            # these particular calculated fields with "1"
            # (ischild1/isneonatal1/isadult1) rather than the bare name every
            # training dataset uses. Confirmed via a real misclassified VA
            # record from that instrument version: without this fallback,
            # is_child/is_neonate/is_adult below were silently all-False for
            # every Ethiopian record, meaning this rule never actually fired
            # for an entire country's predictions.
            s = self._col(cleaned_df, name)
            if s is None:
                s = self._col(cleaned_df, name + '1')
            if s is None:
                return np.zeros(len(cleaned_df), dtype=bool)
            return s.astype(str).str.strip().str.lower().isin(['1', 'yes', 'true']).to_numpy()

        sex = self._col(cleaned_df, 'id10019')
        is_male = (
            sex.astype(str).str.strip().str.lower().eq('male').to_numpy()
            if sex is not None else np.zeros(len(cleaned_df), dtype=bool)
        )

        # age_group is far more reliably populated across instrument
        # versions than the calculated ischild/isneonatal/isadult flags -
        # those are entirely empty in some training sets and, as above,
        # renamed with a "1" suffix in at least one live instrument version.
        # Prefer age_group when present; fall back to the flags otherwise.
        age_group = self._col(cleaned_df, 'age_group')
        if age_group is not None:
            age_group_lower = age_group.astype(str).str.strip().str.lower()
            is_child = age_group_lower.eq('child').to_numpy()
            is_neonate = age_group_lower.eq('neonate').to_numpy()
            is_adult = age_group_lower.eq('adult').to_numpy()
        else:
            is_child = _flag('ischild')
            is_neonate = _flag('isneonatal')
            is_adult = _flag('isadult')

        age_years = self._col(cleaned_df, 'ageinyears')
        too_old_for_maternal = (
            (pd.to_numeric(age_years, errors='coerce') > self._MATERNAL_MAX_AGE_YEARS).to_numpy()
            if age_years is not None else np.zeros(len(cleaned_df), dtype=bool)
        )

        # Id10310 ("Please confirm, when she died, she was NEITHER pregnant
        # NOR had delivered, had an abortion, or miscarried within 12 months
        # of when she died - is that right?") is a direct clinical
        # disqualifier, not just a demographic one - "yes" here means the
        # respondent actively confirmed she was NOT pregnant/recently
        # pregnant, regardless of her being an adult female of reproductive
        # age. Confirmed via VA uuid:00ce86c9-...: the model gave 'Pregnancy
        # & Childbirth Disorders' 96.41% confidence on a 43-year-old woman
        # with Id10310 = "yes" (InterVA5 called it Undeterminant; the actual
        # record shows a confirmed HIV-positive test, wasting, and IV fluid
        # treatment - none of it maternal). Checked against training data:
        # none of the 11 genuine maternal-cause rows in train16_tz.csv have
        # Id10310 = "yes" (all 11 are NaN, i.e. the question was never asked
        # for them), while "yes" appears 1175 times among non-maternal rows
        # - as clean a disqualifying signal as a feature gets, but the loose
        # decision boundary of the WHO-cluster "Pregnancy & Childbirth
        # Disorders" absorbs below-min_vc specific causes (see
        # _cluster_rare_causes) override it for this record regardless.
        confirmed_not_pregnant = _flag('id10310')

        # Only applies the rule when at least one of the underlying injury
        # columns is actually present - same "leave untouched if the flags
        # this rule needs aren't in the data" behaviour as the other two
        # rules, rather than treating an instrument variant that lacks
        # these columns entirely as "no evidence of injury, for everyone".
        injury_columns = (self._INJURY_GATE_COLUMN,) + self._INJURY_MECHANISM_COLUMNS
        injury_columns_present = [c for c in injury_columns if self._col(cleaned_df, c) is not None]
        if injury_columns_present:
            has_injury_evidence = np.zeros(len(cleaned_df), dtype=bool)
            for col in injury_columns_present:
                has_injury_evidence |= _flag(col)
            no_injury_evidence = ~has_injury_evidence
        else:
            no_injury_evidence = np.zeros(len(cleaned_df), dtype=bool)

        # Stricter than the general injury-evidence check above: each class
        # in _MECHANISM_SPECIFIC_CLASSES needs one of its own direct
        # confirming question(s), not just "an injury happened" - one
        # disallow-mask per class, each becoming its own rules entry below,
        # since different mechanism classes must not share one combined
        # mask (a record confirming drowning but not road traffic must
        # disallow 'Road traffic accident' without that also depending on
        # whether Assault's own columns happen to be answered).
        mechanism_rules = []
        for class_name, confirmation_columns in self._MECHANISM_SPECIFIC_CLASSES.items():
            columns_present = [c for c in confirmation_columns if self._col(cleaned_df, c) is not None]
            if columns_present:
                has_evidence = np.zeros(len(cleaned_df), dtype=bool)
                for col in columns_present:
                    has_evidence |= _flag(col)
                no_evidence = ~has_evidence
            else:
                no_evidence = np.zeros(len(cleaned_df), dtype=bool)
            mechanism_rules.append((frozenset({class_name}), no_evidence))

        rules = (
            (
                self._MATERNAL_ONLY_CLASSES,
                is_male | is_child | is_neonate | too_old_for_maternal | confirmed_not_pregnant,
            ),
            (self._NEONATE_ONLY_CLASSES, is_child | is_adult),
            (self._EXTERNAL_CAUSE_CLASSES, no_injury_evidence),
            *mechanism_rules,
        )

        adjusted = probs.copy()
        any_disallowed = np.zeros(len(cleaned_df), dtype=bool)
        for class_names, disallow in rules:
            cols = self._class_columns(class_names)
            if cols.size == 0 or not disallow.any():
                continue
            adjusted[np.ix_(disallow, cols)] = 0.0
            any_disallowed |= disallow

        if not any_disallowed.any():
            return probs

        row_sums = adjusted.sum(axis=1)
        safe = row_sums > 0
        renormalise = any_disallowed & safe
        if renormalise.any():
            adjusted[renormalise] = adjusted[renormalise] / row_sums[renormalise, None]
        # A row where every last bit of probability mass happened to sit on
        # now-disallowed classes (safe==False) falls back to the original
        # distribution rather than dividing by zero - this should be rare
        # enough in practice to just fall through to normal OOD handling.
        never_safe = any_disallowed & ~safe
        if never_safe.any():
            adjusted[never_safe] = probs[never_safe]
        return adjusted

    @staticmethod
    def _wilson_ci(p, n, z=1.96):
        """Wilson score 95% confidence interval for a proportion p with sample size n."""
        n      = np.maximum(n, 1).astype(float)
        n_adj  = n + z ** 2
        center = (p * n + z ** 2 / 2) / n_adj
        margin = z * np.sqrt(n * p * (1 - p) + z ** 2 / 4) / n_adj
        return np.clip(center - margin, 0, 1), np.clip(center + margin, 0, 1)

    # ---------------------------------------------------------------------- #
    #  Public API                                                              #
    # ---------------------------------------------------------------------- #

    def predict(self, cleaned_df):
        """Return a 1-D array of predicted cause-of-death labels (or 'out_of_distribution')."""
        return self.predict_detailed(cleaned_df)['prediction'].values

    def predict_detailed(self, cleaned_df,
                         progress_callback: Optional[Callable[[int, str], None]] = None,
                         n_parallel_workers: int = 0):
        """Predict cause of death and return a DataFrame with confidence statistics.

        Columns returned
        ----------------
        prediction              : Predicted cause of death (or 'out_of_distribution')
        pred_probability        : P(predicted class) from the model's softmax output
        pred_confidence_lower   : Lower bound of 95% Wilson CI on pred_probability
        pred_confidence_upper   : Upper bound of 95% Wilson CI on pred_probability
        pred_margin             : P(top-1) - P(top-2) — how decisively the class won
        pred_entropy            : Normalized Shannon entropy (0=certain, 1=maximally
                                  uncertain across all classes)
        pred_second_prediction  : Runner-up class (useful when margin is small)

        The Wilson CI uses per-class training counts as the effective sample size,
        so rarer classes produce wider intervals even at the same raw probability.

        Parameters
        ----------
        progress_callback : callable(pct: int, msg: str) → None, optional
            Called at key milestones with an integer 0-100 and a status message.
            Milestones: 5 (starting), 20 (features prepared), 20-90 (during
            predict_proba chunks), 95 (post-processing), 100 (done).
        n_parallel_workers : int
            Number of parallel threads for the predict_proba step.
            0 (default) = auto-detect from os.cpu_count().
            1 = sequential (original behaviour).
        """
        def _cb(pct: int, msg: str = "") -> None:
            if progress_callback:
                try:
                    progress_callback(pct, msg)
                except Exception:
                    pass

        try:
            _cb(5, "Preparing features...")
            t0 = time.perf_counter()
            scaled, dk_ood_mask = self._prepare_features(cleaned_df)
            t_prep = time.perf_counter() - t0
            _cb(20, f"Features prepared in {t_prep:.1f}s — starting predictions...")

            if hasattr(self.model, 'predict_proba'):
                # ── Parallel chunked predict_proba ────────────────────────────
                # _prepare_features is sequential (preprocessor has mutable state).
                # predict_proba on a numpy array is read-only on model params →
                # safe to run in parallel threads.
                n_cpus = os.cpu_count() or 4
                n_workers = n_parallel_workers if n_parallel_workers > 0 else max(1, min(4, n_cpus // 2))

                # Each worker gets a proportionate share of the model's internal threads
                # to avoid CPU over-subscription across the parallel pool.
                threads_per_worker = max(1, n_cpus // n_workers)
                saved_threads = _set_model_threads(self.model, threads_per_worker)

                # Split the scaled array into one chunk per worker (or fewer if dataset is small)
                n_chunks = max(1, min(n_workers * 5, len(scaled) // 50))
                chunk_size = max(1, len(scaled) // n_chunks)
                chunks = [(i, scaled[i:i + chunk_size]) for i in range(0, len(scaled), chunk_size)]
                n_chunks = len(chunks)

                probs_ordered: list = [None] * n_chunks
                completed = 0
                t_predict_start = time.perf_counter()

                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        future_to_idx = {
                            pool.submit(self.model.predict_proba, chunk): idx
                            for idx, chunk in chunks
                        }
                        for future in as_completed(future_to_idx):
                            chunk_idx = future_to_idx[future]
                            probs_ordered[chunk_idx // chunk_size] = future.result()
                            completed += 1
                            elapsed_predict = time.perf_counter() - t_predict_start
                            pct_done = completed / n_chunks
                            eta = (elapsed_predict / pct_done * (1 - pct_done)) if pct_done > 0 else 0
                            # Map 20→90% range for prediction step
                            ui_pct = 20 + int(pct_done * 70)
                            _cb(ui_pct,
                                f"Predicting chunk {completed}/{n_chunks} "
                                f"({pct_done:.0%} done, ETA ~{eta:.0f}s)")
                finally:
                    _restore_model_threads(self.model, saved_threads)

                probs = np.concatenate([p for p in probs_ordered if p is not None], axis=0)
                probs = self._apply_plausibility_constraints(probs, cleaned_df)
                t_predict_total = time.perf_counter() - t_predict_start
                throughput = len(scaled) / t_predict_total if t_predict_total > 0 else 0
                _cb(90, f"Predictions done in {t_predict_total:.1f}s "
                        f"({throughput:.0f} records/s, {n_workers} workers)")

                pred_idx    = np.argmax(probs, axis=1)                  # integer indices
                predictions = self.model.classes_[pred_idx]

                # Top-1 probability
                confidence = probs[np.arange(len(probs)), pred_idx]

                # Margin: P(top-1) - P(top-2)
                sorted_probs = np.sort(probs, axis=1)[:, ::-1]
                margin = sorted_probs[:, 0] - (sorted_probs[:, 1] if probs.shape[1] > 1
                                               else np.zeros(len(probs)))

                # Runner-up prediction
                second_idx        = np.argsort(probs, axis=1)[:, -2]
                second_pred_enc   = self.model.classes_[second_idx]
                second_prediction = self.label_encoder.inverse_transform(second_pred_enc)

                # Normalized Shannon entropy (0 = certain, 1 = uniform)
                eps          = 1e-12
                raw_entropy  = -np.sum(probs * np.log(probs + eps), axis=1)
                max_entropy  = np.log(probs.shape[1])
                norm_entropy = raw_entropy / max_entropy if max_entropy > 0 else raw_entropy

                # Wilson 95% CI — width reflects how many training examples the model
                # saw for this class (rarer class → wider interval)
                class_labels = self.label_encoder.classes_
                n_arr = np.array(
                    [self.training_class_counts.get(class_labels[i], 10) for i in predictions],
                    dtype=float,
                )
                lower, upper = self._wilson_ci(confidence, n_arr)

                # Entropy-based OOD (primary signal — normalised entropy ∈
                # [0,1], 0 = certain, 1 = uniform; more robust than raw
                # confidence because it measures spread across ALL classes,
                # not just the top-1 probability) OR'd with confidence-based
                # OOD when both are set. These used to be if/elif - setting
                # ood_threshold silently discarded the model's calibrated
                # entropy threshold in favour of the much cruder confidence
                # check, even on a model that has a perfectly good entropy
                # threshold of its own. Now a caller-supplied ood_threshold
                # only adds an extra (typically stricter) net rather than
                # replacing the better one.
                entropy_mask = (
                    norm_entropy > self.ood_entropy_threshold
                    if self.ood_entropy_threshold is not None
                    else np.zeros(len(predictions), dtype=bool)
                )
                confidence_mask = (
                    confidence < self.ood_threshold
                    if self.ood_threshold is not None
                    else np.zeros(len(predictions), dtype=bool)
                )
                ood_mask = entropy_mask | confidence_mask

                if self.verbose:
                    print(
                        f"Confidence — min={confidence.min():.3f}, "
                        f"median={np.median(confidence):.3f}, "
                        f"max={confidence.max():.3f}"
                    )
                    if self.ood_entropy_threshold is not None:
                        print(
                            f"Entropy   — median={np.median(norm_entropy):.3f}, "
                            f"OOD threshold={self.ood_entropy_threshold:.3f} "
                            f"({ood_mask.sum()} conf-OOD)"
                        )
            else:
                _cb(90, "Running predictions (no probability model)...")
                predictions      = self.model.predict(scaled)
                nan_col          = np.full(len(predictions), np.nan)
                confidence       = nan_col.copy()
                margin           = nan_col.copy()
                norm_entropy     = nan_col.copy()
                lower            = nan_col.copy()
                upper            = nan_col.copy()
                second_prediction = np.full(len(predictions), '', dtype=object)
                ood_mask         = np.zeros(len(predictions), dtype=bool)
                entropy_mask     = np.zeros(len(predictions), dtype=bool)
                confidence_mask  = np.zeros(len(predictions), dtype=bool)

            _cb(95, "Decoding predictions and computing OOD flags...")
            final_ood_mask = ood_mask | dk_ood_mask.values
            decoded = self.label_encoder.inverse_transform(predictions)
            decoded[final_ood_mask] = 'out_of_distribution'

            # Which signal(s) actually fired, kept alongside the collapsed
            # 'out_of_distribution' / 'Undetermined' label so a stored record
            # can be diagnosed later without re-running the model - plain
            # entropy/confidence/DK-ratio numbers alone don't say which, if
            # any, crossed this model version's threshold at prediction time.
            ood_reason = np.full(len(predictions), '', dtype=object)

            def _tag_reason(mask, name):
                for i in np.where(mask)[0]:
                    ood_reason[i] = f"{ood_reason[i]},{name}" if ood_reason[i] else name

            _tag_reason(entropy_mask, 'entropy')
            _tag_reason(confidence_mask, 'confidence')
            _tag_reason(dk_ood_mask.values, 'dk_ratio')

            # A low-confidence cluster_* prediction gets demoted to the
            # model's genuine "I don't know" class (if this model was
            # trained with one - see processing.py's quality filter) or to
            # out_of_distribution (older models that predate it) - see
            # cluster_confidence_threshold's definition in __init__ for why.
            cluster_mask = np.array(
                [isinstance(c, str) and c.startswith('cluster_') for c in decoded]
            )
            low_confidence_cluster = (
                cluster_mask & (confidence < self.cluster_confidence_threshold) & ~final_ood_mask
            )
            if low_confidence_cluster.any():
                cluster_fallback = (
                    'Unknown and ill-defined cause of death'
                    if 'Unknown and ill-defined cause of death' in self.original_classes
                    else 'out_of_distribution'
                )
                decoded[low_confidence_cluster] = cluster_fallback
                _tag_reason(low_confidence_cluster, 'cluster_confidence')

            valid   = set(self.original_classes) | {'out_of_distribution'}
            decoded[~np.isin(decoded, list(valid))] = 'out_of_distribution'

            if self.verbose:
                n_ood = final_ood_mask.sum()
                print(f"Predictions: {len(decoded) - n_ood} classified, {n_ood} OOD")

            notes = self._generate_notes(scaled, predictions, cleaned_df)
            _cb(100, "Predictions complete.")

            # Snapshot of the thresholds this model version actually used,
            # repeated per row so a stored record is self-describing even in
            # isolation - without this, a historical "Undetermined" can't be
            # explained later since the threshold a given model's artifact
            # carried is not recorded anywhere else once a newer model
            # replaces it (see model_registry.json, which tracks accuracy
            # metrics but not these).
            n = len(predictions)
            entropy_thresh_used = np.full(
                n, self.ood_entropy_threshold if self.ood_entropy_threshold is not None else np.nan
            )
            confidence_thresh_used = np.full(
                n, self.ood_threshold if self.ood_threshold is not None else np.nan
            )
            dk_thresh_used = np.full(n, self.dk_threshold)
            cluster_thresh_used = np.full(n, self.cluster_confidence_threshold)

            return pd.DataFrame({
                'prediction':            decoded,
                'pred_probability':      np.round(confidence, 4),
                'pred_confidence_lower': np.round(lower, 4),
                'pred_confidence_upper': np.round(upper, 4),
                'pred_margin':           np.round(margin, 4),
                'pred_entropy':          np.round(norm_entropy, 4),
                'pred_second_prediction': second_prediction,
                'pred_notes':            notes,
                'ood_reason':            ood_reason,
                'ood_entropy_threshold_used':    np.round(entropy_thresh_used, 4),
                'ood_confidence_threshold_used': np.round(confidence_thresh_used, 4),
                'dk_threshold_used':              np.round(dk_thresh_used, 4),
                'cluster_confidence_threshold_used': np.round(cluster_thresh_used, 4),
            }, index=cleaned_df.index)

        except Exception as e:
            import traceback
            print(f"Prediction error: {e}")
            traceback.print_exc()
            nan_col = np.full(len(cleaned_df), np.nan)
            return pd.DataFrame({
                'prediction':            np.array(['PREDICTION_ERROR'] * len(cleaned_df)),
                'pred_probability':      nan_col,
                'pred_confidence_lower': nan_col,
                'pred_confidence_upper': nan_col,
                'pred_margin':           nan_col,
                'pred_entropy':          nan_col,
                'pred_second_prediction': np.full(len(cleaned_df), '', dtype=object),
                'pred_notes':            np.full(len(cleaned_df), '', dtype=object),
                'ood_reason':            np.full(len(cleaned_df), '', dtype=object),
                'ood_entropy_threshold_used':    nan_col,
                'ood_confidence_threshold_used': nan_col,
                'dk_threshold_used':              nan_col,
                'cluster_confidence_threshold_used': nan_col,
            }, index=cleaned_df.index)

    def generate_data_quality_report(self, df):
        """Generate a report on data quality issues in the input DataFrame."""
        report = {
            'missing_columns': list(set(self.expected_columns) - set(df.columns)),
            'empty_columns': [],
            'type_mismatches': [],
            'problematic_records': {},
            'dk_stats': {
                'total_dk': 0,
                'columns_with_dk': [],
                'records_with_dk': 0,
            },
        }

        for col in self.expected_columns:
            if col not in df.columns:
                continue

            try:
                is_empty = bool(df[col].isna().all()) or bool(df[col].eq('').all())
            except Exception:
                is_empty = False

            if is_empty:
                report['empty_columns'].append(col)

            if col in self.feature_encoders and not pd.api.types.is_string_dtype(df[col]):
                report['type_mismatches'].append(col)

            if col in self.feature_encoders:
                try:
                    mask = ~df[col].astype(str).str.match(r'^[\w\s-]+$')
                    if mask.any():
                        report['problematic_records'][col] = df.loc[mask, col].unique().tolist()
                except Exception:
                    report['problematic_records'][col] = ['ERROR_CHECKING_VALUES']

        return report
