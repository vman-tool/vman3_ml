# vman3_ml/vman3_ml/training.py
from sklearn.experimental import enable_halving_search_cv  # noqa: F401 - required to unlock HalvingRandomSearchCV
from sklearn.model_selection import train_test_split, HalvingRandomSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, get_scorer, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
from .processing import DataPreprocessor, normalize_categorical_series

import pandas as pd
import numpy as np
import joblib
import os
import json
import sys
import time
import threading

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


_PARAM_GRIDS = {
    'RandomForest': {
        'n_estimators':       [100, 200, 300],
        'max_depth':          [None, 10, 20, 30],
        'min_samples_split':  [2, 5, 10],
        'min_samples_leaf':   [1, 2, 4],
    },
    'XGBoost': {
        'n_estimators':      [100, 200, 300],
        'max_depth':         [3, 6, 9],
        'learning_rate':     [0.05, 0.1, 0.2],
        'subsample':         [0.8, 1.0],
        'colsample_bytree':  [0.8, 1.0],
        'min_child_weight':  [1, 3],
    },
}

# All searches run sequentially (n_jobs=1) to avoid macOS loky/OpenMP
# interaction that segfaults XGBoost when RF's parallel workers ran first.
# Each model still uses its own internal n_jobs for tree building.
_SEARCH_N_JOBS = {
    'RandomForest': 1,
    'XGBoost': 1,
}

# XGBoost's sklearn wrapper hard-errors ("Invalid classes inferred from
# unique values of y") when it sees a different class set across fits on the
# same estimator instance. HalvingRandomSearchCV fits candidates on small
# sub-samples first, growing the sample each round - with a long-tailed
# multiclass target (confirmed: one cause had only 11 training examples),
# different sub-samples/CV folds can easily end up missing different rare
# classes, and XGBoost then crashes on every single fit while RandomForest
# (no such restriction) sails through - silently disqualifying XGBoost from
# the comparison entirely rather than losing it fairly. RandomForest keeps
# the halving speedup since it isn't affected; XGBoost falls back to a plain
# RandomizedSearchCV, where every fit always sees the full training set.
_SEARCH_CLASS = {
    'RandomForest': HalvingRandomSearchCV,
    'XGBoost':      RandomizedSearchCV,
}

_SCORING = 'f1_macro'


class _FitProgress:
    """Live progress feedback for a hyperparameter search.

    sklearn gives no per-fit callback, so progress is tracked by wrapping the
    scorer (called exactly once per completed fit) in a counter, then
    rendering it from a background thread. This only works because
    _SEARCH_N_JOBS forces every search to run with n_jobs=1 - the scorer then
    always runs in this same process/thread, so the counter needs no
    cross-process synchronisation.

    total=None (or 0) means "unknown" - used for HalvingRandomSearchCV, whose
    real fit count depends on its internal rung schedule (number of
    candidates eliminated at each successive-halving round), which isn't a
    simple candidates*folds product and isn't worth re-deriving/risking
    drifting out of sync with sklearn's own implementation. Progress then
    renders as an open-ended fit counter + elapsed time instead of a
    percentage.
    """
    _SPINNER = '|/-\\'
    _INTERVAL = 0.3

    def __init__(self, label, total=None):
        self.label = label
        self.total = total
        self.count = 0
        self._start = time.time()
        self._stop = threading.Event()
        self._thread = None
        self._is_tty = sys.stdout.isatty()

    def wrap_scorer(self, real_scorer):
        # sample_weight=None kwarg matters, not just style: HalvingRandomSearchCV
        # inspects the scoring callable's signature and, when fit_params carries
        # sample_weight, forwards it to scoring too so validation-fold F1 is
        # itself weighted - sklearn's real scorers (get_scorer(...)) already
        # accept this kwarg natively. Without it here, sklearn warns and scores
        # unweighted, silently diverging from what sample_weight is supposed to
        # mean throughout the rest of this pipeline (see train.py's
        # compute_confirmation_sample_weights).
        def scorer(estimator, X, y, sample_weight=None):
            score = real_scorer(estimator, X, y, sample_weight=sample_weight)
            self.count += 1
            return score
        return scorer

    def _line(self, spin_char):
        elapsed = time.time() - self._start
        mins, secs = divmod(int(elapsed), 60)
        if self.total:
            pct = 100 * self.count / self.total
            fits = f"{self.count}/{self.total} fits ({pct:3.0f}%)"
        else:
            fits = f"{self.count} fits"
        return f"  {spin_char} {self.label}: {fits}  elapsed {mins}m{secs:02d}s"

    _LOG_EVERY = 15.0  # seconds, non-tty fallback when total is unknown

    def _run(self):
        i = 0
        last_logged_pct = -1
        last_logged_at  = 0.0
        while not self._stop.is_set():
            if self._is_tty:
                sys.stdout.write('\r' + self._line(self._SPINNER[i % len(self._SPINNER)]).ljust(70))
                sys.stdout.flush()
            elif self.total:
                pct = int(100 * self.count / self.total)
                if pct != last_logged_pct and pct % 10 == 0:
                    print(self._line('.'), flush=True)
                    last_logged_pct = pct
            else:
                now = time.time()
                if now - last_logged_at >= self._LOG_EVERY:
                    print(self._line('.'), flush=True)
                    last_logged_at = now
            i += 1
            self._stop.wait(self._INTERVAL)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()
        status = 'failed' if exc_type else 'done'
        line = self._line('*') + f'  {status}.'
        if self._is_tty:
            sys.stdout.write('\r' + line.ljust(70) + '\n')
        else:
            print(line, flush=True)
        return False


class ModelTrainer:
    def __init__(self, verbose=False, ood_entropy_threshold_override=None):
        self.verbose = verbose
        # See train() for how this interacts with the auto-computed value -
        # train.py's --ood-entropy-threshold is the CLI entry point for this.
        self.ood_entropy_threshold_override = ood_entropy_threshold_override
        # XGBoost must be inserted first — RF's loky workers contaminate XGBoost's
        # OpenMP runtime on macOS, causing a SIGSEGV if RF runs before XGBoost.
        self.models = {}
        if _HAS_XGB:
            self.models['XGBoost'] = XGBClassifier(
                objective='multi:softprob',
                eval_metric='mlogloss',
                tree_method='hist',
                device='cpu',
                # Benchmarked directly on this project's real combined dataset
                # (7,177 rows x 357 features, same params XGBoost actually
                # searches): 1 thread 19.65s, 4 threads 10.93s, 8 threads
                # 11.91s, 14 threads 18.02s. 4 wins outright - this dataset
                # doesn't have enough parallel work to keep 8+ threads busy,
                # so coordination overhead erases the gain (14 threads is
                # barely better than 1 - "nthread=-1", all cores, would have
                # been the wrong default). Safe to set above 1 at all only
                # because narrative embedding now runs in an isolated
                # subprocess (NarrativeEmbedder.embed_isolated()) - torch is
                # never imported into this process, which is what used to
                # make any nthread>1 crash.
                nthread=4,
                random_state=42,
                verbosity=0,
            )
        self.models['RandomForest'] = RandomForestClassifier(
            class_weight='balanced_subsample',
            random_state=42,
            n_jobs=-1,
        )
        if not _HAS_XGB:
            print("WARNING: xgboost not installed — training with RandomForest only.")

        self.original_classes = None
        self.ood_threshold         = None
        self.ood_entropy_threshold = None
        self.ood_entropy_threshold_auto_computed = None
        self.dk_threshold          = None
        self.best_model        = None
        self.best_model_name_  = None
        self.best_params_      = None
        self.scaler            = None
        self.label_encoder     = None
        self.encoders          = None
        self.classes_          = None
        self._X_test                  = None
        self._y_test                  = None
        self._encoded_feature_columns = None
        self.comparison_report_: dict = {}
        self.training_seconds_: float | None = None

    # ---------------------------------------------------------------------- #
    #  Training                                                                #
    # ---------------------------------------------------------------------- #

    def train(self, X, y, sample_weight=None, test_size=0.2, n_iter_search=10):
        """Train all configured models and select the best by test macro-F1.

        sample_weight, if given, must be a 1-D array aligned to X/y's row
        order (see DataPreprocessor.compute_confirmation_sample_weights) -
        it's carried through the same row-dropping and train/val split X and
        y go through below, then passed to each model's .fit() so training
        penalises misclassifying those rows more heavily. Never applied to
        the held-out evaluation split - it only affects fitting, not scoring.
        """
        if len(X) != len(y):
            raise ValueError(
                f"Mismatched shapes: X has {len(X)} rows, y has {len(y)}."
            )
        if sample_weight is not None and len(sample_weight) != len(X):
            raise ValueError(
                f"sample_weight has {len(sample_weight)} entries, X has {len(X)} rows."
            )

        try:
            self.original_classes = set(pd.Series(y).unique())
        except Exception as exc:
            raise ValueError(f"Could not determine unique classes: {exc}")

        from sklearn.preprocessing import StandardScaler

        preprocessor = DataPreprocessor(verbose=self.verbose)
        X_encoded, self.encoders = preprocessor._encode_features(X)

        # Dedup check on encoded (before scaling)
        if isinstance(X_encoded, pd.DataFrame):
            dup = X_encoded.columns.duplicated()
            if dup.any():
                print(f"Warning: {dup.sum()} duplicate columns after encoding — removing.")
                X_encoded = X_encoded.loc[:, ~dup]

        # Store encoded column order for holdout transform (before rows are dropped)
        self._encoded_feature_columns = (
            list(X_encoded.columns) if isinstance(X_encoded, pd.DataFrame) else None
        )

        y_encoded, self.label_encoder = preprocessor._encode_target(y)

        # Capture original row index before any filtering (used by LabelAuditor)
        _audit_idx = list(X.index) if hasattr(X, 'index') else list(range(len(X_encoded)))

        # Drop classes too small for stratified CV (need ≥ cv_folds + 2 samples)
        _cv_folds        = 5
        _min_class_size  = _cv_folds + 2
        class_counts     = pd.Series(y_encoded).value_counts()
        tiny_classes     = class_counts[class_counts < _min_class_size].index
        if len(tiny_classes):
            keep_mask    = ~pd.Series(y_encoded).isin(tiny_classes).values
            n_dropped    = (~keep_mask).sum()
            dropped_labels = self.label_encoder.inverse_transform(sorted(tiny_classes))
            print(
                f"Warning: dropping {n_dropped} sample(s) from {len(tiny_classes)} "
                f"class(es) with < {_min_class_size} members: {list(dropped_labels)}"
            )
            _audit_idx = [_audit_idx[i] for i in np.where(keep_mask)[0]]
            X_encoded = np.asarray(X_encoded)[keep_mask]
            y_encoded = np.asarray(y_encoded)[keep_mask]
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[keep_mask]

        # Re-map class indices to be consecutive starting at 0.
        # Dropping tiny classes leaves gaps (e.g. [0,1,2,4,5]) which causes
        # XGBoost to raise "Invalid classes" because it expects [0..N-1].
        unique_remaining = sorted(set(y_encoded))
        if unique_remaining != list(range(len(unique_remaining))):
            remap = {old: new for new, old in enumerate(unique_remaining)}
            y_encoded = np.array([remap[c] for c in y_encoded])
            # Keep the label_encoder in sync so inverse_transform still works
            self.label_encoder.classes_ = self.label_encoder.classes_[unique_remaining]

        # Split on encoded data (before scaling) so the scaler never sees val rows.
        # This is the internal train/val split used only for model comparison — the
        # caller in train.py holds out a separate 20% that train() never receives.
        X_enc_arr = np.asarray(X_encoded, dtype=float)
        if sample_weight is not None:
            X_train, X_test, y_train, y_test, w_train, self._w_test = train_test_split(
                X_enc_arr, np.asarray(y_encoded), np.asarray(sample_weight, dtype=float),
                test_size=test_size, random_state=42, stratify=y_encoded,
            )
            self._w_train = w_train
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_enc_arr, np.asarray(y_encoded),
                test_size=test_size, random_state=42, stratify=y_encoded,
            )
            self._w_train = None

        # Fit scaler on training rows ONLY — no leakage from val or external holdout
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_test  = self.scaler.transform(X_test)

        # Store full scaled dataset for post-training label audit
        self._X_all_scaled       = self.scaler.transform(X_enc_arr)
        self._y_all              = np.asarray(y_encoded)
        self._audit_source_index = _audit_idx

        self._X_test = X_test
        self._y_test = y_test
        # Per-class training counts — used by CCVAPredictor for Wilson CIs
        self.training_class_counts_ = {
            self.label_encoder.classes_[i]: int((y_train == i).sum())
            for i in range(len(self.label_encoder.classes_))
        }

        print(f"Train: {X_train.shape}  Val: {X_test.shape}", flush=True)
        print(f"Class distribution (train): {Counter(y_train)}\n", flush=True)

        best_score = -1.0
        train_start = time.time()

        for name, model in self.models.items():
            print(f"─── {name} ───────────────────────────────────────", flush=True)
            sys.stdout.flush()
            model_start = time.time()
            param_grid = _PARAM_GRIDS.get(name, {})

            search_n_jobs = _SEARCH_N_JOBS.get(name, -1)
            # sample_weight is a fit param on the underlying estimator (both
            # XGBClassifier and RandomForestClassifier accept it), forwarded
            # through HalvingRandomSearchCV's **fit_params - it does not affect
            # which CV folds are drawn, only the loss each fold optimises.
            fit_params = {'sample_weight': self._w_train} if self._w_train is not None else {}

            grid_size    = 1
            for _values in param_grid.values():
                grid_size *= len(_values)
            n_candidates = min(n_iter_search, grid_size) if grid_size else n_iter_search

            search_cls = _SEARCH_CLASS.get(name, RandomizedSearchCV)
            if search_cls is HalvingRandomSearchCV:
                # total=None: eliminates candidates round by round (successive
                # halving), so the real fit count isn't a simple
                # candidates*folds product - see _FitProgress docstring.
                progress     = _FitProgress(label=name)
                search_kwargs = {'n_candidates': n_candidates}
            else:
                progress     = _FitProgress(label=name, total=n_candidates * _cv_folds)
                search_kwargs = {'n_iter': n_candidates}

            try:
                with progress:
                    search = search_cls(
                        model,
                        param_distributions=param_grid,
                        cv=_cv_folds,
                        scoring=progress.wrap_scorer(get_scorer(_SCORING)),
                        random_state=42,
                        n_jobs=search_n_jobs,
                        **search_kwargs,
                    )
                    search.fit(X_train, y_train, **fit_params)
            except Exception as exc:
                import traceback; traceback.print_exc()
                print(f"  FAILED: {exc} — skipping {name}.", flush=True)
                continue

            best_classifier = model.set_params(**search.best_params_)
            best_classifier.fit(X_train, y_train, **fit_params)

            y_pred = best_classifier.predict(X_test)
            acc    = accuracy_score(y_test, y_pred)
            f1     = f1_score(y_test, y_pred, average='macro', zero_division=0)

            print(f"  CV macro-F1 : {search.best_score_:.4f}", flush=True)
            print(f"  Test accuracy: {acc:.4f}   Test macro-F1: {f1:.4f}", flush=True)
            print(f"  Best params : {search.best_params_}", flush=True)

            fit_seconds = time.time() - model_start
            print(f"  Fit time    : {fit_seconds:.1f}s", flush=True)

            self.comparison_report_[name] = {
                'cv_f1_macro':    round(float(search.best_score_), 4),
                'test_accuracy':  round(float(acc), 4),
                'test_f1_macro':  round(float(f1), 4),
                'best_params':    search.best_params_,
                'fit_seconds':    round(fit_seconds, 1),
            }

            if f1 > best_score:
                best_score            = f1
                self.best_model       = best_classifier
                self.best_model_name_ = name
                self.best_params_     = search.best_params_

                if hasattr(best_classifier, 'predict_proba'):
                    probs     = best_classifier.predict_proba(X_test)
                    n_classes = probs.shape[1]

                    # --- Confidence threshold (fallback for old-model compat) ---
                    # Use 1st percentile so that only the 1% least-confident val
                    # records define the floor — less aggressive than the old 2nd.
                    self.ood_threshold = float(np.percentile(probs.max(axis=1), 1))

                    # --- Entropy threshold (primary OOD signal) ---
                    # Normalised Shannon entropy ∈ [0, 1]: 0 = certain, 1 = uniform.
                    # Using the 97th percentile means only the 3% most uncertain val
                    # records are flagged as OOD — this signal is robust to distribution
                    # shift between training and prediction data... in theory. In
                    # practice this percentile is computed over the *validation*
                    # split of quality-filtered training data, which is far cleaner/
                    # lower-entropy than real field submissions - confirmed directly
                    # on v1.3.5: this auto-computed basis gave 0.398, which produced
                    # a 44.5% real-world OOD rate against a design target of ~3%.
                    # Recalibrating against 4,589 real field submissions gave 0.629,
                    # which matched the design target - see README "OOD Entropy
                    # Threshold" for the full writeup. ood_entropy_threshold_override
                    # (train.py's --ood-entropy-threshold) lets each run start from
                    # that lesson instead of the auto-computed value, while still
                    # recording the auto-computed figure below for comparison.
                    eps      = 1e-12
                    raw_ent  = -np.sum(probs * np.log(probs + eps), axis=1)
                    norm_ent = raw_ent / np.log(n_classes)
                    self.ood_entropy_threshold_auto_computed = float(np.percentile(norm_ent, 97))
                    self.ood_entropy_threshold = (
                        self.ood_entropy_threshold_override
                        if self.ood_entropy_threshold_override is not None
                        else self.ood_entropy_threshold_auto_computed
                    )

                    # --- DK (missingness) threshold ---
                    # Training data is quality-filtered so its DK rates are artificially
                    # low; the 95th percentile would be ~15 % — far too tight for
                    # unfiltered real-world prediction data.  Use 99th percentile and
                    # cap at 60 %: only records where >60 % of features are missing
                    # (genuinely unusable) are DK-OOD.
                    dk_ratios = (
                        (X == 'dk').mean(axis=1)
                        if hasattr(X, 'mean')
                        else np.zeros(len(X))
                    )
                    dk_99 = float(np.percentile(dk_ratios, 99))
                    self.dk_threshold = min(dk_99, 0.60)

                elif hasattr(best_classifier, 'decision_function'):
                    scores = best_classifier.decision_function(X_test)
                    self.ood_threshold = float(np.percentile(
                        scores.max(axis=1) if scores.ndim > 1 else scores, 1
                    ))
                else:
                    self.ood_threshold = None

        self.training_seconds_ = round(time.time() - train_start, 1)

        # Print comparison table
        self._print_comparison()
        return self.best_model

    def _print_comparison(self):
        if not self.comparison_report_:
            return
        lines = [
            f"\n{'═'*70}",
            f"  MODEL COMPARISON",
            f"{'═'*70}",
            f"  {'Model':<16} {'CV F1':>8}  {'Test Acc':>9}  {'Test F1':>8}  {'Fit Time':>9}",
            f"  {'─'*14}  {'─'*8}  {'─'*9}  {'─'*8}  {'─'*9}",
        ]
        for name, m in self.comparison_report_.items():
            marker = ' ◀ best' if name == self.best_model_name_ else ''
            fit_s  = m.get('fit_seconds')
            fit_str = f"{fit_s:>8.1f}s" if fit_s is not None else f"{'n/a':>9}"
            lines.append(
                f"  {name:<16} {m['cv_f1_macro']:>8.4f}  "
                f"{m['test_accuracy']:>9.4f}  {m['test_f1_macro']:>8.4f}  {fit_str}{marker}"
            )
        if self.training_seconds_ is not None:
            mins, secs = divmod(int(self.training_seconds_), 60)
            lines.append(f"  Total hyperparameter-search time: {mins}m{secs:02d}s")
        lines.append(f"{'═'*70}\n")
        print('\n'.join(lines), flush=True)

    # ---------------------------------------------------------------------- #
    #  Save                                                                    #
    # ---------------------------------------------------------------------- #

    def save_model(self, path='models', preprocessor=None, version=None, metrics=None):
        """Save the best trained model and all preprocessing objects.

        metrics, if given, is embedded as artifacts['metrics'] - the same
        headline numbers (accuracy/f1_macro/f1_weighted/auroc_macro/
        cv_f1_macro/n_training_samples/n_test_samples) shown in training_
        summary.md's "Model Upload Info" section, so a backend that reads the
        uploaded .pkl directly could pre-fill the admin panel's model-upload
        form instead of requiring them typed in by hand. See train.py's
        caller for how this dict is assembled from the hold-out evaluation.
        """
        os.makedirs(path, exist_ok=True)

        versions = getattr(preprocessor, 'training_instrument_versions_', None)
        if versions and len(versions) > 1:
            version = 'combined'
        else:
            version = version or getattr(preprocessor, 'instrument_version', None)
        # vman_ccva.pkl is the standard name for the combined (multi-instrument)
        # model - the one artifact actually deployed into VMan3 (see "Deployment
        # in VMan3" below). Version-specific models keep the older ccva_model_*
        # naming; only the combined one was asked to adopt the new convention.
        model_filename = (
            'vman_ccva.pkl' if version == 'combined'
            else f"ccva_model_{version}.pkl" if version
            else "ccva_model.pkl"
        )

        artifacts = {
            'model':                   self.best_model,
            'model_name':              self.best_model_name_,
            'scaler':                  self.scaler,
            'label_encoder':           self.label_encoder,
            'feature_encoders':        self.encoders,
            'preprocessor':            preprocessor,
            'original_classes':        self.original_classes,
            'ood_threshold':           self.ood_threshold,
            'ood_entropy_threshold':   self.ood_entropy_threshold,
            # Kept alongside the value actually in effect above purely for
            # visibility into the next retrain's own validation-split figure -
            # see README "OOD Entropy Threshold" for why the two usually
            # shouldn't match.
            'ood_entropy_threshold_auto_computed': self.ood_entropy_threshold_auto_computed,
            'dk_threshold':            self.dk_threshold if self.dk_threshold is not None else 0.60,
            'best_params':             self.best_params_,
            'comparison_report':       self.comparison_report_,
            'final_feature_order':     preprocessor.final_training_columns,
            'training_quality_report': getattr(preprocessor, 'training_quality_report_', {}),
            'rare_label_mapping':      getattr(preprocessor, 'rare_label_mapping_', {}),
            'instrument_version':      version,
            'instrument_detection':    getattr(preprocessor, 'instrument_detection_', {}),
            'instrument_dictionary':   getattr(preprocessor, 'instrument_dictionary', None),
            'training_instrument_versions': getattr(
                preprocessor, 'training_instrument_versions_', [version]
            ),
            'union_feature_columns': getattr(
                preprocessor, 'union_feature_columns_', preprocessor.final_training_columns
            ),
            # Narrative embedding metadata
            'narrative_model_name': (
                preprocessor.narrative_embedder.model_name
                if getattr(preprocessor, 'narrative_embedder', None) is not None
                   and getattr(preprocessor, 'narrative_dims_', 0) > 0
                else None
            ),
            'narrative_dims': getattr(preprocessor, 'narrative_dims_', 0),
            'training_class_counts': getattr(self, 'training_class_counts_', {}),
            # Exact column order the scaler was fit on — used by CCVAPredictor
            # to reindex encoded prediction features to the right order.
            'scaler_feature_columns': self._encoded_feature_columns or [],
            'metrics': metrics or {},
        }

        joblib.dump(artifacts, f"{path}/{model_filename}")
        if version:
            joblib.dump(artifacts, f"{path}/ccva_model.pkl")

        if self.verbose:
            print(f"Model saved: {path}/{model_filename}")
            print(f"  Winner: {self.best_model_name_}  |  "
                  f"Features: {len(preprocessor.final_training_columns)}  |  "
                  f"Narrative dims: {getattr(preprocessor, 'narrative_dims_', 0)}")
            if self.best_params_:
                print(f"  Best params: {self.best_params_}")

    # ---------------------------------------------------------------------- #
    #  Evaluate                                                                #
    # ---------------------------------------------------------------------- #

    def transform_features(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Apply fitted encoders and scaler to a raw feature DataFrame.

        Used to prepare a held-out split for evaluation after training.
        Categorical columns are transformed using the already-fitted encoders;
        unseen values fall back to the first known class rather than raising.
        """
        if not isinstance(X_raw, pd.DataFrame):
            X_raw = pd.DataFrame(X_raw)
        X = X_raw.copy()

        for col, enc in (self.encoders or {}).items():
            if col not in X.columns:
                continue
            col_data = normalize_categorical_series(X[col])
            if isinstance(enc, dict):
                X[col] = col_data.map(enc).fillna(-1).astype(float)
            else:
                known = set(enc.classes_)
                safe  = col_data.apply(lambda v: v if v in known else enc.classes_[0])
                X[col] = enc.transform(safe).astype(float)

        X_num = X.select_dtypes(include=[np.number])
        if self._encoded_feature_columns:
            X_num = X_num.reindex(columns=self._encoded_feature_columns, fill_value=0.0)

        return self.scaler.transform(X_num.values.astype(float))

    def _auroc(self, X_test, y_test):
        """One-vs-rest AUROC, per class + macro (unweighted mean of per-class).

        Computed per class with its own try/except rather than one call to
        roc_auc_score(..., average='macro') because several causes have very
        low support (some holdout classes have single-digit records - see
        README's "Training Data & Quality Filters") and can end up with zero
        positive (or zero negative) examples in a given eval split, which
        roc_auc_score treats as a hard error ("Only one class present").
        That would otherwise kill the whole metric instead of just excluding
        the one undecidable class. Returns (macro_auroc_or_None, {class: auc}).
        """
        if not hasattr(self.best_model, 'predict_proba'):
            return None, {}
        try:
            y_proba = self.best_model.predict_proba(X_test)
        except Exception:
            return None, {}

        per_class = {}
        for i, cls in enumerate(self.label_encoder.classes_):
            y_true_binary = (np.asarray(y_test) == i).astype(int)
            if y_true_binary.sum() == 0 or y_true_binary.sum() == len(y_true_binary):
                continue  # class absent (or universal) in this split - AUROC undefined
            try:
                per_class[cls] = round(float(roc_auc_score(y_true_binary, y_proba[:, i])), 4)
            except ValueError:
                continue

        macro = round(float(np.mean(list(per_class.values()))), 4) if per_class else None
        return macro, per_class

    def evaluate(self, X_test, y_test, save_path=None, label='Val'):
        """Evaluate the best model on a test/holdout set.

        Returns the headline metrics dict (label, model, n_records, accuracy,
        f1_macro, f1_weighted, auroc_macro) - same shape saved to save_path,
        minus the per-class detail - so a caller (train.py) can thread the
        hold-out numbers into save_model()'s embedded metrics without
        re-reading them back off disk.
        """
        if self.best_model is None:
            raise ValueError("No trained model. Call train() first.")

        y_pred        = self.best_model.predict(X_test)
        acc           = accuracy_score(y_test, y_pred)
        f1_macro      = f1_score(y_test, y_pred, average='macro', zero_division=0)
        f1_weighted   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        y_pred_labels = self.label_encoder.inverse_transform(y_pred)
        y_test_labels = self.label_encoder.inverse_transform(y_test)
        auroc_macro, auroc_per_class = self._auroc(X_test, y_test)

        print(
            f"{label} ({len(y_test):,} records) — "
            f"Accuracy: {acc:.4f}  Macro-F1: {f1_macro:.4f}  "
            f"Weighted-F1: {f1_weighted:.4f}"
            + (f"  Macro-AUROC: {auroc_macro:.4f}" if auroc_macro is not None else "")
            + f"  [{self.best_model_name_}]"
        )
        print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

        summary = {
            'label':       label,
            'model':       self.best_model_name_,
            'n_records':   int(len(y_test)),
            'accuracy':    round(float(acc), 4),
            'f1_macro':    round(float(f1_macro), 4),
            'f1_weighted': round(float(f1_weighted), 4),
            'auroc_macro': auroc_macro,
        }

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            output_data = {
                **summary,
                'comparison':      self.comparison_report_,
                'classification_report': classification_report(
                    y_test_labels, y_pred_labels, zero_division=0, output_dict=True
                ),
                'auroc_per_class': auroc_per_class,
            }
            with open(save_path, 'w', encoding='utf-8') as fh:
                json.dump(output_data, fh, indent=4)
            print(f"Evaluation saved → {save_path}")

        return summary
