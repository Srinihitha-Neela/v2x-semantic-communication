"""
Poster Step 7:
ML Risk Prediction with grouped/video-level splitting.

Models:
1. Logistic Regression - video collision prediction
2. Random Forest - video collision prediction
3. XGBoost - video collision prediction (if installed)
4. Random Forest - object future-risk prediction

Important:
- Entire videos are kept together during train/test splitting.
- Ground-truth metadata is NEVER aggregated into predictor features.
- All-empty features are removed before model fitting.
- SSM-derived leakage columns are excluded from the object future-risk model.
- Matplotlib uses the non-GUI Agg backend.
"""

import warnings
import joblib
import numpy as np
import pandas as pd

# ============================================================
# MATPLOTLIB - NON-GUI BACKEND
# Must be set before importing pyplot.
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

import config as C


# ============================================================
# VIDEO-LEVEL METADATA
# ============================================================
# These fields describe the label, event annotation, or selected
# temporal window. They must NOT be aggregated into ML predictors.

VIDEO_METADATA_COLS = {
    "frame_idx",
    "track_id",
    "timestamp",
    "target",
    "time_of_event",
    "window_start",
    "window_end",
}


# ============================================================
# OBJECT FUTURE-RISK LEAKAGE COLUMNS
# ============================================================
# future_risk is derived from the risk/SSM pipeline.
# Therefore the object future-risk classifier must not receive
# the label or direct SSM/risk quantities that generated it.

OBJECT_LEAKAGE_COLS = {
    "risk_level",
    "high_risk",
    "future_risk",
    "ttc_image",
    "ttc_ground",
    "priority_score",
    "time_headway_proxy",
    "pet_like_proxy",
    "drac_like",
    "ground_Z_m",
    "ground_closing_mps",
}


# ============================================================
# HELPERS
# ============================================================

def _remove_all_nan_columns(X):
    """
    Remove predictor columns that contain no usable observations.

    This is especially useful when USE_GROUND_PLANE=False,
    because calibrated ground-plane variables are intentionally NaN.
    """

    X = X.copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    all_nan = [
        col
        for col in X.columns
        if X[col].isna().all()
    ]

    if all_nan:
        print("\nDropping all-empty features:")

        for col in all_nan:
            print(f"  - {col}")

        X = X.drop(columns=all_nan)

    return X


def _check_video_feature_leakage(columns):
    """
    Safety check.

    Raises an error if forbidden metadata-derived aggregate
    columns accidentally enter the video classifier.
    """

    forbidden_prefixes = (
        "target_",
        "time_of_event_",
        "window_start_",
        "window_end_",
    )

    leaked = [
        col
        for col in columns
        if col.startswith(forbidden_prefixes)
    ]

    if leaked:
        raise RuntimeError(
            "TARGET/METADATA LEAKAGE DETECTED. "
            f"Forbidden video features: {leaked}"
        )


def metrics(y, pred, prob):
    """
    Binary classification metrics.
    """

    y = np.asarray(y)
    pred = np.asarray(pred)
    prob = np.asarray(prob)

    result = {
        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "confusion_matrix":
            confusion_matrix(
                y,
                pred,
                labels=[0, 1],
            ).tolist(),
    }

    if len(np.unique(y)) > 1:

        result["roc_auc"] = float(
            roc_auc_score(
                y,
                prob,
            )
        )

        result["pr_auc"] = float(
            average_precision_score(
                y,
                prob,
            )
        )

    else:

        result["roc_auc"] = None
        result["pr_auc"] = None

    return result


# ============================================================
# VIDEO-LEVEL FEATURE AGGREGATION
# ============================================================

def build_video_features(df, summaries):
    """
    Convert object/frame-level information into one row per video.

    For usable numeric perception/risk features, calculate:
        mean
        standard deviation
        maximum
        minimum

    Also calculate:
        unique_tracks
        vru_fraction

    IMPORTANT:
    Ground-truth and temporal-selection metadata are explicitly
    excluded BEFORE aggregation.
    """

    df = df.copy()
    summaries = summaries.copy()

    # Normalize video IDs.
    df["video_id"] = (
        df["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    summaries["video_id"] = (
        summaries["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    # --------------------------------------------------------
    # CRITICAL LEAKAGE FIX
    # --------------------------------------------------------
    # Previously target/time_of_event/window_start/window_end
    # were numeric and therefore became:
    #
    # target_mean
    # target_std
    # target_max
    # target_min
    # ...
    #
    # They must never enter feature aggregation.

    numeric = [
        col
        for col in df.select_dtypes(
            include=np.number
        ).columns
        if col not in VIDEO_METADATA_COLS
    ]

    rows = []

    for vid, g in df.groupby("video_id"):

        row = {
            "video_id": str(vid).zfill(5)
        }

        for col in numeric:

            values = (
                g[col]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
            )

            # Skip variables that have no observed value
            # for this video.
            if not values.notna().any():
                continue

            row[f"{col}_mean"] = float(
                values.mean()
            )

            row[f"{col}_std"] = float(
                values.std(ddof=0)
            )

            row[f"{col}_max"] = float(
                values.max()
            )

            row[f"{col}_min"] = float(
                values.min()
            )

        # Number of unique tracked objects.
        row["unique_tracks"] = int(
            g["track_id"].nunique()
        )

        # Vulnerable road-user fraction.
        row["vru_fraction"] = float(
            g["class_name"]
            .isin(
                [
                    "person",
                    "bicycle",
                    "motorcycle",
                ]
            )
            .mean()
        )

        rows.append(row)

    video_features = pd.DataFrame(rows)

    # --------------------------------------------------------
    # Add video-level labels/metadata only AFTER feature
    # construction.
    #
    # These are retained for splitting/evaluation but explicitly
    # removed from X before model training.
    # --------------------------------------------------------

    summary_cols = [
        col
        for col in [
            "video_id",
            "target",
            "time_of_event",
            "window_start",
            "window_end",
            "min_ttc",
            "max_priority",
            "time_high",
            "critical_frames",
        ]
        if col in summaries.columns
    ]

    video_features = video_features.merge(
        summaries[summary_cols],
        on="video_id",
        how="left",
    )

    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    _check_video_feature_leakage(
        video_features.columns
    )

    return video_features


# ============================================================
# MODELS
# ============================================================

def _models():

    models = {
        "logistic": Pipeline(
            [
                (
                    "imp",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "sc",
                    StandardScaler(),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=C.SEED,
                    ),
                ),
            ]
        ),

        "random_forest": Pipeline(
            [
                (
                    "imp",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        class_weight="balanced",
                        random_state=C.SEED,
                        n_jobs=C.N_JOBS,
                    ),
                ),
            ]
        ),
    }

    # XGBoost is optional.
    try:

        from xgboost import XGBClassifier

        models["xgboost"] = Pipeline(
            [
                (
                    "imp",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=400,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=C.SEED,
                        n_jobs=C.N_JOBS,
                    ),
                ),
            ]
        )

    except Exception as exc:

        warnings.warn(
            f"XGBoost unavailable: {exc}"
        )

    return models


# ============================================================
# PLOTTING
# ============================================================

def _plot_curves(y, prob, name, outdir):

    # ROC requires both classes.
    if len(np.unique(y)) > 1:

        fpr, tpr, _ = roc_curve(
            y,
            prob,
        )

        plt.figure()

        plt.plot(
            fpr,
            tpr,
            label=name,
        )

        plt.plot(
            [0, 1],
            [0, 1],
            "--",
        )

        plt.xlabel(
            "False Positive Rate"
        )

        plt.ylabel(
            "True Positive Rate"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            outdir / f"roc_{name}.png",
            dpi=160,
        )

        plt.close()

    # Precision-recall curve.
    precision, recall, _ = (
        precision_recall_curve(
            y,
            prob,
        )
    )

    plt.figure()

    plt.plot(
        recall,
        precision,
        label=name,
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        outdir / f"pr_{name}.png",
        dpi=160,
    )

    plt.close()


def _plot_cm(cm, name, outdir):

    cm = np.asarray(cm)

    plt.figure()

    plt.imshow(cm)

    plt.xticks([0, 1])
    plt.yticks([0, 1])

    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.title(name)

    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i][j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    plt.savefig(
        outdir / f"cm_{name}.png",
        dpi=160,
    )

    plt.close()


# ============================================================
# VIDEO-LEVEL COLLISION PREDICTION
# ============================================================

def train_video_models(vf):

    out = C.OUTPUT_DIR

    vf = vf.copy()

    vf["video_id"] = (
        vf["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    if "target" not in vf.columns:
        raise RuntimeError(
            "video_features does not contain target."
        )

    y = vf["target"].astype(int)

    groups = (
        vf["video_id"]
        .astype(str)
    )

    # --------------------------------------------------------
    # Metadata exclusion
    # --------------------------------------------------------

    exclude = {
        "video_id",
        "target",
        "time_of_event",
        "window_start",
        "window_end",
    }

    feature_cols = [
        col
        for col in vf.columns
        if col not in exclude
    ]

    # Explicit safety check before constructing X.
    _check_video_feature_leakage(
        feature_cols
    )

    X = (
        vf[feature_cols]
        .select_dtypes(
            include=np.number
        )
    )

    X = _remove_all_nan_columns(X)

    if X.shape[1] == 0:

        raise RuntimeError(
            "No usable video-level features "
            "remain after preprocessing."
        )

    # Final leakage guard.
    _check_video_feature_leakage(
        X.columns
    )

    # --------------------------------------------------------
    # STRATIFIED VIDEO-LEVEL HELD-OUT TEST SPLIT
    # --------------------------------------------------------

    rng = np.random.default_rng(
        C.SEED
    )

    test_idx = []

    y_array = y.to_numpy()

    for label in [0, 1]:

        ids = np.where(
            y_array == label
        )[0]

        if len(ids) == 0:
            continue

        n_test = max(
            1,
            int(
                round(
                    len(ids)
                    * C.ML_TEST_SIZE
                )
            ),
        )

        # Leave at least one video for training.
        if len(ids) > 1:

            n_test = min(
                n_test,
                len(ids) - 1,
            )

        chosen = rng.choice(
            ids,
            n_test,
            replace=False,
        )

        test_idx.extend(
            chosen.tolist()
        )

    test_mask = np.zeros(
        len(vf),
        dtype=bool,
    )

    test_mask[test_idx] = True

    Xtr = X.loc[
        ~test_mask
    ].copy()

    Xte = X.loc[
        test_mask
    ].copy()

    ytr = y.loc[
        ~test_mask
    ].copy()

    yte = y.loc[
        test_mask
    ].copy()

    gtr = groups.loc[
        ~test_mask
    ].copy()

    # --------------------------------------------------------
    # REPORT SPLIT
    # --------------------------------------------------------

    print(
        "\nVideo-level dataset:"
    )

    print(
        f"  Total videos: {len(vf)}"
    )

    print(
        f"  Train videos: {len(Xtr)}"
    )

    print(
        f"  Test videos:  {len(Xte)}"
    )

    print(
        "  Train class distribution:",
        ytr.value_counts().to_dict(),
    )

    print(
        "  Test class distribution:",
        yte.value_counts().to_dict(),
    )

    print(
        f"  Number of features: {X.shape[1]}"
    )

    print(
        "  Leakage check: PASSED"
    )

    # --------------------------------------------------------
    # VALIDATE SPLIT
    # --------------------------------------------------------

    if ytr.nunique() < 2:

        raise RuntimeError(
            "Video training set contains "
            "only one target class."
        )

    if len(Xte) == 0:

        raise RuntimeError(
            "Video test set is empty."
        )

    if yte.nunique() < 2:

        warnings.warn(
            "Video test set contains only one class. "
            "ROC-AUC will not be meaningful."
        )

    # --------------------------------------------------------
    # GROUPED CROSS-VALIDATION
    # --------------------------------------------------------

    min_class = int(
        ytr.value_counts().min()
    )

    n_splits = min(
        C.CV_FOLDS,
        min_class,
    )

    if n_splits < 2:

        raise RuntimeError(
            "Not enough training videos "
            "for grouped cross-validation."
        )

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=C.SEED,
    )

    results = {}

    # ========================================================
    # TRAIN VIDEO MODELS
    # ========================================================

    for name, model in _models().items():

        print(
            f"\nTraining video model: {name}"
        )

        folds = []

        for fold_no, (
            train_idx,
            val_idx,
        ) in enumerate(
            cv.split(
                Xtr,
                ytr,
                gtr,
            ),
            start=1,
        ):

            fold_model = clone(
                model
            )

            fold_model.fit(
                Xtr.iloc[train_idx],
                ytr.iloc[train_idx],
            )

            probability = (
                fold_model.predict_proba(
                    Xtr.iloc[val_idx]
                )[:, 1]
            )

            prediction = (
                probability
                >= C.ML_THRESHOLD
            ).astype(int)

            fold_metrics = metrics(
                ytr.iloc[val_idx],
                prediction,
                probability,
            )

            folds.append(
                fold_metrics
            )

            print(
                f"  Fold {fold_no}: "
                f"F1={fold_metrics['f1']:.3f}, "
                f"ROC-AUC={fold_metrics['roc_auc']}"
            )

        # ----------------------------------------------------
        # FINAL FIT ON TRAINING VIDEOS
        # ----------------------------------------------------

        model.fit(
            Xtr,
            ytr,
        )

        probability = (
            model.predict_proba(
                Xte
            )[:, 1]
        )

        prediction = (
            probability
            >= C.ML_THRESHOLD
        ).astype(int)

        test_metrics = metrics(
            yte,
            prediction,
            probability,
        )

        results[name] = {
            "cv": folds,
            "test": test_metrics,
        }

        print(
            f"  Test Accuracy: "
            f"{test_metrics['accuracy']:.3f}"
        )

        print(
            f"  Test Precision: "
            f"{test_metrics['precision']:.3f}"
        )

        print(
            f"  Test Recall: "
            f"{test_metrics['recall']:.3f}"
        )

        print(
            f"  Test F1: "
            f"{test_metrics['f1']:.3f}"
        )

        print(
            f"  Test ROC-AUC: "
            f"{test_metrics['roc_auc']}"
        )

        print(
            f"  Test PR-AUC: "
            f"{test_metrics['pr_auc']}"
        )

        print(
            "  Confusion Matrix:",
            test_metrics[
                "confusion_matrix"
            ],
        )

        # ----------------------------------------------------
        # SAVE MODEL
        # ----------------------------------------------------

        joblib.dump(
            model,
            out / f"{name}_video.joblib",
        )

        # ----------------------------------------------------
        # SAVE PLOTS
        # ----------------------------------------------------

        _plot_curves(
            yte,
            probability,
            name,
            out,
        )

        _plot_cm(
            test_metrics[
                "confusion_matrix"
            ],
            name,
            out,
        )

        # ----------------------------------------------------
        # RANDOM FOREST FEATURE IMPORTANCE
        # ----------------------------------------------------

        if name == "random_forest":

            importance = (
                model
                .named_steps["clf"]
                .feature_importances_
            )

            top_n = min(
                20,
                len(importance),
            )

            indices = np.argsort(
                importance
            )[-top_n:]

            # Save feature importance CSV as well.
            importance_df = pd.DataFrame(
                {
                    "feature":
                        np.array(
                            X.columns
                        ),

                    "importance":
                        importance,
                }
            ).sort_values(
                "importance",
                ascending=False,
            )

            importance_df.to_csv(
                out
                / "feature_importance_video.csv",
                index=False,
            )

            plt.figure(
                figsize=(8, 6)
            )

            plt.barh(
                np.array(
                    X.columns
                )[indices],
                importance[indices],
            )

            plt.xlabel(
                "Random Forest Feature Importance"
            )

            plt.tight_layout()

            plt.savefig(
                out
                / "feature_importance_video.png",
                dpi=160,
            )

            plt.close()

    # ========================================================
    # RULE-ONLY BASELINE
    # ========================================================

    if (
        "min_ttc" in vf.columns
        and
        "max_priority" in vf.columns
    ):

        rule = (
            (
                vf["min_ttc"]
                < C.RULE_TTC_THRESHOLD
            )
            |
            (
                vf["max_priority"]
                > C.PRIORITY_HIGH_THRESHOLD
            )
        ).astype(int)

        results[
            "rule_baseline"
        ] = metrics(
            y,
            rule,
            rule.astype(float),
        )

    return results


# ============================================================
# OBJECT-LEVEL FUTURE-RISK MODEL
# ============================================================

def train_object_future_model(df):

    df = df.copy()

    df["video_id"] = (
        df["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    # --------------------------------------------------------
    # EXCLUDE IDENTIFIERS, LABELS, RAW COORDINATES,
    # DATASET METADATA AND SSM-DERIVED VARIABLES
    # --------------------------------------------------------

    base_exclude = {
        "video_id",
        "timestamp",
        "frame_idx",
        "track_id",
        "target",
        "time_of_event",
        "window_start",
        "window_end",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "interpolated",
    } | OBJECT_LEAKAGE_COLS

    numeric = [
        col
        for col in df.select_dtypes(
            include=np.number
        ).columns
        if col not in base_exclude
    ]

    X = df[numeric].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X = _remove_all_nan_columns(X)

    numeric = X.columns.tolist()

    if len(numeric) == 0:

        raise RuntimeError(
            "No usable object-level "
            "features remain."
        )

    y = (
        df["future_risk"]
        .astype(int)
    )

    groups = (
        df["video_id"]
        .astype(str)
    )

    # --------------------------------------------------------
    # VIDEO-LEVEL LABEL FOR GROUPED HOLDOUT
    # --------------------------------------------------------
    # A video is considered positive for stratification if it
    # contains at least one future-risk-positive observation.

    video_labels = (
        df.groupby(
            "video_id"
        )["future_risk"]
        .max()
        .reset_index(
            name="y"
        )
    )

    rng = np.random.default_rng(
        C.SEED
    )

    test_vids = set()

    for label in [0, 1]:

        ids = (
            video_labels.loc[
                video_labels["y"]
                == label,
                "video_id",
            ]
            .astype(str)
            .to_numpy()
        )

        if len(ids) == 0:
            continue

        n_test = max(
            1,
            int(
                round(
                    len(ids)
                    * C.ML_TEST_SIZE
                )
            ),
        )

        if len(ids) > 1:

            n_test = min(
                n_test,
                len(ids) - 1,
            )

        chosen = rng.choice(
            ids,
            n_test,
            replace=False,
        )

        test_vids.update(
            chosen.tolist()
        )

    test_mask = groups.isin(
        test_vids
    )

    train_mask = ~test_mask

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if train_mask.sum() == 0:

        raise RuntimeError(
            "Object future-risk "
            "training set is empty."
        )

    if test_mask.sum() == 0:

        raise RuntimeError(
            "Object future-risk "
            "test set is empty."
        )

    if (
        y.loc[
            train_mask
        ].nunique()
        < 2
    ):

        raise RuntimeError(
            "Object future-risk training "
            "set contains only one class."
        )

    # --------------------------------------------------------
    # REPORT DATASET
    # --------------------------------------------------------

    print(
        "\nObject future-risk dataset:"
    )

    print(
        f"  Training rows: "
        f"{train_mask.sum()}"
    )

    print(
        f"  Test rows: "
        f"{test_mask.sum()}"
    )

    print(
        "  Training labels:",
        y.loc[
            train_mask
        ].value_counts().to_dict(),
    )

    print(
        "  Test labels:",
        y.loc[
            test_mask
        ].value_counts().to_dict(),
    )

    print(
        f"  Number of features: "
        f"{len(numeric)}"
    )

    # ========================================================
    # RANDOM FOREST
    # ========================================================

    model = Pipeline(
        [
            (
                "imp",
                SimpleImputer(
                    strategy="median"
                ),
            ),

            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    class_weight="balanced",
                    random_state=C.SEED,
                    n_jobs=C.N_JOBS,
                ),
            ),
        ]
    )

    model.fit(
        X.loc[
            train_mask
        ],
        y.loc[
            train_mask
        ],
    )

    probability = (
        model.predict_proba(
            X.loc[
                test_mask
            ]
        )[:, 1]
    )

    prediction = (
        probability
        >= C.ML_THRESHOLD
    ).astype(int)

    result_metrics = metrics(
        y.loc[
            test_mask
        ],
        prediction,
        probability,
    )

    print(
        "  Object Future-Risk Accuracy:",
        f"{result_metrics['accuracy']:.3f}",
    )

    print(
        "  Object Future-Risk Precision:",
        f"{result_metrics['precision']:.3f}",
    )

    print(
        "  Object Future-Risk Recall:",
        f"{result_metrics['recall']:.3f}",
    )

    print(
        "  Object Future-Risk Test F1:",
        f"{result_metrics['f1']:.3f}",
    )

    print(
        "  Object Future-Risk ROC-AUC:",
        result_metrics["roc_auc"],
    )

    print(
        "  Object Future-Risk PR-AUC:",
        result_metrics["pr_auc"],
    )

    print(
        "  Object Future-Risk Confusion Matrix:",
        result_metrics[
            "confusion_matrix"
        ],
    )

    # --------------------------------------------------------
    # SAVE MODEL + EXACT FEATURE LIST
    # --------------------------------------------------------

    joblib.dump(
        {
            "model": model,
            "features": numeric,
        },
        C.OUTPUT_DIR
        / "object_future_rf.joblib",
    )

    prediction_df = pd.DataFrame(
        {
            "video_id":
                groups.loc[
                    test_mask
                ].values,

            "timestamp":
                df.loc[
                    test_mask,
                    "timestamp",
                ].values,

            "track_id":
                df.loc[
                    test_mask,
                    "track_id",
                ].values,

            "y":
                y.loc[
                    test_mask
                ].values,

            "prob":
                probability,
        }
    )

    return (
        {
            "object_future_rf":
                result_metrics
        },
        prediction_df,
    )


# ============================================================
# EARLY-WARNING EVALUATION
# ============================================================

def early_warning(pred, meta):

    meta = meta.copy()
    pred = pred.copy()

    meta["video_id"] = (
        meta["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    pred["video_id"] = (
        pred["video_id"]
        .astype(str)
        .str.zfill(5)
    )

    video_meta = (
        meta[
            [
                "video_id",
                "target",
                "time_of_event",
            ]
        ]
        .drop_duplicates(
            subset=["video_id"]
        )
    )

    merged = pred.merge(
        video_meta,
        on="video_id",
        how="left",
    )

    lead_times = []

    # --------------------------------------------------------
    # POSITIVE COLLISION VIDEOS
    # --------------------------------------------------------

    for vid, g in (
        merged[
            merged["target"] == 1
        ]
        .groupby(
            "video_id"
        )
    ):

        alerts = g[
            g["prob"]
            >= C.ML_THRESHOLD
        ]

        event_time = (
            g["time_of_event"]
            .iloc[0]
        )

        if (
            len(alerts)
            and
            pd.notna(event_time)
        ):

            first_alert = float(
                alerts[
                    "timestamp"
                ].min()
            )

            lead = (
                float(event_time)
                - first_alert
            )

            # Only genuine pre-event warning time.
            if lead >= 0:

                lead_times.append(
                    lead
                )

    # --------------------------------------------------------
    # NEGATIVE-VIDEO FALSE-ALARM RATE
    # --------------------------------------------------------

    negative = merged[
        merged["target"] == 0
    ]

    if len(negative):

        false_alarm_rate = float(
            negative
            .groupby(
                "video_id"
            )["prob"]
            .max()
            .ge(
                C.ML_THRESHOLD
            )
            .mean()
        )

    else:

        false_alarm_rate = None

    return {
        "mean_lead_time_sec":
            float(
                np.mean(
                    lead_times
                )
            )
            if lead_times
            else None,

        "median_lead_time_sec":
            float(
                np.median(
                    lead_times
                )
            )
            if lead_times
            else None,

        "negative_video_false_alarm_rate":
            false_alarm_rate,

        "n_positive_alerted":
            int(
                len(
                    lead_times
                )
            ),
    }