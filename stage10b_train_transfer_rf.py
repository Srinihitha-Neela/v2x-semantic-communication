"""
SEMANTIC V2X
STAGE 10B

Train and evaluate a transferable future-risk Random Forest
using NEXAR DATA ONLY.

IMPORTANT
---------
1. Phase-1 / nuScenes data is NOT used for training.
2. Split is performed by VIDEO ID to avoid row/frame leakage.
3. The target is the existing Nexar future_risk label.
4. Only the 9 Stage-10A common features are used.
5. Missing values are imputed using TRAINING data only.
6. The fitted model package is saved for Stage 10C inference.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

INPUT_FILE = OUTPUT_DIR / "nexar_common_features.csv"

MODEL_FILE = OUTPUT_DIR / "transfer_rf.joblib"
METRICS_FILE = OUTPUT_DIR / "transfer_rf_metrics.json"
PREDICTIONS_FILE = OUTPUT_DIR / "transfer_rf_test_predictions.csv"
IMPORTANCE_FILE = OUTPUT_DIR / "transfer_rf_feature_importance.csv"
SPLIT_FILE = OUTPUT_DIR / "transfer_rf_video_split.csv"


# ============================================================
# COMMON FEATURES
# ============================================================

FEATURES = [
    "motion_norm",
    "acceleration_norm",
    "nearest_distance_norm",
    "relative_speed_norm",
    "closing_speed_norm",
    "track_age_norm",
    "scene_object_fraction",
    "scene_vru_fraction",
    "converging_trajectory",
]

TARGET = "future_risk"
GROUP = "video_id"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("SEMANTIC V2X")
    print("STAGE 10B: NEXAR-TRAINED TRANSFERABLE RANDOM FOREST")
    print("=" * 72)

    # --------------------------------------------------------
    # Load Stage-10A Nexar representation
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage-10A Nexar features not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"video_id": str}
    )

    print(f"\nInput: {INPUT_FILE}")
    print(f"Total object-frame rows: {len(df)}")
    print(f"Unique videos: {df[GROUP].nunique()}")

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    required = FEATURES + [TARGET, GROUP]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns:\n{missing}"
        )

    # Target must be numeric binary.
    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    before = len(df)

    df = df.dropna(
        subset=[TARGET, GROUP]
    ).copy()

    df[TARGET] = df[TARGET].astype(int)

    print(
        f"Rows after target/group validation: "
        f"{len(df)} / {before}"
    )

    print("\nOverall target distribution:")
    print(
        df[TARGET]
        .value_counts()
        .sort_index()
    )

    print(
        f"Overall positive fraction: "
        f"{df[TARGET].mean():.4f}"
    )

    # --------------------------------------------------------
    # Group split BY VIDEO
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            y=df[TARGET],
            groups=df[GROUP],
        )
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_videos = set(
        train_df[GROUP].astype(str).unique()
    )

    test_videos = set(
        test_df[GROUP].astype(str).unique()
    )

    overlap = train_videos.intersection(
        test_videos
    )

    print("\n" + "=" * 72)
    print("VIDEO-LEVEL SPLIT")
    print("=" * 72)

    print(
        f"Train videos : {len(train_videos)}"
    )

    print(
        f"Test videos  : {len(test_videos)}"
    )

    print(
        f"Video overlap: {len(overlap)}"
    )

    print(
        f"Train rows   : {len(train_df)}"
    )

    print(
        f"Test rows    : {len(test_df)}"
    )

    print(
        f"Train positive fraction: "
        f"{train_df[TARGET].mean():.4f}"
    )

    print(
        f"Test positive fraction : "
        f"{test_df[TARGET].mean():.4f}"
    )

    if overlap:
        raise RuntimeError(
            "VIDEO LEAKAGE DETECTED."
        )

    # --------------------------------------------------------
    # Prepare X / y
    # --------------------------------------------------------

    X_train = train_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_test = test_df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)

    print("\nMissing feature values:")

    print(
        f"Train missing cells: "
        f"{int(X_train.isna().sum().sum())}"
    )

    print(
        f"Test missing cells : "
        f"{int(X_test.isna().sum().sum())}"
    )

    # --------------------------------------------------------
    # TRAIN-ONLY imputation
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = imputer.fit_transform(
        X_train
    )

    X_test_imp = imputer.transform(
        X_test
    )

    print(
        "\nMedian imputer fitted on TRAINING data only."
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")

    model.fit(
        X_train_imp,
        y_train
    )

    print("Training complete.")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test_imp
    )

    y_prob = model.predict_proba(
        X_test_imp
    )[:, 1]

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # These require both classes in test data.
    if y_test.nunique() == 2:
        roc_auc = roc_auc_score(
            y_test,
            y_prob
        )

        pr_auc = average_precision_score(
            y_test,
            y_prob
        )
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n" + "=" * 72)
    print("HELD-OUT NEXAR VIDEO RESULTS")
    print("=" * 72)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print(
        "\nMatrix interpretation:"
    )

    print(
        f"TN={tn}, FP={fp}, "
        f"FN={fn}, TP={tp}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            digits=4,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": model.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False
    )

    print("\n" + "=" * 72)
    print("FEATURE IMPORTANCE")
    print("=" * 72)

    print(
        importance_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save test predictions
    # --------------------------------------------------------

    prediction_cols = [
        col
        for col in [
            "video_id",
            "frame_idx",
            "timestamp",
            "track_id",
            "class_name",
        ]
        if col in test_df.columns
    ]

    pred_df = test_df[
        prediction_cols
    ].copy()

    pred_df["true_future_risk"] = (
        y_test.values
    )

    pred_df["predicted_future_risk"] = (
        y_pred
    )

    pred_df["risk_score"] = (
        y_prob
    )

    pred_df.to_csv(
        PREDICTIONS_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Save feature importance
    # --------------------------------------------------------

    importance_df.to_csv(
        IMPORTANCE_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Save exact video split
    # --------------------------------------------------------

    split_rows = []

    for video in sorted(train_videos):
        split_rows.append(
            {
                "video_id": video,
                "split": "train",
            }
        )

    for video in sorted(test_videos):
        split_rows.append(
            {
                "video_id": video,
                "split": "test",
            }
        )

    split_df = pd.DataFrame(
        split_rows
    )

    split_df.to_csv(
        SPLIT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Save model package
    # --------------------------------------------------------

    model_package = {
        "model": model,
        "imputer": imputer,
        "features": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_source": "Nexar",
        "model_purpose":
            "transferable object future-risk prediction",
        "risk_score_interpretation":
            (
                "Nexar-trained future-risk score. "
                "Not calibrated as nuScenes collision probability."
            ),
    }

    joblib.dump(
        model_package,
        MODEL_FILE
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics = {
        "stage": "10B",
        "training_dataset": "Nexar",
        "phase1_used_for_training": False,

        "total_rows": int(len(df)),
        "total_videos": int(
            df[GROUP].nunique()
        ),

        "train_rows": int(
            len(train_df)
        ),

        "test_rows": int(
            len(test_df)
        ),

        "train_videos": int(
            len(train_videos)
        ),

        "test_videos": int(
            len(test_videos)
        ),

        "video_overlap": int(
            len(overlap)
        ),

        "train_positive_fraction": float(
            train_df[TARGET].mean()
        ),

        "test_positive_fraction": float(
            test_df[TARGET].mean()
        ),

        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),

        "roc_auc": (
            None
            if np.isnan(roc_auc)
            else float(roc_auc)
        ),

        "pr_auc": (
            None
            if np.isnan(pr_auc)
            else float(pr_auc)
        ),

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },

        "features": FEATURES,
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("STAGE 10B VALIDATION")
    print("=" * 72)

    checks = {
        "No video leakage":
            len(overlap) == 0,

        "Nine transferable features":
            len(FEATURES) == 9,

        "Both classes in train":
            y_train.nunique() == 2,

        "Both classes in test":
            y_test.nunique() == 2,

        "Model trained on Nexar only":
            True,

        "Phase-1 excluded from training":
            True,

        "Model saved":
            MODEL_FILE.exists(),
    }

    for name, passed in checks.items():
        print(
            f"{name:35s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    all_passed = all(
        checks.values()
    )

    print()

    if all_passed:
        print(
            "STAGE 10B PIPELINE VALIDATION: PASS"
        )
    else:
        print(
            "STAGE 10B PIPELINE VALIDATION: CHECK REQUIRED"
        )

    print("\nOutputs:")

    print(
        f"Model       : {MODEL_FILE}"
    )

    print(
        f"Metrics     : {METRICS_FILE}"
    )

    print(
        f"Predictions : {PREDICTIONS_FILE}"
    )

    print(
        f"Importance  : {IMPORTANCE_FILE}"
    )

    print(
        f"Video split : {SPLIT_FILE}"
    )

    print("\nSTAGE 10B COMPLETE")


if __name__ == "__main__":
    main()