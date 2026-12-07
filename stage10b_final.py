"""
SEMANTIC V2X
STAGE 10B FINAL

Final Nexar-trained transferable risk model.

Key principle:
Split Nexar by VIDEO first.

The model is trained only on Nexar.
Phase-1 is transformed only for compatibility checking.
It is NOT used for training.
"""

from pathlib import Path
import sys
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
)
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(ROOT)
)

from integration.transfer_features_final import (
    FINAL_FEATURES,
    build_nexar_final,
    build_phase1_final,
)


NEXAR_RAW = (
    ROOT
    / "outputs"
    / "features.csv"
)

PHASE1_RAW = Path(
    r"C:\Users\DELL\Downloads"
    r"\semantic_v2x_phase1"
    r"\outputs"
    r"\unified_semantic_objects.csv"
)

OUT = ROOT / "outputs"

NEXAR_FINAL = (
    OUT
    / "nexar_transfer_features_final.csv"
)

PHASE1_FINAL = (
    OUT
    / "phase1_transfer_features_final.csv"
)

MODEL_FILE = (
    OUT
    / "transfer_rf_final.joblib"
)

METRICS_FILE = (
    OUT
    / "transfer_rf_final_metrics.json"
)

IMPORTANCE_FILE = (
    OUT
    / "transfer_rf_final_importance.csv"
)

PREDICTIONS_FILE = (
    OUT
    / "transfer_rf_final_test_predictions.csv"
)


RANDOM_STATE = 42


def main():

    print("=" * 72)
    print("SEMANTIC V2X")
    print("STAGE 10B-FINAL")
    print("FINAL NEXAR-TRAINED TRANSFERABLE RF")
    print("=" * 72)

    if not NEXAR_RAW.exists():
        raise FileNotFoundError(
            NEXAR_RAW
        )

    if not PHASE1_RAW.exists():
        raise FileNotFoundError(
            PHASE1_RAW
        )

    # ========================================================
    # LOAD RAW FEATURES
    # ========================================================

    nexar_raw = pd.read_csv(
        NEXAR_RAW,
        dtype={"video_id": str}
    )

    phase1_raw = pd.read_csv(
        PHASE1_RAW
    )

    print(
        f"\nNexar rows : "
        f"{len(nexar_raw)}"
    )

    print(
        f"Phase-1 rows: "
        f"{len(phase1_raw)}"
    )

    # ========================================================
    # BUILD FINAL DIMENSIONLESS FEATURES
    # ========================================================

    print(
        "\nConstructing final "
        "dimensionless features..."
    )

    nexar = build_nexar_final(
        nexar_raw
    )

    phase1 = build_phase1_final(
        phase1_raw
    )

    nexar.to_csv(
        NEXAR_FINAL,
        index=False
    )

    phase1.to_csv(
        PHASE1_FINAL,
        index=False
    )

    print(
        f"Feature dimension: "
        f"{len(FINAL_FEATURES)}"
    )

    print("\nFeatures:")

    for i, feature in enumerate(
        FINAL_FEATURES,
        1
    ):
        print(
            f"{i:02d}. {feature}"
        )

    # ========================================================
    # VIDEO SPLIT
    # ========================================================

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(
            nexar,
            y=nexar["future_risk"],
            groups=nexar["video_id"],
        )
    )

    train = (
        nexar.iloc[train_idx]
        .copy()
    )

    test = (
        nexar.iloc[test_idx]
        .copy()
    )

    train_videos = set(
        train["video_id"]
        .astype(str)
        .unique()
    )

    test_videos = set(
        test["video_id"]
        .astype(str)
        .unique()
    )

    overlap = (
        train_videos
        &
        test_videos
    )

    print("\n" + "=" * 72)
    print("VIDEO SPLIT")
    print("=" * 72)

    print(
        f"Train videos : "
        f"{len(train_videos)}"
    )

    print(
        f"Test videos  : "
        f"{len(test_videos)}"
    )

    print(
        f"Video overlap: "
        f"{len(overlap)}"
    )

    print(
        f"Train rows   : "
        f"{len(train)}"
    )

    print(
        f"Test rows    : "
        f"{len(test)}"
    )

    print(
        f"Train positive fraction: "
        f"{train['future_risk'].mean():.4f}"
    )

    print(
        f"Test positive fraction : "
        f"{test['future_risk'].mean():.4f}"
    )

    if overlap:
        raise RuntimeError(
            "Video leakage detected."
        )

    # ========================================================
    # X / Y
    # ========================================================

    X_train = (
        train[FINAL_FEATURES]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    X_test = (
        test[FINAL_FEATURES]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    y_train = (
        train["future_risk"]
        .astype(int)
    )

    y_test = (
        test["future_risk"]
        .astype(int)
    )

    print("\nMissing cells:")

    print(
        "Train:",
        int(
            X_train
            .isna()
            .sum()
            .sum()
        )
    )

    print(
        "Test :",
        int(
            X_test
            .isna()
            .sum()
            .sum()
        )
    )

    # ========================================================
    # TRAIN-ONLY IMPUTER
    # ========================================================

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = (
        imputer.fit_transform(
            X_train
        )
    )

    X_test_imp = (
        imputer.transform(
            X_test
        )
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print(
        "\nTraining final RF..."
    )

    model.fit(
        X_train_imp,
        y_train
    )

    # ========================================================
    # TEST
    # ========================================================

    pred = model.predict(
        X_test_imp
    )

    prob = model.predict_proba(
        X_test_imp
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        zero_division=0
    )

    roc = roc_auc_score(
        y_test,
        prob
    )

    pr = average_precision_score(
        y_test,
        prob
    )

    cm = confusion_matrix(
        y_test,
        pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    print("\n" + "=" * 72)
    print("FINAL HELD-OUT NEXAR RESULTS")
    print("=" * 72)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1       : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc:.4f}"
    )

    print(
        f"PR-AUC   : {pr:.4f}"
    )

    print(
        "\nConfusion matrix:"
    )

    print(cm)

    print(
        f"\nTN={tn}, "
        f"FP={fp}, "
        f"FN={fn}, "
        f"TP={tp}"
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    importance = pd.DataFrame(
        {
            "feature":
                FINAL_FEATURES,

            "importance":
                model.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False
    )

    print("\n" + "=" * 72)
    print("FEATURE IMPORTANCE")
    print("=" * 72)

    print(
        importance.to_string(
            index=False
        )
    )

    importance.to_csv(
        IMPORTANCE_FILE,
        index=False
    )

    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    prediction_cols = [
        "video_id",
        "frame_idx",
        "timestamp",
        "track_id",
        "class_name",
    ]

    result = (
        test[
            prediction_cols
        ]
        .copy()
    )

    result[
        "true_future_risk"
    ] = y_test.values

    result[
        "predicted_future_risk"
    ] = pred

    result[
        "risk_score"
    ] = prob

    result.to_csv(
        PREDICTIONS_FILE,
        index=False
    )

    # ========================================================
    # MODEL PACKAGE
    # ========================================================

    package = {
        "model": model,
        "imputer": imputer,
        "features": FINAL_FEATURES,

        "training_dataset":
            "Nexar",

        "target":
            "future_risk",

        "feature_strategy":
            (
                "dimensionless "
                "within-frame ranks "
                "and relative features"
            ),

        "phase1_training":
            False,

        "interpretation":
            (
                "Transferred Nexar "
                "future-risk score; "
                "not a calibrated "
                "nuScenes collision "
                "probability."
            ),
    }

    joblib.dump(
        package,
        MODEL_FILE
    )

    # ========================================================
    # METRICS
    # ========================================================

    metrics = {
        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1":
            float(f1),

        "roc_auc":
            float(roc),

        "pr_auc":
            float(pr),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "train_videos":
            len(train_videos),

        "test_videos":
            len(test_videos),

        "video_overlap":
            len(overlap),

        "train_rows":
            len(train),

        "test_rows":
            len(test),

        "features":
            FINAL_FEATURES,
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

    # ========================================================
    # CROSS-DATASET CONSTRUCTION CHECK
    # ========================================================

    print("\n" + "=" * 72)
    print("PHASE-1 COMPATIBILITY CHECK")
    print("=" * 72)

    print(
        f"Phase-1 observations: "
        f"{len(phase1)}"
    )

    print(
        f"Phase-1 feature dimension: "
        f"{len(FINAL_FEATURES)}"
    )

    print(
        "Phase-1 duplicate identities:",
        phase1[
            [
                "sample_token",
                "instance_token"
            ]
        ]
        .duplicated()
        .sum()
    )

    print(
        "\nPhase-1 feature availability:"
    )

    for feature in FINAL_FEATURES:

        available = (
            phase1[feature]
            .notna()
            .sum()
        )

        print(
            f"{feature:28s}: "
            f"{available:4d} / "
            f"{len(phase1)}"
        )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 72)
    print("STAGE 10B-FINAL VALIDATION")
    print("=" * 72)

    checks = {
        "Nexar-only training":
            True,

        "Phase-1 excluded from training":
            True,

        "No train/test video overlap":
            len(overlap) == 0,

        "Eight final features":
            len(FINAL_FEATURES) == 8,

        "Phase-1 rows preserved":
            len(phase1)
            ==
            len(phase1_raw),

        "Model saved":
            MODEL_FILE.exists(),
    }

    for name, ok in checks.items():

        print(
            f"{name:35s}: "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print()

    if all(checks.values()):

        print(
            "STAGE 10B-FINAL "
            "PIPELINE VALIDATION: PASS"
        )

    else:

        print(
            "STAGE 10B-FINAL "
            "PIPELINE VALIDATION: "
            "CHECK REQUIRED"
        )

    print("\nOutputs:")

    print(
        f"Model              : "
        f"{MODEL_FILE}"
    )

    print(
        f"Metrics            : "
        f"{METRICS_FILE}"
    )

    print(
        f"Nexar features     : "
        f"{NEXAR_FINAL}"
    )

    print(
        f"Phase-1 features   : "
        f"{PHASE1_FINAL}"
    )

    print(
        f"Test predictions   : "
        f"{PREDICTIONS_FILE}"
    )

    print(
        f"Feature importance : "
        f"{IMPORTANCE_FILE}"
    )

    print(
        "\nSTAGE 10B-FINAL COMPLETE"
    )


if __name__ == "__main__":
    main()