"""
SEMANTIC V2X
STAGE 10C

Apply the frozen Nexar-trained transferable Random Forest
to Phase-1 nuScenes semantic objects.

NO TRAINING OCCURS IN THIS STAGE.

Inputs
------
1. Phase-1 unified_semantic_objects.csv
2. Stage-10B-Final phase1_transfer_features_final.csv
3. Stage-10B-Final transfer_rf_final.joblib

Output
------
phase2_safety_semantic_objects.csv

The output contains the original Phase-1 semantic representation
plus the Phase-2 transferred future-risk information.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

PHASE1_ROOT = Path(
    r"C:\Users\DELL\Downloads\semantic_v2x_phase1"
)

PHASE1_SEMANTIC_FILE = (
    PHASE1_ROOT
    / "outputs"
    / "unified_semantic_objects.csv"
)

TRANSFER_FEATURE_FILE = (
    OUT
    / "phase1_transfer_features_final.csv"
)

MODEL_FILE = (
    OUT
    / "transfer_rf_final.joblib"
)

FINAL_OUTPUT = (
    OUT
    / "phase2_safety_semantic_objects.csv"
)

RISK_SUMMARY_OUTPUT = (
    OUT
    / "phase2_risk_summary.csv"
)


# ============================================================
# RISK CATEGORY
# ============================================================

def risk_level(score):
    """
    Convert transferred RF score into a communication-priority bin.

    IMPORTANT:
    These thresholds do NOT represent calibrated nuScenes
    collision probabilities.

    They are used to obtain convenient safety-priority groups
    for Phase 3.
    """

    if pd.isna(score):
        return "UNKNOWN"

    if score >= 0.70:
        return "CRITICAL"

    if score >= 0.50:
        return "HIGH"

    if score >= 0.30:
        return "MEDIUM"

    return "LOW"


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 74)
    print("SEMANTIC V2X")
    print("STAGE 10C")
    print("PHASE-1 -> NEXAR-TRAINED PHASE-2 RISK INFERENCE")
    print("=" * 74)

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    required_files = [
        PHASE1_SEMANTIC_FILE,
        TRANSFER_FEATURE_FILE,
        MODEL_FILE,
    ]

    for path in required_files:

        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found:\n{path}"
            )

    print("\nInputs:")

    print(
        f"Phase-1 semantic objects : "
        f"{PHASE1_SEMANTIC_FILE}"
    )

    print(
        f"Transfer features        : "
        f"{TRANSFER_FEATURE_FILE}"
    )

    print(
        f"Frozen Nexar RF          : "
        f"{MODEL_FILE}"
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    semantic = pd.read_csv(
        PHASE1_SEMANTIC_FILE
    )

    transfer = pd.read_csv(
        TRANSFER_FEATURE_FILE
    )

    package = joblib.load(
        MODEL_FILE
    )

    print("\nLoaded:")

    print(
        f"Phase-1 semantic rows : "
        f"{len(semantic)}"
    )

    print(
        f"Transfer feature rows : "
        f"{len(transfer)}"
    )

    # --------------------------------------------------------
    # Validate frozen model package
    # --------------------------------------------------------

    required_package_keys = [
        "model",
        "imputer",
        "features",
        "training_dataset",
        "phase1_training",
    ]

    missing_package = [
        key
        for key in required_package_keys
        if key not in package
    ]

    if missing_package:

        raise KeyError(
            "Model package missing keys: "
            f"{missing_package}"
        )

    model = package["model"]
    imputer = package["imputer"]
    features = package["features"]

    print("\nFrozen model information:")

    print(
        f"Training dataset     : "
        f"{package['training_dataset']}"
    )

    print(
        f"Phase-1 used training: "
        f"{package['phase1_training']}"
    )

    print(
        f"Feature dimension    : "
        f"{len(features)}"
    )

    print("\nModel features:")

    for i, feature in enumerate(
        features,
        1
    ):
        print(
            f"{i:02d}. {feature}"
        )

    if package["training_dataset"] != "Nexar":
        raise RuntimeError(
            "Expected Nexar-trained model."
        )

    if package["phase1_training"] is not False:
        raise RuntimeError(
            "Phase-1 must not have been used for training."
        )

    # --------------------------------------------------------
    # Validate identity
    # --------------------------------------------------------

    identity = [
        "sample_token",
        "instance_token",
    ]

    for column in identity:

        if column not in semantic.columns:
            raise KeyError(
                f"Semantic file missing: {column}"
            )

        if column not in transfer.columns:
            raise KeyError(
                f"Transfer file missing: {column}"
            )

    semantic_duplicates = (
        semantic[identity]
        .duplicated()
        .sum()
    )

    transfer_duplicates = (
        transfer[identity]
        .duplicated()
        .sum()
    )

    print("\nIdentity validation:")

    print(
        f"Semantic duplicate identities : "
        f"{semantic_duplicates}"
    )

    print(
        f"Transfer duplicate identities : "
        f"{transfer_duplicates}"
    )

    if semantic_duplicates != 0:
        raise RuntimeError(
            "Duplicate identities in semantic data."
        )

    if transfer_duplicates != 0:
        raise RuntimeError(
            "Duplicate identities in transfer data."
        )

    # --------------------------------------------------------
    # Validate feature columns
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in transfer.columns
    ]

    if missing_features:

        raise KeyError(
            "Phase-1 transfer representation "
            "missing model features:\n"
            f"{missing_features}"
        )

    # --------------------------------------------------------
    # Prepare inference matrix
    # --------------------------------------------------------

    X = (
        transfer[features]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    missing_before = int(
        X.isna()
        .sum()
        .sum()
    )

    print(
        f"\nMissing feature cells before "
        f"imputation: {missing_before}"
    )

    # IMPORTANT:
    # transform(), not fit_transform().
    #
    # The imputer was already fitted on Nexar training data.
    X_imp = imputer.transform(
        X
    )

    remaining_nan = int(
        np.isnan(X_imp)
        .sum()
    )

    print(
        f"Missing feature cells after "
        f"frozen imputation: {remaining_nan}"
    )

    if remaining_nan != 0:
        raise RuntimeError(
            "NaNs remain after frozen imputation."
        )

    # --------------------------------------------------------
    # FROZEN RF INFERENCE
    # --------------------------------------------------------

    print(
        "\nRunning frozen Nexar RF "
        "on Phase-1 objects..."
    )

    risk_score = (
        model.predict_proba(
            X_imp
        )[:, 1]
    )

    predicted = (
        model.predict(
            X_imp
        )
    )

    print(
        "Inference complete."
    )

    # --------------------------------------------------------
    # Attach prediction to transfer table
    # --------------------------------------------------------

    risk = transfer[
        identity
    ].copy()

    risk[
        "transferred_risk_score"
    ] = risk_score

    risk[
        "predicted_future_risk"
    ] = predicted.astype(int)

    risk[
        "risk_level"
    ] = risk[
        "transferred_risk_score"
    ].apply(
        risk_level
    )

    risk[
        "risk_model_source"
    ] = "nexar_transfer_rf_final"

    risk[
        "risk_score_interpretation"
    ] = (
        "Nexar-trained transferred future-risk score"
    )

    # --------------------------------------------------------
    # Merge with ORIGINAL Phase-1 semantic representation
    # --------------------------------------------------------

    final = semantic.merge(
        risk,
        on=identity,
        how="left",
        validate="one_to_one",
    )

    print("\nMerge validation:")

    print(
        f"Original Phase-1 rows : "
        f"{len(semantic)}"
    )

    print(
        f"Final Phase-2 rows    : "
        f"{len(final)}"
    )

    matched = (
        final[
            "transferred_risk_score"
        ]
        .notna()
        .sum()
    )

    print(
        f"Objects receiving risk score: "
        f"{matched} / {len(final)}"
    )

    # --------------------------------------------------------
    # Risk statistics
    # --------------------------------------------------------

    print("\n" + "=" * 74)
    print("TRANSFERRED RISK RESULTS")
    print("=" * 74)

    scores = final[
        "transferred_risk_score"
    ]

    print(
        f"Mean risk score   : "
        f"{scores.mean():.4f}"
    )

    print(
        f"Median risk score : "
        f"{scores.median():.4f}"
    )

    print(
        f"Minimum risk score: "
        f"{scores.min():.4f}"
    )

    print(
        f"Maximum risk score: "
        f"{scores.max():.4f}"
    )

    print(
        f"Std risk score    : "
        f"{scores.std():.4f}"
    )

    positive_count = int(
        final[
            "predicted_future_risk"
        ].sum()
    )

    positive_fraction = (
        final[
            "predicted_future_risk"
        ].mean()
    )

    print(
        f"\nPredicted future-risk objects: "
        f"{positive_count} / {len(final)}"
    )

    print(
        f"Predicted positive fraction : "
        f"{positive_fraction:.4f}"
    )

    print("\nRisk-level distribution:")

    risk_counts = (
        final[
            "risk_level"
        ]
        .value_counts()
        .reindex(
            [
                "LOW",
                "MEDIUM",
                "HIGH",
                "CRITICAL",
                "UNKNOWN",
            ],
            fill_value=0,
        )
    )

    print(risk_counts)

    # --------------------------------------------------------
    # Per-frame summary
    # --------------------------------------------------------

    summary = (
        final
        .groupby(
            "frame_index",
            as_index=False
        )
        .agg(
            object_count=(
                "instance_token",
                "count"
            ),

            mean_risk_score=(
                "transferred_risk_score",
                "mean"
            ),

            max_risk_score=(
                "transferred_risk_score",
                "max"
            ),

            predicted_risk_objects=(
                "predicted_future_risk",
                "sum"
            ),
        )
    )

    summary[
        "predicted_risk_fraction"
    ] = (
        summary[
            "predicted_risk_objects"
        ]
        /
        summary[
            "object_count"
        ]
    )

    # --------------------------------------------------------
    # Show highest transferred-risk objects
    # --------------------------------------------------------

    display_columns = [
        column
        for column in [
            "frame_index",
            "instance_token",
            "class",
            "nearest_distance",
            "relative_speed",
            "closing_speed",
            "ttc_proxy",
            "transferred_risk_score",
            "predicted_future_risk",
            "risk_level",
        ]
        if column in final.columns
    ]

    print(
        "\nHighest transferred-risk "
        "Phase-1 observations:"
    )

    top = (
        final
        .sort_values(
            "transferred_risk_score",
            ascending=False
        )
        [display_columns]
        .head(15)
    )

    print(
        top.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    final.to_csv(
        FINAL_OUTPUT,
        index=False
    )

    summary.to_csv(
        RISK_SUMMARY_OUTPUT,
        index=False
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\n" + "=" * 74)
    print("STAGE 10C VALIDATION")
    print("=" * 74)

    checks = {
        "Frozen Nexar model loaded":
            True,

        "No model fitting in Stage 10C":
            True,

        "Phase-1 rows preserved":
            len(final)
            ==
            len(semantic),

        "All Phase-1 objects scored":
            matched
            ==
            len(semantic),

        "No semantic identity duplicates":
            semantic_duplicates
            == 0,

        "No transfer identity duplicates":
            transfer_duplicates
            == 0,

        "No NaNs after imputation":
            remaining_nan
            == 0,

        "Risk scores within [0,1]":
            (
                scores.between(
                    0,
                    1
                ).all()
            ),

        "Final output saved":
            FINAL_OUTPUT.exists(),
    }

    for name, ok in checks.items():

        print(
            f"{name:38s}: "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print()

    if all(
        checks.values()
    ):

        print(
            "STAGE 10C VALIDATION: PASS"
        )

    else:

        print(
            "STAGE 10C VALIDATION: "
            "CHECK REQUIRED"
        )

    print("\nOutputs:")

    print(
        f"Final Phase-2 output : "
        f"{FINAL_OUTPUT}"
    )

    print(
        f"Risk summary         : "
        f"{RISK_SUMMARY_OUTPUT}"
    )

    print(
        "\nSTAGE 10C COMPLETE"
    )


if __name__ == "__main__":
    main()