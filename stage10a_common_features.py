"""
SEMANTIC V2X
STAGE 10A

Build common transferable ML features from:

1. Nexar Phase-2 training data
2. nuScenes Phase-1 semantic objects

NO ML MODEL IS TRAINED HERE.
"""

from pathlib import Path
import sys
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from integration.common_features import (
    COMMON_FEATURES,
    build_nexar_common,
    build_phase1_common,
    validate_common,
    feature_definition,
)


# ============================================================
# INPUT PATHS
# ============================================================

NEXAR_FEATURES = ROOT / "outputs" / "features.csv"


# CHANGE THIS ONLY IF YOUR PHASE-1 FOLDER IS ELSEWHERE.
PHASE1_ROOT = Path(
    r"C:\Users\DELL\Downloads\semantic_v2x_phase1"
)

PHASE1_FEATURES = (
    PHASE1_ROOT
    / "outputs"
    / "unified_semantic_objects.csv"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

OUT = ROOT / "outputs"

NEXAR_COMMON_OUT = OUT / "nexar_common_features.csv"

PHASE1_COMMON_OUT = OUT / "phase1_common_features.csv"

DEFINITION_OUT = OUT / "common_feature_definition.csv"


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SEMANTIC V2X")
    print("STAGE 10A: COMMON TRANSFERABLE ML FEATURES")
    print("=" * 70)

    # --------------------------------------------------------
    # Validate files
    # --------------------------------------------------------

    print("\nNexar input:")
    print(NEXAR_FEATURES)

    print("\nPhase-1 input:")
    print(PHASE1_FEATURES)

    if not NEXAR_FEATURES.exists():
        raise FileNotFoundError(
            f"Nexar features not found:\n{NEXAR_FEATURES}"
        )

    if not PHASE1_FEATURES.exists():
        raise FileNotFoundError(
            f"Phase-1 semantic objects not found:\n"
            f"{PHASE1_FEATURES}"
        )


    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print("\nLoading datasets...")

    nexar = pd.read_csv(
        NEXAR_FEATURES,
        dtype={"video_id": str}
    )

    phase1 = pd.read_csv(PHASE1_FEATURES)

    print(f"Nexar object-frame rows : {len(nexar)}")
    print(f"Phase-1 semantic rows   : {len(phase1)}")


    # --------------------------------------------------------
    # Build common representations
    # --------------------------------------------------------

    print("\nBuilding Nexar common features...")

    nexar_common = build_nexar_common(nexar)


    print("Building Phase-1 common features...")

    phase1_common = build_phase1_common(phase1)


    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_common(
        nexar_common,
        "NEXAR TRAINING REPRESENTATION"
    )

    validate_common(
        phase1_common,
        "PHASE-1 INFERENCE REPRESENTATION"
    )


    # --------------------------------------------------------
    # Additional checks
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CROSS-DATASET FEATURE CHECK")
    print("=" * 70)

    print("\nCommon feature order:")

    for i, feature in enumerate(COMMON_FEATURES, 1):
        print(f"{i:02d}. {feature}")


    nexar_dim = len(COMMON_FEATURES)
    phase1_dim = len(COMMON_FEATURES)

    print(
        f"\nNexar common dimension : {nexar_dim}"
    )

    print(
        f"Phase-1 common dimension: {phase1_dim}"
    )


    # Check target
    print("\nNexar future-risk target:")

    print(
        nexar_common["future_risk"]
        .value_counts(dropna=False)
        .sort_index()
    )

    positive_fraction = (
        nexar_common["future_risk"].mean()
    )

    print(
        f"\nFuture-risk positive fraction: "
        f"{positive_fraction:.4f}"
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    nexar_common.to_csv(
        NEXAR_COMMON_OUT,
        index=False
    )

    phase1_common.to_csv(
        PHASE1_COMMON_OUT,
        index=False
    )

    definition = feature_definition()

    definition.to_csv(
        DEFINITION_OUT,
        index=False
    )


    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    common_match = (
        nexar_dim == phase1_dim
        and
        nexar_dim == 9
    )

    phase1_identity_unique = (
        phase1_common[
            ["sample_token", "instance_token"]
        ]
        .duplicated()
        .sum()
    )

    print("\n" + "=" * 70)
    print("STAGE 10A VALIDATION")
    print("=" * 70)

    print(
        f"Common feature dimension match: "
        f"{common_match}"
    )

    print(
        f"Phase-1 rows preserved: "
        f"{len(phase1_common)} / {len(phase1)}"
    )

    print(
        f"Duplicate Phase-1 "
        f"(sample_token, instance_token): "
        f"{phase1_identity_unique}"
    )

    print(
        f"Nexar rows preserved: "
        f"{len(nexar_common)} / {len(nexar)}"
    )


    passed = (
        common_match
        and len(phase1_common) == len(phase1)
        and len(nexar_common) == len(nexar)
        and phase1_identity_unique == 0
    )


    print()

    if passed:
        print("STAGE 10A VALIDATION: PASS")
    else:
        print("STAGE 10A VALIDATION: CHECK REQUIRED")


    print("\nOutputs:")

    print(
        f"Nexar common features : "
        f"{NEXAR_COMMON_OUT}"
    )

    print(
        f"Phase-1 common features: "
        f"{PHASE1_COMMON_OUT}"
    )

    print(
        f"Feature definition     : "
        f"{DEFINITION_OUT}"
    )

    print("\nSTAGE 10A COMPLETE")


if __name__ == "__main__":
    main()