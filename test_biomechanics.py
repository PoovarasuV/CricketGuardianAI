from pathlib import Path

import pandas as pd

from src.biomechanics.extractor import (
    BiomechanicalExtractor,
)


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = Path(
    "data/processed/delivery_001_segment.csv"
)

FPS = 30.0


# ============================================================
# LOAD DATA
# ============================================================

if not CSV_PATH.exists():

    raise FileNotFoundError(
        f"Pose dataset not found: {CSV_PATH}"
    )


dataframe = pd.read_csv(
    CSV_PATH
)


print("=" * 60)
print("CRICKETGUARDIAN AI")
print("BIOMECHANICAL FEATURE VALIDATION")
print("=" * 60)

print()

print(
    f"Dataset rows: {len(dataframe)}"
)

print(
    f"Dataset columns: {len(dataframe.columns)}"
)

print()


# ============================================================
# EXTRACT
# ============================================================

extractor = (
    BiomechanicalExtractor(
        confidence_threshold=0.50
    )
)


features = extractor.extract(
    dataframe,
    FPS,
)


# ============================================================
# OUTPUT
# ============================================================

print(
    "BIOMECHANICAL FEATURES"
)

print("-" * 60)

print(
    f"Peak frame: "
    f"{features.peak_frame}"
)

print(
    f"Front-foot candidate: "
    f"{features.front_foot_candidate_frame}"
)

print(
    f"Bowling arm: "
    f"{features.bowling_arm}"
)

print(
    f"Front leg: "
    f"{features.front_leg}"
)

print()

print(
    f"Delivery window: "
    f"{features.delivery_window_duration_seconds:.3f} s"
)

print(
    f"Follow-through: "
    f"{features.follow_through_duration_seconds:.3f} s"
)

print()

print(
    f"Front-leg alignment: "
    f"{features.front_leg_alignment_angle_deg:.2f}°"
)

print(
    f"Hip orientation: "
    f"{features.hip_orientation_deg:.2f}°"
)

print(
    f"Shoulder orientation: "
    f"{features.shoulder_orientation_deg:.2f}°"
)

print(
    f"Shoulder-hip separation: "
    f"{features.shoulder_hip_separation_deg:.2f}°"
)

print(
    f"Trunk flexion: "
    f"{features.trunk_flexion_deg:.2f}°"
)

print(
    f"Forearm orientation: "
    f"{features.wrist_forearm_orientation_deg:.2f}°"
)

print(
    f"Elbow angle: "
    f"{features.elbow_angle_deg:.2f}°"
)

print(
    f"Inter-ankle separation ratio: "
    f"{features.inter_ankle_separation_ratio:.3f}"
)

print()

print(
    f"Mean pose confidence: "
    f"{features.mean_pose_confidence:.3f}"
)

print(
    f"Minimum pose confidence: "
    f"{features.min_pose_confidence:.3f}"
)

print(
    f"Valid feature ratio: "
    f"{features.valid_feature_ratio:.3f}"
)

print()

print(
    f"Feature vector valid: "
    f"{features.is_valid()}"
)

print()

print("=" * 60)