from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np


@dataclass
class BiomechanicalFeatures:
    """
    Delivery-level biomechanical features extracted from
    2D normalized pose data.

    IMPORTANT:
    These are 2D image-plane / normalized geometric features.
    They are not true 3D biomechanical measurements yet.
    """

    # ========================================================
    # DELIVERY INFORMATION
    # ========================================================

    peak_frame: int

    front_foot_candidate_frame: int

    bowling_arm: str

    front_leg: str

    # ========================================================
    # TEMPORAL FEATURES
    # ========================================================

    delivery_window_duration_seconds: float

    follow_through_duration_seconds: float

    # ========================================================
    # KINEMATIC FEATURES
    # ========================================================

    front_leg_alignment_angle_deg: float

    hip_orientation_deg: float

    shoulder_orientation_deg: float

    shoulder_hip_separation_deg: float

    trunk_flexion_deg: float

    wrist_forearm_orientation_deg: float

    elbow_angle_deg: float

    # ========================================================
    # SPATIAL FEATURES
    # ========================================================

    inter_ankle_separation_ratio: float

    # ========================================================
    # QUALITY
    # ========================================================

    mean_pose_confidence: float

    min_pose_confidence: float

    valid_feature_ratio: float

    # ========================================================
    # METADATA
    # ========================================================

    coordinate_space: str = (
        "2D normalized image coordinates"
    )

    feature_version: str = "phase_3_5"

    # ========================================================
    # SERIALIZATION
    # ========================================================

    def to_dict(self) -> Dict:

        return asdict(self)

    # ========================================================
    # VALIDITY
    # ========================================================

    def is_valid(self) -> bool:
        """
        Determine whether the feature vector is sufficiently
        complete for downstream processing.
        """

        return (
            self.valid_feature_ratio >= 0.70
            and self.mean_pose_confidence >= 0.50
        )

    # ========================================================
    # DISPLAY
    # ========================================================

    @staticmethod
    def display_value(
        value: float,
        decimals: int = 2,
    ) -> str:
        """
        Format numerical feature safely for UI display.
        """

        if not np.isfinite(value):

            return "N/A"

        return f"{value:.{decimals}f}"