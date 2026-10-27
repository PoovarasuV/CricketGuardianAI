from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .angles import (
    angular_difference,
    angle_from_vertical,
    joint_angle,
    midpoint,
    segment_orientation,
    vector_length,
)

from .features import BiomechanicalFeatures


Point = Tuple[float, float]


class BiomechanicalExtractor:
    """
    Extracts delivery-level biomechanical features from
    normalized 2D pose data.

    Pipeline:

        YOLO11 Pose
              ↓
        Normalized Pose
              ↓
        Delivery Segment
              ↓
        Geometric Features
              ↓
        Temporal Features
              ↓
        Biomechanical Feature Vector

    IMPORTANT:
    Current implementation uses 2D normalized pose.

    It does NOT claim true 3D biomechanics.
    """

    # ========================================================
    # REQUIRED JOINTS
    # ========================================================

    REQUIRED_JOINTS = [

        "left_shoulder",
        "right_shoulder",

        "left_elbow",
        "right_elbow",

        "left_wrist",
        "right_wrist",

        "left_hip",
        "right_hip",

        "left_knee",
        "right_knee",

        "left_ankle",
        "right_ankle",
    ]

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        confidence_threshold: float = 0.50,
    ):

        self.confidence_threshold = (
            confidence_threshold
        )

    # ========================================================
    # COLUMN HELPERS
    # ========================================================

    @staticmethod
    def _coordinate_columns(
        joint: str,
    ) -> Tuple[str, str]:

        return (
            f"{joint}_x",
            f"{joint}_y",
        )

    @staticmethod
    def _confidence_column(
        joint: str,
    ) -> str:

        return f"{joint}_confidence"

    # ========================================================
    # POINT EXTRACTION
    # ========================================================

    def _get_point(
        self,
        row: pd.Series,
        joint: str,
    ) -> Optional[Point]:

        x_col, y_col = (
            self._coordinate_columns(
                joint
            )
        )

        if (
            x_col not in row.index
            or y_col not in row.index
        ):

            return None

        x = row[x_col]
        y = row[y_col]

        if (
            pd.isna(x)
            or pd.isna(y)
        ):

            return None

        confidence_col = (
            self._confidence_column(
                joint
            )
        )

        if confidence_col in row.index:

            confidence = row[
                confidence_col
            ]

            if (
                pd.isna(confidence)
                or float(confidence)
                < self.confidence_threshold
            ):

                return None

        return (
            float(x),
            float(y),
        )

    # ========================================================
    # ROW CONFIDENCE
    # ========================================================

    def _row_confidence(
        self,
        row: pd.Series,
    ) -> float:

        values: List[float] = []

        for joint in self.REQUIRED_JOINTS:

            column = (
                self._confidence_column(
                    joint
                )
            )

            if column not in row.index:

                continue

            value = row[column]

            if pd.notna(value):

                value = float(value)

                if np.isfinite(value):

                    values.append(value)

        if not values:

            return 0.0

        return float(
            np.mean(values)
        )

    # ========================================================
    # FRAME COLUMN
    # ========================================================

    @staticmethod
    def _get_frame_column(
        dataframe: pd.DataFrame,
    ) -> Optional[str]:

        candidates = [
            "frame",
            "frame_index",
            "frame_id",
        ]

        for column in candidates:

            if column in dataframe.columns:

                return column

        return None

    # ========================================================
    # PEAK FRAME
    # ========================================================

    def _get_peak_frame(
        self,
        dataframe: pd.DataFrame,
    ) -> int:

        if (
            "delivery_peak_frame"
            in dataframe.columns
        ):

            values = (
                dataframe[
                    "delivery_peak_frame"
                ]
                .dropna()
            )

            if len(values):

                return int(
                    values.iloc[0]
                )

        frame_column = (
            self._get_frame_column(
                dataframe
            )
        )

        if frame_column:

            return int(
                dataframe[
                    frame_column
                ].iloc[
                    len(dataframe) // 2
                ]
            )

        return int(
            len(dataframe) // 2
        )

    # ========================================================
    # BOWLING ARM
    # ========================================================

    def _infer_bowling_arm(
        self,
        dataframe: pd.DataFrame,
        peak_index: int,
    ) -> Tuple[str, float]:

        """
        Infer bowling arm using wrist movement around
        the delivery peak.

        This is an MVP heuristic.

        The returned confidence is a relative movement
        dominance score, NOT a calibrated probability.
        """

        window = max(
            3,
            min(
                15,
                len(dataframe) // 8,
            ),
        )

        start = max(
            0,
            peak_index - window,
        )

        end = min(
            len(dataframe),
            peak_index + window + 1,
        )

        scores = {}

        for side in [
            "left",
            "right",
        ]:

            x_col = (
                f"{side}_wrist_x"
            )

            y_col = (
                f"{side}_wrist_y"
            )

            if (
                x_col not in dataframe.columns
                or y_col not in dataframe.columns
            ):

                scores[side] = 0.0

                continue

            x = (
                dataframe[
                    x_col
                ]
                .iloc[
                    start:end
                ]
                .to_numpy(
                    dtype=float
                )
            )

            y = (
                dataframe[
                    y_col
                ]
                .iloc[
                    start:end
                ]
                .to_numpy(
                    dtype=float
                )
            )

            if len(x) < 2:

                scores[side] = 0.0

                continue

            dx = np.diff(x)
            dy = np.diff(y)

            speed = np.sqrt(
                dx ** 2
                + dy ** 2
            )

            speed = speed[
                np.isfinite(speed)
            ]

            scores[side] = (
                float(
                    np.sum(speed)
                )
                if len(speed)
                else 0.0
            )

        left_score = scores["left"]
        right_score = scores["right"]

        total = (
            left_score
            + right_score
        )

        if total <= 1e-8:

            return (
                "unknown",
                0.0,
            )

        if left_score > right_score:

            confidence = (
                left_score
                / total
            )

            return (
                "left",
                float(confidence),
            )

        confidence = (
            right_score
            / total
        )

        return (
            "right",
            float(confidence),
        )

    # ========================================================
    # FRONT LEG
    # ========================================================

    @staticmethod
    def _front_leg_from_arm(
        bowling_arm: str,
    ) -> str:

        if bowling_arm == "left":

            return "right"

        if bowling_arm == "right":

            return "left"

        return "unknown"

    # ========================================================
    # FRONT-FOOT CONTACT CANDIDATE
    # ========================================================

    def _estimate_front_foot_frame(
        self,
        dataframe: pd.DataFrame,
        front_leg: str,
        peak_index: int,
    ) -> int:

        """
        Estimate a front-foot contact CANDIDATE.

        This is deliberately NOT called ground-contact detection.

        The current MVP searches around the delivery peak and
        identifies the frame where the front ankle is at its
        greatest downward displacement relative to the hip centre.

        Because image coordinates are used, this remains a
        contact proxy.
        """

        if front_leg == "unknown":

            return peak_index

        ankle_y = (
            f"{front_leg}_ankle_y"
        )

        hip_y_left = "left_hip_y"
        hip_y_right = "right_hip_y"

        required = [
            ankle_y,
            hip_y_left,
            hip_y_right,
        ]

        if not all(
            column in dataframe.columns
            for column in required
        ):

            return peak_index

        # Approximately ±0.5 second around peak
        radius = 15

        start = max(
            0,
            peak_index - radius,
        )

        end = min(
            len(dataframe),
            peak_index + radius + 1,
        )

        window = dataframe.iloc[
            start:end
        ].copy()

        hip_center_y = (
            window[
                hip_y_left
            ]
            + window[
                hip_y_right
            ]
        ) / 2.0

        foot_drop = (
            window[
                ankle_y
            ]
            - hip_center_y
        )

        foot_drop = (
            foot_drop
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna()
        )

        if foot_drop.empty:

            return peak_index

        local_index = int(
            foot_drop.idxmax()
        )

        try:

            return int(
                dataframe.index.get_loc(
                    local_index
                )
            )

        except (
            KeyError,
            TypeError,
        ):

            return peak_index

    # ========================================================
    # FRAME FEATURES
    # ========================================================

    def _extract_frame_features(
        self,
        row: pd.Series,
        bowling_arm: str,
        front_leg: str,
    ) -> Dict[str, float]:

        features: Dict[str, float] = {}

        # ====================================================
        # REQUIRED POINTS
        # ====================================================

        left_shoulder = self._get_point(
            row,
            "left_shoulder",
        )

        right_shoulder = self._get_point(
            row,
            "right_shoulder",
        )

        left_hip = self._get_point(
            row,
            "left_hip",
        )

        right_hip = self._get_point(
            row,
            "right_hip",
        )

        # ====================================================
        # SHOULDER ORIENTATION
        # ====================================================

        if (
            left_shoulder
            and right_shoulder
        ):

            shoulder_orientation = (
                segment_orientation(
                    left_shoulder,
                    right_shoulder,
                )
            )

        else:

            shoulder_orientation = np.nan

        features[
            "shoulder_orientation_deg"
        ] = shoulder_orientation

        # ====================================================
        # HIP ORIENTATION
        # ====================================================

        if (
            left_hip
            and right_hip
        ):

            hip_orientation = (
                segment_orientation(
                    left_hip,
                    right_hip,
                )
            )

        else:

            hip_orientation = np.nan

        features[
            "hip_orientation_deg"
        ] = hip_orientation

        # ====================================================
        # SHOULDER-HIP SEPARATION
        # ====================================================

        features[
            "shoulder_hip_separation_deg"
        ] = angular_difference(
            shoulder_orientation,
            hip_orientation,
        )

        # ====================================================
        # TRUNK FLEXION
        # ====================================================

        if (
            left_shoulder
            and right_shoulder
            and left_hip
            and right_hip
        ):

            shoulder_center = midpoint(
                left_shoulder,
                right_shoulder,
            )

            hip_center = midpoint(
                left_hip,
                right_hip,
            )

            features[
                "trunk_flexion_deg"
            ] = angle_from_vertical(
                hip_center,
                shoulder_center,
            )

        else:

            features[
                "trunk_flexion_deg"
            ] = np.nan

        # ====================================================
        # FRONT-LEG ALIGNMENT
        # ====================================================

        if front_leg != "unknown":

            knee = self._get_point(
                row,
                f"{front_leg}_knee",
            )

            ankle = self._get_point(
                row,
                f"{front_leg}_ankle",
            )

            if knee and ankle:

                features[
                    "front_leg_alignment_angle_deg"
                ] = angle_from_vertical(
                    knee,
                    ankle,
                )

            else:

                features[
                    "front_leg_alignment_angle_deg"
                ] = np.nan

        else:

            features[
                "front_leg_alignment_angle_deg"
            ] = np.nan

        # ====================================================
        # BOWLING ARM
        # ====================================================

        if bowling_arm != "unknown":

            shoulder = self._get_point(
                row,
                f"{bowling_arm}_shoulder",
            )

            elbow = self._get_point(
                row,
                f"{bowling_arm}_elbow",
            )

            wrist = self._get_point(
                row,
                f"{bowling_arm}_wrist",
            )

            # ------------------------------------------------
            # Elbow angle
            # ------------------------------------------------

            features[
                "elbow_angle_deg"
            ] = joint_angle(
                shoulder,
                elbow,
                wrist,
            )

            # ------------------------------------------------
            # Forearm orientation
            # ------------------------------------------------

            if elbow and wrist:

                features[
                    "wrist_forearm_orientation_deg"
                ] = angle_from_vertical(
                    elbow,
                    wrist,
                )

            else:

                features[
                    "wrist_forearm_orientation_deg"
                ] = np.nan

        else:

            features[
                "elbow_angle_deg"
            ] = np.nan

            features[
                "wrist_forearm_orientation_deg"
            ] = np.nan

        return features

    # ========================================================
    # INTER-ANKLE SEPARATION RATIO
    # ========================================================

    def _calculate_inter_ankle_ratio(
        self,
        row: pd.Series,
    ) -> float:

        """
        Calculate normalized separation between ankles.

        IMPORTANT:

        This is NOT true delivery stride length.

        It is:

            distance(left ankle, right ankle)
            --------------------------------
                   torso-length proxy

        This is useful as a normalized stance/separation
        feature for the MVP.
        """

        left_ankle = self._get_point(
            row,
            "left_ankle",
        )

        right_ankle = self._get_point(
            row,
            "right_ankle",
        )

        left_shoulder = self._get_point(
            row,
            "left_shoulder",
        )

        right_shoulder = self._get_point(
            row,
            "right_shoulder",
        )

        left_hip = self._get_point(
            row,
            "left_hip",
        )

        right_hip = self._get_point(
            row,
            "right_hip",
        )

        if not (
            left_ankle
            and right_ankle
            and left_shoulder
            and right_shoulder
            and left_hip
            and right_hip
        ):

            return np.nan

        ankle_distance = (
            vector_length(
                left_ankle,
                right_ankle,
            )
        )

        shoulder_center = midpoint(
            left_shoulder,
            right_shoulder,
        )

        hip_center = midpoint(
            left_hip,
            right_hip,
        )

        torso_length = (
            vector_length(
                hip_center,
                shoulder_center,
            )
        )

        if (
            not np.isfinite(
                ankle_distance
            )
            or not np.isfinite(
                torso_length
            )
            or torso_length <= 1e-8
        ):

            return np.nan

        return float(
            ankle_distance
            / torso_length
        )

    # ========================================================
    # DELIVERY WINDOW
    # ========================================================

    @staticmethod
    def _get_metadata_frame(
        dataframe: pd.DataFrame,
        column: str,
    ) -> Optional[int]:

        if column not in dataframe.columns:

            return None

        values = (
            dataframe[column]
            .dropna()
        )

        if values.empty:

            return None

        return int(
            values.iloc[0]
        )

    # ========================================================
    # MAIN EXTRACTION
    # ========================================================

    def extract(
        self,
        dataframe: pd.DataFrame,
        fps: float,
    ) -> BiomechanicalFeatures:

        if dataframe.empty:

            raise ValueError(
                "Cannot extract biomechanics from "
                "an empty dataframe."
            )

        if fps <= 0:

            raise ValueError(
                "FPS must be greater than zero."
            )

        # ====================================================
        # PEAK FRAME
        # ====================================================

        peak_frame = (
            self._get_peak_frame(
                dataframe
            )
        )

        # ====================================================
        # FIND PEAK POSITION
        # ====================================================

        frame_column = (
            self._get_frame_column(
                dataframe
            )
        )

        if frame_column:

            frame_values = (
                dataframe[
                    frame_column
                ]
                .to_numpy()
            )

            peak_position = int(
                np.argmin(
                    np.abs(
                        frame_values
                        - peak_frame
                    )
                )
            )

        else:

            peak_position = (
                len(dataframe) // 2
            )

        # ====================================================
        # BOWLING ARM
        # ====================================================

        bowling_arm, arm_confidence = (
            self._infer_bowling_arm(
                dataframe,
                peak_position,
            )
        )

        front_leg = (
            self._front_leg_from_arm(
                bowling_arm
            )
        )

        # ====================================================
        # FRONT-FOOT CANDIDATE
        # ====================================================

        front_foot_position = (
            self._estimate_front_foot_frame(
                dataframe,
                front_leg,
                peak_position,
            )
        )

        if frame_column:

            front_foot_candidate_frame = int(
                dataframe[
                    frame_column
                ].iloc[
                    front_foot_position
                ]
            )

            peak_frame = int(
                dataframe[
                    frame_column
                ].iloc[
                    peak_position
                ]
            )

        else:

            front_foot_candidate_frame = (
                front_foot_position
            )

            peak_frame = (
                peak_position
            )

        # ====================================================
        # PEAK FRAME FEATURES
        # ====================================================

        peak_row = dataframe.iloc[
            peak_position
        ]

        peak_features = (
            self._extract_frame_features(
                peak_row,
                bowling_arm,
                front_leg,
            )
        )

        # ====================================================
        # INTER-ANKLE SEPARATION
        # ====================================================

        inter_ankle_ratio = (
            self._calculate_inter_ankle_ratio(
                peak_row
            )
        )

        # ====================================================
        # DELIVERY START
        # ====================================================

        delivery_start = (
            self._get_metadata_frame(
                dataframe,
                "delivery_start_frame",
            )
        )

        # ====================================================
        # DELIVERY END
        # ====================================================

        delivery_end = (
            self._get_metadata_frame(
                dataframe,
                "delivery_end_frame",
            )
        )

        # ====================================================
        # DELIVERY WINDOW DURATION
        # ====================================================

        if (
            delivery_start is not None
            and delivery_end is not None
        ):

            delivery_window_duration = (
                max(
                    0,
                    delivery_end
                    - delivery_start,
                )
                / fps
            )

        else:

            delivery_window_duration = np.nan

        # ====================================================
        # FOLLOW-THROUGH DURATION
        # ====================================================

        if delivery_end is not None:

            follow_through_duration = (
                max(
                    0,
                    delivery_end
                    - peak_frame,
                )
                / fps
            )

        else:

            follow_through_duration = np.nan

        # ====================================================
        # POSE CONFIDENCE
        # ====================================================

        confidence_values = []

        for _, row in dataframe.iterrows():

            confidence_values.append(
                self._row_confidence(
                    row
                )
            )

        confidence_values = np.asarray(
            confidence_values,
            dtype=float,
        )

        valid_confidences = (
            confidence_values[
                np.isfinite(
                    confidence_values
                )
            ]
        )

        if len(valid_confidences):

            mean_confidence = float(
                np.mean(
                    valid_confidences
                )
            )

            min_confidence = float(
                np.min(
                    valid_confidences
                )
            )

        else:

            mean_confidence = 0.0
            min_confidence = 0.0

        # ====================================================
        # FEATURE VALIDITY
        # ====================================================

        feature_values = [

            peak_features.get(
                "front_leg_alignment_angle_deg",
                np.nan,
            ),

            peak_features.get(
                "hip_orientation_deg",
                np.nan,
            ),

            peak_features.get(
                "shoulder_orientation_deg",
                np.nan,
            ),

            peak_features.get(
                "shoulder_hip_separation_deg",
                np.nan,
            ),

            peak_features.get(
                "trunk_flexion_deg",
                np.nan,
            ),

            peak_features.get(
                "wrist_forearm_orientation_deg",
                np.nan,
            ),

            peak_features.get(
                "elbow_angle_deg",
                np.nan,
            ),

            inter_ankle_ratio,

            delivery_window_duration,

            follow_through_duration,
        ]

        feature_values = np.asarray(
            feature_values,
            dtype=float,
        )

        valid_feature_ratio = float(
            np.mean(
                np.isfinite(
                    feature_values
                )
            )
        )

        # ====================================================
        # RETURN
        # ====================================================

        return BiomechanicalFeatures(

            peak_frame=peak_frame,

            front_foot_candidate_frame=(
                front_foot_candidate_frame
            ),

            bowling_arm=bowling_arm,

            front_leg=front_leg,

            delivery_window_duration_seconds=(
                delivery_window_duration
            ),

            follow_through_duration_seconds=(
                follow_through_duration
            ),

            front_leg_alignment_angle_deg=(
                peak_features[
                    "front_leg_alignment_angle_deg"
                ]
            ),

            hip_orientation_deg=(
                peak_features[
                    "hip_orientation_deg"
                ]
            ),

            shoulder_orientation_deg=(
                peak_features[
                    "shoulder_orientation_deg"
                ]
            ),

            shoulder_hip_separation_deg=(
                peak_features[
                    "shoulder_hip_separation_deg"
                ]
            ),

            trunk_flexion_deg=(
                peak_features[
                    "trunk_flexion_deg"
                ]
            ),

            wrist_forearm_orientation_deg=(
                peak_features[
                    "wrist_forearm_orientation_deg"
                ]
            ),

            elbow_angle_deg=(
                peak_features[
                    "elbow_angle_deg"
                ]
            ),

            inter_ankle_separation_ratio=(
                inter_ankle_ratio
            ),

            mean_pose_confidence=(
                mean_confidence
            ),

            min_pose_confidence=(
                min_confidence
            ),

            valid_feature_ratio=(
                valid_feature_ratio
            ),
        )