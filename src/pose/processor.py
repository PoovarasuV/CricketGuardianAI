from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from scipy.signal import savgol_filter

from src.pose.estimator import PoseEstimator
from src.pose.keypoints import KEYPOINT_NAMES


class BowlingPoseProcessor:
    """
    Main bowling-pose processing pipeline.

    Pipeline:

        Video
          ↓
        YOLO11x-Pose
          ↓
        ByteTrack
          ↓
        Bowler Selection
          ↓
        Raw Pixel Keypoints
          ↓
        Normalized Keypoints
          ↓
        Normalized Trajectory Smoothing
          ↓
        Pose Dataset

    IMPORTANT
    ---------
    Two coordinate spaces are intentionally preserved.

    1. RAW PIXEL COORDINATES
       <joint>_raw_x
       <joint>_raw_y

       These represent the actual YOLO keypoint location
       in the original video frame.

       Used for:
           - Skeleton visualization
           - Visual pose verification

    2. NORMALIZED COORDINATES
       <joint>_x
       <joint>_y

       These are:
           - translated relative to hip center
           - scaled using shoulder width

       Used for:
           - Biomechanical calculations
           - Temporal analysis
           - Personalized stability analysis

    Raw coordinates are NEVER smoothed.
    Normalized coordinates are smoothed.
    """

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        confidence_threshold=0.40,
    ):
        """
        Initialize the pose processor.

        Parameters
        ----------
        confidence_threshold:
            Minimum person detection confidence passed
            to YOLO11x-Pose.
        """

        self.confidence_threshold = (
            confidence_threshold
        )

        self.estimator = PoseEstimator(
            confidence=confidence_threshold
        )

        self.selected_track_id = None

    # ========================================================
    # BOWLER SELECTION
    # ========================================================

    def select_bowler(
        self,
        people,
    ):
        """
        Automatically select the main bowler.

        Strategy
        --------
        1. Continue using the previously selected track.
        2. If unavailable, select the largest reliable person.

        This prevents the system from jumping between people
        when ByteTrack provides a stable track ID.
        """

        if not people:

            return None

        # ----------------------------------------------------
        # Continue previously selected track
        # ----------------------------------------------------

        if (
            self.selected_track_id
            is not None
        ):

            for person in people:

                if (
                    person["track_id"]
                    == self.selected_track_id
                ):

                    return person

        # ----------------------------------------------------
        # Select largest reliable person
        # ----------------------------------------------------

        valid_people = []

        for person in people:

            bbox = person.get(
                "bbox"
            )

            if bbox is None:

                continue

            x1, y1, x2, y2 = bbox

            width = max(
                0.0,
                x2 - x1,
            )

            height = max(
                0.0,
                y2 - y1,
            )

            area = (
                width * height
            )

            confidence = float(
                person.get(
                    "confidence",
                    0.0,
                )
            )

            if (
                confidence
                >= self.confidence_threshold
            ):

                valid_people.append(
                    (
                        area,
                        person,
                    )
                )

        if not valid_people:

            return None

        # Largest person first
        valid_people.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        selected = (
            valid_people[0][1]
        )

        self.selected_track_id = (
            selected.get(
                "track_id"
            )
        )

        return selected

    # ========================================================
    # NORMALIZATION
    # ========================================================

    def normalize_keypoints(
        self,
        keypoints,
    ):
        """
        Normalize pose coordinates.

        Translation
        -----------
        Hip center becomes the origin.

        Scale
        -----
        Shoulder width is used as body scale.

        Input
        -----
        keypoints:
            shape (17, 3)

        Format:
            x
            y
            confidence

        Output
        ------
        normalized:
            shape (17, 3)

        Format:
            normalized_x
            normalized_y
            confidence

        IMPORTANT
        ---------
        This function does NOT modify the original
        keypoints array.
        """

        points = np.asarray(
            keypoints,
            dtype=float,
        ).copy()

        # ----------------------------------------------------
        # Validate shape
        # ----------------------------------------------------

        if points.ndim != 2:

            raise ValueError(
                "Keypoints must be a 2D array."
            )

        if points.shape[1] < 3:

            raise ValueError(
                "Keypoints must contain x, y and confidence."
            )

        if points.shape[0] < 13:

            raise ValueError(
                "At least 13 keypoints are required "
                "for hip/shoulder normalization."
            )

        # ----------------------------------------------------
        # Extract coordinates
        # ----------------------------------------------------

        x = points[:, 0]

        y = points[:, 1]

        confidence = points[:, 2]

        # ====================================================
        # HIP CENTER
        # ====================================================

        left_hip = points[
            11,
            :2,
        ]

        right_hip = points[
            12,
            :2,
        ]

        left_hip_valid = (
            confidence[11] > 0.20
            and np.all(
                np.isfinite(
                    left_hip
                )
            )
        )

        right_hip_valid = (
            confidence[12] > 0.20
            and np.all(
                np.isfinite(
                    right_hip
                )
            )
        )

        if (
            left_hip_valid
            and right_hip_valid
        ):

            hip_center = (
                left_hip
                + right_hip
            ) / 2.0

        else:

            # ------------------------------------------------
            # Fallback to shoulder center
            # ------------------------------------------------

            left_shoulder = points[
                5,
                :2,
            ]

            right_shoulder = points[
                6,
                :2,
            ]

            left_shoulder_valid = (
                confidence[5] > 0.20
                and np.all(
                    np.isfinite(
                        left_shoulder
                    )
                )
            )

            right_shoulder_valid = (
                confidence[6] > 0.20
                and np.all(
                    np.isfinite(
                        right_shoulder
                    )
                )
            )

            if (
                left_shoulder_valid
                and right_shoulder_valid
            ):

                hip_center = (
                    left_shoulder
                    + right_shoulder
                ) / 2.0

            else:

                # ------------------------------------------------
                # Last-resort fallback
                # ------------------------------------------------

                finite_points = points[
                    np.isfinite(
                        points[:, 0]
                    )
                    & np.isfinite(
                        points[:, 1]
                    )
                ]

                if len(
                    finite_points
                ) == 0:

                    hip_center = np.array(
                        [
                            0.0,
                            0.0,
                        ],
                        dtype=float,
                    )

                else:

                    hip_center = np.nanmean(
                        finite_points[
                            :,
                            :2,
                        ],
                        axis=0,
                    )

        # ====================================================
        # BODY SCALE
        # ====================================================

        left_shoulder = points[
            5,
            :2,
        ]

        right_shoulder = points[
            6,
            :2,
        ]

        shoulder_valid = (
            confidence[5] > 0.20
            and confidence[6] > 0.20
            and np.all(
                np.isfinite(
                    left_shoulder
                )
            )
            and np.all(
                np.isfinite(
                    right_shoulder
                )
            )
        )

        if shoulder_valid:

            shoulder_width = (
                np.linalg.norm(
                    left_shoulder
                    - right_shoulder
                )
            )

        else:

            shoulder_width = 0.0

        # ----------------------------------------------------
        # Shoulder width fallback
        # ----------------------------------------------------

        if (
            not np.isfinite(
                shoulder_width
            )
            or shoulder_width < 1.0
        ):

            if (
                np.all(
                    np.isfinite(
                        left_shoulder
                    )
                )
                and np.all(
                    np.isfinite(
                        right_shoulder
                    )
                )
            ):

                shoulder_center = (
                    left_shoulder
                    + right_shoulder
                ) / 2.0

                scale = np.linalg.norm(
                    shoulder_center
                    - hip_center
                )

            else:

                scale = 1.0

        else:

            scale = (
                shoulder_width
            )

        # ----------------------------------------------------
        # Protect against invalid scale
        # ----------------------------------------------------

        if (
            not np.isfinite(scale)
            or scale < 1.0
        ):

            scale = 1.0

        # ====================================================
        # NORMALIZE
        # ====================================================

        normalized_x = (
            x - hip_center[0]
        ) / scale

        normalized_y = (
            y - hip_center[1]
        ) / scale

        normalized = np.column_stack(
            [
                normalized_x,
                normalized_y,
                confidence,
            ]
        )

        return normalized

    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    def process_video(
        self,
        video_path,
    ):
        """
        Process the complete bowling video.

        Returns
        -------
        dataframe:
            Frame-level pose dataset containing:

            - original frame number
            - timestamp
            - track ID
            - raw pixel coordinates
            - normalized coordinates
            - confidence

        fps:
            Video FPS.

        frame_count:
            Total number of frames in original video.
        """

        capture = cv2.VideoCapture(
            str(video_path)
        )

        if not capture.isOpened():

            raise RuntimeError(
                "Unable to open video."
            )

        # ====================================================
        # VIDEO INFORMATION
        # ====================================================

        fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        if (
            not np.isfinite(fps)
            or fps <= 0
        ):

            fps = 30.0

        frame_count = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        # ====================================================
        # RESET TRACK
        # ====================================================

        self.selected_track_id = None

        records = []

        frame_index = 0

        # ====================================================
        # FRAME LOOP
        # ====================================================

        while True:

            success, frame = (
                capture.read()
            )

            if not success:

                break

            # =================================================
            # POSE + TRACKING
            # =================================================

            try:

                result = (
                    self.estimator.process_frame(
                        frame
                    )
                )

                people = (
                    self.estimator.extract_people(
                        result
                    )
                )

            except Exception as error:

                capture.release()

                raise RuntimeError(
                    f"Pose estimation failed "
                    f"at frame {frame_index}: "
                    f"{error}"
                ) from error

            # =================================================
            # SELECT BOWLER
            # =================================================

            bowler = (
                self.select_bowler(
                    people
                )
            )

            if bowler is None:

                frame_index += 1

                continue

            # =================================================
            # RAW YOLO KEYPOINTS
            # =================================================

            raw_keypoints = np.asarray(
                bowler[
                    "keypoints"
                ],
                dtype=float,
            )

            # -------------------------------------------------
            # Validate keypoint shape
            # -------------------------------------------------

            if (
                raw_keypoints.ndim != 2
                or raw_keypoints.shape[1] < 3
            ):

                frame_index += 1

                continue

            if (
                raw_keypoints.shape[0]
                < len(KEYPOINT_NAMES)
            ):

                frame_index += 1

                continue

            # =================================================
            # NORMALIZATION
            # =================================================

            normalized = (
                self.normalize_keypoints(
                    raw_keypoints
                )
            )

            # =================================================
            # FRAME RECORD
            # =================================================

            track_id = bowler.get(
                "track_id"
            )

            record = {
                "frame": int(
                    frame_index
                ),

                "time": float(
                    frame_index / fps
                ),

                "track_id": (
                    int(track_id)
                    if track_id is not None
                    else None
                ),
            }

            # =================================================
            # SAVE BOTH COORDINATE SPACES
            # =================================================

            for i, name in enumerate(
                KEYPOINT_NAMES
            ):

                # =============================================
                # RAW PIXEL COORDINATES
                #
                # IMPORTANT:
                # These are the actual YOLO coordinates
                # in the original video frame.
                #
                # DO NOT SMOOTH THESE.
                # =============================================

                record[
                    f"{name}_raw_x"
                ] = float(
                    raw_keypoints[
                        i,
                        0,
                    ]
                )

                record[
                    f"{name}_raw_y"
                ] = float(
                    raw_keypoints[
                        i,
                        1,
                    ]
                )

                # =============================================
                # NORMALIZED COORDINATES
                #
                # Used for biomechanics.
                # =============================================

                record[
                    f"{name}_x"
                ] = float(
                    normalized[
                        i,
                        0,
                    ]
                )

                record[
                    f"{name}_y"
                ] = float(
                    normalized[
                        i,
                        1,
                    ]
                )

                # =============================================
                # CONFIDENCE
                # =============================================

                record[
                    f"{name}_confidence"
                ] = float(
                    normalized[
                        i,
                        2,
                    ]
                )

            records.append(
                record
            )

            frame_index += 1

        # ====================================================
        # RELEASE VIDEO
        # ====================================================

        capture.release()

        # ====================================================
        # VALIDATION
        # ====================================================

        if not records:

            raise RuntimeError(
                "No bowler pose could be detected "
                "in the video."
            )

        dataframe = pd.DataFrame(
            records
        )

        # ====================================================
        # SMOOTH NORMALIZED COORDINATES ONLY
        # ====================================================

        dataframe = (
            self.smooth_dataframe(
                dataframe
            )
        )

        return (
            dataframe,
            fps,
            frame_count,
        )

    # ========================================================
    # SMOOTHING
    # ========================================================

    def smooth_dataframe(
        self,
        dataframe,
    ):
        """
        Apply Savitzky-Golay smoothing only to normalized
        x/y trajectories.

        RAW coordinates are intentionally untouched.

        This is critical because the raw coordinates are
        required for visually verifying whether YOLO's
        keypoints are actually positioned on the bowler.
        """

        dataframe = dataframe.copy()

        number_of_rows = len(
            dataframe
        )

        # ----------------------------------------------------
        # Not enough samples
        # ----------------------------------------------------

        if number_of_rows < 7:

            return dataframe

        # ====================================================
        # WINDOW
        # ====================================================

        window = min(
            11,
            number_of_rows,
        )

        # Window must be odd
        if window % 2 == 0:

            window -= 1

        if window < 5:

            return dataframe

        # ====================================================
        # NORMALIZED COORDINATE COLUMNS ONLY
        # ====================================================

        coordinate_columns = []

        for name in KEYPOINT_NAMES:

            coordinate_columns.append(
                f"{name}_x"
            )

            coordinate_columns.append(
                f"{name}_y"
            )

        # ====================================================
        # APPLY SMOOTHING
        # ====================================================

        for column in coordinate_columns:

            if column not in dataframe.columns:

                continue

            values = (
                dataframe[
                    column
                ]
                .astype(float)
                .to_numpy()
            )

            # ------------------------------------------------
            # Avoid smoothing invalid arrays
            # ------------------------------------------------

            if len(values) < window:

                continue

            if not np.all(
                np.isfinite(values)
            ):

                # Safely interpolate temporary invalid values
                series = pd.Series(
                    values
                )

                series = (
                    series
                    .interpolate(
                        limit_direction="both"
                    )
                )

                values = (
                    series
                    .to_numpy()
                )

            if not np.all(
                np.isfinite(values)
            ):

                continue

            dataframe[
                column
            ] = savgol_filter(
                values,
                window_length=window,
                polyorder=2,
            )

        return dataframe

    # ========================================================
    # SAVE CSV
    # ========================================================

    def save_csv(
        self,
        dataframe,
        output_path,
    ):
        """
        Save pose dataframe as CSV.
        """

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataframe.to_csv(
            output_path,
            index=False,
        )

    # ========================================================
    # SAVE JSON
    # ========================================================

    def save_json(
        self,
        dataframe,
        output_path,
        video_path,
        fps,
        total_frames,
    ):
        """
        Save pose dataframe and metadata as JSON.

        The JSON explicitly documents the two coordinate
        systems used by CricketGuardian.
        """

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {

            # ------------------------------------------------
            # Video metadata
            # ------------------------------------------------

            "video": str(
                video_path
            ),

            "fps": float(
                fps
            ),

            "total_frames": int(
                total_frames
            ),

            # ------------------------------------------------
            # Model / tracking
            # ------------------------------------------------

            "pose_model": (
                "YOLO11x-Pose"
            ),

            "tracking": (
                "ByteTrack"
            ),

            # ------------------------------------------------
            # Coordinate systems
            # ------------------------------------------------

            "coordinate_spaces": {

                "raw": (
                    "Original image pixel coordinates. "
                    "Used for skeleton visualization."
                ),

                "normalized": (
                    "Hip-center translated and "
                    "shoulder-width scaled coordinates. "
                    "Used for biomechanical analysis."
                ),
            },

            # ------------------------------------------------
            # Normalization metadata
            # ------------------------------------------------

            "normalization": {

                "translation": (
                    "hip_center"
                ),

                "scale": (
                    "shoulder_width"
                ),
            },

            # ------------------------------------------------
            # Keypoint definition
            # ------------------------------------------------

            "keypoints": (
                KEYPOINT_NAMES
            ),

            # ------------------------------------------------
            # Frames
            # ------------------------------------------------

            "frames": (
                dataframe.to_dict(
                    orient="records"
                )
            ),
        }

        # ====================================================
        # WRITE JSON
        # ====================================================

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                payload,
                file,
                indent=2,
            )
