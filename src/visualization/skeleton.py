from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from src.pose.keypoints import (
    KEYPOINT_NAMES,
    SKELETON_CONNECTIONS,
)


# ============================================================
# COLUMN HELPERS
# ============================================================

def find_frame_column(
    dataframe: pd.DataFrame,
) -> Optional[str]:
    """
    Find the frame-number column used by the pose dataset.
    """

    possible_names = [
        "frame",
        "frame_index",
        "frame_id",
        "original_frame",
    ]

    for name in possible_names:

        if name in dataframe.columns:
            return name

    return None


def get_raw_coordinate_columns(
    dataframe: pd.DataFrame,
    joint: str,
):
    """
    Find ORIGINAL IMAGE PIXEL coordinate columns.

    Expected format:

        joint_raw_x
        joint_raw_y

    These coordinates must NOT be normalized.
    """

    x_column = f"{joint}_raw_x"
    y_column = f"{joint}_raw_y"

    if (
        x_column in dataframe.columns
        and y_column in dataframe.columns
    ):
        return x_column, y_column

    return None, None


def get_confidence_column(
    dataframe: pd.DataFrame,
    joint: str,
):
    """
    Find the confidence column for a keypoint.
    """

    column = f"{joint}_confidence"

    if column in dataframe.columns:
        return column

    return None


# ============================================================
# GET RAW PIXEL KEYPOINTS
# ============================================================

def extract_raw_points(
    row: pd.Series,
    width: int,
    height: int,
    confidence_threshold: float = 0.35,
):
    """
    Extract keypoints directly in original image pixel space.

    IMPORTANT:
    This function intentionally uses *_raw_x and *_raw_y.

    It does NOT use normalized biomechanical coordinates.
    """

    points = {}

    row_dataframe = row.to_frame().T

    for joint in KEYPOINT_NAMES:

        x_column, y_column = (
            get_raw_coordinate_columns(
                row_dataframe,
                joint,
            )
        )

        if (
            x_column is None
            or y_column is None
        ):
            continue

        x = row[x_column]
        y = row[y_column]

        # ----------------------------------------------------
        # Validate coordinates
        # ----------------------------------------------------

        if (
            pd.isna(x)
            or pd.isna(y)
        ):
            continue

        try:

            x = float(x)
            y = float(y)

        except (
            TypeError,
            ValueError,
        ):

            continue

        if not (
            np.isfinite(x)
            and np.isfinite(y)
        ):
            continue

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = 1.0

        confidence_column = (
            get_confidence_column(
                row_dataframe,
                joint,
            )
        )

        if confidence_column is not None:

            value = row[
                confidence_column
            ]

            if pd.notna(value):

                try:

                    confidence = float(
                        value
                    )

                except (
                    TypeError,
                    ValueError,
                ):

                    confidence = 0.0

        if (
            confidence
            < confidence_threshold
        ):
            continue

        # ----------------------------------------------------
        # Coordinates are already pixels
        # ----------------------------------------------------

        pixel_x = int(
            np.clip(
                round(x),
                0,
                width - 1,
            )
        )

        pixel_y = int(
            np.clip(
                round(y),
                0,
                height - 1,
            )
        )

        points[joint] = (
            pixel_x,
            pixel_y,
        )

    return points


# ============================================================
# ESTIMATE BOUNDING BOX FROM KEYPOINTS
# ============================================================

def estimate_bounding_box(
    points,
    width: int,
    height: int,
):
    """
    Estimate the bowler bounding box from detected
    keypoints.

    This is used as a fallback when the processor does
    not explicitly store the original YOLO bounding box.
    """

    if not points:
        return None

    coordinates = np.array(
        list(points.values()),
        dtype=float,
    )

    min_x = np.min(
        coordinates[:, 0]
    )

    min_y = np.min(
        coordinates[:, 1]
    )

    max_x = np.max(
        coordinates[:, 0]
    )

    max_y = np.max(
        coordinates[:, 1]
    )

    # --------------------------------------------------------
    # Add padding around the pose
    # --------------------------------------------------------

    pose_width = max_x - min_x
    pose_height = max_y - min_y

    padding_x = max(
        20,
        int(
            pose_width * 0.12
        ),
    )

    padding_y = max(
        20,
        int(
            pose_height * 0.12
        ),
    )

    x1 = int(
        np.clip(
            min_x - padding_x,
            0,
            width - 1,
        )
    )

    y1 = int(
        np.clip(
            min_y - padding_y,
            0,
            height - 1,
        )
    )

    x2 = int(
        np.clip(
            max_x + padding_x,
            0,
            width - 1,
        )
    )

    y2 = int(
        np.clip(
            max_y + padding_y,
            0,
            height - 1,
        )
    )

    return (
        x1,
        y1,
        x2,
        y2,
    )


# ============================================================
# DRAW BOUNDING BOX
# ============================================================

def draw_bounding_box(
    frame: np.ndarray,
    bbox,
):
    """
    Draw a clean cyan bounding box around the bowler.
    """

    if bbox is None:
        return frame

    x1, y1, x2, y2 = bbox

    # Cyan in BGR
    box_color = (
        255,
        220,
        0,
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        box_color,
        2,
        cv2.LINE_AA,
    )

    return frame


# ============================================================
# DRAW SKELETON
# ============================================================

def draw_skeleton_on_frame(
    frame: np.ndarray,
    row: pd.Series,
    width: int,
    height: int,
    confidence_threshold: float = 0.35,
    draw_labels: bool = False,
    draw_bbox: bool = True,
):
    """
    Draw the bowler skeleton directly over the original
    video frame.

    Visual design:

        GREEN  = keypoints
        RED    = skeleton connections
        CYAN   = bowler bounding box

    IMPORTANT:
        Uses raw pixel coordinates.

        *_raw_x
        *_raw_y

    NOT normalized coordinates.
    """

    # ========================================================
    # EXTRACT RAW PIXEL KEYPOINTS
    # ========================================================

    points = extract_raw_points(
        row=row,
        width=width,
        height=height,
        confidence_threshold=confidence_threshold,
    )

    # ========================================================
    # BOUNDING BOX
    # ========================================================

    if draw_bbox:

        bbox = estimate_bounding_box(
            points,
            width,
            height,
        )

        frame = draw_bounding_box(
            frame,
            bbox,
        )

    # ========================================================
    # SKELETON CONNECTIONS
    # ========================================================

    for joint_a, joint_b in SKELETON_CONNECTIONS:

        if (
            joint_a not in points
            or joint_b not in points
        ):
            continue

        point_a = points[
            joint_a
        ]

        point_b = points[
            joint_b
        ]

        # ----------------------------------------------------
        # Red skeleton line
        # ----------------------------------------------------

        cv2.line(
            frame,
            point_a,
            point_b,
            (
                0,
                0,
                255,
            ),
            3,
            cv2.LINE_AA,
        )

    # ========================================================
    # KEYPOINTS
    # ========================================================

    for joint, point in points.items():

        # ----------------------------------------------------
        # Green outer circle
        # ----------------------------------------------------

        cv2.circle(
            frame,
            point,
            6,
            (
                0,
                255,
                0,
            ),
            -1,
            cv2.LINE_AA,
        )

        # ----------------------------------------------------
        # White outline
        # ----------------------------------------------------

        cv2.circle(
            frame,
            point,
            7,
            (
                255,
                255,
                255,
            ),
            1,
            cv2.LINE_AA,
        )

    # ========================================================
    # OPTIONAL LABELS
    # ========================================================

    if draw_labels:

        for joint, point in points.items():

            label = joint.replace(
                "_",
                " ",
            )

            text_x = (
                point[0] + 8
            )

            text_y = (
                point[1] - 8
            )

            # ------------------------------------------------
            # Black background for readability
            # ------------------------------------------------

            (
                text_width,
                text_height,
            ), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                1,
            )

            cv2.rectangle(
                frame,
                (
                    text_x - 2,
                    text_y - text_height - 2,
                ),
                (
                    text_x + text_width + 2,
                    text_y + baseline + 2,
                ),
                (
                    0,
                    0,
                    0,
                ),
                -1,
            )

            cv2.putText(
                frame,
                label,
                (
                    text_x,
                    text_y,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (
                    255,
                    255,
                    255,
                ),
                1,
                cv2.LINE_AA,
            )

    return frame


# ============================================================
# CREATE SKELETON VIDEO
# ============================================================

def create_skeleton_video(
    video_path: str,
    dataframe: pd.DataFrame,
    output_path: str,
    confidence_threshold: float = 0.35,
    draw_labels: bool = False,
    draw_bbox: bool = True,
):
    """
    Create an annotated bowling video.

    The original video is preserved.

    The pose overlay is drawn directly using the RAW YOLO
    pixel coordinates stored by BowlingPoseProcessor.

    Parameters
    ----------
    video_path:
        Original uploaded video.

    dataframe:
        Pose dataframe containing *_raw_x / *_raw_y columns.

    output_path:
        Destination MP4 file.

    confidence_threshold:
        Minimum keypoint confidence required for drawing.

    draw_labels:
        Whether to display keypoint names.

    draw_bbox:
        Whether to display the bowler bounding box.
    """

    # ========================================================
    # OPEN VIDEO
    # ========================================================

    video = cv2.VideoCapture(
        str(video_path)
    )

    if not video.isOpened():

        raise RuntimeError(
            "Unable to open input video."
        )

    fps = video.get(
        cv2.CAP_PROP_FPS
    )

    if (
        fps <= 0
        or not np.isfinite(fps)
    ):

        fps = 30.0

    width = int(
        video.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        video.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if width <= 0 or height <= 0:

        video.release()

        raise RuntimeError(
            "Invalid input video dimensions."
        )

    # ========================================================
    # FRAME COLUMN
    # ========================================================

    frame_column = find_frame_column(
        dataframe
    )

    if frame_column is None:

        raise RuntimeError(
            "Pose dataframe does not contain a frame column."
        )

    # ========================================================
    # CREATE FRAME → ROW MAPPING
    # ========================================================

    frame_mapping = {}

    for _, row in dataframe.iterrows():

        try:

            frame_number = int(
                row[frame_column]
            )

            frame_mapping[
                frame_number
            ] = row

        except (
            TypeError,
            ValueError,
        ):

            continue

    if not frame_mapping:

        video.release()

        raise RuntimeError(
            "No valid pose frames found."
        )

    # ========================================================
    # VERIFY RAW COORDINATES EXIST
    # ========================================================

    raw_coordinate_exists = False

    for joint in KEYPOINT_NAMES:

        if (
            f"{joint}_raw_x"
            in dataframe.columns
            and
            f"{joint}_raw_y"
            in dataframe.columns
        ):

            raw_coordinate_exists = True
            break

    if not raw_coordinate_exists:

        video.release()

        raise RuntimeError(
            """
            Raw pixel coordinates were not found in the pose
            dataframe.

            Expected columns such as:

                nose_raw_x
                nose_raw_y
                left_shoulder_raw_x
                left_shoulder_raw_y

            Please re-process the video using the updated
            BowlingPoseProcessor.
            """
        )

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # VIDEO WRITER
    # ========================================================

    # mp4v is widely supported by OpenCV on macOS.
    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (
            width,
            height,
        ),
    )

    if not writer.isOpened():

        video.release()

        raise RuntimeError(
            "Unable to create output skeleton video."
        )

    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    frame_number = 0

    while True:

        success, frame = (
            video.read()
        )

        if not success:
            break

        # ----------------------------------------------------
        # Draw pose only where pose data exists
        # ----------------------------------------------------

        if frame_number in frame_mapping:

            row = frame_mapping[
                frame_number
            ]

            frame = draw_skeleton_on_frame(
                frame=frame,
                row=row,
                width=width,
                height=height,
                confidence_threshold=(
                    confidence_threshold
                ),
                draw_labels=draw_labels,
                draw_bbox=draw_bbox,
            )

        # ----------------------------------------------------
        # Write frame
        # ----------------------------------------------------

        writer.write(
            frame
        )

        frame_number += 1

    # ========================================================
    # RELEASE
    # ========================================================

    video.release()
    writer.release()

    # ========================================================
    # VERIFY OUTPUT
    # ========================================================

    if not output_path.exists():

        raise RuntimeError(
            "Skeleton video was not created."
        )

    if output_path.stat().st_size == 0:

        raise RuntimeError(
            "Skeleton video was created but is empty."
        )

    return str(
        output_path
    )
