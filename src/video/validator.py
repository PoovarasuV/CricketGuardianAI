from dataclasses import dataclass
from pathlib import Path

import cv2

from config.config import (
    MIN_VIDEO_WIDTH,
    MIN_VIDEO_HEIGHT,
    MIN_FPS,
    MAX_FPS,
    MIN_DURATION_SECONDS,
    MAX_DURATION_SECONDS,
)


@dataclass
class VideoInfo:
    valid: bool
    message: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration: float = 0.0


def validate_video(video_path: str) -> VideoInfo:
    """
    Validate the uploaded bowling video.

    Checks:
    - File exists
    - Video can be opened
    - Resolution
    - FPS
    - Frame count
    - Duration
    """

    path = Path(video_path)

    if not path.exists():
        return VideoInfo(
            valid=False,
            message="Video file does not exist."
        )

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        return VideoInfo(
            valid=False,
            message="Unable to open the video."
        )

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    capture.release()

    if fps <= 0:
        return VideoInfo(
            valid=False,
            message="Invalid video FPS."
        )

    duration = frame_count / fps

    # Resolution check
    if width < MIN_VIDEO_WIDTH or height < MIN_VIDEO_HEIGHT:
        return VideoInfo(
            valid=False,
            message=(
                f"Video resolution is too low. "
                f"Minimum required: "
                f"{MIN_VIDEO_WIDTH}x{MIN_VIDEO_HEIGHT}."
            ),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
        )

    # FPS check
    if fps < MIN_FPS or fps > MAX_FPS:
        return VideoInfo(
            valid=False,
            message=(
                f"Video FPS must be between "
                f"{MIN_FPS} and {MAX_FPS}."
            ),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
        )

    # Duration check
    if duration < MIN_DURATION_SECONDS:
        return VideoInfo(
            valid=False,
            message="Video is too short.",
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
        )

    if duration > MAX_DURATION_SECONDS:
        return VideoInfo(
            valid=False,
            message=(
                f"Video is too long. "
                f"Maximum allowed duration: "
                f"{MAX_DURATION_SECONDS} seconds."
            ),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
        )

    return VideoInfo(
        valid=True,
        message="Video passed basic validation.",
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
    )