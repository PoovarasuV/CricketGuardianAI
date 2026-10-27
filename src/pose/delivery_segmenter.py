from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DeliverySegment:
    start_frame: int
    end_frame: int
    peak_frame: int
    confidence: float


class DeliverySegmenter:
    """
    Automatically identifies the main bowling-action window
    from a normalized pose sequence.

    The method is camera-only and does not require ball detection.

    Basic idea:

        Pose sequence
             ↓
        Joint movement
             ↓
        Motion energy
             ↓
        Bowling-action peak
             ↓
        Expand around peak
             ↓
        Delivery segment
    """

    # Important joints for detecting the bowling action.
    MOTION_JOINTS = [
        "left_wrist",
        "right_wrist",
        "left_elbow",
        "right_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

    def __init__(
        self,
        pre_peak_seconds: float = 1.5,
        post_peak_seconds: float = 0.9,
        smoothing_window: int = 7,
    ):
        self.pre_peak_seconds = pre_peak_seconds
        self.post_peak_seconds = post_peak_seconds
        self.smoothing_window = smoothing_window

    # ---------------------------------------------------------
    # Calculate frame-to-frame movement
    # ---------------------------------------------------------

    def _calculate_motion_energy(
        self,
        dataframe: pd.DataFrame,
    ) -> np.ndarray:

        available_joints = []

        for joint in self.MOTION_JOINTS:

            x_column = f"{joint}_x"
            y_column = f"{joint}_y"

            if (
                x_column in dataframe.columns
                and y_column in dataframe.columns
            ):
                available_joints.append(joint)

        if not available_joints:

            raise ValueError(
                "No valid pose joints found for delivery segmentation."
            )

        motion_values = []

        for joint in available_joints:

            x = (
                dataframe[f"{joint}_x"]
                .astype(float)
                .interpolate(limit_direction="both")
                .to_numpy()
            )

            y = (
                dataframe[f"{joint}_y"]
                .astype(float)
                .interpolate(limit_direction="both")
                .to_numpy()
            )

            dx = np.diff(
                x,
                prepend=x[0],
            )

            dy = np.diff(
                y,
                prepend=y[0],
            )

            velocity = np.sqrt(
                dx ** 2 + dy ** 2
            )

            motion_values.append(
                velocity
            )

        motion_matrix = np.vstack(
            motion_values
        )

        # Median is more robust than mean against
        # one incorrectly detected joint.
        energy = np.median(
            motion_matrix,
            axis=0,
        )

        # Smooth the movement energy.
        energy_series = pd.Series(
            energy
        )

        energy = (
            energy_series
            .rolling(
                window=self.smoothing_window,
                center=True,
                min_periods=1,
            )
            .mean()
            .to_numpy()
        )

        return energy

    # ---------------------------------------------------------
    # Normalize motion energy
    # ---------------------------------------------------------

    @staticmethod
    def _normalize_energy(
        energy: np.ndarray,
    ) -> np.ndarray:

        minimum = np.percentile(
            energy,
            5,
        )

        maximum = np.percentile(
            energy,
            95,
        )

        denominator = maximum - minimum

        if denominator < 1e-8:

            return np.zeros_like(
                energy
            )

        normalized = (
            energy - minimum
        ) / denominator

        return np.clip(
            normalized,
            0.0,
            1.0,
        )

    # ---------------------------------------------------------
    # Find the main movement peak
    # ---------------------------------------------------------

    @staticmethod
    def _find_peak(
        energy: np.ndarray,
    ) -> int:

        if len(energy) == 0:

            raise ValueError(
                "Empty pose sequence."
            )

        return int(
            np.argmax(
                energy
            )
        )

    # ---------------------------------------------------------
    # Segment one delivery
    # ---------------------------------------------------------

    def segment(
        self,
        dataframe: pd.DataFrame,
        fps: float,
    ) -> tuple[pd.DataFrame, DeliverySegment]:

        if dataframe.empty:

            raise ValueError(
                "Pose dataframe is empty."
            )

        if fps <= 0:

            raise ValueError(
                "FPS must be greater than zero."
            )

        energy = (
            self._calculate_motion_energy(
                dataframe
            )
        )

        normalized_energy = (
            self._normalize_energy(
                energy
            )
        )

        peak_frame_index = (
            self._find_peak(
                normalized_energy
            )
        )

        pre_frames = int(
            self.pre_peak_seconds * fps
        )

        post_frames = int(
            self.post_peak_seconds * fps
        )

        start_index = max(
            0,
            peak_frame_index - pre_frames,
        )

        end_index = min(
            len(dataframe) - 1,
            peak_frame_index + post_frames,
        )

        segment = (
            dataframe
            .iloc[
                start_index : end_index + 1
            ]
            .copy()
        )

        # Keep original frame numbers.
        segment.reset_index(
            drop=True,
            inplace=True,
        )

        # Calculate confidence based on
        # how strong the detected peak was.
        peak_strength = float(
            normalized_energy[
                peak_frame_index
            ]
        )

        result = DeliverySegment(
            start_frame=int(
                dataframe.iloc[
                    start_index
                ]["frame"]
            ),
            end_frame=int(
                dataframe.iloc[
                    end_index
                ]["frame"]
            ),
            peak_frame=int(
                dataframe.iloc[
                    peak_frame_index
                ]["frame"]
            ),
            confidence=peak_strength,
        )

        return segment, result

    # ---------------------------------------------------------
    # Add segmentation metadata
    # ---------------------------------------------------------

    @staticmethod
    def add_metadata(
        dataframe: pd.DataFrame,
        segment: DeliverySegment,
    ) -> pd.DataFrame:

        result = dataframe.copy()

        result["delivery_start_frame"] = (
            segment.start_frame
        )

        result["delivery_end_frame"] = (
            segment.end_frame
        )

        result["delivery_peak_frame"] = (
            segment.peak_frame
        )

        result["segmentation_confidence"] = (
            segment.confidence
        )

        return result