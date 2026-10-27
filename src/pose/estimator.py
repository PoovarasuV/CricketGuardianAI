from typing import Any, Dict, List

import numpy as np
from ultralytics import YOLO


class PoseEstimator:
    """
    YOLO11x-Pose + ByteTrack pose estimator.

    IMPORTANT:
    The keypoints returned by this class are RAW PIXEL
    coordinates in the original video frame.

    Format:
        keypoints -> (17, 3)

        [:, 0] -> x pixel coordinate
        [:, 1] -> y pixel coordinate
        [:, 2] -> keypoint confidence
    """

    def __init__(
        self,
        model_path: str = "yolo11x-pose.pt",
        confidence: float = 0.40,
    ):

        self.model = YOLO(
            model_path
        )

        self.confidence = confidence

    # ========================================================
    # PROCESS FRAME
    # ========================================================

    def process_frame(
        self,
        frame: np.ndarray,
    ):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            verbose=False,
        )

        if not results:

            return None

        return results[0]

    # ========================================================
    # EXTRACT PEOPLE
    # ========================================================

    def extract_people(
        self,
        result: Any,
    ) -> List[Dict]:

        people = []

        if result is None:

            return people

        if result.boxes is None:

            return people

        if result.keypoints is None:

            return people

        boxes = result.boxes

        keypoints = result.keypoints

        # ----------------------------------------------------
        # Number of detected people
        # ----------------------------------------------------

        if boxes.xyxy is None:

            return people

        number_of_people = len(
            boxes.xyxy
        )

        for index in range(
            number_of_people
        ):

            # =================================================
            # BOUNDING BOX
            # =================================================

            bbox = boxes.xyxy[
                index
            ].detach().cpu().numpy()

            x1, y1, x2, y2 = (
                map(
                    float,
                    bbox,
                )
            )

            # =================================================
            # PERSON CONFIDENCE
            # =================================================

            if boxes.conf is not None:

                person_confidence = float(
                    boxes.conf[
                        index
                    ].detach().cpu().item()
                )

            else:

                person_confidence = 0.0

            # =================================================
            # TRACK ID
            # =================================================

            track_id = None

            if boxes.id is not None:

                track_id = int(
                    boxes.id[
                        index
                    ].detach().cpu().item()
                )

            # =================================================
            # KEYPOINT COORDINATES
            # =================================================

            xy = (
                keypoints.xy[
                    index
                ]
                .detach()
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # Keypoint confidence
            # ------------------------------------------------

            if keypoints.conf is not None:

                kp_conf = (
                    keypoints.conf[
                        index
                    ]
                    .detach()
                    .cpu()
                    .numpy()
                )

            else:

                kp_conf = np.ones(
                    xy.shape[0],
                    dtype=float,
                )

            # =================================================
            # CREATE (17, 3)
            # =================================================

            person_keypoints = np.column_stack(
                [
                    xy[:, 0],
                    xy[:, 1],
                    kp_conf,
                ]
            ).astype(
                float
            )

            people.append(
                {
                    "track_id": track_id,
                    "confidence": person_confidence,
                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2,
                    ),
                    "keypoints": person_keypoints,
                }
            )

        return people
