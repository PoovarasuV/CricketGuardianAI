import math
from typing import Optional, Tuple

import numpy as np


Point = Tuple[float, float]


def is_valid_point(point: Optional[Point]) -> bool:
    """
    Check whether a 2D point contains valid finite coordinates.
    """

    if point is None:
        return False

    x, y = point

    return (
        np.isfinite(x)
        and np.isfinite(y)
    )


def vector(
    a: Point,
    b: Point,
) -> np.ndarray:
    """
    Vector from point a to point b.
    """

    return np.array(
        [
            b[0] - a[0],
            b[1] - a[1],
        ],
        dtype=float,
    )


def vector_length(
    a: Point,
    b: Point,
) -> float:
    """
    Euclidean distance between two points.
    """

    if not (
        is_valid_point(a)
        and is_valid_point(b)
    ):
        return np.nan

    return float(
        np.linalg.norm(
            vector(a, b)
        )
    )


def angle_between_vectors(
    v1: np.ndarray,
    v2: np.ndarray,
) -> float:
    """
    Unsigned angle between two vectors in degrees.

    Returns:
        0–180 degrees
    """

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if (
        norm1 < 1e-8
        or norm2 < 1e-8
    ):
        return np.nan

    cosine = np.dot(v1, v2) / (
        norm1 * norm2
    )

    cosine = np.clip(
        cosine,
        -1.0,
        1.0,
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def joint_angle(
    a: Point,
    b: Point,
    c: Point,
) -> float:
    """
    Calculate angle ABC.

    Example:

        shoulder -> elbow -> wrist

    gives the elbow angle.
    """

    if not (
        is_valid_point(a)
        and is_valid_point(b)
        and is_valid_point(c)
    ):
        return np.nan

    v1 = vector(b, a)
    v2 = vector(b, c)

    return angle_between_vectors(
        v1,
        v2,
    )


def segment_orientation(
    a: Point,
    b: Point,
) -> float:
    """
    Orientation of line a -> b relative
    to the positive horizontal axis.

    Result:
        -180 to +180 degrees
    """

    if not (
        is_valid_point(a)
        and is_valid_point(b)
    ):
        return np.nan

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    return float(
        np.degrees(
            np.arctan2(
                dy,
                dx,
            )
        )
    )


def angle_from_vertical(
    a: Point,
    b: Point,
) -> float:
    """
    Angle of segment a -> b relative to
    the image vertical axis.

    Result:
        0 degrees   = vertical
        90 degrees  = horizontal
    """

    if not (
        is_valid_point(a)
        and is_valid_point(b)
    ):
        return np.nan

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    length = math.sqrt(
        dx * dx + dy * dy
    )

    if length < 1e-8:
        return np.nan

    cosine = abs(dy) / length

    cosine = np.clip(
        cosine,
        0.0,
        1.0,
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def midpoint(
    a: Point,
    b: Point,
) -> Point:
    """
    Midpoint between two points.
    """

    return (
        (a[0] + b[0]) / 2.0,
        (a[1] + b[1]) / 2.0,
    )


def angular_difference(
    angle_a: float,
    angle_b: float,
) -> float:
    """
    Smallest absolute difference between
    two orientations.

    Handles the circular nature of angles.
    """

    if (
        not np.isfinite(angle_a)
        or not np.isfinite(angle_b)
    ):
        return np.nan

    difference = (
        angle_a - angle_b + 180
    ) % 360 - 180

    return float(
        abs(difference)
    )