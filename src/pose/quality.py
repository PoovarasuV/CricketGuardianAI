from __future__ import annotations

import numpy as np
import pandas as pd


class PoseQualityController:
    """
    Cleans low-confidence pose measurements before
    biomechanical feature extraction.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.50,
        interpolation_limit: int = 5,
    ):
        self.confidence_threshold = confidence_threshold
        self.interpolation_limit = interpolation_limit

    def clean(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:

        result = dataframe.copy()

        for column in list(result.columns):

            if not column.endswith(
                "_confidence"
            ):
                continue

            joint = column.replace(
                "_confidence",
                "",
            )

            x_column = f"{joint}_x"
            y_column = f"{joint}_y"

            if (
                x_column not in result.columns
                or y_column not in result.columns
            ):
                continue

            low_confidence = (
                result[column]
                < self.confidence_threshold
            )

            result.loc[
                low_confidence,
                x_column,
            ] = np.nan

            result.loc[
                low_confidence,
                y_column,
            ] = np.nan

        coordinate_columns = [
            column
            for column in result.columns
            if (
                column.endswith("_x")
                or column.endswith("_y")
            )
        ]

        for column in coordinate_columns:

            result[column] = (
                result[column]
                .interpolate(
                    method="linear",
                    limit=self.interpolation_limit,
                    limit_direction="both",
                )
            )

        return result