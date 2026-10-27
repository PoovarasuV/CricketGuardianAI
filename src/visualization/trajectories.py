import plotly.graph_objects as go

from src.pose.keypoints import KEYPOINT_NAMES


def create_joint_trajectory(
    dataframe,
    joint_name,
):
    """
    Create normalized X/Y trajectory
    for a selected joint.
    """

    x_column = f"{joint_name}_x"
    y_column = f"{joint_name}_y"

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=dataframe[x_column],
            y=dataframe[y_column],
            mode="lines+markers",
            name=joint_name,
            marker={
                "size": 4
            },
        )
    )

    figure.update_layout(
        title=f"{joint_name.replace('_', ' ').title()} Trajectory",
        xaxis_title="Normalized X",
        yaxis_title="Normalized Y",
        yaxis={
            "autorange": "reversed"
        },
        height=500,
    )

    return figure


def create_joint_time_series(
    dataframe,
    joint_name,
):
    """
    Show normalized X and Y movement over time.
    """

    x_column = f"{joint_name}_x"
    y_column = f"{joint_name}_y"

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=dataframe["time"],
            y=dataframe[x_column],
            mode="lines",
            name="X"
        )
    )

    figure.add_trace(
        go.Scatter(
            x=dataframe["time"],
            y=dataframe[y_column],
            mode="lines",
            name="Y"
        )
    )

    figure.update_layout(
        title=f"{joint_name.replace('_', ' ').title()} Movement",
        xaxis_title="Time (seconds)",
        yaxis_title="Normalized Position",
        height=500,
    )

    return figure