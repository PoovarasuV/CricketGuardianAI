# ============================================================
# COCO-17 KEYPOINT DEFINITIONS
# ============================================================

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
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


# ============================================================
# KEYPOINT → INDEX
# ============================================================

KEYPOINT_INDEX = {
    name: index
    for index, name in enumerate(KEYPOINT_NAMES)
}


# ============================================================
# COCO-17 SKELETON CONNECTIONS
# ============================================================

SKELETON_CONNECTIONS = [

    # --------------------------------------------------------
    # HEAD
    # --------------------------------------------------------

    ("nose", "left_eye"),
    ("nose", "right_eye"),

    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),

    # --------------------------------------------------------
    # SHOULDERS
    # --------------------------------------------------------

    ("left_shoulder", "right_shoulder"),

    # --------------------------------------------------------
    # LEFT ARM
    # --------------------------------------------------------

    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),

    # --------------------------------------------------------
    # RIGHT ARM
    # --------------------------------------------------------

    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),

    # --------------------------------------------------------
    # TORSO
    # --------------------------------------------------------

    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),

    ("left_hip", "right_hip"),

    # --------------------------------------------------------
    # LEFT LEG
    # --------------------------------------------------------

    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),

    # --------------------------------------------------------
    # RIGHT LEG
    # --------------------------------------------------------

    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


# ============================================================
# COCO-17 CONNECTION INDEX PAIRS
# ============================================================

SKELETON_INDEX_CONNECTIONS = [
    (
        KEYPOINT_INDEX[start],
        KEYPOINT_INDEX[end],
    )
    for start, end in SKELETON_CONNECTIONS
]
