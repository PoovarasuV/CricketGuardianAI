from pathlib import Path


# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CALIBRATION_DIR = DATA_DIR / "calibration"
ANALYSIS_DIR = DATA_DIR / "analysis"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"


# Create directories automatically
for directory in [
    CALIBRATION_DIR,
    ANALYSIS_DIR,
    PROCESSED_DIR,
    MODEL_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# VIDEO REQUIREMENTS
# --------------------------------------------------

MIN_VIDEO_WIDTH = 640
MIN_VIDEO_HEIGHT = 360

MIN_FPS = 20
MAX_FPS = 120

MIN_DURATION_SECONDS = 1
MAX_DURATION_SECONDS = 60

MIN_BOWLER_VISIBILITY = 0.50


# --------------------------------------------------
# POSE MODEL
# --------------------------------------------------

POSE_MODEL_NAME = "yolo11n-pose.pt"

POSE_CONFIDENCE = 0.40
POSE_IOU = 0.50


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

APP_NAME = "CricketGuardian AI"

APP_VERSION = "0.1.0"