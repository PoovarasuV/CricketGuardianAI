# CricketGuardian AI

**Camera-Only Personalized Bowling Stability Assessment & Intervention Engine**

CricketGuardian AI is a computer-vision-based biomechanical analysis system for cricket bowlers. Instead of relying on expensive multi-camera motion-capture setups or generic reference thresholds, it uses a single camera feed to learn a bowler's natural movement baseline, track mechanical drift across deliveries, flag failure modes, suggest bounded corrections, and verify whether interventions work in subsequent deliveries.

## Core Capabilities

* **Calibration Phase (BSP Construction):** Analyzes reference deliveries using pose estimation and 2D vector geometry to build a Personalized Bowling Stability Profile (mean and standard deviation for key joint angles).
* **Analyze Phase (Stability & Failure Detection):** Compares new deliveries against the active BSP baseline using Z-scores to compute a **Bowling Stability Index (BSI)** on a 0–100 scale and detects five failure modes:
  * Front-Foot Collapse
  * Trunk Instability
  * Hip-Rotation Delay
  * Shoulder-Sequencing Breakdown
  * Landing Imbalance
* **Counterfactual Recommendations & Closed-Loop Verification:** Highlights primary Z-score drivers, proposes target angle envelopes with predicted BSI gains, logs attempted corrections, and compares subsequent deliveries.
* **AI Coach Assistant:** Provides grounded natural-language answers about BSI drops, active failure modes, and correction outcomes using session analytics[cite: 3].
* **Browser-Ready Annotated Video:** Renders custom bowler bounding boxes and COCO 17-keypoint skeletons via OpenCV, then transcodes output to H.264 (`libx264`, `yuv420p`) with FFmpeg for Streamlit playback[cite: 3].

## Tech Stack

* **UI & App Framework:** Streamlit[cite: 3]
* **Pose Estimation:** Ultralytics YOLO Pose (`yolov8n-pose.pt` in `app.py`; adaptable to YOLO11-Pose checkpoints)[cite: 3]
* **Vision & Video Processing:** OpenCV (`cv2`), FFmpeg (`subprocess`)[cite: 3]
* **Numerical & Tabular Processing:** NumPy, Pandas[cite: 3]

## Project Structure

```text
.
├── app.py              # Streamlit app, pose tracking, BSP/BSI engine, AI Coach UI
└── yolov8n-pose.pt     # Pose weights (downloaded/loaded automatically if present)