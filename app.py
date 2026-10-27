import os
import tempfile
import subprocess
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="CricketGuardian AI - Biomechanical Engine",
    layout="wide"
)

# Initialize Session State Variables
if "bsp_profile" not in st.session_state:
    st.session_state.bsp_profile = None
if "calibration_metrics_history" not in st.session_state:
    st.session_state.calibration_metrics_history = []
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []
if "verification_log" not in st.session_state:
    st.session_state.verification_log = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Load YOLO Pose Model
@st.cache_resource
def load_pose_model():
    with st.spinner("Loading YOLO Pose Model..."):
        return YOLO("yolov8n-pose.pt")

pose_model = load_pose_model()

# ==========================================
# BIOMECHANICAL & GEOMETRIC UTILITY FUNCTIONS
# ==========================================

COCO_KEYPOINTS = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16
}

SKELETON_CONNECTIONS = [
    ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"), ("right_knee", "right_ankle")
]

def calculate_angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return float(np.degrees(angle))

def extract_frame_metrics(keypoints_xy: np.ndarray, confs: np.ndarray) -> dict:
    metrics = {}
    r_hip, r_knee, r_ankle = keypoints_xy[12], keypoints_xy[14], keypoints_xy[16]
    if confs[12] > 0.4 and confs[14] > 0.4 and confs[16] > 0.4:
        metrics["front_knee_angle"] = calculate_angle_2d(r_hip, r_knee, r_ankle)
    else:
        metrics["front_knee_angle"] = np.nan

    l_sh, r_sh = keypoints_xy[5], keypoints_xy[6]
    l_hip, r_hip = keypoints_xy[11], keypoints_xy[12]
    
    if min(confs[5], confs[6], confs[11], confs[12]) > 0.4:
        mid_shoulder = (l_sh + r_sh) / 2.0
        mid_hip = (l_hip + r_hip) / 2.0
        trunk_vec = mid_shoulder - mid_hip
        vertical_vec = np.array([0, -1])
        cosine_angle = np.dot(trunk_vec, vertical_vec) / (np.linalg.norm(trunk_vec) + 1e-6)
        metrics["trunk_flexion"] = float(np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0))))
    else:
        metrics["trunk_flexion"] = np.nan

    if confs[5] > 0.4 and confs[6] > 0.4:
        sh_vec = r_sh - l_sh
        metrics["shoulder_angle"] = float(np.degrees(np.arctan2(sh_vec[1], sh_vec[0])))
    else:
        metrics["shoulder_angle"] = np.nan

    if confs[11] > 0.4 and confs[12] > 0.4:
        hip_vec = r_hip - l_hip
        metrics["hip_angle"] = float(np.degrees(np.arctan2(hip_vec[1], hip_vec[0])))
    else:
        metrics["hip_angle"] = np.nan

    r_sh, r_el, r_wr = keypoints_xy[6], keypoints_xy[8], keypoints_xy[10]
    if confs[6] > 0.4 and confs[8] > 0.4 and confs[10] > 0.4:
        metrics["arm_extension_angle"] = calculate_angle_2d(r_sh, r_el, r_wr)
    else:
        metrics["arm_extension_angle"] = np.nan

    return metrics

def is_valid_kp(pt: np.ndarray, conf: float, conf_thresh: float = 0.4) -> bool:
    return conf >= conf_thresh and pt[0] > 5 and pt[1] > 5

def draw_custom_skeleton(frame: np.ndarray, bbox: list, keypoints: np.ndarray, confs: np.ndarray, bowler_id: int = 1, conf_val: float = 0.94) -> np.ndarray:
    canvas = frame.copy()
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 4)
    
    label = f"BOWLER ID:{bowler_id} Conf:{conf_val:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    text_y = max(y1 - 15, 35)
    
    cv2.putText(canvas, label, (x1, text_y), font, font_scale, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(canvas, label, (x1, text_y), font, font_scale, (255, 255, 0), 3, cv2.LINE_AA)
    
    for part_a, part_b in SKELETON_CONNECTIONS:
        idx_a, idx_b = COCO_KEYPOINTS[part_a], COCO_KEYPOINTS[part_b]
        pt_a_raw, conf_a = keypoints[idx_a], confs[idx_a]
        pt_b_raw, conf_b = keypoints[idx_b], confs[idx_b]
        
        if is_valid_kp(pt_a_raw, conf_a) and is_valid_kp(pt_b_raw, conf_b):
            pt_a = (int(pt_a_raw[0]), int(pt_a_raw[1]))
            pt_b = (int(pt_b_raw[0]), int(pt_b_raw[1]))
            cv2.line(canvas, pt_a, pt_b, (0, 0, 0), 14, cv2.LINE_AA)
            cv2.line(canvas, pt_a, pt_b, (0, 0, 220), 8, cv2.LINE_AA)
            
    idx_lh, idx_rh = COCO_KEYPOINTS["left_hip"], COCO_KEYPOINTS["right_hip"]
    if is_valid_kp(keypoints[idx_lh], confs[idx_lh]) and is_valid_kp(keypoints[idx_rh], confs[idx_rh]):
        mid_hip = (
            int((keypoints[idx_lh][0] + keypoints[idx_rh][0]) / 2),
            int((keypoints[idx_lh][1] + keypoints[idx_rh][1]) / 2)
        )
        cv2.circle(canvas, mid_hip, 15, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, mid_hip, 10, (255, 0, 0), -1, cv2.LINE_AA)

    for pt, conf in zip(keypoints, confs):
        if is_valid_kp(pt, conf):
            center = (int(pt[0]), int(pt[1]))
            cv2.circle(canvas, center, 15, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, center, 10, (0, 255, 0), -1, cv2.LINE_AA)
            
    return canvas

def convert_to_h264(input_path: str, output_path: str):
    command = [
        "ffmpeg", "-y", "-i", input_path,
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", output_path
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def detect_bowler_initial_bbox(video_path: str, pose_model, scan_frames: int = 15) -> list:
    cap = cv2.VideoCapture(video_path)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frame_0_boxes, frame_N_boxes = None, None
    count = 0
    
    while cap.isOpened() and count < scan_frames:
        ret, frame = cap.read()
        if not ret:
            break
        results = pose_model(frame, verbose=False)
        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            if count == 0:
                frame_0_boxes = boxes
            frame_N_boxes = boxes
        count += 1
    cap.release()

    if frame_0_boxes is None or frame_N_boxes is None or len(frame_0_boxes) == 0:
        return None

    max_displacement = -1.0
    best_bbox = None

    for b0 in frame_0_boxes:
        c0 = np.array([(b0[0] + b0[2]) / 2.0, (b0[1] + b0[3]) / 2.0])
        if c0[1] > height * 0.70:
            continue
            
        cN_list = np.column_stack([
            (frame_N_boxes[:, 0] + frame_N_boxes[:, 2]) / 2.0,
            (frame_N_boxes[:, 1] + frame_N_boxes[:, 3]) / 2.0
        ])
        
        distances = np.linalg.norm(cN_list - c0, axis=1)
        min_dist = np.min(distances)
        
        if min_dist > max_displacement:
            max_displacement = min_dist
            best_bbox = b0

    if max_displacement > 5.0 and best_bbox is not None:
        return best_bbox
    
    upper_boxes = [b for b in frame_0_boxes if ((b[1] + b[3]) / 2.0) < height * 0.65]
    if upper_boxes:
        return sorted(upper_boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)[0]
    
    return frame_0_boxes[0]

# ==========================================
# ANALYTICS & REASONING ENGINE
# ==========================================

FEATURE_KEYS = [
    "min_knee_flexion", "max_trunk_flexion",
    "max_shoulder_rotation", "max_hip_rotation", "avg_arm_extension"
]

def calculate_bsi_and_failures(delivery_metrics: dict, bsp_summary: dict) -> dict:
    """Calculates Bowling Stability Index (BSI) and identifies mechanical failure modes."""
    deviations = {}
    z_scores = {}
    
    mapping = {
        "min_knee_flexion": ("front_knee_angle_mean", "front_knee_angle_std"),
        "max_trunk_flexion": ("trunk_flexion_mean", "trunk_flexion_std"),
        "max_shoulder_rotation": ("shoulder_rotation_mean", "shoulder_rotation_std"),
        "max_hip_rotation": ("hip_rotation_mean", "hip_rotation_std"),
        "avg_arm_extension": ("arm_extension_mean", "arm_extension_std")
    }

    total_z = 0.0
    count = 0
    
    for feat, (m_key, std_key) in mapping.items():
        val = delivery_metrics.get(feat, np.nan)
        mean_val = bsp_summary.get(m_key, np.nan)
        std_val = bsp_summary.get(std_key, 1.0)
        
        if std_val < 0.1:
            std_val = 1.0
            
        if not np.isnan(val) and not np.isnan(mean_val):
            diff = val - mean_val
            z = abs(diff) / std_val
            deviations[feat] = diff
            z_scores[feat] = z
            total_z += z
            count += 1

    avg_z = (total_z / count) if count > 0 else 0.0
    bsi = max(0.0, min(100.0, 100.0 - (avg_z * 15.0)))

    # 5 Failure Modes Threshold Rules
    failures = {}
    
    # 1. Front-foot collapse
    knee_diff = deviations.get("min_knee_flexion", 0.0)
    failures["Front-Foot Collapse"] = {
        "active": knee_diff < -10.0,
        "severity": min(100, int(abs(knee_diff) * 3)) if knee_diff < -10.0 else 0,
        "detail": f"Knee flexion excessive by {abs(knee_diff):.1f}° relative to BSP baseline."
    }
    
    # 2. Trunk Instability
    trunk_diff = deviations.get("max_trunk_flexion", 0.0)
    failures["Trunk Instability"] = {
        "active": abs(trunk_diff) > 8.0,
        "severity": min(100, int(abs(trunk_diff) * 4)) if abs(trunk_diff) > 8.0 else 0,
        "detail": f"Trunk flexed {trunk_diff:+.1f}° outside baseline envelope."
    }
    
    # 3. Hip-Rotation Delay
    hip_diff = deviations.get("max_hip_rotation", 0.0)
    failures["Hip-Rotation Delay"] = {
        "active": hip_diff < -12.0,
        "severity": min(100, int(abs(hip_diff) * 2.5)) if hip_diff < -12.0 else 0,
        "detail": f"Hip rotation under-rotated by {abs(hip_diff):.1f}°."
    }

    # 4. Shoulder-Sequencing Breakdown
    sh_diff = deviations.get("max_shoulder_rotation", 0.0)
    failures["Shoulder-Sequencing Breakdown"] = {
        "active": abs(sh_diff) > 15.0,
        "severity": min(100, int(abs(sh_diff) * 2.0)) if abs(sh_diff) > 15.0 else 0,
        "detail": f"Shoulder orientation deviated by {sh_diff:+.1f}°."
    }

    # 5. Landing Imbalance (Arm/Kinetic chain proxy)
    arm_diff = deviations.get("avg_arm_extension", 0.0)
    failures["Landing Imbalance"] = {
        "active": abs(arm_diff) > 12.0,
        "severity": min(100, int(abs(arm_diff) * 3.0)) if abs(arm_diff) > 12.0 else 0,
        "detail": f"Arm extension angle deviated by {arm_diff:+.1f}° during release."
    }

    # Explainable AI Construction
    top_contributors = sorted(z_scores.items(), key=lambda x: x[1], reverse=True)[:2]
    xai_reasons = []
    for feat, z in top_contributors:
        diff = deviations[feat]
        direction = "increased" if diff > 0 else "decreased"
        xai_reasons.append(f"{feat.replace('_', ' ')} {direction} by {abs(diff):.1f}° (z-score: {z:.2f})")
        
    xai_summary = f"BSI score is {bsi:.1f}/100. Primary drivers: " + ", ".join(xai_reasons) + "."

    # Counterfactual Recommendation
    recs = []
    for feat, z in top_contributors:
        if z > 1.0:
            m_key = mapping[feat][0]
            target_val = bsp_summary[m_key]
            curr_val = delivery_metrics[feat]
            pred_bsi_gain = min(100.0, bsi + (z * 10.0))
            recs.append({
                "feature": feat,
                "current": curr_val,
                "target_envelope": f"{target_val - 2.5:.1f}° to {target_val + 2.5:.1f}°",
                "recommendation": f"Adjust {feat.replace('_', ' ')} from {curr_val:.1f}° towards baseline {target_val:.1f}°",
                "predicted_bsi": pred_bsi_gain
            })

    return {
        "bsi": bsi,
        "deviations": deviations,
        "z_scores": z_scores,
        "failures": failures,
        "xai_summary": xai_summary,
        "recommendations": recs
    }

# ==========================================
# STREAMLIT USER INTERFACE
# ==========================================

st.title("CricketGuardian AI")
st.caption("Camera-Only Personalized Bowling Stability Assessment & Intervention Engine")

app_mode = st.sidebar.radio(
    "Select System Operational Phase",
    ["Calibration Phase (Profile Baseline)", "Analyze Phase (Stability Assessment)", "AI Coach Assistant"]
)

# ------------------------------------------
# 1. CALIBRATION PHASE
# ------------------------------------------
if app_mode == "Calibration Phase (Profile Baseline)":
    st.header("Calibration Phase: Construct Personalized BSP Baseline")
    st.write(
        "Upload multiple stable bowling delivery videos. The system will detect keypoints, draw the biomechanical skeleton, "
        "extract delivery-level joint metrics, and synthesize your **Personalized Bowling Stability Profile (BSP)**."
    )

    uploaded_files = st.file_uploader(
        "Upload Calibration Delivery Video(s)",
        type=["mp4", "mov", "avi"],
        accept_multiple_files=True,
        key="calib_uploader"
    )

    if uploaded_files:
        st.info(f"Loaded {len(uploaded_files)} calibration video(s). Click process to extract features.")
        
        if st.button("Process Deliveries & Build BSP Profile", type="primary"):
            st.session_state.calibration_metrics_history = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing Calibration Video {idx + 1}/{len(uploaded_files)}: {uploaded_file.name}...")
                
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                tfile.write(uploaded_file.read())
                video_path = tfile.name
                
                initial_bowler_bbox = detect_bowler_initial_bbox(video_path, pose_model, scan_frames=15)
                
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                temp_raw_path = os.path.join(tempfile.gettempdir(), f"calib_raw_{idx}.mp4")
                web_h264_path = os.path.join(tempfile.gettempdir(), f"calib_annotated_{idx}.mp4")
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(temp_raw_path, fourcc, fps, (width, height))
                
                delivery_frames_metrics = []
                tracked_bbox = initial_bowler_bbox
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    results = pose_model(frame, verbose=False)
                    if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        conf_scores = results[0].boxes.conf.cpu().numpy() if results[0].boxes.conf is not None else np.ones(len(boxes)) * 0.90
                        
                        if tracked_bbox is None:
                            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                            best_idx = int(np.argmax(areas * conf_scores))
                        else:
                            prev_center = np.array([
                                (tracked_bbox[0] + tracked_bbox[2]) / 2.0,
                                (tracked_bbox[1] + tracked_bbox[3]) / 2.0
                            ])
                            curr_centers = np.column_stack([
                                (boxes[:, 0] + boxes[:, 2]) / 2.0,
                                (boxes[:, 1] + boxes[:, 3]) / 2.0
                            ])
                            distances = np.linalg.norm(curr_centers - prev_center, axis=1)
                            best_idx = int(np.argmin(distances))
                        
                        tracked_bbox = boxes[best_idx]
                        conf_val = float(conf_scores[best_idx])
                        
                        keypoints_xy = results[0].keypoints.xy[best_idx].cpu().numpy()
                        keypoints_conf = results[0].keypoints.conf[best_idx].cpu().numpy()
                        
                        annotated_frame = draw_custom_skeleton(frame, tracked_bbox, keypoints_xy, keypoints_conf, bowler_id=1, conf_val=conf_val)
                        f_metrics = extract_frame_metrics(keypoints_xy, keypoints_conf)
                        delivery_frames_metrics.append(f_metrics)
                    else:
                        annotated_frame = frame
                        
                    out.write(annotated_frame)
                    
                cap.release()
                out.release()
                
                convert_to_h264(temp_raw_path, web_h264_path)
                
                st.subheader(f"Calibration Delivery #{idx + 1}: {uploaded_file.name}")
                with open(web_h264_path, "rb") as video_file:
                    st.video(video_file.read())
                
                df_delivery = pd.DataFrame(delivery_frames_metrics)
                if not df_delivery.empty:
                    summary_delivery = {
                        "delivery_id": idx + 1,
                        "min_knee_flexion": df_delivery["front_knee_angle"].min(),
                        "max_trunk_flexion": df_delivery["trunk_flexion"].max(),
                        "max_shoulder_rotation": df_delivery["shoulder_angle"].max(),
                        "max_hip_rotation": df_delivery["hip_angle"].max(),
                        "avg_arm_extension": df_delivery["arm_extension_angle"].mean()
                    }
                    st.session_state.calibration_metrics_history.append(summary_delivery)
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
                
            status_text.text("All calibration deliveries processed successfully!")
            
            if st.session_state.calibration_metrics_history:
                df_all = pd.DataFrame(st.session_state.calibration_metrics_history)
                
                bsp_summary = {
                    "front_knee_angle_mean": float(df_all["min_knee_flexion"].mean()),
                    "front_knee_angle_std": float(df_all["min_knee_flexion"].std() or 1.0),
                    "trunk_flexion_mean": float(df_all["max_trunk_flexion"].mean()),
                    "trunk_flexion_std": float(df_all["max_trunk_flexion"].std() or 1.0),
                    "shoulder_rotation_mean": float(df_all["max_shoulder_rotation"].mean()),
                    "shoulder_rotation_std": float(df_all["max_shoulder_rotation"].std() or 1.0),
                    "hip_rotation_mean": float(df_all["max_hip_rotation"].mean()),
                    "hip_rotation_std": float(df_all["max_hip_rotation"].std() or 1.0),
                    "arm_extension_mean": float(df_all["avg_arm_extension"].mean()),
                    "arm_extension_std": float(df_all["avg_arm_extension"].std() or 1.0),
                }
                
                st.session_state.bsp_profile = {
                    "deliveries_analyzed": len(uploaded_files),
                    "summary_stats": bsp_summary,
                    "raw_history": df_all.to_dict(orient="records")
                }
                
                st.markdown("---")
                st.success("Personalized Bowling Stability Profile (BSP) Generated & Saved!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("### Consolidated BSP Baseline Metrics")
                    st.dataframe(pd.DataFrame([bsp_summary]))
                with col2:
                    st.write("### Delivery Breakdown History")
                    st.dataframe(df_all)

# ------------------------------------------
# 2. ANALYZE PHASE
# ------------------------------------------
elif app_mode == "Analyze Phase (Stability Assessment)":
    st.header("Delivery Analysis Phase")
    
    if st.session_state.bsp_profile is None:
        st.warning("No Personalized Bowling Stability Profile (BSP) found! Please complete the Calibration Phase first.")
    else:
        st.success(f"Active BSP Baseline Loaded (Generated from {st.session_state.bsp_profile['deliveries_analyzed']} calibration deliveries).")
        
        with st.expander("View Active BSP Reference Baseline"):
            st.json(st.session_state.bsp_profile["summary_stats"])

        st.markdown("---")
        st.subheader("Upload Deliveries for Assessment")
        
        eval_files = st.file_uploader(
            "Upload Assessment Delivery Video(s)",
            type=["mp4", "mov", "avi"],
            accept_multiple_files=True,
            key="eval_uploader"
        )
        
        if eval_files and st.button("Run Comprehensive Assessment", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, eval_file in enumerate(eval_files):
                status_text.text(f"Evaluating Delivery {idx + 1}/{len(eval_files)}: {eval_file.name}...")
                
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                tfile.write(eval_file.read())
                video_path = tfile.name
                
                initial_bowler_bbox = detect_bowler_initial_bbox(video_path, pose_model, scan_frames=15)
                
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                temp_raw_path = os.path.join(tempfile.gettempdir(), f"eval_raw_{idx}.mp4")
                web_h264_path = os.path.join(tempfile.gettempdir(), f"eval_annotated_{idx}.mp4")
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(temp_raw_path, fourcc, fps, (width, height))
                
                delivery_frames_metrics = []
                tracked_bbox = initial_bowler_bbox
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    results = pose_model(frame, verbose=False)
                    if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        conf_scores = results[0].boxes.conf.cpu().numpy() if results[0].boxes.conf is not None else np.ones(len(boxes)) * 0.90
                        
                        if tracked_bbox is None:
                            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                            best_idx = int(np.argmax(areas * conf_scores))
                        else:
                            prev_center = np.array([
                                (tracked_bbox[0] + tracked_bbox[2]) / 2.0,
                                (tracked_bbox[1] + tracked_bbox[3]) / 2.0
                            ])
                            curr_centers = np.column_stack([
                                (boxes[:, 0] + boxes[:, 2]) / 2.0,
                                (boxes[:, 1] + boxes[:, 3]) / 2.0
                            ])
                            distances = np.linalg.norm(curr_centers - prev_center, axis=1)
                            best_idx = int(np.argmin(distances))
                        
                        tracked_bbox = boxes[best_idx]
                        conf_val = float(conf_scores[best_idx])
                        
                        keypoints_xy = results[0].keypoints.xy[best_idx].cpu().numpy()
                        keypoints_conf = results[0].keypoints.conf[best_idx].cpu().numpy()
                        
                        annotated_frame = draw_custom_skeleton(frame, tracked_bbox, keypoints_xy, keypoints_conf, bowler_id=1, conf_val=conf_val)
                        f_metrics = extract_frame_metrics(keypoints_xy, keypoints_conf)
                        delivery_frames_metrics.append(f_metrics)
                    else:
                        annotated_frame = frame
                        
                    out.write(annotated_frame)
                    
                cap.release()
                out.release()
                
                convert_to_h264(temp_raw_path, web_h264_path)
                
                df_delivery = pd.DataFrame(delivery_frames_metrics)
                if not df_delivery.empty:
                    del_metrics = {
                        "min_knee_flexion": float(df_delivery["front_knee_angle"].min()),
                        "max_trunk_flexion": float(df_delivery["trunk_flexion"].max()),
                        "max_shoulder_rotation": float(df_delivery["shoulder_angle"].max()),
                        "max_hip_rotation": float(df_delivery["hip_angle"].max()),
                        "avg_arm_extension": float(df_delivery["arm_extension_angle"].mean())
                    }
                    
                    assessment = calculate_bsi_and_failures(del_metrics, st.session_state.bsp_profile["summary_stats"])
                    
                    record = {
                        "delivery_num": len(st.session_state.analysis_history) + 1,
                        "filename": eval_file.name,
                        "video_path": web_h264_path,
                        "metrics": del_metrics,
                        "bsi": assessment["bsi"],
                        "failures": assessment["failures"],
                        "xai": assessment["xai_summary"],
                        "recommendations": assessment["recommendations"]
                    }
                    st.session_state.analysis_history.append(record)
                    
                progress_bar.progress((idx + 1) / len(eval_files))
                
            status_text.text("Assessment completed for all uploaded deliveries!")

        # Display Analysis Dashboard Results
        if st.session_state.analysis_history:
            st.markdown("---")
            st.subheader("Assessment Dashboard Results")
            
            # BSI Sequential Trend Graph
            history_df = pd.DataFrame([
                {"Delivery": r["delivery_num"], "BSI": r["bsi"], "Filename": r["filename"]}
                for r in st.session_state.analysis_history
            ])
            
            st.write("### Sequential Bowling Stability Index (BSI) Drift Trend")
            st.line_chart(history_df, x="Delivery", y="BSI")
            
            # Breakdown per Delivery
            for record in reversed(st.session_state.analysis_history):
                st.markdown(f"#### Delivery #{record['delivery_num']}: {record['filename']}")
                
                c1, c2 = st.columns([1, 1])
                with c1:
                    if os.path.exists(record["video_path"]):
                        with open(record["video_path"], "rb") as vf:
                            st.video(vf.read())
                
                with c2:
                    st.metric("Bowling Stability Index (BSI)", f"{record['bsi']:.1f} / 100")
                    st.info(f"**Explainable AI Analysis:**\n{record['xai']}")
                    
                    # Display Failure Modes
                    st.write("**Detected Biomechanical Failure Modes:**")
                    fail_found = False
                    for f_name, f_data in record["failures"].items():
                        if f_data["active"]:
                            fail_found = True
                            st.error(f"⚠️ **{f_name}** (Severity: {f_data['severity']}/100)\n{f_data['detail']}")
                    if not fail_found:
                        st.success("No critical failure modes detected for this delivery.")

                # Recommendations & Closed-Loop Verification
                if record["recommendations"]:
                    st.write("**Personalized Counterfactual Recommendations:**")
                    for rec_idx, rec in enumerate(record["recommendations"]):
                        st.warning(
                            f"💡 {rec['recommendation']} | Target Envelope: `{rec['target_envelope']}` | "
                            f"Predicted BSI Improvement: **{rec['predicted_bsi']:.1f}**"
                        )
                        
                        # Unique element key using delivery_num, feature name, and index
                        unique_btn_key = f"verify_{record['delivery_num']}_{rec['feature']}_{rec_idx}"
                        
                        if st.button(
                            f"Mark Correction Attempted ({rec['feature'].replace('_', ' ').title()})",
                            key=unique_btn_key
                        ):
                            st.session_state.verification_log.append({
                                "delivery_num": record['delivery_num'],
                                "feature": rec['feature'],
                                "predicted": rec['predicted_bsi'],
                                "actual_prev": record['bsi']
                            })
                            st.success(f"Intervention logged for {rec['feature']}! Upload the next delivery to perform closed-loop verification.")

                st.markdown("---")

            # Verification Results Display
            if st.session_state.verification_log and len(st.session_state.analysis_history) > 1:
                st.subheader("Closed-Loop Intervention Verification")
                v_df = []
                for v in st.session_state.verification_log:
                    curr_del_num = v["delivery_num"]
                    if curr_del_num < len(st.session_state.analysis_history):
                        next_del = st.session_state.analysis_history[curr_del_num]
                        v_df.append({
                            "Intervention Delivery": curr_del_num,
                            "Target Feature": v.get("feature", "N/A"),
                            "Original BSI": v["actual_prev"],
                            "Predicted BSI": v["predicted"],
                            "Verified Subsequent BSI": next_del["bsi"],
                            "Outcome": "Effective ✅" if next_del["bsi"] > v["actual_prev"] else "Ineffective ❌"
                        })
                if v_df:
                    st.dataframe(pd.DataFrame(v_df))

# ------------------------------------------
# 3. AI COACH ASSISTANT
# ------------------------------------------
elif app_mode == "AI Coach Assistant":
    st.header("AI Coach Assistant")
    st.write("Ask natural-language questions grounded in your actual BSP, BSI trends, and biomechanical analysis results.")
    
    if st.session_state.bsp_profile is None:
        st.warning("Please complete the Calibration Phase first to give the AI Coach context regarding your mechanics.")
    else:
        # Pre-built Prompt Shortcuts
        st.write("**Quick Coaching Questions:**")
        q_cols = st.columns(3)
        q_input = None
        
        if q_cols[0].button("Why did my BSI decrease?"):
            q_input = "Why did my BSI decrease?"
        if q_cols[1].button("What is my biggest mechanical problem?"):
            q_input = "What is my biggest mechanical problem?"
        if q_cols[2].button("Did my previous correction work?"):
            q_input = "Did my previous correction work?"
            
        user_query = st.chat_input("Ask your AI Coach a question...") or q_input
        
        # Render Chat Log
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["text"])
                
        if user_query:
            st.session_state.chat_history.append({"role": "user", "text": user_query})
            with st.chat_message("user"):
                st.write(user_query)
                
            # Grounded Response Logic
            with st.chat_message("assistant"):
                latest_analysis = st.session_state.analysis_history[-1] if st.session_state.analysis_history else None
                bsp_stats = st.session_state.bsp_profile["summary_stats"]
                
                response = ""
                q_lower = user_query.lower()
                
                if "bsi decrease" in q_lower or "why did my bsi" in q_lower:
                    if latest_analysis:
                        response = f"In your latest delivery (#{latest_analysis['delivery_num']}), your BSI was {latest_analysis['bsi']:.1f}. {latest_analysis['xai']}"
                    else:
                        response = "No assessment deliveries analyzed yet. Upload a video in the Analyze Phase to see BSI changes."
                        
                elif "problem" in q_lower or "issue" in q_lower or "focus" in q_lower:
                    if latest_analysis and latest_analysis["failures"]:
                        active_fails = [k for k, v in latest_analysis["failures"].items() if v["active"]]
                        if active_fails:
                            response = f"Your primary mechanical bottleneck right now is **{active_fails[0]}**. Detail: {latest_analysis['failures'][active_fails[0]]['detail']}"
                        else:
                            response = "Your mechanics are currently well-aligned with your baseline profile. Focus on maintaining your run-up rhythm!"
                    else:
                        response = "Your baseline mechanics look solid. Run an assessment video to detect emerging issues."
                        
                elif "correction work" in q_lower or "verification" in q_lower:
                    if len(st.session_state.analysis_history) >= 2:
                        prev = st.session_state.analysis_history[-2]
                        curr = st.session_state.analysis_history[-1]
                        diff = curr["bsi"] - prev["bsi"]
                        if diff > 0:
                            response = f"Yes! Your BSI improved by +{diff:.1f} points (from {prev['bsi']:.1f} to {curr['bsi']:.1f}). The adjustment was effective."
                        else:
                            response = f"Your BSI dropped by {abs(diff):.1f} points between delivery #{prev['delivery_num']} and #{curr['delivery_num']}. Focus on bringing your front knee angle back into the stable envelope."
                    else:
                        response = "I need at least two evaluated deliveries to verify if your correction worked."
                else:
                    response = (
                        f"Based on your BSP profile baseline (Mean Knee Angle: {bsp_stats.get('front_knee_angle_mean', 0):.1f}°, "
                        f"Mean Trunk Flexion: {bsp_stats.get('trunk_flexion_mean', 0):.1f}°), your movements are mapped against your own historical capabilities. "
                        "Keep your delivery focus within your personalized stability envelope!"
                    )
                
                st.write(response)
                st.session_state.chat_history.append({"role": "assistant", "text": response})

