import os
import shutil
import cv2
from ultralytics import YOLO

# Configuration
SOURCE_VIDEOS_DIR = "/Users/poovarasu/Desktop/dataset"  # Path to your Desktop dataset folder
DATASET_DIR = "cricket_dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)

# Step 1: Collect video files from /Users/poovarasu/Desktop/dataset
if not os.path.exists(SOURCE_VIDEOS_DIR):
    raise FileNotFoundError(f"Directory not found: {SOURCE_VIDEOS_DIR}. Please ensure the folder exists on your Desktop.")

supported_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
video_files = [f for f in os.listdir(SOURCE_VIDEOS_DIR) if f.lower().endswith(supported_extensions)]

# Sort video files numerically/alphabetically (handles 1.mp4, 2.mp4, etc.)
video_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

if not video_files:
    raise FileNotFoundError(f"No video files found in '{SOURCE_VIDEOS_DIR}'. Supported formats: {supported_extensions}")

print(f"Found {len(video_files)} video(s) in '{SOURCE_VIDEOS_DIR}': {video_files}")

# Step 2: Extract Frames from All Input Videos
total_frames = 0
for video_name in video_files:
    video_path = os.path.join(SOURCE_VIDEOS_DIR, video_name)
    video_prefix = os.path.splitext(video_name)[0]  # Extracts '1', '2', '3', etc.
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Saves files as vid1_frame_0000.jpg, vid2_frame_0000.jpg, etc.
        frame_filename = f"vid{video_prefix}_frame_{frame_count:04d}.jpg"
        frame_path = os.path.join(IMAGES_DIR, frame_filename)
        cv2.imwrite(frame_path, frame)
        
        frame_count += 1
        total_frames += 1

    cap.release()
    print(f"Extracted {frame_count} frames from '{video_name}'.")

print(f"Total extracted frames across all videos: {total_frames}")

# Step 3: Auto-Generate Keypoint Labels using YOLO11 Pose
print("\nGenerating pose keypoint labels with YOLO11...")
model = YOLO("yolo11n-pose.pt")

results = model.predict(
    source=IMAGES_DIR,
    save_txt=True,
    project=DATASET_DIR,
    name="temp_runs",
    exist_ok=True
)

# Step 4: Move generated .txt label files into cricket_dataset/labels/
temp_labels_dir = os.path.join(DATASET_DIR, "temp_runs", "labels")

if os.path.exists(temp_labels_dir):
    for label_file in os.listdir(temp_labels_dir):
        src_file = os.path.join(temp_labels_dir, label_file)
        dst_file = os.path.join(LABELS_DIR, label_file)
        shutil.move(src_file, dst_file)
    
    # Clean up temporary run directory
    shutil.rmtree(os.path.join(DATASET_DIR, "temp_runs"))
    print(f"Successfully moved {len(os.listdir(LABELS_DIR))} label files to '{LABELS_DIR}'.")

# Step 5: Generate data.yaml Configuration File
yaml_content = f"""path: {os.path.abspath(DATASET_DIR)}
train: images
val: images

kpt_shape: [17, 3]

names:
  0: person
"""

yaml_path = os.path.join(DATASET_DIR, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"Dataset config written to '{yaml_path}'.")