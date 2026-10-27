import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO

# Load model
model = YOLO("yolo11n-pose.pt")

# Run accuracy evaluation without plotting to bypass multi-thread conflict
metrics = model.val(data="cricket_dataset/data.yaml", plots=False)

# Print Key Accuracy Metrics
print("\n=== POSE ESTIMATION ACCURACY METRICS ===")
print(f"Box mAP@50:     {metrics.box.map50 * 100:.2f}%")
print(f"Box mAP@50-95:  {metrics.box.map * 100:.2f}%")
print(f"Pose mAP@50:    {metrics.pose.map50 * 100:.2f}%")
print(f"Pose mAP@50-95: {metrics.pose.map * 100:.2f}%")