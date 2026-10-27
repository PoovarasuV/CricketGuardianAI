import unittest
import numpy as np

def calculate_angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    # Check for zero-length vectors to avoid division by zero safely
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
        
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return float(np.degrees(angle))

def extract_frame_metrics(keypoints_xy: np.ndarray, confs: np.ndarray) -> dict:
    metrics = {}
    r_hip, r_knee, r_ankle = keypoints_xy[12], keypoints_xy[14], keypoints_xy[16]
    if confs[12] > 0.4 and confs[14] > 0.4 and confs[16] > 0.4:
        metrics["front_knee_angle"] = calculate_angle_2d(r_hip, r_knee, r_ankle)
    else:
        metrics["front_knee_angle"] = np.nan
    return metrics

class TestKeypointGeometricCalculations(unittest.TestCase):
    def test_right_angle_triangle(self):
        a = np.array([0.0, 1.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 0.0])
        angle = calculate_angle_2d(a, b, c)
        self.assertAlmostEqual(angle, 90.0, delta=0.01)

    def test_straight_line_angle(self):
        a = np.array([0.0, 1.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, -1.0])
        angle = calculate_angle_2d(a, b, c)
        self.assertAlmostEqual(angle, 180.0, delta=0.01)

    def test_confidence_threshold_fallback(self):
        dummy_kps = np.zeros((17, 2))
        dummy_confs = np.array([0.9] * 17)
        dummy_confs[14] = 0.35  # Confidence drops below 0.40 threshold
        
        metrics = extract_frame_metrics(dummy_kps, dummy_confs)
        self.assertTrue(np.isnan(metrics["front_knee_angle"]))

if __name__ == "__main__":
    unittest.main()