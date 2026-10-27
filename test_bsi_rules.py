import unittest
import numpy as np

def calculate_bsi_and_failures(delivery_metrics: dict, bsp_summary: dict) -> dict:
    deviations = {}
    
    mapping = {
        "min_knee_flexion": ("front_knee_angle_mean", "front_knee_angle_std"),
        "max_trunk_flexion": ("trunk_flexion_mean", "trunk_flexion_std")
    }

    total_z, count = 0.0, 0
    for feat, (m_key, std_key) in mapping.items():
        val = delivery_metrics.get(feat, np.nan)
        mean_val = bsp_summary.get(m_key, np.nan)
        std_val = bsp_summary.get(std_key, 1.0)
        
        if not np.isnan(val) and not np.isnan(mean_val):
            diff = val - mean_val
            z = abs(diff) / (std_val if std_val >= 0.1 else 1.0)
            deviations[feat] = diff
            total_z += z
            count += 1

    avg_z = (total_z / count) if count > 0 else 0.0
    bsi = max(0.0, min(100.0, 100.0 - (avg_z * 15.0)))

    knee_diff = deviations.get("min_knee_flexion", 0.0)
    failures = {
        "Front-Foot Collapse": {
            "active": knee_diff < -10.0,
            "severity": min(100, int(abs(knee_diff) * 3)) if knee_diff < -10.0 else 0
        }
    }

    return {"bsi": bsi, "failures": failures}

class TestBSIRules(unittest.TestCase):
    def setUp(self):
        self.bsp_summary = {
            "front_knee_angle_mean": 150.0,
            "front_knee_angle_std": 2.0,
            "trunk_flexion_mean": 30.0,
            "trunk_flexion_std": 1.5
        }

    def test_ideal_delivery(self):
        ideal_metrics = {"min_knee_flexion": 150.0, "max_trunk_flexion": 30.0}
        res = calculate_bsi_and_failures(ideal_metrics, self.bsp_summary)
        self.assertEqual(res["bsi"], 100.0)
        self.assertFalse(res["failures"]["Front-Foot Collapse"]["active"])

    def test_knee_collapse_perturbation(self):
        # Inject -15.0° knee collapse perturbation
        perturbed_metrics = {"min_knee_flexion": 135.0, "max_trunk_flexion": 30.0}
        res = calculate_bsi_and_failures(perturbed_metrics, self.bsp_summary)
        
        self.assertAlmostEqual(res["bsi"], 43.75, delta=0.01)
        self.assertTrue(res["failures"]["Front-Foot Collapse"]["active"])
        self.assertEqual(res["failures"]["Front-Foot Collapse"]["severity"], 45)

if __name__ == "__main__":
    unittest.main()