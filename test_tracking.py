import unittest
import numpy as np

def detect_bowler_initial_bbox(simulated_frames: list, scan_frames: int = 15) -> list:
    if not simulated_frames:
        return None, 0.0

    frame_0_boxes = simulated_frames[0]
    frame_N_boxes = simulated_frames[min(scan_frames - 1, len(simulated_frames) - 1)]

    max_displacement = -1.0
    best_bbox = None

    for b0 in frame_0_boxes:
        c0 = np.array([(b0[0] + b0[2]) / 2.0, (b0[1] + b0[3]) / 2.0])
        cN_list = np.column_stack([
            (frame_N_boxes[:, 0] + frame_N_boxes[:, 2]) / 2.0,
            (frame_N_boxes[:, 1] + frame_N_boxes[:, 3]) / 2.0
        ])
        distances = np.linalg.norm(cN_list - c0, axis=1)
        min_dist = np.min(distances)
        
        if min_dist > max_displacement:
            max_displacement = min_dist
            best_bbox = b0

    return best_bbox, max_displacement

class TestBoundingBoxDrift(unittest.TestCase):
    def test_bowler_isolation_from_stationary_persons(self):
        # Frame 0: Bounding boxes [x1, y1, x2, y2]
        umpire_f0 = np.array([100, 200, 150, 400])   # Stationary Umpire
        bowler_f0 = np.array([300, 200, 350, 400])   # Dynamic Bowler
        frame_0 = np.array([umpire_f0, bowler_f0])

        # Frame 14: Bowler approaches pitch, umpire stays nearly still
        umpire_f14 = np.array([101, 200, 151, 400])  # Jitter ~1px
        bowler_f14 = np.array([500, 200, 550, 400])  # Displacement ~200px
        frame_14 = np.array([umpire_f14, bowler_f14])

        simulated_sequence = [frame_0] + [frame_0]*13 + [frame_14]
        selected_bbox, displacement = detect_bowler_initial_bbox(simulated_sequence)

        np.testing.assert_array_equal(selected_bbox, bowler_f0)
        self.assertGreater(displacement, 150.0)

if __name__ == "__main__":
    unittest.main()