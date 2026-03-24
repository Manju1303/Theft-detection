import sys
import os
import time
import numpy as np

# Mocking Detection for testing logic
class MockDetection:
    def __init__(self, bbox, class_name, track_id=None):
        self.bbox = bbox
        self.class_name = class_name
        self.track_id = track_id
        self.center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        self.is_weapon = "weapon" in class_name.lower()
        self.confidence = 0.9

# Mock Detector to test VLM reasoning
class MockDetector:
    def reason_with_vlm(self, frame, prompt):
        print(f"  [VLM Triggered] Brain reasoning about: '{prompt}'")
        return "The behavior is SUSPICIOUS. Intent of theft is likely."

# Append project root to sys.path
sys.path.append(os.getcwd())

from core.theft_detector import TheftDetector

def test_advanced_logic():
    print("--- Testing Advanced 'Brain' Features (VLM + Group) ---")
    
    config = {
        "overlap_iou_threshold": 0.15,
        "disappear_frames": 10,
        "loitering_seconds": 2,
        "suspicious_level": 0.5,
        "score_thresholds": {"low": 0.3, "medium": 0.5, "high": 0.8}
    }
    
    zones = [
        {"name": "VIP Zone", "points": [[0,0], [500,0], [500,500], [0,500]], "theft_sensitive": True}
    ]
    
    detector_logic = TheftDetector(config, zones)
    mock_brain = MockDetector()
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # 1. Test VLM Reasoning Trigger
    print("\n[Test 1] VLM Reasoning Trigger")
    # Higher overlap: product is now 40% of person's area
    person = MockDetection([100, 100, 200, 200], "person", track_id=1)
    product = MockDetection([120, 120, 180, 180], "luxury watch", track_id=101)
    
    # Simulate enough interactions to reach score > 0.5
    for i in range(4):
        detector_logic.update(persons=[person], objects=[product], weapons=[], frame=frame, detector=mock_brain)
    
    o_state = detector_logic._objects["luxury watch_101"]
    print(f"  Theft Score after VLM: {o_state.theft_score:.2f}")
    
    # 2. Test Group Interaction Detection
    print("\n[Test 2] Group Interaction Detection")
    person2 = MockDetection([110, 110, 210, 210], "person", track_id=2) # Close to person 1
    
    pre_score = o_state.theft_score
    detector_logic.update(persons=[person, person2], objects=[product], weapons=[], frame=frame, detector=mock_brain)
    post_score = o_state.theft_score
    
    print(f"  Theft Score before group: {pre_score:.2f}")
    print(f"  Theft Score after group: {post_score:.2f}")
    if post_score > pre_score:
        print("  Group synergy detected!")

    print("\n--- Advanced Verification Completed ---")

if __name__ == "__main__":
    test_advanced_logic()
