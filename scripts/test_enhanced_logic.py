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

# Append project root to sys.path
sys.path.append(os.getcwd())

from core.theft_detector import TheftDetector

def test_theft_logic():
    print("--- Testing Enhanced Theft & Loitering Logic ---")
    
    config = {
        "overlap_iou_threshold": 0.15,
        "disappear_frames": 10,
        "loitering_seconds": 2,
        "suspicious_level": 0.5,
        "score_thresholds": {"low": 0.3, "medium": 0.5, "high": 0.8}
    }
    
    zones = [
        {"name": "Sensitive Zone", "points": [[0,0], [200,0], [200,200], [0,200]], "theft_sensitive": True}
    ]
    
    detector = TheftDetector(config, zones)
    
    # 1. Simulate Person entering sensitive zone
    person = MockDetection([50, 50, 150, 150], "person", track_id=1)
    product = MockDetection([80, 80, 120, 120], "bottle", track_id=101)
    
    print("Step 1: Person enters zone and touches product...")
    events = detector.update(persons=[person], objects=[product], weapons=[])
    
    p_state = detector._person_states[1]
    o_state = detector._objects["bottle_101"]
    
    print(f"  Loitering Score: {p_state.loitering_score:.2f}")
    print(f"  Theft Score: {o_state.theft_score:.2f}")
    
    # 2. Simulate Loitering
    print("\nStep 2: Simulating loitering (waiting 3 seconds)...")
    time.sleep(3)
    events = detector.update(persons=[person], objects=[product], weapons=[])
    print(f"  Loitering Score: {p_state.loitering_score:.2f} (Suspicious: {p_state.is_loitering})")
    
    # 3. Simulate Suspicious Interactions (multiple touches)
    print("\nStep 3: Simulating multiple suspicious interactions...")
    for _ in range(5):
        time.sleep(0.5)
        detector.update(persons=[person], objects=[product], weapons=[])
    
    print(f"  Interaction Count: {p_state.suspicious_interaction_count}")
    print(f"  Theft Score: {o_state.theft_score:.2f}")
    
    # 4. Simulate Product Disappearance (Theft)
    print("\nStep 4: Product disappears while person is present...")
    for _ in range(12): # frames_gone >= disappear_frames (10)
        events = detector.update(persons=[person], objects=[], weapons=[])
        if events:
            print(f"  🚨 THEFT EVENT DETECTED! Level: {events[0].level.upper()}, Score: {events[0].score:.2f}")
            break

    print("\n--- Test Completed ---")

if __name__ == "__main__":
    test_theft_logic()
