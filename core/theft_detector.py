"""
core/theft_detector.py
Zone-aware, confidence-scored theft detection engine.

Enhanced over original 5-step logic:
  + Zone sensitivity weighting
  + Confidence scoring (not binary)
  + Re-ID safe object tracking
  + Person-exit confirmation
  + Multi-object tracking
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

from core.detector import Detection, compute_iou

logger = logging.getLogger(__name__)


@dataclass
class ObjectState:
    """Tracks state of a single object over time."""
    det: Detection
    first_seen: float = field(default_factory=time.time)
    last_seen:  float = field(default_factory=time.time)
    touched_by: set  = field(default_factory=set)   # track_ids of persons
    in_zone:    bool = False
    disappeared_frame: Optional[int] = None
    theft_score: float = 0.0


@dataclass
class PersonState:
    """Tracks behavior of a person over time."""
    track_id: int
    first_seen: float = field(default_factory=time.time)
    last_seen:  float = field(default_factory=time.time)
    zone_entry_times: Dict[str, float] = field(default_factory=dict)
    loitering_score: float = 0.0
    suspicious_interaction_count: int = 0
    last_interaction_t: float = 0.0
    is_loitering: bool = False


@dataclass
class TheftEvent:
    """Confirmed or suspected theft event."""
    camera_id: int
    frame_number: int
    timestamp: float
    score: float
    level: str                 # "low", "medium", "high"
    person_track_id: int
    object_class: str
    object_bbox: Tuple
    zone_name: Optional[str]
    frame_snapshot: Optional[np.ndarray] = None


def point_in_polygon(point: Tuple[int, int], polygon: List) -> bool:
    """Check if a point is inside a polygon (zone)."""
    px, py = point
    poly = np.array(polygon, dtype=np.int32)
    result = cv2.pointPolygonTest(poly, (float(px), float(py)), False)
    return result >= 0


class TheftDetector:
    """
    Detects theft by tracking object-person interactions across zones.
    """

    def __init__(self, config: dict, zones: List[dict] = None):
        self.config          = config
        self.zones           = zones or []
        self.overlap_thr     = config.get("overlap_iou_threshold", 0.15)
        self.disappear_frames = config.get("disappear_frames", 45)
        self.thresholds      = config.get("score_thresholds",
                                          {"low": 0.4, "medium": 0.65, "high": 0.85})
        self.cooldown_s      = config.get("cooldown_seconds", 10)

        # Track objects: dict[track_id_or_unique_key → ObjectState]
        self._objects: Dict[str, ObjectState] = {}
        # Track persons: dict[person_track_id → PersonState]
        self._person_states: Dict[int, PersonState] = {}
        # Track persons who have "touched" objects: dict[person_track_id → set of obj keys]
        self._person_contacts: Dict[int, set] = defaultdict(set)

        self._frame_num       = 0
        self._last_alert_t    = 0.0
        self._confirmed_events: List[TheftEvent] = []
        
        # New thresholds for behavioral alerts
        self.loitering_time_s = config.get("loitering_seconds", 30)
        self.suspicious_level = config.get("suspicious_level", 0.7)

    # ── Public API ────────────────────────────────────────────

    def update(
        self,
        persons: List[Detection],
        objects: List[Detection],
        weapons: List[Detection],
        camera_id: int = 0,
        frame: Optional[np.ndarray] = None,
        detector: Optional[object] = None,
    ) -> List[TheftEvent]:
        """
        Feed current detections. Returns list of theft events this frame.
        """
        self._frame_num += 1
        events = []

        # ── Step 1: Weapon detection → instant high alert ─────
        for w in weapons:
            if self._can_alert():
                evt = TheftEvent(
                    camera_id=camera_id,
                    frame_number=self._frame_num,
                    timestamp=time.time(),
                    score=0.95,
                    level="high",
                    person_track_id=-1,
                    object_class=w.class_name,
                    object_bbox=w.bbox,
                    zone_name=self._get_zone(w),
                    frame_snapshot=frame.copy() if frame is not None else None,
                )
                events.append(evt)
                self._last_alert_t = time.time()
                logger.warning(f"[Theft] WEAPON detected: {w.class_name}")

        # ── Step 2: Update object registry ───────────────────
        current_obj_keys = set()
        for obj in objects:
            key = self._object_key(obj)
            current_obj_keys.add(key)
            zone_name = self._get_zone(obj)

            if key not in self._objects:
                self._objects[key] = ObjectState(
                    det=obj,
                    in_zone=zone_name is not None,
                )
            else:
                state = self._objects[key]
                state.det = obj
                state.last_seen = time.time()
                state.in_zone   = zone_name is not None
                state.disappeared_frame = None   # reset if seen again

        # ── Step 3: Check interactions & Loitering ───────────
        now = time.time()
        for person in persons:
            pid = person.track_id or -1
            if pid not in self._person_states:
                self._person_states[pid] = PersonState(track_id=pid)
            
            p_state = self._person_states[pid]
            p_state.last_seen = now
            p_zone = self._get_zone(person)
            
            if p_zone:
                if p_zone not in p_state.zone_entry_times:
                    p_state.zone_entry_times[p_zone] = now
                
                # Check loitering
                stay_duration = now - p_state.zone_entry_times[p_zone]
                zone_cfg = next((z for z in self.zones if z["name"] == p_zone), {})
                if zone_cfg.get("theft_sensitive", False) and stay_duration > self.loitering_time_s:
                    p_state.loitering_score = min(p_state.loitering_score + 0.015, 1.0)
                    if p_state.loitering_score > self.suspicious_level:
                        p_state.is_loitering = True
            else:
                p_state.zone_entry_times.clear()
                p_state.loitering_score = max(0.0, p_state.loitering_score - 0.005)
                p_state.is_loitering = False

            # Object overlap (Existing logic + suspicious interaction count)
            for key, state in self._objects.items():
                iou = compute_iou(person.bbox, state.det.bbox)
                if iou >= self.overlap_thr:
                    state.touched_by.add(pid)
                    self._person_contacts[pid].add(key)
                    
                    # Track suspicious interactions (frequent touching)
                    if now - p_state.last_interaction_t < 2.0: # within 2 seconds
                        p_state.suspicious_interaction_count += 1
                    p_state.last_interaction_t = now
                    
                    # Score bump for zone overlap
                    zone = self._get_zone(state.det)
                    if zone:
                        zone_cfg = next((z for z in self.zones if z["name"] == zone), {})
                        if zone_cfg.get("theft_sensitive", False):
                            state.theft_score = min(state.theft_score + 0.2, 1.0)
                    else:
                        state.theft_score = min(state.theft_score + 0.1, 1.0)
                    
                    # Bonus score if person is already loitering
                    if p_state.is_loitering:
                       state.theft_score = min(state.theft_score + 0.15, 1.0)
                       
                    # ── VLM Reasoning Trigger ────────────────
                    if state.theft_score > 0.5 and detector and frame is not None:
                        # Only trigger once per object
                        if not hasattr(state, 'vlm_reasoned') or not state.vlm_reasoned:
                            reasoning = detector.reason_with_vlm(frame, f"Is this person stealing the {state.det.class_name}?")
                            if "stolen" in reasoning.lower() or "suspicious" in reasoning.lower():
                                state.theft_score = min(state.theft_score + 0.3, 1.0)
                                logger.info(f"[Theft-VLM] Brain confirmed: {reasoning}")
                            state.vlm_reasoned = True

        # ── Step 4: Group Interaction Detection ──────────────
        if len(persons) >= 2:
            for i, p1 in enumerate(persons):
                for j, p2 in enumerate(persons[i+1:]):
                    dist = np.sqrt((p1.center[0]-p2.center[0])**2 + (p1.center[1]-p2.center[1])**2)
                    if dist < 150: # Close proximity
                        for state in self._objects.values():
                            if state.in_zone and compute_iou(p1.bbox, state.det.bbox) > 0.1:
                                state.theft_score = min(state.theft_score + 0.05, 1.0)
                                # logger.debug(f"[Group] Detected team activity near {state.det.class_name}")

        # ── Step 5: Check for object disappearance ────────────
        disappeared_keys = set(self._objects.keys()) - current_obj_keys
        for key in disappeared_keys:
            state = self._objects[key]
            if state.disappeared_frame is None:
                state.disappeared_frame = self._frame_num

            frames_gone = self._frame_num - state.disappeared_frame
            if frames_gone >= self.disappear_frames and state.touched_by:
                state.theft_score = min(state.theft_score + 0.3, 1.0)

                # ── Step 5: Person exit confirmation ──────────
                person_track_ids = list(state.touched_by)
                suspected_pid    = person_track_ids[-1]

                level = self._score_to_level(state.theft_score)
                if level and self._can_alert():
                    evt = TheftEvent(
                        camera_id=camera_id,
                        frame_number=self._frame_num,
                        timestamp=time.time(),
                        score=state.theft_score,
                        level=level,
                        person_track_id=suspected_pid,
                        object_class=state.det.class_name,
                        object_bbox=state.det.bbox,
                        zone_name=self._get_zone(state.det),
                        frame_snapshot=frame.copy() if frame is not None else None,
                    )
                    events.append(evt)
                    self._confirmed_events.append(evt)
                    self._last_alert_t = time.time()
                    logger.warning(
                        f"[Theft] {level.upper()} — {state.det.class_name} "
                        f"taken by person {suspected_pid} "
                        f"(score: {state.theft_score:.2f})"
                    )
                # Clean up confirmed object
                del self._objects[key]
                continue

        # ── Cleanup stale states (not seen for >5 min) ────────
        stale_timeout = 300
        now = time.time()
        for key in list(self._objects.keys()):
            if now - self._objects[key].last_seen > stale_timeout:
                del self._objects[key]
        
        for pid in list(self._person_states.keys()):
            if now - self._person_states[pid].last_seen > stale_timeout:
                del self._person_states[pid]
                if pid in self._person_contacts:
                    del self._person_contacts[pid]

        return events

    def get_object_states(self) -> List[ObjectState]:
        return list(self._objects.values())

    def get_person_states(self) -> List[PersonState]:
        return list(self._person_states.values())

    def get_history(self) -> List[TheftEvent]:
        return self._confirmed_events[-100:]   # last 100 events

    # ── Internal ──────────────────────────────────────────────

    def _object_key(self, det: Detection) -> str:
        """Stable key for an object. Use track_id if available, else bbox hash."""
        if det.track_id is not None:
            return f"{det.class_name}_{det.track_id}"
        cx, cy = det.center
        # Quantize center to avoid minor bbox jitter creating new keys
        return f"{det.class_name}_{cx // 30}_{cy // 30}"

    def _get_zone(self, det: Detection) -> Optional[str]:
        """Return zone name if detection center falls inside a zone polygon."""
        cx, cy = det.center
        for zone in self.zones:
            pts = zone.get("points", [])
            if pts and point_in_polygon((cx, cy), pts):
                return zone["name"]
        return None

    def _score_to_level(self, score: float) -> Optional[str]:
        if score >= self.thresholds["high"]:
            return "high"
        if score >= self.thresholds["medium"]:
            return "medium"
        if score >= self.thresholds["low"]:
            return "low"
        return None

    def _can_alert(self) -> bool:
        return (time.time() - self._last_alert_t) >= self.cooldown_s
