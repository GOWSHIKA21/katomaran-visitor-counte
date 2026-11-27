import numpy as np
import pytest
from vcount.tracker import Tracker, iou
from vcount.detector import Detection

def test_iou_math():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10]], dtype=float)
    # Perfect overlap: IoU = 1.0
    assert pytest.approx(iou(a, b)[0, 0], 1e-4) == 1.0

    # Half overlap: (0,0,10,10) and (5,0,15,10) -> inter=50, union=150 -> 1/3
    c = np.array([[5, 0, 15, 10]], dtype=float)
    assert pytest.approx(iou(a, c)[0, 0], 1e-4) == 1.0 / 3.0

    # No overlap: (0,0,10,10) and (20,20,30,30)
    d = np.array([[20, 20, 30, 30]], dtype=float)
    assert pytest.approx(iou(a, d)[0, 0], 1e-4) == 0.0

def test_tracker_lifecycle():
    tracker = Tracker(max_age_s=1.0, iou_threshold=0.3)
    kps = np.zeros((5, 2), dtype=float)

    # Frame 1 at t=0.0: new detection
    d1 = Detection(bbox=np.array([10, 10, 50, 50]), score=0.9, kps=kps)
    matched, new, removed = tracker.update([d1], t=0.0)
    assert len(matched) == 0
    assert len(new) == 1
    assert len(removed) == 0
    t_id = new[0].track_id

    # Frame 2 at t=0.1: slight shift, should match existing track
    d2 = Detection(bbox=np.array([12, 12, 52, 52]), score=0.88, kps=kps)
    matched, new, removed = tracker.update([d2], t=0.1)
    assert len(matched) == 1
    assert matched[0].track_id == t_id
    assert len(new) == 0
    assert len(removed) == 0

    # Frame 3 at t=0.5: no detection (missed frame)
    matched, new, removed = tracker.update([], t=0.5)
    assert len(matched) == 0
    assert len(new) == 0
    assert len(removed) == 0
    assert len(tracker.tracks) == 1

    # Frame 4 at t=1.2: gap is 1.2 - 0.1 = 1.1s > max_age_s (1.0s), track should be removed
    matched, new, removed = tracker.update([], t=1.2)
    assert len(removed) == 1
    assert removed[0].track_id == t_id
    assert len(tracker.tracks) == 0
