import numpy as np
import pytest
from vcount.visits import Visits, Event, Visit

def test_entry_exit_lifecycle():
    visits = Visits(exit_grace_s=2.0)
    bbox1 = np.array([10, 10, 50, 50])
    crop1 = np.zeros((40, 40, 3), dtype=np.uint8)

    # First sighting at t=1.0: should generate an entry event
    ev1 = visits.seen(face_id=1, t=1.0, bbox=bbox1, crop=crop1,
                      entry_t=1.0, entry_bbox=bbox1, entry_crop=crop1)
    assert ev1 is not None
    assert ev1.event == "entry"
    assert ev1.face_id == 1
    assert ev1.video_time_s == 1.0
    assert np.array_equal(ev1.bbox, bbox1)

    # Expiry at t=2.5 (grace period 2.0s not yet passed, 2.5 - 1.0 = 1.5 <= 2.0)
    assert visits.expire(t=2.5) == []

    # Expiry at t=3.5 (3.5 - 1.0 = 2.5 > 2.0): visit expires
    closed = visits.expire(t=3.5)
    assert len(closed) == 1
    ev_exit = closed[0]
    assert ev_exit.event == "exit"
    assert ev_exit.face_id == 1
    assert ev_exit.video_time_s == 1.0  # exit timestamp is at last sighting t=1.0
    assert len(visits.open) == 0

def test_duplicate_event_prevention():
    visits = Visits(exit_grace_s=2.0)
    bbox1 = np.array([10, 10, 50, 50])
    crop1 = np.zeros((40, 40, 3), dtype=np.uint8)

    # Sighting at t=1.0 opens visit
    ev_entry = visits.seen(face_id=1, t=1.0, bbox=bbox1, crop=crop1,
                           entry_t=1.0, entry_bbox=bbox1, entry_crop=crop1)
    assert ev_entry is not None

    # Subsequent sightings during active visit MUST NOT produce duplicate entries
    for t_step in [1.2, 1.4, 1.8, 2.2]:
        ev_sub = visits.seen(face_id=1, t=t_step, bbox=bbox1, crop=crop1,
                             entry_t=1.0, entry_bbox=bbox1, entry_crop=crop1)
        assert ev_sub is None, f"Duplicate entry produced at t={t_step}"
    
    assert visits.open[1].last_t == 2.2

    # Still open at t=3.0 (3.0 - 2.2 = 0.8 <= 2.0)
    assert visits.expire(t=3.0) == []

    # Expires at t=4.5 (4.5 - 2.2 = 2.3 > 2.0)
    closed = visits.expire(t=4.5)
    assert len(closed) == 1
    assert closed[0].video_time_s == 2.2  # exit at last sighting

def test_visitor_reidentification_and_reentry():
    visits = Visits(exit_grace_s=1.0)
    bbox = np.array([20, 20, 60, 60])
    crop = np.zeros((40, 40, 3), dtype=np.uint8)

    # Visit 1: enters at t=1.0, exits after t=2.5
    ev1 = visits.seen(1, 1.0, bbox, crop, 1.0, bbox, crop)
    assert ev1.event == "entry"
    closed1 = visits.expire(2.5)
    assert len(closed1) == 1
    assert closed1[0].event == "exit"
    assert closed1[0].face_id == 1

    # Re-entry: same face_id seen again at t=10.0
    ev2 = visits.seen(1, 10.0, bbox, crop, 10.0, bbox, crop)
    assert ev2 is not None
    assert ev2.event == "entry"
    assert ev2.face_id == 1
    assert ev2.video_time_s == 10.0

    # Exits again at t=12.0
    closed2 = visits.expire(12.0)
    assert len(closed2) == 1
    assert closed2[0].event == "exit"
    assert closed2[0].video_time_s == 10.0

def test_close_all():
    visits = Visits(exit_grace_s=5.0)
    bbox = np.array([0, 0, 10, 10])
    crop = np.zeros((10, 10, 3), dtype=np.uint8)

    visits.seen(1, 1.0, bbox, crop, 1.0, bbox, crop)
    visits.seen(2, 2.0, bbox, crop, 2.0, bbox, crop)
    assert len(visits.open) == 2

    # Close all remaining at shutdown
    closed = visits.close_all()
    assert len(closed) == 2
    fids = {ev.face_id for ev in closed}
    assert fids == {1, 2}
    assert all(ev.event == "exit" for ev in closed)
    assert len(visits.open) == 0
