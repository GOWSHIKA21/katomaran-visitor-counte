import json
import sqlite3
import numpy as np
import cv2
import pytest
from pathlib import Path

from vcount.store import Store
from vcount.visits import Event
import eval as evaluator

def test_store_and_output_consistency(tmp_path):
    out_dir = tmp_path / "out_test"
    store = Store(out_dir)

    # 1. Register a face
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    fid = store.add_face(emb, video_s=1.23)
    assert fid == 1

    # 2. Add entry event
    crop_entry = np.full((60, 60, 3), 120, dtype=np.uint8)
    bbox_entry = np.array([50, 50, 110, 110])
    ev_entry = Event(face_id=fid, event="entry", video_time_s=1.23, bbox=bbox_entry, crop=crop_entry)
    store.add_event(ev_entry)

    # 3. Add exit event
    crop_exit = np.full((60, 60, 3), 150, dtype=np.uint8)
    bbox_exit = np.array([55, 55, 115, 115])
    ev_exit = Event(face_id=fid, event="exit", video_time_s=5.67, bbox=bbox_exit, crop=crop_exit)
    store.add_event(ev_exit)

    # Flush and close
    store.close()

    # Verify using eval.py's check_output
    problems, summary = evaluator.check_output(out_dir)
    assert problems == [], f"Validation problems found: {problems}"
    assert summary["events"] == 2
    assert summary["visitors"] == 1
    assert summary["faces_table"] == 1

    # Verify crops decode properly
    lines, _ = evaluator.read_events(out_dir)
    for line in lines:
        crop_path = out_dir / line["crop"]
        assert crop_path.exists()
        img = cv2.imread(str(crop_path))
        assert img is not None
        assert img.shape == (60, 60, 3)

def test_crash_recovery_and_reconciliation(tmp_path):
    out_dir = tmp_path / "crash_test"
    store = Store(out_dir)

    emb = np.zeros(512, dtype=np.float32)
    emb[10] = 1.0
    fid = store.add_face(emb, video_s=0.5)

    crop = np.full((50, 50, 3), 200, dtype=np.uint8)
    ev_entry = Event(face_id=fid, event="entry", video_time_s=0.5, bbox=np.array([10, 10, 60, 60]), crop=crop)
    store.add_event(ev_entry)
    store.flush()

    ev_exit = Event(face_id=fid, event="exit", video_time_s=3.0, bbox=np.array([15, 15, 65, 65]), crop=crop)
    store.add_event(ev_exit)
    store.flush()
    store.close()

    # Verify initial state passes check_output
    problems, _ = evaluator.check_output(out_dir)
    assert problems == []

    # Simulate a crash right after a kill:
    # Append a torn trailing line to events.jsonl
    jsonl_path = out_dir / "events.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write('{"face_id": 999, "event": "ent')  # torn line cut off by kill

    # Test eval's check_after_kill
    kill_problems, open_faces = evaluator.check_after_kill(out_dir)
    assert kill_problems == []

    # Now open Store again (reconciliation on restart)
    restarted_store = Store(out_dir)
    restarted_store.close()

    # Torn line should have been dropped, and jsonl remains intact
    problems, summary = evaluator.check_output(out_dir)
    assert problems == [], f"Reconciliation failed: {problems}"
    assert summary["events"] == 2
    assert summary["visitors"] == 1
