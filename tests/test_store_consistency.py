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

def test_crop_written_before_db_commit(tmp_path):
    out_dir = tmp_path / "crop_durability_test"
    store = Store(out_dir)

    emb = np.zeros(512, dtype=np.float32)
    fid = store.add_face(emb, video_s=1.0)

    crop = np.full((40, 40, 3), 80, dtype=np.uint8)
    ev = Event(face_id=fid, event="entry", video_time_s=1.0, bbox=np.array([5, 5, 45, 45]), crop=crop)

    # Calling add_event writes crop immediately before db.commit
    store.add_event(ev)

    # Query DB immediately before flush()
    rows = store.db.execute("SELECT crop FROM events WHERE face_id = ?", (fid,)).fetchall()
    assert len(rows) == 1
    crop_rel = rows[0][0]
    # Crop file MUST already exist on disk even before flush()!
    crop_file = out_dir / crop_rel
    assert crop_file.exists()
    decoded = cv2.imread(str(crop_file))
    assert decoded is not None
    assert decoded.shape == (40, 40, 3)
    store.close()

def test_repeated_recovery_idempotence(tmp_path):
    out_dir = tmp_path / "idempotence_test"
    store = Store(out_dir)

    emb = np.zeros(512, dtype=np.float32)
    fid = store.add_face(emb, video_s=1.0)
    crop = np.full((30, 30, 3), 100, dtype=np.uint8)
    ev1 = Event(face_id=fid, event="entry", video_time_s=1.0, bbox=np.array([0, 0, 30, 30]), crop=crop)
    ev2 = Event(face_id=fid, event="exit", video_time_s=2.0, bbox=np.array([0, 0, 30, 30]), crop=crop)
    store.add_event(ev1)
    store.add_event(ev2)
    store.close()

    # Repeatedly open and close store (multiple restart cycles)
    for _ in range(5):
        s = Store(out_dir)
        faces = s.load_faces()
        assert len(faces) == 1
        assert faces[0][0] == fid
        s.close()

    problems, summary = evaluator.check_output(out_dir)
    assert problems == []
    assert summary["events"] == 2
    assert summary["visitors"] == 1

def test_kill_after_crop_write_before_db_commit_removes_orphans(tmp_path):
    out_dir = tmp_path / "orphan_test"
    store = Store(out_dir)
    emb = np.zeros(512, dtype=np.float32)
    fid = store.add_face(emb, video_s=1.0)
    crop = np.full((35, 35, 3), 90, dtype=np.uint8)
    ev_valid_entry = Event(face_id=fid, event="entry", video_time_s=1.0, bbox=np.array([10, 10, 45, 45]), crop=crop)
    ev_valid_exit = Event(face_id=fid, event="exit", video_time_s=3.0, bbox=np.array([15, 15, 50, 50]), crop=crop)
    store.add_event(ev_valid_entry)
    store.add_event(ev_valid_exit)
    store.flush()
    store.close()

    # Simulate kill after crop is written to disk, but BEFORE database commit:
    # A crop file is created on disk at an uncommitted location
    orphaned_crop_path = out_dir / "logs/exits/2026-11-28/99_exit_9.99.jpg"
    orphaned_crop_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(orphaned_crop_path), crop)
    assert orphaned_crop_path.exists()

    # Restart store into the same directory: reconciliation should detect and purge the orphaned crop
    restarted_store = Store(out_dir)
    restarted_store.close()

    # The orphaned crop must be purged
    assert not orphaned_crop_path.exists(), "Orphaned crop was not purged on restart reconciliation"

    # All committed outputs must remain 100% consistent
    problems, summary = evaluator.check_output(out_dir)
    assert problems == []
    assert summary["events"] == 2
    assert summary["visitors"] == 1
