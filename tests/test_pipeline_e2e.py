import cv2
import numpy as np
import pytest
from pathlib import Path
import json

from vcount.pipeline import Pipeline
from vcount.source import VideoSource
from vcount.store import Store
from vcount.models import load_models

def test_pipeline_on_no_face_blank_video(tmp_path):
    # 1. Create a 15-frame blank (black) video
    video_path = tmp_path / "black_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (640, 480))
    for _ in range(15):
        out.write(np.zeros((480, 640, 3), dtype=np.uint8))
    out.release()

    # 2. Setup pipeline components
    with open("config.json") as f:
        cfg = json.load(f)

    out_dir = tmp_path / "out_blank"
    store = Store(out_dir)
    detector, embedder = load_models(cfg)

    pipeline = Pipeline(cfg, detector, embedder, store)

    src = VideoSource(str(video_path))
    # Run through frames manually using process & flush or run
    while True:
        res = src.read()
        if res is None:
            break
        frame, pts_s, _ = res
        pipeline.process(frame, pts_s)
    
    # Close visits and store
    for ev in pipeline.visits.close_all():
        pipeline.store.add_event(ev)
    store.close()
    src.close()

    # Verify no faces or events were registered
    assert len(pipeline.gallery.embs) == 0
    assert len(pipeline.visits.open) == 0

    # Verify output directory is cleanly initialized
    assert (out_dir / "events.jsonl").exists()
    assert (out_dir / "events.log").exists()
    assert (out_dir / "visitors.db").exists()
