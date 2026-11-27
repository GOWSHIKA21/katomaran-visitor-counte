import pytest
import numpy as np
import cv2
from pathlib import Path
from vcount.source import VideoSource, open_source

def test_invalid_video_source():
    with pytest.raises(RuntimeError, match="cannot open video"):
        VideoSource("non_existent_file_path_12345.mp4")

def test_synthetic_video_read(tmp_path):
    video_path = tmp_path / "blank.mp4"
    # Create a 10-frame black synthetic video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
    for _ in range(10):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        out.write(frame)
    out.release()

    src = VideoSource(str(video_path))
    frames = []
    while True:
        res = src.read()
        if res is None:
            break
        frame, pts_s, read_t = res
        frames.append(frame)
        assert pts_s >= 0.0
    src.close()

    assert len(frames) == 10
    assert src.frames_read == 10
    assert src.ended is True
