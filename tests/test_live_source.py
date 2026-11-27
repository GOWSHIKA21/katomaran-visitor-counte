import time
import pytest
import numpy as np
import cv2
from vcount.source import LiveSource

class MockCapture:
    def __init__(self, frame_count=5, fail_after=None):
        self.frame_count = frame_count
        self.fail_after = fail_after
        self.pos = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.fail_after is not None and self.pos >= self.fail_after:
            return False, None
        if self.pos >= self.frame_count:
            return False, None
        self.pos += 1
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        return True, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return float(self.pos * 40.0)  # 25 fps -> 40ms per frame
        return 0.0

    def release(self):
        self.released = True

def test_live_source_read_and_shutdown():
    mock = MockCapture(frame_count=10)
    src = LiveSource("rtsp://mock.local/live", open_capture=lambda url: mock, reconnect_s=0.1)

    read_frames = []
    # Read a few frames
    for _ in range(5):
        item = src.read(timeout=1.0)
        if item is not None:
            read_frames.append(item)

    assert len(read_frames) > 0
    frame, pts, t_perf = read_frames[0]
    assert frame.shape == (100, 100, 3)
    assert pts >= 0.0

    # Clean shutdown
    src.close()
    assert not src._thread.is_alive()

def test_live_source_timeout():
    # Empty capture that never yields frames
    mock = MockCapture(frame_count=0)
    src = LiveSource("rtsp://mock.local/empty", open_capture=lambda url: mock, reconnect_s=0.5)

    res = src.read(timeout=0.05)
    assert res is None

    src.close()
    assert not src._thread.is_alive()

def test_live_source_reconnect_logic():
    # Factory that simulates stream drop on first connection then recovery on second
    attempts = [0]
    def capture_factory(url):
        attempts[0] += 1
        if attempts[0] == 1:
            return MockCapture(frame_count=2, fail_after=2)
        return MockCapture(frame_count=5)

    src = LiveSource("rtsp://mock.local/drop", open_capture=capture_factory, reconnect_s=0.05)

    frames = []
    t_start = time.time()
    while len(frames) < 4 and time.time() - t_start < 3.0:
        item = src.read(timeout=0.5)
        if item is not None:
            frames.append(item)

    src.close()
    assert attempts[0] >= 2, "Stream did not attempt reconnection after drop"
    assert len(frames) >= 3, "Stream did not recover frames after reconnect"
