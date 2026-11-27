import numpy as np
import pytest
from vcount.recognition import Gallery

def test_gallery_matching_and_threshold():
    gallery = Gallery(threshold=0.4, max_per_id=4)

    # Empty gallery matches nothing
    fid, sim = gallery.match(np.ones(512, dtype=np.float32) / np.sqrt(512))
    assert fid is None
    assert sim == -1.0

    # Create two orthogonal unit vectors
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0  # face_id 1

    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 1.0  # face_id 2

    gallery.add(1, v1)
    gallery.add(2, v2)

    # Query matching face_id 1 exactly
    fid, sim = gallery.match(v1)
    assert fid == 1
    assert pytest.approx(sim, 1e-5) == 1.0

    # Query matching face_id 2 exactly
    fid, sim = gallery.match(v2)
    assert fid == 2
    assert pytest.approx(sim, 1e-5) == 1.0

    # Query orthogonal to both (v3[2] = 1.0): similarity is 0.0, below threshold 0.4
    v3 = np.zeros(512, dtype=np.float32)
    v3[2] = 1.0
    fid, sim = gallery.match(v3)
    assert fid is None
    assert pytest.approx(sim, 1e-5) == 0.0

def test_gallery_eviction_preserves_anchor():
    gallery = Gallery(threshold=0.4, max_per_id=3)
    v_anchor = np.zeros(512, dtype=np.float32)
    v_anchor[0] = 1.0
    gallery.add(1, v_anchor)

    # Add 4 more embeddings for face_id 1
    for i in range(1, 5):
        v = np.zeros(512, dtype=np.float32)
        v[i] = 1.0
        gallery.add(1, v)

    # Max per id is 3. Index 0 MUST remain v_anchor
    assert len(gallery.embs[1]) == 3
    assert np.array_equal(gallery.embs[1][0], v_anchor)
