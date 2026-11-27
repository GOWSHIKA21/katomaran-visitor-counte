"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    n = num_threads if num_threads > 0 else os.cpu_count()
    cv2.setNumThreads(n)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    if num_threads > 0:
        so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    num_threads = cfg["num_threads"]
    set_threads(num_threads)
    detector = Detector(_session(cfg["models"]["detector"], num_threads), cfg["det_input_size"], cfg["det_conf"])
    embedder = Embedder(_session(cfg["models"]["recognizer"], num_threads))
    return detector, embedder
