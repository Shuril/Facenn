import numpy as np
import pytest
import torch
from facenn.core import Facenn
from facenn.detectors.base import FaceDetector


class MockDetector(FaceDetector):
    def __init__(self, return_faces=True):
        super().__init__("MockDetector")
        self.return_faces = return_faces

    def detect_faces(self, img):
        if not self.return_faces:
            return []
        h, w = img.shape[:2]
        return [
            {
                "box": [10, 10, min(50, w - 20), min(50, h - 20)],
                "confidence": 0.99,
                "landmarks": np.array([
                    [20.0, 20.0],
                    [40.0, 20.0],
                    [30.0, 30.0],
                    [22.0, 40.0],
                    [38.0, 40.0],
                ], dtype=np.float32),
                "keypoints": {},
            }
        ]


def test_facenn_initialization():
    app = Facenn(detector_backend="opencv", db_path=":memory:")
    assert app.detector_backend == "opencv"
    assert app.recognition_model_name == "ArcFace"


def test_facenn_verify_no_faces():
    app = Facenn(detector_backend="opencv", db_path=":memory:")
    app.detector = MockDetector(return_faces=False)

    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2 = np.zeros((100, 100, 3), dtype=np.uint8)

    res = app.verify(img1, img2, enforce_detection=True)
    assert not res["verified"]
    assert "reason" in res


class MockRecognitionModel:
    def __init__(self):
        self.input_shape = (112, 112)
        self.backend = "torch"

    def predict(self, tensor):
        # Deterministic 512-dim normalized embedding
        emb = torch.zeros((1, 512), dtype=torch.float32)
        emb[0, 0] = 1.0
        return emb


def test_facenn_db_operations():
    app = Facenn(detector_backend="opencv", db_path=":memory:")
    app.detector = MockDetector(return_faces=True)
    app._recognition_model = MockRecognitionModel()

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    embs = app.represent(img)
    assert len(embs) == 1
    assert embs[0].ndim == 1
    assert pytest.approx(np.linalg.norm(embs[0]), abs=1e-3) == 1.0

    # Add to DB
    ok = app.add_to_db(img, "PersonA")
    assert ok is True

    # Find in DB
    matches = app.find(img, threshold=0.1)
    assert len(matches) == 1
    assert matches.iloc[0]["identity"] == "PersonA"
    app.close()


class MultiFaceMockDetector(FaceDetector):
    def __init__(self):
        super().__init__("MultiFaceMockDetector")

    def detect_faces(self, img):
        return [
            {"box": [10, 10, 40, 40], "confidence": 0.99, "landmarks": None, "keypoints": None},
            {"box": [50, 50, 40, 40], "confidence": 0.95, "landmarks": None, "keypoints": None},
        ]


class BatchedSpyRecognitionModel:
    def __init__(self, color_format="RGB"):
        self.input_shape = (112, 112)
        self.backend = "torch"
        self.input_color_format = color_format
        self.calls = []

    def predict(self, tensor):
        self.calls.append(tensor.detach().cpu().numpy().copy())
        batch_size = tensor.shape[0]
        embs = torch.zeros((batch_size, 16), dtype=torch.float32)
        for i in range(batch_size):
            embs[i, i % 16] = 1.0
        return embs


def test_facenn_batched_represent_and_color_space():
    # Pure red in BGR is (0, 0, 255)
    img_bgr = np.zeros((120, 120, 3), dtype=np.uint8)
    img_bgr[:, :, 2] = 255

    app = Facenn(detector_backend="opencv", db_path=":memory:")
    app.detector = MultiFaceMockDetector()
    spy_rgb = BatchedSpyRecognitionModel(color_format="RGB")
    app._recognition_model = spy_rgb

    embs = app.represent(img_bgr, align=False)
    assert len(embs) == 2
    # Must have batched both faces into a single predict() call
    assert len(spy_rgb.calls) == 1
    assert spy_rgb.calls[0].shape == (2, 3, 112, 112)
    # In RGB, red is channel 0 -> (255 - 127.5) / 128.0 > 0, channel 2 < 0
    assert spy_rgb.calls[0][0, 0, 0, 0] > 0.9
    assert spy_rgb.calls[0][0, 2, 0, 0] < -0.9

    # For BGR models (like SFace), red stays in channel 2
    spy_bgr = BatchedSpyRecognitionModel(color_format="BGR")
    app._recognition_model = spy_bgr
    app.represent(img_bgr, align=False)
    assert spy_bgr.calls[0][0, 2, 0, 0] > 0.9
    assert spy_bgr.calls[0][0, 0, 0, 0] < -0.9


def test_facenn_verify_enforce_detection_false():
    app = Facenn(detector_backend="opencv", db_path=":memory:")
    app.detector = MockDetector(return_faces=False)
    app._recognition_model = MockRecognitionModel()

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    res = app.verify(img, img, enforce_detection=False)
    assert res["verified"] is True
    assert res["distance"] == 0.0
    assert res["similarity"] == 1.0


def test_facenn_analyze_rgb_imagenet_and_string_action():
    captured = []

    class SpyEmotion:
        def analyze(self, x):
            captured.append(np.asarray(x))
            return "Happiness"

    # Pure red in BGR = (0, 0, 255) -> RGB = (255, 0, 0)
    img_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    img_bgr[:, :, 2] = 255

    app = Facenn(detector_backend="opencv", analyzer_backend="onnx", db_path=":memory:")
    app.detector = MockDetector(return_faces=True)
    app._emotion_analyzer = SpyEmotion()

    res = app.analyze(img_bgr, actions="emotion")
    assert len(res) == 1
    assert res[0]["emotion"] == "Happiness"
    assert len(captured) == 1
    assert captured[0].shape == (1, 3, 224, 224)
    # Channel 0 (R=1.0) normalized with ImageNet mean=0.485, std=0.229 -> ~2.2489
    assert pytest.approx(captured[0][0, 0, 0, 0], abs=1e-2) == (1.0 - 0.485) / 0.229


def test_retinaface_generate_priors():
    from facenn.detectors.retinaface import _generate_priors

    priors = _generate_priors((64, 64))
    # Feature maps: 8x8*2 + 4x4*2 + 2x2*2 = 128 + 32 + 8 = 168
    assert priors.shape == (168, 4)
    # First anchor: step=8, i=0, j=0, min_size=16 -> cx=4/64, cy=4/64, s_kx=16/64, s_ky=16/64
    assert torch.allclose(priors[0], torch.tensor([4 / 64, 4 / 64, 16 / 64, 16 / 64]))
    # Cached object should be reused
    assert _generate_priors((64, 64)) is priors

