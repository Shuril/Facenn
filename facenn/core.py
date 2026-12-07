from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import logging
import cv2
import numpy as np
import pandas as pd
import torch

import facenn.config as facenn_config
from facenn.database import FaceDB
from facenn.detectors.base import FaceDetector
from facenn.detectors.retinaface import OpenCVFaceDetector, RetinaFaceWrapper
from facenn.detectors.yunet import YuNetWrapper
from facenn.models.arcface import ArcFace
from facenn.models.buffalo_l import Buffalo_L
from facenn.models.edgeface import EdgeFace
from facenn.models.facenet import FaceNet
from facenn.models.lvface import LVFace, LVFaceB, LVFaceL, LVFaceS, LVFaceT
from facenn.models.mobilefacenet import MobileFaceNet, MobileFaceNetV2
from facenn.models.sface import SFace
from facenn.models.vggface import VGGFace
from facenn.utils.distance import find_cosine_distance
from facenn.utils.image import clip_box, crop_and_align_face, load_image

logger = logging.getLogger("facenn")

# Precomputed ImageNet normalization constants (CHW, float32) for RGB [0, 1] inputs
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class Facenn:
    """
    Main face analysis and recognition interface.
    """

    RECOGNITION_MODELS = {
        "ArcFace": ArcFace,
        "FaceNet": FaceNet,
        "MobileFaceNet": MobileFaceNet,
        "MobileFaceNet v2": MobileFaceNetV2,
        "SFace": SFace,
        "EdgeFace": EdgeFace,
        "Buffalo_L": Buffalo_L,
        "VGG-Face": VGGFace,
        "LVFace": LVFace,
        "LVFace-T": LVFaceT,
        "LVFace-S": LVFaceS,
        "LVFace-B": LVFaceB,
        "LVFace-L": LVFaceL,
    }

    DETECTORS = {
        "yunet": YuNetWrapper,
        "retinaface": RetinaFaceWrapper,
        "opencv": OpenCVFaceDetector,
        "haarcascade": OpenCVFaceDetector,
    }

    def __init__(
        self,
        recognition_model_name: str = "ArcFace",
        detector_backend: str = "yunet",
        analyzer_backend: str = "onnx",
        recognition_backend: str = "torch",
        db_path: Optional[str] = None,
    ):
        self.recognition_model_name = recognition_model_name
        self.detector_backend = detector_backend.lower()
        self.analyzer_backend = analyzer_backend.lower()
        self.recognition_backend = recognition_backend.lower()
        self.db_path = db_path

        self._recognition_model = None
        self._detector = None
        self._db: Optional[FaceDB] = None
        self._fairface_analyzer = None
        self._emotion_analyzer = None

    def __enter__(self) -> "Facenn":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Closes any owned database connection."""
        if self._db is not None:
            self._db.close()
            self._db = None

    @property
    def recognition_model(self):
        if self._recognition_model is None:
            if self.recognition_model_name not in self.RECOGNITION_MODELS:
                available = list(self.RECOGNITION_MODELS.keys())
                raise ValueError(
                    f"Unknown model '{self.recognition_model_name}'. Available: {available}"
                )
            model_cls = self.RECOGNITION_MODELS[self.recognition_model_name]
            self._recognition_model = model_cls()
            self._recognition_model.backend = self.recognition_backend
        return self._recognition_model

    @property
    def detector(self) -> FaceDetector:
        if self._detector is None:
            if self.detector_backend not in self.DETECTORS:
                available = list(self.DETECTORS.keys())
                raise ValueError(
                    f"Unknown detector backend '{self.detector_backend}'. Available: {available}"
                )
            detector_cls = self.DETECTORS[self.detector_backend]
            self._detector = detector_cls()
        return self._detector

    @detector.setter
    def detector(self, value: FaceDetector):
        self._detector = value

    @property
    def db(self) -> FaceDB:
        if self._db is None:
            self._db = FaceDB(self.db_path)
        return self._db

    def detect_faces(self, img: Union[str, np.ndarray, Any]) -> List[Dict[str, Any]]:
        """Detects faces and facial landmarks in the given image."""
        img_bgr = load_image(img)
        return self.detector.detect_faces(img_bgr)

    def extract_faces(
        self,
        img: Union[str, np.ndarray, Any],
        target_size: Optional[Tuple[int, int]] = None,
        align: bool = True,
    ) -> List[np.ndarray]:
        """
        Extracts cropped and optionally aligned face chips from an image.
        """
        img_bgr = load_image(img)
        detections = self.detector.detect_faces(img_bgr)
        size = target_size or self.recognition_model.input_shape

        faces = []
        for det in detections:
            landmarks = det.get("landmarks") if align else None
            chip = crop_and_align_face(img_bgr, box=det["box"], landmarks=landmarks, target_size=size)
            faces.append(chip)
        return faces

    def _predict_chips(self, chips: List[np.ndarray]) -> List[np.ndarray]:
        """Preprocesses a list of BGR face chips and runs batched recognition inference."""
        if not chips:
            return []

        model = self.recognition_model
        color_fmt = getattr(model, "input_color_format", "RGB").upper()

        batch_list = []
        for chip in chips:
            img = cv2.cvtColor(chip, cv2.COLOR_BGR2RGB) if color_fmt == "RGB" else chip
            arr = (img.transpose(2, 0, 1).astype(np.float32) - 127.5) / 128.0
            batch_list.append(arr)

        batch_np = np.stack(batch_list, axis=0)

        # Avoid GPU/MPS roundtrip when model runs on ONNX or OpenCV CPU
        use_torch_device = (
            getattr(model, "backend", "torch") == "torch"
            and not isinstance(model, (SFace, MobileFaceNet, LVFace))
        )
        tensor_in = torch.from_numpy(batch_np)
        if use_torch_device:
            tensor_in = tensor_in.to(facenn_config.DEVICE)

        with torch.inference_mode():
            embs = model.predict(tensor_in)

        if isinstance(embs, torch.Tensor):
            embs_np = embs.detach().cpu().numpy()
        else:
            embs_np = np.asarray(embs)

        if embs_np.ndim == 1:
            embs_np = embs_np.reshape(1, -1)

        return [embs_np[i].astype(np.float32, copy=False) for i in range(embs_np.shape[0])]

    def represent(
        self,
        img: Union[str, np.ndarray, Any],
        align: bool = True,
    ) -> List[np.ndarray]:
        """
        Extracts L2-normalized embedding vectors for all detected faces.
        Returns a list of 1D numpy arrays.
        """
        img_bgr = load_image(img)
        detections = self.detector.detect_faces(img_bgr)
        if not detections:
            return []

        target_size = self.recognition_model.input_shape
        chips = [
            crop_and_align_face(
                img_bgr,
                box=det["box"],
                landmarks=det.get("landmarks") if align else None,
                target_size=target_size,
            )
            for det in detections
        ]
        return self._predict_chips(chips)

    def verify(
        self,
        img1: Union[str, np.ndarray, Any],
        img2: Union[str, np.ndarray, Any],
        threshold: float = 0.4,
        enforce_detection: bool = True,
        align: bool = True,
    ) -> Dict[str, Any]:
        """
        Verifies whether two face images belong to the same person.
        """
        img1_bgr = load_image(img1)
        img2_bgr = load_image(img2)

        emb1 = self.represent(img1_bgr, align=align)
        emb2 = self.represent(img2_bgr, align=align)

        if not emb1 or not emb2:
            if enforce_detection:
                return {
                    "verified": False,
                    "distance": 1.0,
                    "similarity": 0.0,
                    "threshold": threshold,
                    "model": self.recognition_model_name,
                    "reason": "Face not detected in one or both images",
                }
            # Fallback: treat entire image as face crop
            emb1 = [self._represent_raw(img1_bgr)] if not emb1 else emb1
            emb2 = [self._represent_raw(img2_bgr)] if not emb2 else emb2

        dist = float(find_cosine_distance(emb1[0], emb2[0]))
        return {
            "verified": dist <= threshold,
            "distance": round(dist, 4),
            "similarity": round(1.0 - dist, 4),
            "threshold": threshold,
            "model": self.recognition_model_name,
        }

    def _represent_raw(self, img: Union[str, np.ndarray, Any]) -> np.ndarray:
        img_bgr = load_image(img)
        target_size = self.recognition_model.input_shape
        resized = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_LINEAR)
        return self._predict_chips([resized])[0]

    def find(
        self,
        img: Union[str, np.ndarray, Any],
        db_path: Optional[str] = None,
        k: int = 5,
        threshold: float = 0.4,
    ) -> pd.DataFrame:
        """
        Searches the database for identities matching the face in the image.
        """
        embs = self.represent(img)
        if not embs:
            return pd.DataFrame(columns=["identity", "distance", "id"])

        if db_path is None:
            return self.db.search(embs[0], k=k, threshold=threshold)

        with FaceDB(db_path) as database:
            return database.search(embs[0], k=k, threshold=threshold)

    def add_to_db(self, img: Union[str, np.ndarray, Any], identity: str) -> bool:
        """
        Registers a face identity into the vector database.
        """
        try:
            embs = self.represent(img)
            if embs:
                self.db.add_face(embs[0], identity)
                return True
        except Exception as exc:
            logger.error("Failed to add face for identity '%s': %s", identity, exc)
        return False

    def analyze(
        self,
        img: Union[str, np.ndarray, Any],
        actions: Union[str, Iterable[str]] = ("age", "gender", "race", "emotion"),
    ) -> List[Dict[str, Any]]:
        """
        Analyzes faces for demographic and emotional attributes.
        """
        action_set = {actions} if isinstance(actions, str) else set(actions)

        img_bgr = load_image(img)
        detections = self.detector.detect_faces(img_bgr)
        if not detections:
            return []

        need_fairface = bool(action_set & {"age", "gender", "race"})
        need_emotion = "emotion" in action_set

        fairface = self._get_fairface_analyzer() if need_fairface else None
        emotion_model = self._get_emotion_analyzer() if need_emotion else None

        results = []
        for det in detections:
            x1, y1, w_box, h_box = clip_box(det["box"], img_bgr.shape[:2])
            crop = img_bgr[y1 : y1 + h_box, x1 : x1 + w_box]
            if crop.size == 0:
                continue

            analysis: Dict[str, Any] = {
                "region": [x1, y1, w_box, h_box],
                "confidence": det.get("confidence", 1.0),
            }

            if need_fairface or need_emotion:
                # Resize & BGR->RGB once, apply ImageNet normalization for both FairFace & HSEmotion
                resized_rgb = cv2.cvtColor(
                    cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR),
                    cv2.COLOR_BGR2RGB,
                )
                norm = (resized_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
                batch_in: Union[np.ndarray, torch.Tensor]
                if self.analyzer_backend == "onnx":
                    batch_in = np.expand_dims(norm, axis=0)
                else:
                    batch_in = torch.from_numpy(norm).unsqueeze(0).to(facenn_config.DEVICE)

                if fairface is not None:
                    ff_res = fairface.analyze(batch_in)
                    if "age" in action_set:
                        analysis["age"] = ff_res["age"]
                    if "gender" in action_set:
                        analysis["gender"] = ff_res["gender"]
                    if "race" in action_set:
                        analysis["race"] = ff_res["race"]

                if emotion_model is not None:
                    analysis["emotion"] = emotion_model.analyze(batch_in)

            results.append(analysis)

        return results

    def _get_fairface_analyzer(self):
        if self._fairface_analyzer is None:
            if self.analyzer_backend == "onnx":
                from facenn.models.analyzers.fairface_onnx import FairFaceONNX

                self._fairface_analyzer = FairFaceONNX()
            else:
                from facenn.models.analyzers.fairface import FairFaceModel

                self._fairface_analyzer = FairFaceModel()
        return self._fairface_analyzer

    def _get_emotion_analyzer(self):
        if self._emotion_analyzer is None:
            if self.analyzer_backend == "onnx":
                from facenn.models.analyzers.emotion_onnx import HSEmotionONNX

                self._emotion_analyzer = HSEmotionONNX()
            else:
                from facenn.models.analyzers.emotion import HSEmotionModel

                self._emotion_analyzer = HSEmotionModel()
        return self._emotion_analyzer


