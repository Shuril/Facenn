from typing import Optional, Union
import os
import cv2
import numpy as np
import torch

from facenn.config import Config
from facenn.models.base import FaceRecognitionModel
from facenn.utils.io import download_file_from_url

SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_URLS = [
    Config.get_release_weights_url(SFACE_FILENAME),
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
]


class SFace(FaceRecognitionModel):
    """
    SFace: Lightweight face recognition model from OpenCV Zoo (128-dim embeddings).
    Runs directly in OpenCV DNN without extra deep learning runtime overhead.
    """

    def __init__(self, model_path: Optional[str] = None):
        super().__init__(model_name="SFace", input_shape=(112, 112), input_color_format="BGR")
        self.model_path = model_path
        self.recognizer: Optional[cv2.FaceRecognizerSF] = None

    def load_model(self):
        weights_path = self.model_path or Config.get_weights_path("SFace", SFACE_FILENAME)
        if not os.path.exists(weights_path):
            download_file_from_url(SFACE_URLS, weights_path)

        self.recognizer = cv2.FaceRecognizerSF.create(
            model=weights_path,
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_DEFAULT,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("SFace uses OpenCV DNN engine; call predict() instead")

    def predict(self, img_tensor: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if self.recognizer is None:
            self.load_model()

        if isinstance(img_tensor, torch.Tensor):
            target_device = img_tensor.device
            batch_np = img_tensor.detach().cpu().numpy()
        else:
            target_device = None
            batch_np = np.asarray(img_tensor)

        batch_embeddings = []
        for i in range(batch_np.shape[0]):
            arr = batch_np[i].transpose(1, 2, 0)
            if arr.min() < 0:
                arr = (arr * 128.0 + 127.5).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
            arr = np.ascontiguousarray(arr)

            feat = self.recognizer.feature(arr)
            norm = np.maximum(np.linalg.norm(feat, axis=-1, keepdims=True), 1e-12)
            feat = feat / norm
            batch_embeddings.append(feat)

        feats_np = np.vstack(batch_embeddings).astype(np.float32)
        out = torch.from_numpy(np.ascontiguousarray(feats_np))
        if target_device is not None and target_device.type != "cpu":
            out = out.to(target_device)
        return out
