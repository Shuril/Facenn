from typing import Optional, Union
import os
import numpy as np
import torch

from facenn.config import Config
from facenn.models.base import FaceRecognitionModel
from facenn.utils.io import download_file_from_url

LVFACE_VARIANTS = {
    "T": "LVFace-T_Glint360K",
    "S": "LVFace-S_Glint360K",
    "B": "LVFace-B_Glint360K",
    "L": "LVFace-L_Glint360K",
}

_HF_BASE = "https://huggingface.co/bytedance-research/LVFace/resolve/main"


def _get_variant_urls(variant_key: str) -> list:
    filename = f"{variant_key}.onnx"
    return [
        Config.get_release_weights_url(filename),
        f"{_HF_BASE}/{variant_key}/{filename}",
    ]


class LVFace(FaceRecognitionModel):
    """
    LVFace: Vision Transformer face recognition model (ByteDance Research, ICCV 2025).
    Runs on ONNX Runtime with 112x112 RGB input and outputs L2-normalized embeddings.
    Supported variants: 'T' (default, ~73 MB), 'S', 'B', 'L'.
    """

    def __init__(self, variant: str = "T", model_path: Optional[str] = None):
        variant_upper = variant.upper()
        if variant_upper not in LVFACE_VARIANTS:
            raise ValueError(
                f"Unknown LVFace variant '{variant}'. Choose from {list(LVFACE_VARIANTS.keys())}."
            )
        self.variant = variant_upper
        self.variant_key = LVFACE_VARIANTS[variant_upper]
        super().__init__(
            model_name=f"LVFace-{self.variant}",
            input_shape=(112, 112),
            input_color_format="RGB",
        )
        self.model_path = model_path
        self.session = None
        self.input_name: Optional[str] = None
        self._static_batch_one: bool = False

    def load_model(self):
        import onnxruntime as ort

        filename = f"{self.variant_key}.onnx"
        weights_path = self.model_path or Config.get_weights_path("LVFace", filename)
        if not os.path.exists(weights_path):
            download_file_from_url(_get_variant_urls(self.variant_key), weights_path)

        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        # CoreMLExecutionProvider fragments ViT graphs into ~100 partitions and fails on dynamic batches
        providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            weights_path, sess_options=sess_options, providers=providers
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self._static_batch_one = isinstance(inp.shape[0], int) and inp.shape[0] == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("LVFace runs on ONNX Runtime; use predict() directly")

    def predict(self, img_tensor: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if self.session is None:
            self.load_model()

        if isinstance(img_tensor, torch.Tensor):
            target_device = img_tensor.device
            np_input = img_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            target_device = None
            np_input = np.asarray(img_tensor, dtype=np.float32)

        if np_input.ndim == 3:
            np_input = np.expand_dims(np_input, axis=0)

        if self._static_batch_one and np_input.shape[0] > 1:
            outs = [
                self.session.run(None, {self.input_name: np_input[i : i + 1]})[0]
                for i in range(np_input.shape[0])
            ]
            emb_np = np.concatenate(outs, axis=0).astype(np.float32, copy=False)
        else:
            outputs = self.session.run(None, {self.input_name: np_input})
            emb_np = np.asarray(outputs[0], dtype=np.float32)

        norm = np.maximum(np.linalg.norm(emb_np, axis=-1, keepdims=True), 1e-12)
        emb_np = emb_np / norm

        out = torch.from_numpy(np.ascontiguousarray(emb_np))
        if target_device is not None and target_device.type != "cpu":
            out = out.to(target_device)
        return out


class LVFaceT(LVFace):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__(variant="T", model_path=model_path)


class LVFaceS(LVFace):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__(variant="S", model_path=model_path)


class LVFaceB(LVFace):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__(variant="B", model_path=model_path)


class LVFaceL(LVFace):
    def __init__(self, model_path: Optional[str] = None):
        super().__init__(variant="L", model_path=model_path)
