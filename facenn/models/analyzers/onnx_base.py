from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union
import numpy as np
import onnxruntime as ort
import torch


class ONNXAnalyzer(ABC):
    def __init__(self, model_name: str, input_shape: Tuple[int, int]):
        self.model_name = model_name
        self.input_shape = input_shape
        self.session: Optional[ort.InferenceSession] = None
        self._input_name: Optional[str] = None
        self.providers = self._get_best_providers()

    def _get_best_providers(self) -> List[str]:
        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if "CoreMLExecutionProvider" in available:
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def _create_session(self, weights_path: str) -> ort.InferenceSession:
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            weights_path, sess_options=sess_options, providers=self.providers
        )
        self._input_name = session.get_inputs()[0].name
        return session

    @abstractmethod
    def load_model(self):
        pass

    def predict(self, face_img: Union[torch.Tensor, np.ndarray]):
        if self.session is None:
            self.load_model()
        if self._input_name is None:
            self._input_name = self.session.get_inputs()[0].name

        if isinstance(face_img, torch.Tensor):
            img_np = face_img.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            img_np = np.asarray(face_img, dtype=np.float32)

        if img_np.ndim == 3:
            img_np = np.expand_dims(img_np, axis=0)

        outputs = self.session.run(None, {self._input_name: img_np})

        res_tensors = []
        for o in outputs:
            t = torch.from_numpy(np.ascontiguousarray(o))
            if t.ndim == 1:
                t = t.unsqueeze(0)
            res_tensors.append(t)

        return res_tensors if len(res_tensors) > 1 else res_tensors[0]

