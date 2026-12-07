from abc import ABC, abstractmethod
from typing import Union
import numpy as np
import torch

from facenn.config import DEVICE


class BaseAnalyzer(ABC):
    def __init__(self, model_name: str, input_shape: tuple):
        self.model_name = model_name
        self.input_shape = input_shape
        self.model = None

    @abstractmethod
    def load_model(self):
        pass

    def predict(self, face_img: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
        if self.model is None:
            self.load_model()
            self.model.to(DEVICE)
            self.model.eval()

        if not isinstance(face_img, torch.Tensor):
            face_img = torch.from_numpy(np.asarray(face_img, dtype=np.float32))
        if face_img.ndim == 3:
            face_img = face_img.unsqueeze(0)

        with torch.inference_mode():
            output = self.model(face_img.to(DEVICE))
        return output
