import numpy as np
import pytest
import torch

from facenn import Facenn
from facenn.models.lvface import LVFace, LVFaceB, LVFaceL, LVFaceS, LVFaceT
from facenn.models.sface import SFace
from facenn.models.mobilefacenet import MobileFaceNet


def test_sface_inference():
    sface = SFace()
    dummy_input = torch.randn(1, 3, 112, 112)
    emb = sface.predict(dummy_input)
    assert emb.shape == (1, 128)
    norm = torch.linalg.norm(emb, dim=-1).item()
    assert pytest.approx(norm, rel=1e-3) == 1.0


def test_mobilefacenet_inference():
    mbf = MobileFaceNet()
    dummy_input = torch.randn(1, 3, 112, 112)
    emb = mbf.predict(dummy_input)
    assert emb.shape == (1, 512)
    norm = torch.linalg.norm(emb, dim=-1).item()
    assert pytest.approx(norm, rel=1e-3) == 1.0


def test_core_model_zoo_dispatch():
    app_sface = Facenn(recognition_model_name="SFace")
    assert isinstance(app_sface.recognition_model, SFace)
    assert app_sface.recognition_model.input_shape == (112, 112)

    app_mbf = Facenn(recognition_model_name="MobileFaceNet")
    assert isinstance(app_mbf.recognition_model, MobileFaceNet)
    assert app_mbf.recognition_model.input_shape == (112, 112)

    app_lv = Facenn(recognition_model_name="LVFace")
    assert isinstance(app_lv.recognition_model, LVFace)
    assert app_lv.recognition_model.variant == "T"
    assert app_lv.recognition_model.input_shape == (112, 112)

    assert isinstance(Facenn(recognition_model_name="LVFace-T").recognition_model, LVFaceT)
    assert isinstance(Facenn(recognition_model_name="LVFace-S").recognition_model, LVFaceS)
    assert isinstance(Facenn(recognition_model_name="LVFace-B").recognition_model, LVFaceB)
    assert isinstance(Facenn(recognition_model_name="LVFace-L").recognition_model, LVFaceL)

    with pytest.raises(ValueError):
        LVFace(variant="X")


def test_lvface_inference():
    lvface = LVFace(variant="T")
    dummy_single = torch.randn(1, 3, 112, 112)
    emb = lvface.predict(dummy_single)
    assert emb.shape == (1, 512)
    assert pytest.approx(torch.linalg.norm(emb, dim=-1).item(), rel=1e-3) == 1.0

    # Batch inference (handles both dynamic and static batch=1 ONNX graphs)
    dummy_batch = torch.randn(2, 3, 112, 112)
    embs = lvface.predict(dummy_batch)
    assert embs.shape == (2, 512)
    norms = torch.linalg.norm(embs, dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-3)
