# Facenn

[![PyPI](https://img.shields.io/pypi/v/facenn.svg)](https://pypi.org/project/facenn/)
[![Python 3.9+](https://img.shields.io/pypi/pyversions/facenn.svg)](https://pypi.org/project/facenn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Python library for face detection, 5-point landmark alignment, face recognition, and attribute analysis (age, gender, race, emotion). Runs on PyTorch and ONNX Runtime without TensorFlow.

Model weights are downloaded automatically on first use from [GitHub Releases](https://github.com/Shuril/Facenn/releases) and cached locally.

## Install

```bash
pip install facenn
```

From source:

```bash
git clone https://github.com/Shuril/Facenn.git
cd Facenn
pip install -e .
```

## Usage

### Verify two faces

```python
from facenn import Facenn

app = Facenn(recognition_model_name="ArcFace", detector_backend="yunet")
result = app.verify("person1.jpg", "person2.jpg", threshold=0.4)
print(result)
# {'verified': True, 'distance': 0.1842, 'similarity': 0.8158, 'threshold': 0.4, 'model': 'ArcFace'}
```

### Extract embeddings and search with FaceDB

`FaceDB` stores embeddings in SQLite and keeps a normalized float32 matrix in memory for cosine or Euclidean search.

```python
from facenn import Facenn

with Facenn() as app:
    app.add_to_db("alice.jpg", identity="Alice")
    app.add_to_db("bob.jpg", identity="Bob")

    matches = app.find("query.jpg", k=3, threshold=0.4)
    print(matches)
```

You can also use `FaceDB` directly (including batch inserts with `add_faces`):

```python
from facenn import FaceDB

with FaceDB("faces.sqlite") as db:
    db.add_face(embedding, identity="Alice")
    hits = db.search(query_embedding, k=5, threshold=0.4)
```

### Age, gender, race, and emotion

```python
from facenn import Facenn

app = Facenn(analyzer_backend="onnx")
faces = app.analyze("photo.jpg", actions=("age", "gender", "race", "emotion"))

for face in faces:
    print(face["region"], face["age"], face["gender"], face["race"], face["emotion"])
```

## Models

| Task | Model | Backend | Input | Output |
| :--- | :--- | :--- | :--- | :--- |
| Detection | `yunet` (default) | OpenCV DNN | Dynamic | Box + 5 landmarks |
| Detection | `retinaface` | PyTorch (ResNet-50) | Dynamic | Box + 5 landmarks |
| Detection | `opencv` / `haarcascade` | OpenCV Cascade | Dynamic | Box |
| Recognition | `ArcFace` (default) | PyTorch (IR-SE-50) | 112x112 | 512-d embedding |
| Recognition | `LVFace` (`LVFace-T`/`S`/`B`/`L`) | ONNX Runtime (ViT) | 112x112 | 512-d embedding |
| Recognition | `SFace` | OpenCV DNN | 112x112 | 128-d embedding |
| Recognition | `MobileFaceNet` | ONNX Runtime | 112x112 | 512-d embedding |
| Recognition | `EdgeFace` | PyTorch Hub | 112x112 | 512-d embedding |
| Recognition | `FaceNet` | PyTorch (Inception-ResNet-V1) | 160x160 | 512-d embedding |
| Recognition | `Buffalo_L` | PyTorch (IR-SE-50) | 112x112 | 512-d embedding |
| Recognition | `VGG-Face` | PyTorch (VGG-16) | 224x224 | 2622-d embedding |
| Analysis | FairFace | ONNX Runtime / PyTorch | 224x224 | Age, gender, race |
| Analysis | HSEmotion | ONNX Runtime / PyTorch | 224x224 | 8 emotions |

By default, Facenn picks CUDA, Apple Silicon (MPS / CoreML), XPU, or CPU depending on what is available.

## Configuration

Weights and the default SQLite database are stored in `~/.cache/facenn`. Override the directory with `FACENN_HOME`:

```bash
export FACENN_HOME=/path/to/cache
```

## Tests

```bash
pytest tests/ -v
```

## License

MIT — see [LICENSE](LICENSE).
