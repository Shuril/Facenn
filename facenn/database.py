from typing import List, Optional, Sequence, Union
import os
import sqlite3
import threading
import numpy as np
import pandas as pd
import torch

from facenn.config import Config


class FaceDB:
    """
    Persistent and thread-safe vector database for face identities.
    Uses SQLite for metadata/storage and a dynamically-grown in-memory normalized
    float32 matrix for fast vectorized similarity search.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = os.path.join(Config.ensure_facenn_home(), "identities.sqlite")
        self.db_path = db_path

        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)

        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row

        self._buffer: Optional[np.ndarray] = None  # (capacity, D) float32 normalized
        self._size: int = 0
        self._dim: Optional[int] = None
        self._identities: List[str] = []
        self._ids: List[int] = []

        self._init_db()
        self.load()

    @property
    def _matrix(self) -> Optional[np.ndarray]:
        """Active view of normalized embeddings of shape (N, D), or None if empty."""
        if self._buffer is None or self._size == 0:
            return None
        return self._buffer[: self._size]

    def __enter__(self) -> "FaceDB":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Closes the underlying SQLite connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("FaceDB connection is closed.")
        return self._conn

    @staticmethod
    def _normalize_vector(embedding: Union[np.ndarray, torch.Tensor, list]) -> np.ndarray:
        if isinstance(embedding, torch.Tensor):
            vec = embedding.detach().cpu().numpy()
        else:
            vec = np.asarray(embedding)

        vec = vec.astype(np.float32, copy=False).ravel()
        if vec.size == 0:
            raise ValueError("Embedding vector must not be empty.")
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            return (vec / norm).astype(np.float32, copy=False)
        return vec.copy()

    def _ensure_capacity(self, required: int, dim: int) -> None:
        if self._buffer is None:
            cap = max(64, required)
            self._buffer = np.empty((cap, dim), dtype=np.float32)
            self._dim = dim
            return

        if required <= self._buffer.shape[0]:
            return

        new_cap = max(self._buffer.shape[0] * 2, required)
        new_buf = np.empty((new_cap, dim), dtype=np.float32)
        if self._size > 0:
            new_buf[: self._size] = self._buffer[: self._size]
        self._buffer = new_buf

    def _init_db(self):
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS faces (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        identity TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        embedding BLOB NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_identity ON faces(identity)")

    def load(self):
        """Loads all embeddings from the database into the in-memory search matrix."""
        with self._lock:
            conn = self._require_conn()
            cursor = conn.execute("SELECT id, identity, dim, embedding FROM faces ORDER BY id ASC")
            rows = cursor.fetchall()

            self._ids = []
            self._identities = []
            self._size = 0
            self._dim = None
            self._buffer = None

            if not rows:
                return

            expected_dim = rows[0]["dim"]
            self._ensure_capacity(len(rows), expected_dim)

            for row in rows:
                row_dim = row["dim"]
                if row_dim != expected_dim:
                    raise ValueError(
                        f"Inconsistent embedding dimensions in database: expected {expected_dim}, "
                        f"found {row_dim} for id={row['id']}."
                    )
                arr = np.frombuffer(row["embedding"], dtype=np.float32).reshape(row_dim)
                norm = float(np.linalg.norm(arr))
                if norm > 0.0:
                    arr = arr / norm
                self._buffer[self._size] = arr
                self._size += 1
                self._ids.append(row["id"])
                self._identities.append(row["identity"])

    def add_face(self, embedding: Union[np.ndarray, torch.Tensor, list], identity: str) -> int:
        """
        Adds a face embedding and its associated identity to the database.
        Returns the inserted record ID.
        """
        vec_norm = self._normalize_vector(embedding)
        dim = int(vec_norm.shape[0])

        with self._lock:
            if self._dim is not None and dim != self._dim:
                raise ValueError(
                    f"Embedding dimension mismatch: database expects {self._dim}, got {dim}."
                )

            conn = self._require_conn()
            blob = vec_norm.tobytes()

            with conn:
                cursor = conn.execute(
                    "INSERT INTO faces (identity, dim, embedding) VALUES (?, ?, ?)",
                    (identity, dim, blob),
                )
                new_id = int(cursor.lastrowid)

            self._ensure_capacity(self._size + 1, dim)
            self._buffer[self._size] = vec_norm
            self._size += 1
            self._ids.append(new_id)
            self._identities.append(identity)

            return new_id

    def add_faces(
        self,
        embeddings: Sequence[Union[np.ndarray, torch.Tensor, list]],
        identities: Sequence[str],
    ) -> List[int]:
        """Batch-inserts multiple face embeddings in a single SQLite transaction."""
        if len(embeddings) != len(identities):
            raise ValueError("embeddings and identities must have the same length.")
        if not embeddings:
            return []

        vecs = [self._normalize_vector(e) for e in embeddings]
        dim = int(vecs[0].shape[0])
        for v in vecs:
            if v.shape[0] != dim:
                raise ValueError(
                    f"Inconsistent embedding dimensions in batch: expected {dim}, got {v.shape[0]}."
                )

        with self._lock:
            if self._dim is not None and dim != self._dim:
                raise ValueError(
                    f"Embedding dimension mismatch: database expects {self._dim}, got {dim}."
                )

            conn = self._require_conn()
            new_ids: List[int] = []
            with conn:
                for vec_norm, identity in zip(vecs, identities):
                    cursor = conn.execute(
                        "INSERT INTO faces (identity, dim, embedding) VALUES (?, ?, ?)",
                        (identity, dim, vec_norm.tobytes()),
                    )
                    new_ids.append(int(cursor.lastrowid))

            self._ensure_capacity(self._size + len(vecs), dim)
            start = self._size
            self._buffer[start : start + len(vecs)] = np.vstack(vecs)
            self._size += len(vecs)
            self._ids.extend(new_ids)
            self._identities.extend(identities)

            return new_ids

    def search(
        self,
        embedding: Union[np.ndarray, torch.Tensor, list],
        k: int = 5,
        metric: str = "cosine",
        threshold: float = 0.4,
    ) -> pd.DataFrame:
        """
        Searches for the k closest matching identities within the given distance threshold.
        Returns a pandas DataFrame with columns ['identity', 'distance', 'id'].
        """
        columns = ["identity", "distance", "id"]
        if k <= 0:
            return pd.DataFrame(columns=columns)

        query = self._normalize_vector(embedding)

        with self._lock:
            matrix = self._matrix
            if matrix is None or self._size == 0:
                return pd.DataFrame(columns=columns)

            if query.shape[0] != self._dim:
                raise ValueError(
                    f"Query embedding dimension mismatch: database has {self._dim}, got {query.shape[0]}."
                )

            if metric == "cosine":
                # Since vectors are unit-normalized: cosine_distance = 1 - dot_product
                sims = np.dot(matrix, query)
                distances = np.clip(1.0 - sims, 0.0, 2.0)
            elif metric == "euclidean":
                distances = np.linalg.norm(matrix - query, axis=1)
            else:
                raise ValueError(f"Unsupported metric: {metric}. Choose 'cosine' or 'euclidean'.")

            valid_indices = np.where(distances <= threshold)[0]
            if len(valid_indices) == 0:
                return pd.DataFrame(columns=columns)

            matched_distances = distances[valid_indices]
            if len(matched_distances) > k:
                # O(N + k log k) top-k selection instead of full O(N log N) sort
                part_idx = np.argpartition(matched_distances, k - 1)[:k]
                order = part_idx[np.argsort(matched_distances[part_idx])]
            else:
                order = np.argsort(matched_distances)

            top_indices = valid_indices[order]

            results = [
                {
                    "identity": self._identities[i],
                    "distance": float(distances[i]),
                    "id": self._ids[i],
                }
                for i in top_indices
            ]

            return pd.DataFrame(results, columns=columns)

    def delete(self, identity: Optional[str] = None, face_id: Optional[int] = None) -> int:
        """Deletes face records by identity string or ID."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                if face_id is not None:
                    cursor = conn.execute("DELETE FROM faces WHERE id = ?", (face_id,))
                elif identity is not None:
                    cursor = conn.execute("DELETE FROM faces WHERE identity = ?", (identity,))
                else:
                    raise ValueError("Specify either identity or face_id to delete")
                deleted_count = cursor.rowcount

            if deleted_count > 0 and self._size > 0:
                if face_id is not None:
                    keep_mask = np.array([fid != face_id for fid in self._ids], dtype=bool)
                else:
                    keep_mask = np.array([ident != identity for ident in self._identities], dtype=bool)

                kept = int(np.sum(keep_mask))
                if kept == 0:
                    self._size = 0
                    self._dim = None
                    self._buffer = None
                    self._ids = []
                    self._identities = []
                else:
                    self._buffer[:kept] = self._buffer[: self._size][keep_mask]
                    self._size = kept
                    self._ids = [fid for fid, m in zip(self._ids, keep_mask) if m]
                    self._identities = [ident for ident, m in zip(self._identities, keep_mask) if m]

            return deleted_count

    def list_identities(self) -> List[str]:
        """Returns unique sorted list of registered identities."""
        with self._lock:
            conn = self._require_conn()
            cursor = conn.execute("SELECT DISTINCT identity FROM faces ORDER BY identity ASC")
            return [row["identity"] for row in cursor.fetchall()]

    def count(self) -> int:
        with self._lock:
            return self._size

    def clear(self):
        """Clears all records from the database."""
        with self._lock:
            conn = self._require_conn()
            with conn:
                conn.execute("DELETE FROM faces")
            self._buffer = None
            self._size = 0
            self._dim = None
            self._identities = []
            self._ids = []

    def save(self):
        """Legacy compatibility no-op (SQLite is saved on transaction commit)."""
        pass

