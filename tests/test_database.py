import numpy as np
import pytest
from facenn.database import FaceDB


def test_facedb_basic():
    db = FaceDB(db_path=":memory:")
    assert db.count() == 0
    assert db.list_identities() == []

    # Insert Alice
    alice_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    id1 = db.add_face(alice_emb, "Alice")
    assert id1 is not None
    assert db.count() == 1
    assert "Alice" in db.list_identities()

    # Insert Bob
    bob_emb = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    db.add_face(bob_emb, "Bob")
    assert db.count() == 2

    # Query for Alice (exact)
    query_alice = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = db.search(query_alice, k=2, threshold=0.1)
    assert len(results) == 1
    assert results.iloc[0]["identity"] == "Alice"
    assert pytest.approx(results.iloc[0]["distance"], abs=1e-5) == 0.0

    # Query with wider threshold should find Alice first, then Bob
    results_all = db.search(query_alice, k=2, threshold=1.5)
    assert len(results_all) == 2
    assert results_all.iloc[0]["identity"] == "Alice"
    assert results_all.iloc[1]["identity"] == "Bob"

    # Delete Alice
    deleted = db.delete(identity="Alice")
    assert deleted == 1
    assert db.count() == 1
    assert "Alice" not in db.list_identities()
    assert "Bob" in db.list_identities()

    # Clear
    db.clear()
    assert db.count() == 0
    db.close()


def test_facedb_dimension_mismatch():
    with FaceDB(db_path=":memory:") as db:
        db.add_face(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), "Alice")

        with pytest.raises(ValueError, match="dimension mismatch"):
            db.add_face(np.array([1.0, 0.0], dtype=np.float32), "Broken")

        # Database state must remain uncorrupted
        assert db.count() == 1
        assert db.list_identities() == ["Alice"]

        with pytest.raises(ValueError, match="dimension mismatch"):
            db.search(np.array([1.0, 0.0], dtype=np.float32))


def test_facedb_batch_insert_growth_and_topk():
    rng = np.random.default_rng(42)
    with FaceDB(db_path=":memory:") as db:
        # Insert 100 faces (exceeds initial buffer capacity of 64)
        embs = [rng.standard_normal(16).astype(np.float32) for _ in range(100)]
        names = [f"Person_{i}" for i in range(100)]
        ids = db.add_faces(embs, names)
        assert len(ids) == 100
        assert db.count() == 100

        # Exact query for Person_42 should be rank 0 with non-negative distance ~ 0
        res = db.search(embs[42], k=5, threshold=2.0)
        assert len(res) == 5
        assert res.iloc[0]["identity"] == "Person_42"
        assert res.iloc[0]["distance"] >= 0.0
        assert pytest.approx(res.iloc[0]["distance"], abs=1e-5) == 0.0
        # Distances must be monotonically non-decreasing
        assert list(res["distance"]) == sorted(res["distance"])

        # k <= 0 returns empty DataFrame
        assert len(db.search(embs[0], k=0, threshold=2.0)) == 0

        # Delete by face_id
        deleted = db.delete(face_id=ids[42])
        assert deleted == 1
        assert db.count() == 99
        assert "Person_42" not in db.list_identities()
