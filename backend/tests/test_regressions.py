"""One test per critical bug that reached main. Redis, MinIO and the ML models are stubbed."""

from __future__ import annotations

import sys
import types
import uuid

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.pipeline import ensemble, preprocessor
from app.pipeline.preprocessor import FaceCrop, PreprocessResult
from app.tasks import analysis as tasks


# ── Face detector ──────────────────────────────────────────────────────

@pytest.fixture
def fresh_detector(monkeypatch):
    monkeypatch.setattr(preprocessor, "_detector", None)
    monkeypatch.setattr(preprocessor, "_backend", None)
    monkeypatch.setattr(preprocessor.settings, "DEVICE", "cpu")


def test_mtcnn_loads_with_installed_torch(fresh_detector):
    pytest.importorskip("facenet_pytorch")
    import torch
    original_load = torch.load
    assert preprocessor._get_detector()[1] == "mtcnn"
    assert torch.load is original_load  # the relaxed loading must not leak


def test_broken_mtcnn_falls_back_to_haar(fresh_detector, monkeypatch):
    def broken(**kwargs):
        raise RuntimeError("bad weights")
    monkeypatch.setitem(sys.modules, "facenet_pytorch", types.SimpleNamespace(MTCNN=broken))
    assert preprocessor._get_detector()[1] == "haarcascade"


# ── Ensemble scoring ───────────────────────────────────────────────────

def _run_ensemble(monkeypatch, results: dict[str, dict]):
    """Run the ensemble with canned pipeline results; anything not listed is unavailable."""
    def fake_import(path):
        name = path.rsplit(".", 1)[1]
        return (lambda *args: results[name]) if name in results else None
    monkeypatch.setattr(ensemble, "_safe_import", fake_import)
    img = np.zeros((64, 64, 3), np.uint8)
    return ensemble.run_all_pipelines(
        PreprocessResult(face_crops=[FaceCrop(img, (0, 0, 64, 64), 1.0)], original_frames=[img]), "x.jpg"
    )


FAILED_AI = {"score": 0.0, "details": {"error": "No models loaded"}}


def test_failed_model_does_not_vote_authentic(monkeypatch):
    fake_face = {"efficientnet": {"score": 0.9, "details": {}}}
    without = _run_ensemble(monkeypatch, fake_face)
    failed = _run_ensemble(monkeypatch, {**fake_face, "ai_ensemble": FAILED_AI})
    assert failed["overall_score"] == pytest.approx(without["overall_score"])
    assert failed["failed_pipelines"] == ["ai_ensemble"]


def test_no_verdict_when_no_ai_detector_ran(monkeypatch):
    with pytest.raises(RuntimeError, match="No AI detector"):
        _run_ensemble(monkeypatch, {"ai_ensemble": FAILED_AI, "ela": {"score": 0.1, "details": {}}})


# ── API ────────────────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("app.token_blocklist._get_redis", lambda: None)
    monkeypatch.setattr("app.storage.store_if_available", lambda *a, **k: None)
    monkeypatch.setattr(tasks.run_analysis_task, "delay", lambda *a: None)
    monkeypatch.setattr(tasks.delete_analysis_files_task, "delay", lambda *a: None)
    from app.deps import limiter
    from app.main import app
    limiter.reset()
    with TestClient(app) as c:
        r = c.post("/api/v1/auth/register",
                   json={"email": f"{uuid.uuid4().hex}@example.test", "password": "Passw0rd!x"})
        c.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        yield c


def _upload(client, data: bytes | None = None, mime="image/png"):
    if data is None:
        data = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()
    return client.post("/api/v1/analyze", files={"file": ("evidence", data, mime)})


@pytest.mark.parametrize("mime", ["video/quicktime", "video/x-msvideo", "video/x-matroska", "video/matroska"])
def test_browser_video_types_accepted(client, mime):
    assert _upload(client, b"\x00\x00\x00\x14ftypqt  " + uuid.uuid4().bytes, mime).status_code == 200


def test_cases_can_be_listed_opened_and_updated(client):
    case_id = client.post("/api/v1/cases", json={"name": "Case"}).json()["case_id"]
    analysis_id = _upload(client).json()["analysis_id"]
    client.post(f"/api/v1/cases/{case_id}/evidence", json={"analysis_id": analysis_id})

    assert client.get(f"/api/v1/cases/{case_id}").json()["evidence_count"] == 1
    assert [c["evidence_count"] for c in client.get("/api/v1/cases").json()] == [1]
    assert client.put(f"/api/v1/cases/{case_id}", json={"name": "New"}).json()["name"] == "New"


def test_delete_keeps_custody_log(client):
    png = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()
    analysis_id = _upload(client, png).json()["analysis_id"]
    assert client.delete(f"/api/v1/results/{analysis_id}").status_code == 200

    log = client.get(f"/api/v1/results/{analysis_id}/custody").json()
    assert [e["action"] for e in log] == ["evidence_intake", "analysis_deleted"]
    assert client.get(f"/api/v1/results/{analysis_id}").status_code == 404
    assert client.get("/api/v1/history").json()["total"] == 0
    assert _upload(client, png).json()["analysis_id"] != analysis_id  # not served from the dedup cache


def test_delete_during_analysis_is_not_undone_by_worker(client, monkeypatch):
    from app.db.models import Analysis
    analysis_id = _upload(client).json()["analysis_id"]
    with tasks.SyncSession() as db:
        row = db.query(Analysis).filter_by(uid=analysis_id).one()
        pk, path = row.id, row.storage_path

    def delete_midway(*args):
        assert client.delete(f"/api/v1/results/{analysis_id}").status_code == 200
        return {"overall_score": 1.0, "verdict": "AUTHENTIC", "pipeline_scores": [],
                "results_raw": {}, "failed_pipelines": []}

    monkeypatch.setattr("app.pipeline.ensemble.run_all_pipelines", delete_midway)
    monkeypatch.setattr("app.pipeline.preprocessor.preprocess", lambda *a: PreprocessResult())
    monkeypatch.setattr(tasks.run_analysis_task, "update_state", lambda **k: None)
    assert tasks.run_analysis_task.run(pk, path, "image") == {"status": "deleted"}
    assert client.get(f"/api/v1/results/{analysis_id}").status_code == 404


def test_report_names_pipelines_that_could_not_run(tmp_path, monkeypatch):
    from app.pipeline import report
    seen = []
    real = report.Paragraph
    monkeypatch.setattr(report, "Paragraph", lambda text, *a, **k: seen.append(text) or real(text, *a, **k))
    report.generate_report(str(tmp_path / "r.pdf"), "a" * 32, "EV-1", "x.jpg", "b" * 64,
                           overall_score=50, verdict="SUSPICIOUS", failed_pipelines=["ai_ensemble"])
    assert any("could not run" in t and "ai_ensemble" in t for t in seen)
