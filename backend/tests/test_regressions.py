"""One test per critical bug that reached main. Redis, MinIO and the ML models are stubbed."""

from __future__ import annotations

import os
import subprocess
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


MAIN_REAL = {"ai_ensemble": {"score": 0.001, "details": {}}}
MAIN_FAKE = {"ai_ensemble": {"score": 0.99, "details": {}}}


def test_failed_model_does_not_vote_authentic(monkeypatch):
    without = _run_ensemble(monkeypatch, MAIN_FAKE)
    failed = _run_ensemble(monkeypatch, {**MAIN_FAKE, "efficientnet": {"score": 0.0, "details": {"error": "x"}}})
    assert failed["overall_score"] == pytest.approx(without["overall_score"])
    assert failed["failed_pipelines"] == ["efficientnet"]


def test_no_verdict_without_the_main_detector(monkeypatch):
    with pytest.raises(RuntimeError, match="main AI detector"):
        _run_ensemble(monkeypatch, {"ai_ensemble": {"score": 0.0, "details": {"error": "x"}},
                                    "efficientnet": {"score": 0.9, "details": {}}})


def test_main_model_decides_the_verdict(monkeypatch):
    others = lambda s: {n: {"score": s, "details": {}} for n in ("efficientnet", "ela", "frequency", "copy_move", "noise_analysis")}
    assert _run_ensemble(monkeypatch, {**others(0.6), **MAIN_REAL})["verdict"] == "LIKELY_AUTHENTIC"
    assert _run_ensemble(monkeypatch, {**others(0.0), **MAIN_FAKE})["verdict"] == "LIKELY_FAKE"
    # Real photos sometimes score near 1, so one model must never "confirm" a fake.
    assert _run_ensemble(monkeypatch, {**others(1.0), **MAIN_FAKE})["verdict"] == "LIKELY_FAKE"


def test_supporting_models_cannot_outvote_the_main_one(monkeypatch):
    from app.models import ai_ensemble
    model = lambda label, score: lambda img: [{"label": label, "score": score}]
    monkeypatch.setattr(ai_ensemble, "_models", {"haywoodsloan": model("artificial", 0.003),
                                                 "umm_maybe": model("artificial", 0.9), "ateeqq": model("ai", 0.999)})
    result = ai_ensemble.predict(np.zeros((64, 64, 3), np.uint8))
    assert result["score"] == 0.003
    assert result["details"]["voting"]["ai_votes"] == 2


def test_main_model_is_loaded_again_after_a_failure(monkeypatch):
    from app.models import ai_ensemble
    calls = []
    def flaky(task, model, device):
        calls.append(model)
        if len(calls) == 1:
            raise OSError("network")
        return model
    monkeypatch.setattr(ai_ensemble, "_models", {})
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=flaky))
    assert "haywoodsloan" not in ai_ensemble._load_models()
    assert "haywoodsloan" in ai_ensemble._load_models()
    assert len(calls) == 4  # the two that loaded the first time are not loaded again


def test_black_opening_frame_does_not_decide_a_video():
    score = lambda frame: {"score": float(frame)}
    assert ensemble._median_frame(score)([0.0] + [0.9] * 20)["score"] == 0.9
    assert ensemble._median_frame(score)([0.7])["score"] == 0.7


def test_analyses_reuse_the_same_threads(monkeypatch):
    before = None
    for _ in range(4):
        _run_ensemble(monkeypatch, {**MAIN_REAL, **{n: {"score": 0.1, "details": {}} for n in ("ela", "copy_move", "frequency")}})
        names = {t.ident for t in ensemble._pool._threads}
        assert len(names) <= 8 and (before is None or before <= names)
        before = names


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
        c.headers.update(_new_user(c))
        yield c


def _new_user(client) -> dict[str, str]:
    r = client.post("/api/v1/auth/register",
                    json={"email": f"{uuid.uuid4().hex}@example.test", "password": "Passw0rd!x"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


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


# ── Face crop matches training ─────────────────────────────────────────

@pytest.mark.parametrize("backend, side", [
    ("mtcnn", 156),        # 1.3 x the 120 px box height
    ("haarcascade", 150),  # training/build_celebdf.py: 100 px box + 25% each side
])
def test_face_crop_is_framed_like_training(monkeypatch, backend, side):
    detector = types.SimpleNamespace(
        detect=lambda rgb: (np.array([[155.0, 140.0, 245.0, 260.0]]), np.array([0.99])),
        detectMultiScale=lambda gray, **kw: np.array([[150, 150, 100, 100]]))
    monkeypatch.setattr(preprocessor, "_get_detector", lambda: (detector, backend))
    face, = preprocessor.extract_faces_from_image(np.zeros((400, 400, 3), np.uint8))
    x1, y1, x2, y2 = face.bbox
    assert (x2 - x1, y2 - y1) == (side, side)  # square, so the face is not stretched
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (200, 200)


def test_moving_background_is_not_face_instability():
    from app.models import temporal
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (380, 380, 3), np.uint8) for _ in range(5)]
    for f in frames:
        f[40:340, 70:310] = 128  # the face itself never changes
    assert temporal.predict(frames)["score"] == 0


# ── Security ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("debug", ["true", "false"])
@pytest.mark.parametrize("secret", [
    "CHANGE-ME-in-production-use-openssl-rand-hex-32",  # config.py default
    "CHANGE-ME-use-openssl-rand-hex-32-in-production",  # .env.example
])
def test_placeholder_jwt_secret_refused(secret, debug):
    r = subprocess.run([sys.executable, "-c", "import app.config"], capture_output=True, text=True,
                       env={**os.environ, "JWT_SECRET": secret, "DEBUG": debug})
    assert r.returncode != 0 and "JWT_SECRET" in r.stderr


def test_forged_and_revoked_tokens_rejected(client, monkeypatch):
    import jwt
    from app.security import create_access_token, decode_access_token
    claims = decode_access_token(client.headers["Authorization"].split()[1])
    for forged in (jwt.encode(claims, "x" * 64, algorithm="HS256"),
                   jwt.encode(claims, None, algorithm="none"),
                   create_access_token({"sub": claims["sub"]}, expires_minutes=-1)):
        assert client.get("/api/v1/history", headers={"Authorization": f"Bearer {forged}"}).status_code == 401

    blocked = []
    monkeypatch.setattr("app.token_blocklist.block_token", lambda jti, ttl: blocked.append(jti))
    client.post("/api/v1/auth/logout")
    assert blocked == [claims["jti"]]


def test_history_rate_limit(client):
    codes = [client.get("/api/v1/history").status_code for _ in range(61)]
    assert codes == [200] * 60 + [429]


def test_analyze_rate_limit(client):
    codes = [_upload(client).status_code for _ in range(21)]
    assert codes == [200] * 20 + [429]


def test_admin_stats_is_rate_limited(client):
    from app.api.routes import router
    route = next(r for r in router.routes if r.path == "/api/v1/admin/stats")
    assert hasattr(route.endpoint, "__wrapped__")  # the bare function here means no limit is applied


def test_same_file_from_another_user_reveals_nothing(client):
    png = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()
    mine = _upload(client, png).json()["analysis_id"]
    assert _upload(client, png).json()["analysis_id"] == mine  # own re-upload still uses the cache

    client.headers.update(_new_user(client))
    other = _upload(client, png).json()
    assert other["analysis_id"] != mine and other["cached"] is False


def test_examiner_cannot_write_to_someone_elses_case(client):
    owner = dict(client.headers)
    case_id = client.post("/api/v1/cases", json={"name": "Case"}).json()["case_id"]
    own_analysis = _upload(client).json()["analysis_id"]

    client.headers.update(_new_user(client))
    other_analysis = _upload(client).json()["analysis_id"]
    evidence, notes = f"/api/v1/cases/{case_id}/evidence", f"/api/v1/cases/{case_id}/notes"
    assert client.post(evidence, json={"analysis_id": other_analysis}).status_code == 403
    assert client.post(notes, json={"content": "x"}).status_code == 403

    client.headers.update(owner)
    assert client.post(evidence, json={"analysis_id": other_analysis}).status_code == 403
    assert client.post(evidence, json={"analysis_id": own_analysis}).status_code == 201
    assert client.post(notes, json={"content": "x"}).status_code == 201
