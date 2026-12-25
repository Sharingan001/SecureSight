"""One test per critical bug that reached main. Redis, MinIO and the ML models are stubbed."""

from __future__ import annotations

import os
import subprocess
import sys
import types
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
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

def _run_ensemble(monkeypatch, results: dict[str, dict], media_type="image"):
    """Run the ensemble with canned pipeline results; anything not listed is unavailable."""
    def fake_import(path):
        name = path.rsplit(".", 1)[1]
        return (lambda *args: results[name]) if name in results else None
    monkeypatch.setattr(ensemble, "_safe_import", fake_import)
    img = np.zeros((64, 64, 3), np.uint8)
    return ensemble.run_all_pipelines(
        PreprocessResult(face_crops=[FaceCrop(img, (0, 0, 64, 64), 1.0)], original_frames=[img],
                         media_type=media_type), "x.jpg"
    )


MAIN_REAL = {"ai_ensemble": {"score": 0.001, "details": {}}}
MAIN_FAKE = {"ai_ensemble": {"score": 0.99, "details": {}}}


def test_failed_model_does_not_vote_authentic(monkeypatch):
    without = _run_ensemble(monkeypatch, MAIN_FAKE)
    failed = _run_ensemble(monkeypatch, {**MAIN_FAKE, "face_swap": {"score": 0.0, "details": {"error": "x"}}})
    assert failed["overall_score"] == pytest.approx(without["overall_score"])
    assert failed["failed_pipelines"] == ["face_swap"]


def test_no_verdict_without_the_main_detector(monkeypatch):
    with pytest.raises(RuntimeError, match="main AI detector"):
        _run_ensemble(monkeypatch, {"ai_ensemble": {"score": 0.0, "details": {"error": "x"}},
                                    "face_swap": {"score": 0.9, "details": {}}})


def test_main_model_decides_the_verdict(monkeypatch):
    others = lambda s: {n: {"score": s, "details": {}} for n in ("ela", "frequency", "copy_move", "noise_analysis")}
    assert _run_ensemble(monkeypatch, {**others(0.6), **MAIN_REAL})["verdict"] == "LIKELY_AUTHENTIC"
    assert _run_ensemble(monkeypatch, {**others(0.0), **MAIN_FAKE})["verdict"] == "LIKELY_FAKE"
    # Real photos sometimes score near 1, so one model must never "confirm" a fake.
    assert _run_ensemble(monkeypatch, {**others(1.0), **MAIN_FAKE})["verdict"] == "LIKELY_FAKE"


def test_suspicious_face_raises_the_score_on_its_own(monkeypatch):
    run = lambda score: _run_ensemble(monkeypatch, {**MAIN_REAL, "face_swap": {"score": score, "details": {}}})
    clean = _run_ensemble(monkeypatch, MAIN_REAL)["overall_score"]
    assert run(0.34)["overall_score"] == pytest.approx(clean)  # an ordinary face changes nothing
    assert run(0.35)["verdict"] == "SUSPICIOUS"
    assert run(0.60)["verdict"] == "LIKELY_FAKE"
    assert run(0.95)["verdict"] == "LIKELY_FAKE"  # one model must never "confirm" a fake


def test_main_model_alone_never_calls_a_video_fake(monkeypatch):
    certain = {"ai_ensemble": {"score": 1.0, "details": {}}}
    assert _run_ensemble(monkeypatch, certain, "video")["verdict"] == "SUSPICIOUS"
    assert _run_ensemble(monkeypatch, MAIN_REAL, "video")["verdict"] == "LIKELY_AUTHENTIC"
    swap = {**MAIN_REAL, "face_swap": {"score": 0.7, "details": {}}}
    assert _run_ensemble(monkeypatch, swap, "video")["verdict"] == "LIKELY_FAKE"


def test_ai_video_detector_decides_about_videos(monkeypatch):
    certain = {"ai_ensemble": {"score": 1.0, "details": {}}}
    run = lambda main, score, kind="video": _run_ensemble(monkeypatch, {**main, "ai_video": {"score": score, "details": {}}}, kind)
    assert run(certain, 0.1)["verdict"] == "LIKELY_AUTHENTIC"  # the main detector alone often flags people talking
    assert run(MAIN_REAL, 0.35)["verdict"] == "SUSPICIOUS"
    assert run(MAIN_REAL, 0.60)["verdict"] == run(MAIN_REAL, 0.95)["verdict"] == "LIKELY_FAKE"
    assert "ai_video" not in [p["pipeline"] for p in run(MAIN_REAL, 0.95, "image")["pipeline_scores"]]
    failed = _run_ensemble(monkeypatch, {**certain, "ai_video": {"score": 0.0, "details": {"error": "x"}}}, "video")
    assert failed["verdict"] == "SUSPICIOUS" and failed["failed_pipelines"] == ["ai_video"]


def test_face_swap_takes_the_worst_face_and_the_mean_over_a_video(monkeypatch):
    from app.models import face_swap
    monkeypatch.setattr(face_swap, "_examine", lambda face: float(face[0, 0, 0]) - 10)
    crop = lambda raw, frame: FaceCrop(None, (0, 0, 1, 1), 1.0, frame, np.full((60, 60, 3), raw + 10, np.uint8))

    group = face_swap.predict([crop(-5, 0), crop(4, 0), crop(-3, 0)])
    assert group["score"] == pytest.approx(0.95) and group["details"]["faces_checked"] == 3
    assert group["face"][0, 0, 0] == 14  # the picture shown is the face that was flagged

    video = lambda raws: face_swap.predict([crop(raw, i) for i, raw in enumerate(raws)])
    one_odd_frame = video([9] + [-5] * 49)
    assert one_odd_frame["score"] < 0.35 and one_odd_frame["details"]["frames_checked"] == 10
    swapped = video([1, 0] * 25)  # weaker than a suspicious photo, but steady
    assert swapped["score"] >= 0.60 and swapped["face"][0, 0, 0] == 11


def test_ai_video_reads_three_squares_of_ten_spread_frames(monkeypatch):
    from app.models import ai_video
    seen = []
    monkeypatch.setattr(ai_video, "examine", lambda name, squares: seen.append(squares) or float(squares[0][0, 0, 0]))
    result = ai_video.predict([np.full((1080, 1920, 3), i, np.uint8) for i in range(46)])
    assert [int(s[0][0, 0, 0]) for s in seen] == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    assert result["details"] == {"raw": 22.5, "frames_checked": 10} and result["score"] == 0.95
    ramp = np.linspace(0, 255, 800).astype(np.uint8)
    wide = [int(s[0, 0, 0]) for s in ai_video._squares(np.repeat(np.tile(ramp, (450, 1))[..., None], 3, 2))]
    tall = [int(s[0, 0, 0]) for s in ai_video._squares(np.repeat(np.tile(ramp[:, None], (1, 450))[..., None], 3, 2))]
    assert wide == tall and wide[0] < wide[1] < wide[2]  # left to right, or top to bottom on a phone video
    assert {s.shape for f in ((64, 64), (200, 2000)) for s in ai_video._squares(np.zeros((*f, 3), np.uint8))} == {(336, 336, 3)}


def test_detectors_share_the_base_model_but_not_their_norms(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from safetensors.torch import save_file
    from app.models import perception

    def base(*args, **kwargs):
        body = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
        body.num_features = 4
        return body
    monkeypatch.setattr(timm, "create_model", base)
    monkeypatch.setattr(perception, "_WEIGHTS", tmp_path)
    monkeypatch.setattr(perception, "_models", {})
    monkeypatch.setattr(perception.settings, "DEVICE", "cpu")
    for i, name in enumerate("ab"):
        save_file({"head.weight": torch.full((2, 4), float(i)), "head.bias": torch.zeros(2),
                   "body.1.weight": torch.full((4,), float(i)), "body.1.bias": torch.zeros(4)}, str(tmp_path / f"{name}.safetensors"))
    (a, _), (b, _) = perception._load("a"), perception._load("b")
    assert a[0].weight is b[0].weight
    assert a[1].weight.tolist() == [0.0] * 4 and b[1].weight.tolist() == [1.0] * 4
    with pytest.raises(FileNotFoundError):
        perception._load("missing")


def test_face_without_landmarks_is_reported_not_called_real():
    from app.models import face_swap
    assert face_swap.predict([FaceCrop(None, (0, 0, 1, 1), 0.9)])["details"]["error"]


def test_face_is_turned_upright():
    from app.pipeline.align import LANDMARKS, align_face
    turn = cv2.getRotationMatrix2D((200, 200), 30, 1.0)
    upright = LANDMARKS * 200 + 100
    points = (np.c_[upright, np.ones(5)] @ turn.T).astype(np.float32)
    photo = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(photo, tuple(int(v) for v in points[0]), 5, (255, 255, 255), -1)  # mark one eye
    face = align_face(photo, points)
    assert face.shape[0] == pytest.approx(200, abs=2)
    y, x = np.unravel_index(face[..., 0].argmax(), face.shape[:2])
    assert (x, y) == pytest.approx(tuple(LANDMARKS[0] * 200), abs=7)


def test_only_a_suspicious_face_is_shown_as_evidence(tmp_path, monkeypatch):
    from app.pipeline import explainability
    monkeypatch.setattr(explainability.settings, "OUTPUT_DIR", tmp_path)
    face = np.zeros((60, 60, 3), np.uint8)
    shown = lambda score: [v["type"] for v in explainability.generate_all_visuals(
        "x", face, {"face_swap": {"score": score, "face": face, "details": {}}})]
    assert shown(0.34) == [] and shown(0.35) == ["flagged_face"]


def test_main_model_is_loaded_again_after_a_failure(monkeypatch):
    from app.models import ai_ensemble
    calls = []

    def flaky(task, model, device):
        calls.append(model)
        if len(calls) == 1:
            raise OSError("network")
        return lambda img: [{"label": "artificial", "score": 0.7}, {"label": "real", "score": 0.3}]
    monkeypatch.setattr(ai_ensemble, "_model", None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=flaky))
    image = np.zeros((64, 64, 3), np.uint8)
    assert ai_ensemble.predict(image)["details"]["error"]
    assert ai_ensemble.predict(image)["score"] == 0.7
    ai_ensemble.predict(image)
    assert len(calls) == 2  # loaded once, then reused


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


# ── Face crops ─────────────────────────────────────────

@pytest.mark.parametrize("backend, side", [
    ("mtcnn", 156),        # 1.3 x the 120 px box height
    ("haarcascade", 150),  # 100 px box + 25% each side
])
def test_face_crop_is_square_and_upright_only_with_landmarks(monkeypatch, backend, side):
    detector = types.SimpleNamespace(
        detect=lambda rgb, landmarks: (np.array([[155.0, 140.0, 245.0, 260.0]]), np.array([0.99]),
                                       np.array([[[180, 185], [220, 185], [200, 210], [184, 232], [216, 232]]])),
        detectMultiScale=lambda gray, **kw: np.array([[150, 150, 100, 100]]))
    monkeypatch.setattr(preprocessor, "_get_detector", lambda: (detector, backend))
    face, = preprocessor.extract_faces_from_image(np.zeros((400, 400, 3), np.uint8))
    x1, y1, x2, y2 = face.bbox
    assert (x2 - x1, y2 - y1) == (side, side)  # square, so the face is not stretched
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (200, 200)
    assert (face.aligned is not None) == (backend == "mtcnn")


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


# ── Storage, cleanup and readiness ─────────────────────────────────────

class FakeMinio:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def bucket_exists(self, bucket):
        return True

    def list_objects(self, bucket, prefix, recursive):
        return [types.SimpleNamespace(object_name=n, size=len(d)) for n, d in self.objects.items() if n.startswith(prefix)]

    def fget_object(self, bucket, name, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.objects[name])

    def remove_object(self, bucket, name):
        del self.objects[name]


@pytest.fixture
def minio(monkeypatch):
    fake = FakeMinio()
    monkeypatch.setattr("app.storage._get_client", lambda: fake)
    return fake


def _old_folder(root, files: dict[str, bytes]) -> Path:
    folder = root / uuid.uuid4().hex
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    os.utime(folder, (0, 0))
    return folder


def test_cleanup_never_deletes_the_only_copy(client, minio):
    from app.tasks.maintenance import cleanup_local_files
    video = _old_folder(settings.UPLOAD_DIR, {"clip.mp4": b"video", "clip.wav": b"extracted"})
    minio.objects[f"evidence/{video.name}/original/clip.mp4"] = b"video"
    results = _old_folder(settings.OUTPUT_DIR, {"report.pdf": b"pdf", "ela_overlay_1.png": b"png"})
    minio.objects |= {f"reports/{results.name}/report.pdf": b"pdf", f"heatmaps/{results.name}/ela_ela_overlay_1.png": b"png"}
    never_stored = _old_folder(settings.UPLOAD_DIR, {"only.jpg": b"evidence"})
    half_stored = _old_folder(settings.OUTPUT_DIR, {"report.pdf": b"new report"})
    minio.objects[f"reports/{half_stored.name}/report.pdf"] = b"old"

    assert cleanup_local_files()["errors"] == 0
    assert [p.exists() for p in (video, results, never_stored, half_stored)] == [False, False, True, True]


def test_cleanup_deletes_nothing_when_storage_is_down(client, monkeypatch):
    from app.tasks.maintenance import cleanup_local_files
    folder = _old_folder(settings.UPLOAD_DIR, {"a.jpg": b"x"})
    monkeypatch.setattr("app.storage._get_client", lambda: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ConnectionError):
        cleanup_local_files()
    assert folder.exists()


def test_files_come_back_from_storage_after_cleanup(client, minio):
    from app.db.models import Analysis, Heatmap
    uid = _upload(client).json()["analysis_id"]
    with tasks.SyncSession() as db:
        row = db.query(Analysis).filter_by(uid=uid).one()
        original, evidence_id = Path(row.storage_path), row.evidence_id
        row.report_path = str(settings.OUTPUT_DIR / uid / "report.pdf")
        db.add(Heatmap(analysis_id=row.id, heatmap_type="ela", storage_path=str(settings.OUTPUT_DIR / uid / "ela_overlay_1.png")))
        db.commit()
    data = original.read_bytes()
    original.unlink()
    assert client.get(f"/api/v1/results/{uid}/report").status_code == 404  # gone everywhere: a clean error

    minio.objects |= {f"evidence/{evidence_id}/original/{original.name}": data,
                      f"reports/{uid}/report.pdf": b"pdf", f"heatmaps/{uid}/ela_ela_overlay_1.png": b"png"}
    assert client.get(f"/api/v1/results/{uid}/report").content == b"pdf"
    assert client.get(f"/api/v1/results/{uid}/heatmap?type=ela").content == b"png"
    assert client.get(f"/api/v1/results/{uid}/original").content == data


def test_deleting_an_analysis_removes_its_local_files(client, minio):
    from app.db.models import Analysis
    uid = _upload(client).json()["analysis_id"]
    with tasks.SyncSession() as db:
        row = db.query(Analysis).filter_by(uid=uid).one()
        original, evidence_id = Path(row.storage_path), row.evidence_id
    output = settings.OUTPUT_DIR / uid
    output.mkdir(parents=True)
    assert client.delete(f"/api/v1/results/{uid}").status_code == 200
    tasks.delete_analysis_files_task.run(uid, evidence_id)
    assert not original.exists() and not output.exists()


def test_upload_can_be_retried_after_the_queue_was_down(client, monkeypatch):
    png = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()

    def down(*args):
        raise ConnectionError
    monkeypatch.setattr(tasks.run_analysis_task, "delay", down)
    assert _upload(client, png).status_code == 503
    monkeypatch.setattr(tasks.run_analysis_task, "delay", lambda *a: None)
    again = _upload(client, png).json()
    assert again["status"] == "processing" and not again["cached"]


def test_ready_reports_a_dead_queue(client, monkeypatch):
    monkeypatch.setattr("app.api.routes._ping_redis", lambda: None)
    assert client.get("/api/v1/ready").json() == {"database": "ok", "queue": "ok"}
    monkeypatch.setattr("app.api.routes._ping_redis", lambda: 1 / 0)
    r = client.get("/api/v1/ready")
    assert r.status_code == 503 and r.json() == {"database": "ok", "queue": "unavailable"}


def test_failed_save_is_not_reported_as_success(client, monkeypatch):
    from app.database import AsyncSession

    async def disk_full(self):
        raise OSError("disk full")
    monkeypatch.setattr(AsyncSession, "commit", disk_full)
    browser = TestClient(client.app, raise_server_exceptions=False, headers=client.headers)
    assert browser.post("/api/v1/cases", json={"name": "Case"}).status_code == 500


def test_audit_log_is_written_for_requests_that_save(client):
    from app.db.models import AuditLog
    with tasks.SyncSession() as db:
        before = db.query(AuditLog).filter_by(endpoint="/api/v1/cases", method="POST").count()
        client.post("/api/v1/cases", json={"name": "Case"})
        db.rollback()
        assert db.query(AuditLog).filter_by(endpoint="/api/v1/cases", method="POST").count() == before + 1


# ── Improvements phase ─────────────────────────────────────────────────

def test_redis_outage_is_not_retried_on_every_request(monkeypatch):
    import redis
    from app import token_blocklist
    tries = []

    def down(*args, **kwargs):
        tries.append(1)
        raise ConnectionError
    monkeypatch.setattr(redis, "from_url", down)
    monkeypatch.setattr(token_blocklist, "_redis_client", None)
    monkeypatch.setattr(token_blocklist, "_retry_at", 0.0)
    assert not any(token_blocklist.is_token_blocked("x") for _ in range(5))
    assert len(tries) == 1
    monkeypatch.setattr(token_blocklist, "_retry_at", 0.0)  # 10 seconds later
    token_blocklist.is_token_blocked("x")
    assert len(tries) == 2


def test_stuck_analysis_is_failed_and_can_be_uploaded_again(client):
    from datetime import datetime, timedelta, timezone
    from app.db.models import Analysis
    from app.tasks.maintenance import fail_stuck_analyses
    png = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()
    stuck, running = _upload(client, png).json()["analysis_id"], _upload(client).json()["analysis_id"]
    with tasks.SyncSession() as db:
        db.query(Analysis).filter_by(uid=stuck).one().created_at = datetime.now(timezone.utc) - timedelta(hours=7)
        db.commit()
    assert fail_stuck_analyses() == 1
    assert client.get(f"/api/v1/results/{stuck}").json()["status"] == "failed"
    assert client.get(f"/api/v1/results/{running}").json()["status"] == "processing"
    assert _upload(client, png).json()["analysis_id"] != stuck


def test_history_can_be_searched(client):
    from app.db.models import Analysis
    ids = [_upload(client).json()["analysis_id"] for _ in range(3)]
    with tasks.SyncSession() as db:
        for uid, name, verdict in zip(ids, ("Passport_100%.png", "holiday.png", "passport2.png"), ("LIKELY_FAKE", "LIKELY_FAKE", None)):
            row = db.query(Analysis).filter_by(uid=uid).one()
            row.filename, row.verdict = name, verdict
        db.commit()
    find = lambda **p: {a["filename"] for a in client.get("/api/v1/history", params=p).json()["analyses"]}
    assert find(q="PASSPORT") == {"Passport_100%.png", "passport2.png"}
    assert find(q="0%") == {"Passport_100%.png"}  # % is text, not a wildcard
    assert find(q="passport", verdict="LIKELY_FAKE") == {"Passport_100%.png"}
    assert client.get("/api/v1/history", params={"q": "passport", "per_page": 1}).json()["total"] == 2


def test_case_lists_its_evidence_once_and_only_to_its_owner(client):
    case_id = client.post("/api/v1/cases", json={"name": "Case"}).json()["case_id"]
    kept, deleted = (_upload(client).json()["analysis_id"] for _ in range(2))
    for uid in (kept, kept, deleted):
        assert client.post(f"/api/v1/cases/{case_id}/evidence", json={"analysis_id": uid}).status_code == 201
    assert client.get(f"/api/v1/cases/{case_id}").json()["evidence_count"] == 2
    client.delete(f"/api/v1/results/{deleted}")
    assert [a["analysis_id"] for a in client.get(f"/api/v1/cases/{case_id}/evidence").json()] == [kept]
    assert client.get(f"/api/v1/cases/{case_id}/evidence", headers=_new_user(client)).status_code == 403
    assert client.post("/api/v1/cases", json={"name": "x" * 256}).status_code == 422


def test_results_name_the_detectors_that_could_not_run(client):
    from app.db.models import Analysis
    uid = _upload(client).json()["analysis_id"]
    assert client.get(f"/api/v1/results/{uid}").json()["failed_pipelines"] == []
    with tasks.SyncSession() as db:
        db.query(Analysis).filter_by(uid=uid).one().failed_pipelines = ["biometric"]
        db.commit()
    assert client.get(f"/api/v1/results/{uid}").json()["failed_pipelines"] == ["biometric"]


def test_repeated_evidence_id_never_overwrites_a_file(client, monkeypatch):
    from app.api import routes
    from app.forensic.chain_of_custody import generate_evidence_id
    ids = {generate_evidence_id() for _ in range(5000)}
    assert len(ids) == 5000 and max(map(len, ids)) <= 30  # the column holds 30

    same = ids.pop()
    monkeypatch.setattr(routes, "generate_evidence_id", lambda prefix: same)
    first = _upload(client).json()["analysis_id"]
    before = client.get(f"/api/v1/results/{first}/original").content
    browser = TestClient(client.app, raise_server_exceptions=False, headers=_new_user(client))
    assert _upload(browser).status_code == 500
    assert client.get(f"/api/v1/results/{first}/original").content == before


# ── Users, passwords and 2FA ───────────────────────────────────────────

PASSWORD = "Passw0rd!x"


@pytest.fixture
def admin(client):
    """Headers of an admin. `client` itself stays an ordinary examiner."""
    import asyncio
    from app.make_admin import make_admin
    headers = _new_user(client)
    assert asyncio.run(make_admin(_email(client, headers))) is None  # existing account keeps its password
    return headers


def _email(client, headers=None):
    return client.get("/api/v1/auth/profile", headers=headers).json()["email"]


def _login(client, email, password=PASSWORD, code=None):
    body = {"email": email, "password": password, **({"totp_code": code} if code else {})}
    return client.post(f"/api/v1/auth/login{'/2fa' if code else ''}", json=body)


def test_only_admins_manage_users(client, admin):
    assert client.get("/api/v1/admin/users").status_code == 403
    assert client.post("/api/v1/admin/users", json={"email": "a@example.test"}).status_code == 403
    me = client.get("/api/v1/auth/profile", headers=admin).json()["user_id"]
    for call in (lambda u: client.patch(u, json={"role": "viewer"}, headers=admin), lambda u: client.post(u + "/reset", headers=admin)):
        assert call(f"/api/v1/admin/users/{me}").status_code == 400  # an admin must remain


def test_admin_adds_disables_and_resets_a_user(client, admin):
    from app.db.models import AuditLog
    email = f"{uuid.uuid4().hex}@example.test"
    added = client.post("/api/v1/admin/users", json={"email": email, "role": "viewer"}, headers=admin)
    assert added.status_code == 201
    url, first = f"/api/v1/admin/users/{added.json()['user_id']}", added.json()["temporary_password"]
    session = {"Authorization": f"Bearer {_login(client, email, first).json()['access_token']}"}
    assert _upload_as(client, session).status_code == 403

    client.patch(url, json={"role": "examiner"}, headers=admin)
    assert _upload_as(client, session).status_code == 200  # no new sign-in needed
    client.patch(url, json={"is_active": False}, headers=admin)
    assert client.get("/api/v1/history", headers=session).status_code == 403
    assert _login(client, email, first).status_code == 403
    client.patch(url, json={"is_active": True}, headers=admin)
    assert client.get("/api/v1/history", headers=session).status_code == 200

    second = client.post(f"{url}/reset", headers=admin).json()["temporary_password"]
    assert client.get("/api/v1/history", headers=session).status_code == 401
    assert _login(client, email, first).status_code == 401 and _login(client, email, second).status_code == 200

    listed = [u for u in client.get("/api/v1/admin/users", headers=admin).json() if u["email"] == email]
    assert listed[0]["temporary_password"] is None
    with tasks.SyncSession() as db:
        log = [a.endpoint.split(":")[0] for a in db.query(AuditLog).filter(AuditLog.method == "ADMIN", AuditLog.endpoint.contains(email)).order_by(AuditLog.id)]
    assert log == ["added as viewer", "role viewer to examiner", "disabled", "enabled", "sign-in reset"]


def _upload_as(client, headers):
    png = cv2.imencode(".png", np.random.randint(0, 255, (16, 16, 3), np.uint8))[1].tobytes()
    return client.post("/api/v1/analyze", files={"file": ("e.png", png, "image/png")}, headers=headers)


def test_2fa_from_setup_to_removal(client, admin):
    import pyotp
    email = _email(client)
    client.post("/api/v1/auth/2fa/setup")
    assert _login(client, email).json()["access_token"]  # an unfinished setup must not lock anyone out
    setup = client.post("/api/v1/auth/2fa/setup").json()  # and can be started again
    totp = pyotp.TOTP(setup["secret"])
    assert client.post("/api/v1/auth/2fa/verify", json={"totp_code": "abcdef"}).status_code == 400  # 401 signs the page out
    assert client.post("/api/v1/auth/2fa/verify", json={"totp_code": totp.now()}).status_code == 200

    login = _login(client, email).json()
    assert login["requires_2fa"] and login["access_token"] is None
    assert _login(client, email, code="abcdef").status_code == 401
    assert _login(client, email, code=totp.now()).json()["access_token"]

    user_id = client.get("/api/v1/auth/profile").json()["user_id"]
    client.patch(f"/api/v1/admin/users/{user_id}", json={"is_active": False}, headers=admin)
    assert _login(client, email, code=totp.now()).status_code == 403
    client.patch(f"/api/v1/admin/users/{user_id}", json={"is_active": True}, headers=admin)
    assert client.request("DELETE", "/api/v1/auth/2fa", json={"totp_code": totp.now()}).status_code == 200
    assert _login(client, email).json()["access_token"]


def test_password_change_ends_other_sessions(client):
    email = _email(client)
    other = {"Authorization": f"Bearer {_login(client, email).json()['access_token']}"}
    change = lambda old, new: client.post("/api/v1/auth/password", json={"current_password": old, "new_password": new})
    assert change("wrong", "N3w!passw").status_code == 400
    assert change(PASSWORD, "weak").status_code == 422
    token = change(PASSWORD, "N3w!passw").json()["access_token"]
    assert client.get("/api/v1/history", headers=other).status_code == 401
    assert client.get("/api/v1/history", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert _login(client, email).status_code == 401 and _login(client, email, "N3w!passw").status_code == 200


def test_password_too_long_for_bcrypt_is_refused_not_a_crash(client):
    long = "Aa1!" + "x" * 80
    assert client.post("/api/v1/auth/register", json={"email": "long@example.test", "password": long}).status_code == 422
    assert _login(client, _email(client), long).status_code == 401


def test_registration_can_be_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_REGISTRATION", False)
    r = client.post("/api/v1/auth/register", json={"email": "x@example.test", "password": PASSWORD})
    assert r.status_code == 403 and "administrator" in r.json()["detail"]

def test_reviewers_see_everyones_work_and_examiners_only_their_own(client, admin):
    uid = _upload(client).json()["analysis_id"]
    case_id = client.post("/api/v1/cases", json={"name": "Case"}).json()["case_id"]
    reviewer = _new_user(client)
    reviewer_id = client.get("/api/v1/auth/profile", headers=reviewer).json()["user_id"]
    assert client.get("/api/v1/history", params={"everyone": True}).status_code == 403
    client.patch(f"/api/v1/admin/users/{reviewer_id}", json={"role": "reviewer"}, headers=admin)

    listed = client.get("/api/v1/history", params={"everyone": True, "per_page": 100}, headers=reviewer).json()["analyses"]
    assert {a["analysis_id"]: a["owner"] for a in listed}[uid] == _email(client)
    assert client.get("/api/v1/history", headers=reviewer).json()["total"] == 0
    assert {c["case_id"]: c["owner"] for c in client.get("/api/v1/cases", headers=reviewer).json()}[case_id] == _email(client)
    assert client.post(f"/api/v1/cases/{case_id}/notes", json={"content": "x"}, headers=reviewer).status_code == 403


def test_closed_case_cannot_change_until_reopened(client):
    case = f"/api/v1/cases/{client.post('/api/v1/cases', json={'name': 'Case'}).json()['case_id']}"
    held, other = (_upload(client).json()["analysis_id"] for _ in range(2))
    client.post(f"{case}/evidence", json={"analysis_id": held})
    client.put(case, json={"status": "closed"})
    client.put(case, json={"status": "closed"})  # no second note

    assert client.post(f"{case}/evidence", json={"analysis_id": other}).status_code == 409
    assert client.post(f"{case}/notes", json={"content": "late"}).status_code == 409
    assert client.delete(f"/api/v1/results/{held}").status_code == 409
    assert client.delete(f"/api/v1/results/{other}").status_code == 200

    client.put(case, json={"status": "in_progress"})
    assert client.post(f"{case}/notes", json={"content": "more"}).status_code == 201
    assert client.delete(f"/api/v1/results/{held}").status_code == 200
    assert [n["content"] for n in client.get(f"{case}/notes").json()] == [
        "Status changed from open to closed", "Status changed from closed to in progress", "more"]

def _finish(uid, tmp, **columns):
    """What the worker leaves behind for a finished analysis."""
    from app.db.models import Analysis
    with tasks.SyncSession() as db:
        row = db.query(Analysis).filter_by(uid=uid).one()
        row.status, row.overall_score, row.verdict = "completed", 70.0, "LIKELY_FAKE"
        row.report_path = str(tmp / uid / "report.pdf")
        for name, value in columns.items():
            setattr(row, name, value)
        db.commit()


def test_examiner_signs_a_conclusion_into_the_report(client, admin, tmp_path, monkeypatch):
    from app.pipeline import report
    uid = _upload(client).json()["analysis_id"]
    url = f"/api/v1/results/{uid}/conclusion"
    fake = {"conclusion": "FAKE", "note": "The left ear is <b>doubled</b>."}
    assert client.put(url, json=fake).status_code == 409  # not finished yet

    _finish(uid, tmp_path, exif_data={"Image Make": "Canon"})
    for bad in ({"conclusion": "FAKE", "note": "  "}, {"conclusion": "MAYBE", "note": "x"}, {"conclusion": "FAKE", "note": "\u0928\u0915\u0932\u0940"}):
        assert client.put(url, json=bad).status_code == 422
    assert client.put(url, json=fake, headers=_new_user(client)).status_code == 403

    seen, real = [], report.Paragraph
    monkeypatch.setattr(report, "Paragraph", lambda text, *a, **k: seen.append(text) or real(text, *a, **k))
    signed = client.put(url, json=fake).json()
    me = _email(client)
    assert (signed["conclusion"], signed["concluded_by"], signed["verdict"]) == ("FAKE", me, "LIKELY_FAKE")
    text = " ".join(seen)
    assert me in text and "&lt;b&gt;doubled&lt;/b&gt;" in text and "Canon" in text and "Not signed" not in text
    assert client.get(f"/api/v1/results/{uid}/report").content.startswith(b"%PDF")

    client.put(url, json={"conclusion": "INCONCLUSIVE", "note": "Second look."}, headers=admin)
    details = [e["details"] for e in client.get(f"/api/v1/results/{uid}/custody").json() if e["action"] == "conclusion_signed"]
    assert "doubled" in details[0] and f"Replaces: fake, signed by {me}" in details[1]
    assert client.get("/api/v1/history").json()["analyses"][0]["conclusion"] == "INCONCLUSIVE"


def test_nothing_is_signed_when_the_report_fails_or_the_case_is_closed(client, tmp_path, monkeypatch):
    uid = _upload(client).json()["analysis_id"]
    _finish(uid, tmp_path)
    url, body = f"/api/v1/results/{uid}/conclusion", {"conclusion": "FAKE", "note": "x"}
    unchanged = lambda: client.get(f"/api/v1/results/{uid}").json()["conclusion"] is None

    def broken(**kwargs):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr("app.pipeline.report.generate_report", broken)
        browser = TestClient(client.app, raise_server_exceptions=False, headers=dict(client.headers))
        assert browser.put(url, json=body).status_code == 500 and unchanged()

    case = f"/api/v1/cases/{client.post('/api/v1/cases', json={'name': 'Case'}).json()['case_id']}"
    client.post(f"{case}/evidence", json={"analysis_id": uid})
    client.put(case, json={"status": "closed"})
    assert client.put(url, json=body).status_code == 409 and unchanged()


def test_worker_puts_the_metadata_and_time_received_in_the_report(client, monkeypatch):
    from app.db.models import Analysis
    uid = _upload(client).json()["analysis_id"]
    with tasks.SyncSession() as db:
        row = db.query(Analysis).filter_by(uid=uid).one()
        pk, path, received = row.id, row.storage_path, row.created_at
    monkeypatch.setattr("app.pipeline.ensemble.run_all_pipelines", lambda *a: {
        "overall_score": 1.0, "verdict": "AUTHENTIC", "pipeline_scores": [], "failed_pipelines": [],
        "results_raw": {"exif": {"exif_data": {"Image Make": "Canon"}}}})
    monkeypatch.setattr("app.pipeline.preprocessor.preprocess", lambda *a: PreprocessResult())
    monkeypatch.setattr(tasks.run_analysis_task, "update_state", lambda **k: None)
    given = {}
    monkeypatch.setattr("app.pipeline.report.generate_report", lambda **k: given.update(k))
    assert tasks.run_analysis_task.run(pk, path, "image")["status"] == "completed"
    assert given["exif_data"] == {"Image Make": "Canon"} and given["received_at"] == received
