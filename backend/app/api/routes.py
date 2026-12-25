"""Core Analysis API — /analyze, /results, /history, /health endpoints.

All analysis routes require authentication via JWT or API key.
The /health and /ready endpoints are public.
"""

from __future__ import annotations

import logging
import os
import time
import asyncio
import aiofiles
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, Query
from fastapi.responses import FileResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import engine, get_db
from app.db import crud
from app.db.models import User
from app.deps import require_min_role, limiter
from app.forensic.chain_of_custody import generate_evidence_id
from app.schemas import (
    AnalysisResponse, AnalysisSummary, HealthResponse, HistoryResponse,
    ConclusionRequest, PipelineScore, AnalysisStatus, MediaType, Verdict,
)
from app.security import compute_file_hash, sanitize_filename
from app.storage import evidence_object, heatmap_object, report_object, restore_if_missing

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["analysis"])

_start_time = time.time()


# ── Magic-byte signatures ──────────────────────────────────────────────
# Maps (offset, magic_bytes) → media_type it proves.
# offset is where in the file to look (most are 0, RIFF-based files differ).
_IMAGE_MAGIC: list[tuple[int, bytes]] = [
    (0, b"\xff\xd8\xff"),           # JPEG
    (0, b"\x89PNG\r\n\x1a\n"),      # PNG
    (0, b"RIFF"),                   # WebP container (checked with WEBP below)
    (0, b"BM"),                     # BMP
    (0, b"II*\x00"),                # TIFF little-endian
    (0, b"MM\x00*"),                # TIFF big-endian
]
_VIDEO_MAGIC: list[tuple[int, bytes]] = [
    (4,  b"ftyp"),                  # MP4 / MOV / M4V (ISO base media)
    (0,  b"RIFF"),                  # AVI container
    (0,  b"\x1aE\xdf\xa3"),         # MKV / WebM (EBML header)
    (0,  b"FLV\x01"),               # FLV (just in case)
]

def _validate_magic_bytes(file_path: str, media_type: str) -> str | None:
    """Read first 16 bytes of file and verify against known magic signatures.

    Returns an error message string on failure, None on success.
    This runs in a thread (blocking I/O is fine here since it's off the event loop).
    """
    try:
        with open(file_path, "rb") as fh:
            header = fh.read(16)
    except OSError as e:
        return f"Cannot read uploaded file: {e}"

    if len(header) < 4:
        return "File is too small to be a valid image or video"

    if media_type == "image":
        # Special case: RIFF container could be WebP — check bytes 8-12
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            return None  # Valid WebP
        for offset, magic in _IMAGE_MAGIC:
            if offset == 0 and header[:len(magic)] == magic and magic != b"RIFF":
                return None  # Known image magic
        return (
            "File content does not match an allowed image format. "
            "Supported: JPEG, PNG, WebP, BMP, TIFF"
        )

    if media_type == "video":
        # RIFF with AVI list
        if header[:4] == b"RIFF":
            return None  # AVI
        for offset, magic in _VIDEO_MAGIC:
            chunk = header[offset:offset + len(magic)]
            if chunk == magic:
                return None
        return (
            "File content does not match an allowed video format. "
            "Supported: MP4, AVI, MOV, WebM, MKV"
        )

    return "Unknown media type"


# ── Health (PUBLIC — no auth required) ─────────────────────────────────


@router.get("/health", response_model=HealthResponse)
async def health():
    gpu_available = False
    gpu_name = None
    device = settings.resolved_device
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        device=device,
        uptime_seconds=time.time() - _start_time,
    )


def _ping_redis() -> None:
    import redis
    redis.from_url(settings.REDIS_URL, socket_connect_timeout=2, socket_timeout=2).ping()


async def _ping_db() -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


@router.get("/ready")
async def ready(response: Response):
    """503 unless the database and the queue answer. For container health checks and uptime monitors."""
    checks = {}
    for name, check in (("database", _ping_db()), ("queue", asyncio.to_thread(_ping_redis))):
        try:
            await asyncio.wait_for(check, timeout=5)
            checks[name] = "ok"
        except Exception as e:
            logger.error(f"Readiness: {name} unavailable: {e}")
            checks[name] = "unavailable"
            response.status_code = 503
    return checks


# ── Response builder (shared by analyze + get_results) ────────────────

def _build_analysis_response(
    analysis,
    pipe_results: list,
    heatmaps: list,
    cached: bool = False,
) -> "AnalysisResponse":
    """Build a consistent AnalysisResponse from DB objects.

    Centralising this prevents the dedup path and the GET /results path
    from returning subtly different shapes.
    """
    return AnalysisResponse(
        analysis_id=analysis.uid,
        evidence_id=analysis.evidence_id,
        status=AnalysisStatus(analysis.status),
        filename=analysis.filename,
        media_type=MediaType(analysis.media_type),
        sha256=analysis.sha256,
        overall_score=analysis.overall_score,
        verdict=analysis.verdict,
        verdict_limits=[settings.THRESH_AUTHENTIC, settings.THRESH_LIKELY_AUTH,
                        settings.THRESH_SUSPICIOUS, settings.THRESH_LIKELY_FAKE],
        pipeline_scores=[
            PipelineScore(
                pipeline=pr.pipeline, tier=pr.tier, score=pr.score,
                confidence=pr.confidence, execution_ms=pr.execution_ms,
                details=pr.details or {},
            )
            for pr in pipe_results
        ],
        heatmap_urls=[
            f"/api/v1/results/{analysis.uid}/heatmap?type={h.heatmap_type}"
            for h in heatmaps
        ],
        exif_data=analysis.exif_data,
        failed_pipelines=analysis.failed_pipelines or [],
        report_url=f"/api/v1/results/{analysis.uid}/report" if analysis.report_path else None,
        created_at=analysis.created_at,
        completed_at=analysis.completed_at,
        conclusion=analysis.conclusion,
        conclusion_note=analysis.conclusion_note,
        concluded_by=analysis.concluded_by,
        concluded_at=analysis.concluded_at,
        cached=cached,
    )


# ── Analyze (AUTHENTICATED — examiner+) ───────────────────────────────

@router.post("/analyze", response_model=AnalysisResponse)
@limiter.limit("20/hour")  # Anti GPU-flood: 20 uploads/hr per IP. Must sit below @router to take effect
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("examiner")),
):
    """Upload media file and run full analysis pipeline."""
    # Validate MIME type from HTTP header (first gate)
    content_type = file.content_type or ""
    is_image = content_type in settings.ALLOWED_IMAGE_TYPES
    is_video = content_type in settings.ALLOWED_VIDEO_TYPES

    if not is_image and not is_video:
        raise HTTPException(400, f"Unsupported file type: {content_type}")

    media_type = "image" if is_image else "video"

    # ── Sanitize filename (CRITICAL: prevents path traversal) ─────────
    safe_filename = sanitize_filename(file.filename or "upload")

    # Save uploaded file with STREAMING (don't buffer into RAM)
    evidence_id = generate_evidence_id(settings.EVIDENCE_ID_PREFIX)
    upload_dir = settings.UPLOAD_DIR / evidence_id
    upload_dir.mkdir(parents=True)  # fails rather than mix two people's evidence in one folder
    file_path = str(upload_dir / safe_filename)

    # Verify resolved path is inside upload_dir (belt + suspenders)
    resolved = Path(file_path).resolve()
    if not str(resolved).startswith(str(upload_dir.resolve())):
        raise HTTPException(400, "Invalid filename")

    total_bytes = 0
    oversized = False
    async with aiofiles.open(file_path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > settings.max_upload_bytes:
                # Flag it and break — let async with close the file cleanly
                oversized = True
                break
            await f.write(chunk)

    # Unlink partial file AFTER async with exits (file is fully closed now)
    if oversized:
        try:
            os.unlink(file_path)
        except OSError:
            pass
        raise HTTPException(413, f"File exceeds {settings.MAX_UPLOAD_MB}MB limit")

    # Magic byte validation (second gate — the real check)
    # HTTP Content-Type is set by the client and trivially spoofable.
    # The file's actual bytes cannot be faked.
    _magic_error = await asyncio.to_thread(_validate_magic_bytes, file_path, media_type)
    if _magic_error:
        try:
            os.unlink(file_path)
        except OSError:
            pass
        raise HTTPException(400, _magic_error)

    sha256 = await asyncio.to_thread(compute_file_hash, file_path, "sha256")
    sha512 = await asyncio.to_thread(compute_file_hash, file_path, "sha512")

    # ── Duplicate detection (SHA-256 dedup) ────────────────────────────
    # Check if this user already analyzed this exact file (same SHA-256).
    # Skip re-processing to avoid wasting GPU cycles on identical input.
    # Never match other users' analyses: that would reveal their filename and verdict.
    existing = await crud.get_analysis_by_sha256(
        db, sha256, user_id=current_user.id, exclude_status="failed"
    )
    if existing:
        # Clean up the freshly uploaded copy — we don't need it
        try:
            import shutil
            shutil.rmtree(str(upload_dir), ignore_errors=True)
        except Exception:
            pass

        # Record that this user re-submitted the same evidence
        client_ip = request.client.host if request.client else "unknown"
        await crud.add_custody_log(
            db, existing.id,
            action="duplicate_submission",
            actor=current_user.email,
            ip_address=client_ip,
            details=(
                f"Duplicate upload detected: SHA-256 matches existing analysis "
                f"{existing.uid}. Re-submitter: {current_user.email}"
            ),
            file_hash=sha256,
        )
        await db.commit()

        # Fetch child records so we can return a full response
        pipe_results = await crud.get_pipeline_results(db, existing.id)
        heatmaps = await crud.get_heatmaps(db, existing.id)

        logger.info(
            f"Dedup hit: analysis {existing.uid} already has SHA-256={sha256[:16]}... "
            f"Returning cached result to {current_user.email}"
        )

        return _build_analysis_response(existing, pipe_results, heatmaps, cached=True)

    # Persist to MinIO for durable storage without blocking event loop
    from app.storage import store_if_available, upload_analysis_file
    await asyncio.to_thread(store_if_available, upload_analysis_file, evidence_id, file_path, content_type)

    # Get client IP for custody log
    client_ip = request.client.host if request.client else "unknown"

    # Create analysis record
    analysis = await crud.create_analysis(
        db,
        evidence_id=evidence_id,
        user_id=current_user.id,
        filename=safe_filename,
        media_type=media_type,
        mime_type=content_type,
        file_size=total_bytes,
        sha256=sha256,
        sha512=sha512,
        storage_path=file_path,
        status="processing",
    )

    # Chain of custody — evidence intake
    await crud.add_custody_log(
        db, analysis.id,
        action="evidence_intake",
        actor=current_user.email,
        ip_address=client_ip,
        details=f"File uploaded: {safe_filename} ({total_bytes} bytes)",
        file_hash=sha256,
    )

    # Commit evidence intake BEFORE dispatching to Celery.
    # If Redis is down and .delay() throws, the custody log must already
    # be durable — the file is on disk and the DB record must reflect that.
    await db.commit()

    # ── Run the full pipeline ─────────────────────────────────────────
    # Dispatch to Celery to prevent blocking the event loop
    from app.tasks.analysis import run_analysis_task
    try:
        await asyncio.to_thread(run_analysis_task.delay, analysis.id, file_path, media_type)
    except Exception:
        # Without this the file would show "processing" forever and could never be uploaded again
        logger.exception(f"Could not queue analysis {analysis.uid}")
        analysis.status = "failed"
        await crud.add_custody_log(
            db, analysis.id, action="analysis_failed", actor="system",
            details="The analysis queue was unavailable", file_hash=sha256,
        )
        await db.commit()
        raise HTTPException(503, "The analysis queue is unavailable. Please upload the file again in a few minutes.")

    # Build response (Processing)
    return AnalysisResponse(
        analysis_id=analysis.uid,
        evidence_id=evidence_id,
        status=AnalysisStatus.PROCESSING,
        filename=safe_filename,
        media_type=MediaType(media_type),
        sha256=sha256,
        created_at=analysis.created_at,
    )


# ── Results (AUTHENTICATED — viewer+) ─────────────────────────────────

@router.get("/results/{analysis_id}", response_model=AnalysisResponse)
async def get_results(
    analysis_id: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")

    # Users can only see their own analyses unless admin/reviewer
    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied to this analysis")

    pipe_results = await crud.get_pipeline_results(db, analysis.id)
    heatmaps = await crud.get_heatmaps(db, analysis.id)

    return _build_analysis_response(analysis, pipe_results, heatmaps)


@router.get("/results/{analysis_id}/report")
async def download_report(
    analysis_id: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis or not analysis.report_path:
        raise HTTPException(404, "Report not found")

    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied")

    if not await asyncio.to_thread(restore_if_missing, analysis.report_path, report_object(analysis.uid)):
        raise HTTPException(404, "Report file missing")
    return FileResponse(analysis.report_path, media_type="application/pdf",
                        filename=f"SecureSight_Report_{analysis_id}.pdf")


# ── Examiner's conclusion (AUTHENTICATED — examiner+) ──────────────────

@router.put("/results/{analysis_id}/conclusion", response_model=AnalysisResponse)
async def sign_conclusion(
    analysis_id: str,
    req: ConclusionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("examiner")),
):
    """Record what the examiner decided, and write it into the PDF report. Can be signed again;
    the custody log keeps every version."""
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")
    if analysis.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(403, "Only the person who uploaded this file, or an admin, can sign a conclusion")
    if closed := await crud.closed_case_with(db, analysis.id):
        raise HTTPException(409, f"This is evidence in the closed case '{closed.name}'. Reopen the case first.")
    await db.refresh(analysis, with_for_update=True)  # two people signing at once: one after the other
    if analysis.status != "completed":
        raise HTTPException(409, "There is no finished analysis to sign")

    replaces = f" Replaces: {analysis.conclusion.lower()}, signed by {analysis.concluded_by}." if analysis.conclusion else ""
    analysis.conclusion = req.conclusion.value
    analysis.conclusion_note = req.note
    analysis.concluded_by = current_user.email
    analysis.concluded_at = datetime.now(timezone.utc)
    await crud.add_custody_log(
        db, analysis.id,
        action="conclusion_signed",
        actor=current_user.email,
        ip_address=request.client.host if request.client else "unknown",
        details=f"Examiner's conclusion: {req.conclusion.value.lower()}. Reasons: {req.note}{replaces}",
        file_hash=analysis.sha256,
    )

    # The report is written before the database is saved: if it fails, nothing counts as signed
    pipe_results = await crud.get_pipeline_results(db, analysis.id)
    heatmaps = await crud.get_heatmaps(db, analysis.id)
    logs = await crud.get_custody_logs(db, analysis.id)
    await asyncio.to_thread(_write_signed_report, analysis, pipe_results, heatmaps, logs, current_user.full_name)
    await db.commit()

    from app.storage import store_if_available, upload_report
    await asyncio.to_thread(store_if_available, upload_report, analysis.uid, analysis.report_path)
    return _build_analysis_response(analysis, pipe_results, heatmaps)


def _write_signed_report(analysis, pipe_results: list, heatmaps: list, logs: list, full_name: str) -> None:
    from app.pipeline.report import generate_report

    for h in heatmaps:
        if not restore_if_missing(h.storage_path, heatmap_object(analysis.uid, h.storage_path, h.heatmap_type)):
            raise HTTPException(503, "The evidence pictures are not available, so the report cannot be written. Try again later.")

    name = full_name.encode("cp1252", "ignore").decode("cp1252").strip()
    path = Path(analysis.report_path or settings.OUTPUT_DIR / analysis.uid / "report.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".new.pdf")
    generate_report(
        output_path=str(draft),
        analysis_id=analysis.uid,
        evidence_id=analysis.evidence_id,
        filename=analysis.filename,
        sha256=analysis.sha256,
        sha512=analysis.sha512,
        overall_score=analysis.overall_score,
        verdict=analysis.verdict,
        pipeline_scores=[
            {"pipeline": p.pipeline, "tier": p.tier, "score": p.score, "confidence": p.confidence,
             "execution_ms": p.execution_ms, "details": p.details or {}}
            for p in pipe_results
        ],
        exif_data=analysis.exif_data,
        custody_log=[
            {"timestamp": str(l.timestamp), "action": l.action, "actor": l.actor, "file_hash": l.file_hash} for l in logs
        ],
        heatmap_paths=[h.storage_path for h in heatmaps],
        failed_pipelines=analysis.failed_pipelines,
        received_at=analysis.created_at,
        conclusion={
            "label": analysis.conclusion.capitalize(),
            "note": analysis.conclusion_note,
            "signed_by": f"{name} ({analysis.concluded_by})" if name else analysis.concluded_by,
            "signed_at": analysis.concluded_at,
        },
    )
    draft.replace(path)  # never leaves a half-written report behind
    analysis.report_path = str(path)


# ── Task progress (AUTHENTICATED — viewer+) ────────────────────────────

@router.get("/results/{analysis_id}/progress")
async def get_analysis_progress(
    analysis_id: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    """Real-time pipeline progress for an in-flight analysis.

    Reads the Celery task state from Redis result backend.
    The task_id is stored in Redis (key: task_id:{analysis_uid}) by the
    worker at task start — no DB migration required.

    Returns a progress object:
      { stage, pct, detail, status, analysis_id }

    Possible statuses: pending, preprocessing, pipelines, visuals,
                       report, completed, failed, unknown
    """
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")
    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied")

    # Short-circuit: if already done, return instantly without hitting Celery
    if analysis.status == "completed":
        return {
            "analysis_id": analysis_id,
            "status": "completed",
            "stage": "complete",
            "pct": 100,
            "detail": "Analysis complete",
        }
    if analysis.status == "failed":
        return {
            "analysis_id": analysis_id,
            "status": "failed",
            "stage": "failed",
            "pct": 0,
            "detail": "Analysis failed — see custody log for error details",
        }

    # Look up Celery task_id from Redis
    try:
        from app.token_blocklist import _get_redis
        _rc = _get_redis()
        task_id = _rc.get(f"task_id:{analysis_id}") if _rc else None
    except Exception:
        task_id = None

    if not task_id:
        # Worker hasn't started yet or Redis is unavailable
        return {
            "analysis_id": analysis_id,
            "status": "pending",
            "stage": "queued",
            "pct": 5,
            "detail": "Waiting for worker to pick up task",
        }

    # Query Celery result backend for task state
    try:
        from app.tasks.celery_app import celery_app as _celery
        result = _celery.AsyncResult(task_id)
        state = result.state
        meta = result.info or {}

        if state == "PROGRESS":
            return {
                "analysis_id": analysis_id,
                "status": "processing",
                "stage": meta.get("stage", "running"),
                "pct": meta.get("pct", 30),
                "detail": meta.get("detail", "Running..."),
            }
        if state == "SUCCESS":
            return {
                "analysis_id": analysis_id,
                "status": "completed",
                "stage": "complete",
                "pct": 100,
                "detail": "Analysis complete",
            }
        if state == "FAILURE":
            return {
                "analysis_id": analysis_id,
                "status": "failed",
                "stage": "failed",
                "pct": 0,
                "detail": str(meta)[:200] if meta else "Task failed",
            }
        # PENDING / STARTED / RETRY
        return {
            "analysis_id": analysis_id,
            "status": state.lower(),
            "stage": "starting",
            "pct": 5,
            "detail": "Task queued or starting",
        }
    except Exception as e:
        logger.warning(f"Progress check failed for {analysis_id}: {e}")
        return {
            "analysis_id": analysis_id,
            "status": analysis.status,
            "stage": "unknown",
            "pct": 50,
            "detail": "Progress unavailable — analysis still running",
        }


@router.get("/results/{analysis_id}/heatmap")
async def get_heatmap(
    analysis_id: str,
    type: str = "ela",
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")

    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied")

    heatmaps = await crud.get_heatmaps(db, analysis.id)
    match = [h for h in heatmaps if h.heatmap_type == type]
    if not match or not await asyncio.to_thread(
        restore_if_missing, match[0].storage_path, heatmap_object(analysis.uid, match[0].storage_path, type)
    ):
        raise HTTPException(404, f"Heatmap '{type}' not found")

    return FileResponse(match[0].storage_path, media_type="image/png")


@router.get("/results/{analysis_id}/original")
async def get_original_file(
    analysis_id: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    """Serve the original uploaded evidence file for the forensic viewer."""
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")

    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied")

    if not analysis.storage_path or not await asyncio.to_thread(
        restore_if_missing, analysis.storage_path, evidence_object(analysis.evidence_id, analysis.storage_path)
    ):
        raise HTTPException(404, "Original file not found on disk")

    # Determine media type from mime_type stored on record
    media_type = analysis.mime_type or "application/octet-stream"
    return FileResponse(
        analysis.storage_path,
        media_type=media_type,
        filename=analysis.filename,
    )


@router.get("/history", response_model=HistoryResponse)
@limiter.limit("60/minute")  # Prevent scraping at high speed
async def get_history(
    request: Request,
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    q: str = Query("", max_length=255, description="Part of the filename or evidence ID"),
    verdict: Verdict | None = None,
    everyone: bool = Query(False, description="All users' analyses. Reviewers and admins only"),
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    if everyone and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Only reviewers and admins can see everyone's analyses")
    total, items = await crud.get_user_analyses(
        db, user_id=None if everyone else current_user.id, page=page, per_page=per_page, search=q, verdict=verdict and verdict.value
    )

    return HistoryResponse(
        total=total, page=page, per_page=per_page,
        analyses=[
            AnalysisSummary(
                analysis_id=a.uid, evidence_id=a.evidence_id, filename=a.filename,
                media_type=a.media_type, status=a.status,
                overall_score=a.overall_score, verdict=a.verdict,
                created_at=a.created_at, owner=a.user.email, conclusion=a.conclusion,
            )
            for a in items
        ],
    )


@router.get("/results/{analysis_id}/custody")
async def get_custody_log(
    analysis_id: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("viewer")),
):
    # The custody log must stay readable after the analysis is deleted
    analysis = await crud.get_analysis_by_uid(db, analysis_id, include_deleted=True)
    if not analysis:
        raise HTTPException(404, "Analysis not found")

    if analysis.user_id != current_user.id and current_user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Access denied")

    logs = await crud.get_custody_logs(db, analysis.id)
    return [
        {"action": l.action, "actor": l.actor, "ip_address": l.ip_address,
         "details": l.details, "file_hash": l.file_hash, "timestamp": str(l.timestamp)}
        for l in logs
    ]

@router.delete("/results/{analysis_id}")
async def delete_analysis_endpoint(
    analysis_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("examiner")),
):
    """Hide an analysis and queue removal of its MinIO files. The record and custody log are kept."""
    analysis = await crud.get_analysis_by_uid(db, analysis_id)
    if not analysis:
        raise HTTPException(404, "Analysis not found")
        
    if analysis.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(403, "Access denied: can only delete your own analyses unless admin")

    if closed := await crud.closed_case_with(db, analysis.id):
        raise HTTPException(409, f"This is evidence in the closed case '{closed.name}'. Reopen the case first.")

    # Queue storage cleanup first: if the broker is down, nothing is marked deleted
    from app.tasks.analysis import delete_analysis_files_task
    delete_analysis_files_task.delay(analysis.uid, analysis.evidence_id)

    await crud.delete_analysis(db, analysis)
    await crud.add_custody_log(
        db, analysis.id,
        action="analysis_deleted",
        actor=current_user.email,
        ip_address=request.client.host if request.client else "unknown",
        details="Analysis deleted; removal of its files from object storage queued",
        file_hash=analysis.sha256,
    )

    return {"status": "ok", "detail": "Analysis deleted and storage cleanup queued"}


# ── Admin Stats (AUTHENTICATED — admin only) ───────────────────────────

@router.get("/admin/stats")
@limiter.limit("30/minute")  # Heavy aggregation — protect DB
async def get_admin_stats(
    request: Request,
    db: AsyncSession = Depends(get_db, scope="function"),
    current_user: User = Depends(require_min_role("admin")),
):
    """System-wide statistics for the admin dashboard.

    Returns:
      - analyses: total count and per-status breakdown
      - verdicts: count per verdict label
      - pipelines: average score per pipeline across all completed analyses
      - top_users: top 5 users by analysis count
      - daily_trend: analyses submitted per day for the last 7 days
    """
    from sqlalchemy import func, cast, Date as SADate, select
    from app.db.models import Analysis, PipelineResult, User as UserModel

    # ── Total + status breakdown ──────────────────────────────────────
    status_rows = await db.execute(
        select(Analysis.status, func.count(Analysis.id).label("cnt"))
        .group_by(Analysis.status)
    )
    status_counts = {r.status: r.cnt for r in status_rows}
    total = sum(status_counts.values())

    # ── Verdict distribution ──────────────────────────────────────────
    verdict_rows = await db.execute(
        select(Analysis.verdict, func.count(Analysis.id).label("cnt"))
        .where(Analysis.verdict.isnot(None))
        .group_by(Analysis.verdict)
    )
    verdict_counts = {r.verdict: r.cnt for r in verdict_rows}

    # ── Per-pipeline average score ────────────────────────────────────
    pipeline_rows = await db.execute(
        select(
            PipelineResult.pipeline,
            func.avg(PipelineResult.score).label("avg_score"),
            func.count(PipelineResult.id).label("runs"),
        )
        .group_by(PipelineResult.pipeline)
        .order_by(PipelineResult.pipeline)
    )
    pipeline_stats = [
        {"pipeline": r.pipeline, "avg_score": round(r.avg_score, 2), "runs": r.runs}
        for r in pipeline_rows
    ]

    # ── Top 5 users by analysis count ────────────────────────────────
    top_user_rows = await db.execute(
        select(
            UserModel.email,
            UserModel.role,
            func.count(Analysis.id).label("cnt"),
        )
        .join(Analysis, Analysis.user_id == UserModel.id)
        .group_by(UserModel.id, UserModel.email, UserModel.role)
        .order_by(func.count(Analysis.id).desc())
        .limit(5)
    )
    top_users = [
        {"email": r.email, "role": r.role, "count": r.cnt}
        for r in top_user_rows
    ]

    # ── 7-day daily submission trend ─────────────────────────────────
    from datetime import datetime, timezone, timedelta
    seven_days_ago = datetime.now(timezone.utc) - timedelta(days=7)
    trend_rows = await db.execute(
        select(
            cast(Analysis.created_at, SADate).label("day"),
            func.count(Analysis.id).label("cnt"),
        )
        .where(Analysis.created_at >= seven_days_ago)
        .group_by(cast(Analysis.created_at, SADate))
        .order_by(cast(Analysis.created_at, SADate))
    )
    daily_trend = [{"day": str(r.day), "count": r.cnt} for r in trend_rows]

    # ── Average processing time (completed analyses only) ─────────────
    avg_time_row = await db.execute(
        select(
            func.avg(
                func.extract("epoch", Analysis.completed_at) -
                func.extract("epoch", Analysis.created_at)
            ).label("avg_seconds")
        )
        .where(Analysis.status == "completed")
        .where(Analysis.completed_at.isnot(None))
    )
    avg_seconds = avg_time_row.scalar()

    return {
        "analyses": {
            "total": total,
            "by_status": status_counts,
        },
        "verdicts": verdict_counts,
        "pipelines": pipeline_stats,
        "top_users": top_users,
        "daily_trend": daily_trend,
        "avg_processing_seconds": round(avg_seconds, 1) if avg_seconds else None,
    }
