"""Maintenance tasks -- periodic cleanup and housekeeping.

Scheduled via Celery Beat (see celery_app.py beat_schedule).
Run without blocking the main analysis queue.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

from sqlalchemy import or_, select

from app.tasks.celery_app import celery_app
from app.config import settings

logger = logging.getLogger(__name__)

# Local files eligible for deletion after this many hours
_LOCAL_RETENTION_HOURS: int = 24
_STUCK_HOURS: int = 6


def _safe_to_remove(folder: Path) -> bool:
    """True if the analysis was deleted, or MinIO holds a full copy of every file in the folder.

    Uploads are skipped when MinIO is down, so the local file can be the only copy of the evidence.
    """
    from app.db.models import Analysis
    from app.storage import _get_client
    from app.tasks.analysis import SyncSession

    with SyncSession() as db:
        statuses = db.execute(
            select(Analysis.status).where(or_(Analysis.uid == folder.name, Analysis.evidence_id == folder.name))
        ).scalars().all()
    if statuses and all(s == "deleted" for s in statuses):
        return True

    client = _get_client()
    stored = {
        (Path(obj.object_name).name, obj.size)
        for kind in ("evidence", "reports", "heatmaps")
        for obj in client.list_objects(settings.MINIO_BUCKET, prefix=f"{kind}/{folder.name}/", recursive=True)
    }
    return all(
        # Heatmaps are stored as <type>_<filename>
        any(size == f.stat().st_size and (name == f.name or name.endswith(f"_{f.name}")) for name, size in stored)
        for f in folder.rglob("*")
        if f.is_file() and f.suffix != ".wav"  # audio track extracted from a video; can be made again
    )


@celery_app.task(name="app.tasks.maintenance.fail_stuck_analyses")
def fail_stuck_analyses() -> int:
    """Mark analyses as failed when their worker died, so the file can be uploaded again.

    shortcut: judged by age only. If the queue ever takes over 6 hours, raise the limit; an
    analysis that still finishes later is saved as completed anyway.
    """
    from app.db.models import Analysis, CustodyLog
    from app.tasks.analysis import SyncSession

    with SyncSession() as db:
        stuck = db.execute(
            select(Analysis)
            .where(Analysis.status.in_(("pending", "processing")),
                   Analysis.created_at < datetime.now(timezone.utc) - timedelta(hours=_STUCK_HOURS))
            .with_for_update(skip_locked=True)
        ).scalars().all()
        for analysis in stuck:
            analysis.status = "failed"
            db.add(CustodyLog(
                analysis_id=analysis.id, action="analysis_failed", actor="system",
                details=f"No result after {_STUCK_HOURS} hours: the worker stopped", file_hash=analysis.sha256,
            ))
        db.commit()
    if stuck:
        logger.error(f"{len(stuck)} stuck analyses marked as failed")
    return len(stuck)


@celery_app.task(name="app.tasks.maintenance.cleanup_local_files", bind=False)
def cleanup_local_files() -> dict:
    """Delete local upload/output dirs for analyses older than 24 hours.

    Strategy:
    - Walk UPLOAD_DIR and OUTPUT_DIR for subdirectories
    - Delete any subdir older than _LOCAL_RETENTION_HOURS (by mtime)
    - Keep anything MinIO has no copy of, unless the analysis was deleted
    - Log bytes reclaimed and directories removed
    - NEVER deletes from MinIO -- only local /tmp disk

    Runs every hour via Celery Beat. At 500MB max upload, a single
    day of analyses without cleanup could consume 50+ GB.
    """
    from app.storage import ensure_bucket
    ensure_bucket()  # MinIO unreachable: stop here, nothing is deleted

    upload_root = settings.UPLOAD_DIR
    output_root = settings.OUTPUT_DIR
    cutoff_ts = (datetime.now(timezone.utc) - timedelta(hours=_LOCAL_RETENTION_HOURS)).timestamp()

    removed_dirs = 0
    freed_bytes = 0
    errors = 0

    for root_dir in (upload_root, output_root):
        if not root_dir.exists():
            continue

        for entry in root_dir.iterdir():
            if not entry.is_dir():
                continue

            try:
                if entry.stat().st_mtime < cutoff_ts:
                    if not _safe_to_remove(entry):
                        logger.warning(f"Cleanup: kept {entry}, MinIO has no full copy of it")
                        continue
                    dir_size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
                    shutil.rmtree(entry, ignore_errors=False)
                    removed_dirs += 1
                    freed_bytes += dir_size
                    logger.info(f"Cleanup: removed {entry} ({dir_size / 1024:.1f} KB)")
            except PermissionError as e:
                logger.warning(f"Cleanup: permission denied on {entry}: {e}")
                errors += 1
            except Exception as e:
                logger.error(f"Cleanup: failed to remove {entry}: {e}")
                errors += 1

    freed_mb = freed_bytes / (1024 * 1024)
    logger.info(
        f"Local file cleanup complete: {removed_dirs} dirs removed, "
        f"{freed_mb:.1f} MB freed, {errors} errors"
    )
    return {
        "status": "ok",
        "dirs_removed": removed_dirs,
        "freed_mb": round(freed_mb, 2),
        "errors": errors,
        "cutoff_hours": _LOCAL_RETENTION_HOURS,
    }