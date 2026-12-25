"""DB CRUD Operations — optimized with bulk inserts and index usage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.db.models import (
    User, Case, CaseEvidence, CaseNote, CaseAssignment,
    Analysis, PipelineResult, CustodyLog, Heatmap, AuditLog,
)


# ── Users ──────────────────────────────────────────────────────────────

async def get_user_by_email(db: AsyncSession, email: str) -> Optional[User]:
    result = await db.execute(select(User).where(User.email == email))
    return result.scalars().first()


async def get_user_by_uid(db: AsyncSession, uid: str) -> Optional[User]:
    result = await db.execute(select(User).where(User.uid == uid))
    return result.scalars().first()


async def get_user_by_api_key_hash(db: AsyncSession, key_hash: str) -> Optional[User]:
    result = await db.execute(select(User).where(User.api_key_hash == key_hash))
    return result.scalars().first()


async def create_user(db: AsyncSession, **kwargs) -> User:
    user = User(**kwargs)
    db.add(user)
    await db.flush()  # Get the auto-generated id/uid
    await db.commit()  # Commit immediately so the row exists before JWT is issued
    await db.refresh(user)  # Refresh to pick up DB-generated defaults
    return user


# ── Analyses ───────────────────────────────────────────────────────────

async def create_analysis(db: AsyncSession, **kwargs) -> Analysis:
    analysis = Analysis(**kwargs)
    db.add(analysis)
    await db.flush()
    return analysis


async def get_analysis_by_uid(db: AsyncSession, uid: str, include_deleted: bool = False) -> Optional[Analysis]:
    q = select(Analysis).where(Analysis.uid == uid)
    if not include_deleted:
        q = q.where(Analysis.status != "deleted")
    result = await db.execute(q)
    return result.scalars().first()


async def get_analysis_by_sha256(
    db: AsyncSession,
    sha256: str,
    user_id: int,
    exclude_status: str | None = "failed",
) -> Optional[Analysis]:
    """Find the user's most recent analysis with a matching SHA-256 hash.

    Used for duplicate detection: if the same file was already analyzed,
    return the existing result instead of re-running the pipeline.

    Args:
        sha256: The file's SHA-256 hex digest.
        user_id: Only this user's analyses are considered.
        exclude_status: Status value to exclude (default: 'failed').
                        Failed analyses should be re-tried, not re-used.

    Returns:
        The most recent matching Analysis, or None.
    """
    q = select(Analysis).where(
        Analysis.sha256 == sha256, Analysis.user_id == user_id, Analysis.status != "deleted"
    )
    if exclude_status:
        q = q.where(Analysis.status != exclude_status)
    q = q.order_by(Analysis.created_at.desc())
    result = await db.execute(q)
    return result.scalars().first()


async def update_analysis(db: AsyncSession, analysis: Analysis, **kwargs) -> Analysis:
    """Update analysis fields. Uses flush only — get_db() manages the commit boundary."""
    for key, value in kwargs.items():
        setattr(analysis, key, value)
    await db.flush()  # Stage changes without committing
    return analysis


async def delete_analysis(db: AsyncSession, analysis: Analysis) -> None:
    """Mark a pre-fetched Analysis as deleted, hiding it everywhere except its custody log.

    The row must stay: removing it would cascade to custody_logs and destroy
    the chain of custody.
    """
    analysis.status = "deleted"
    await db.flush()  # Stage the change; get_db() commits on exit


async def get_user_analyses(
    db: AsyncSession, user_id: int | None, page: int = 1, per_page: int = 20, search: str = "", verdict: str | None = None
):
    """One user's analyses, or everyone's when user_id is None."""
    offset = (page - 1) * per_page
    visible = [Analysis.status != "deleted"]
    if user_id is not None:
        visible.append(Analysis.user_id == user_id)
    if search:
        visible.append(or_(Analysis.filename.icontains(search, autoescape=True),
                           Analysis.evidence_id.icontains(search, autoescape=True)))
    if verdict:
        visible.append(Analysis.verdict == verdict)
    count_q = select(func.count()).select_from(Analysis).where(*visible)
    total = (await db.execute(count_q)).scalar() or 0

    items_q = (select(Analysis).options(joinedload(Analysis.user)).where(*visible)
               .order_by(Analysis.created_at.desc()).offset(offset).limit(per_page))
    items = (await db.execute(items_q)).scalars().all()

    return total, items




# ── Pipeline Results ─────────────────────────────────────────────

async def get_pipeline_results(db: AsyncSession, analysis_id: int) -> list[PipelineResult]:
    result = await db.execute(
        select(PipelineResult).where(PipelineResult.analysis_id == analysis_id)
    )
    return list(result.scalars().all())


# ── Custody Log ────────────────────────────────────────────────────────

async def add_custody_log(db: AsyncSession, analysis_id: int, **kwargs) -> CustodyLog:
    entry = CustodyLog(analysis_id=analysis_id, **kwargs)
    db.add(entry)
    await db.flush()
    return entry


async def get_custody_logs(db: AsyncSession, analysis_id: int) -> list[CustodyLog]:
    result = await db.execute(
        select(CustodyLog).where(CustodyLog.analysis_id == analysis_id).order_by(CustodyLog.timestamp)
    )
    return list(result.scalars().all())


# ── Cases ──────────────────────────────────────────────────────────────

async def create_case(db: AsyncSession, **kwargs) -> Case:
    case = Case(**kwargs)
    db.add(case)
    await db.flush()
    return case


async def get_case_by_uid(db: AsyncSession, uid: str) -> Optional[Case]:
    result = await db.execute(select(Case).where(Case.uid == uid))
    return result.scalars().first()


async def get_user_cases(db: AsyncSession, user_id: int) -> list[Case]:
    result = await db.execute(
        select(Case).where(Case.created_by == user_id).order_by(Case.created_at.desc())
    )
    return list(result.scalars().all())


async def get_all_cases(db: AsyncSession) -> list[Case]:
    """Every user's cases, for reviewers and admins."""
    # shortcut: no paging, like get_user_cases; add it when a team passes a few hundred cases
    result = await db.execute(select(Case).order_by(Case.created_at.desc()))
    return list(result.scalars().all())


async def get_case_analyses(db: AsyncSession, case_id: int) -> list[Analysis]:
    """The analyses linked to a case, without deleted ones."""
    linked = select(CaseEvidence.analysis_id).where(CaseEvidence.case_id == case_id)
    result = await db.execute(
        select(Analysis).options(joinedload(Analysis.user))
        .where(Analysis.id.in_(linked), Analysis.status != "deleted").order_by(Analysis.created_at.desc())
    )
    return list(result.scalars().all())


async def closed_case_with(db: AsyncSession, analysis_id: int) -> Optional[Case]:
    """A closed case that holds this analysis, if there is one."""
    result = await db.execute(
        select(Case).join(CaseEvidence).where(CaseEvidence.analysis_id == analysis_id, Case.status == "closed")
    )
    return result.scalars().first()


async def add_evidence_to_case(db: AsyncSession, case_id: int, analysis_id: int, user_id: int) -> CaseEvidence:
    existing = await db.execute(
        select(CaseEvidence).where(CaseEvidence.case_id == case_id, CaseEvidence.analysis_id == analysis_id)
    )
    if ev := existing.scalars().first():
        return ev
    ev = CaseEvidence(case_id=case_id, analysis_id=analysis_id, added_by=user_id)
    db.add(ev)
    await db.flush()
    return ev


async def add_case_note(db: AsyncSession, case_id: int, author_id: int, content: str) -> CaseNote:
    note = CaseNote(case_id=case_id, author_id=author_id, content=content)
    db.add(note)
    await db.flush()
    return note


async def get_case_notes(db: AsyncSession, case_id: int) -> list[CaseNote]:
    result = await db.execute(
        select(CaseNote).where(CaseNote.case_id == case_id).order_by(CaseNote.created_at)
    )
    return list(result.scalars().all())


# ── Heatmaps ───────────────────────────────────────────────────────────

async def get_heatmaps(db: AsyncSession, analysis_id: int) -> list[Heatmap]:
    result = await db.execute(select(Heatmap).where(Heatmap.analysis_id == analysis_id))
    return list(result.scalars().all())


# ── User updates ───────────────────────────────────────────────────────

async def update_user_api_key(db: AsyncSession, user: User, api_key_hash: str) -> None:
    """Store hashed API key on user record."""
    user.api_key_hash = api_key_hash
    await db.flush()


async def update_user_2fa(db: AsyncSession, user: User, twofa_secret: str | None) -> None:
    """Update user's 2FA secret. Pass None to disable."""
    user.twofa_secret = twofa_secret
    await db.flush()


# ── Admin queries ──────────────────────────────────────────────────────

async def get_all_analyses(db: AsyncSession, page: int = 1, per_page: int = 20):
    """Admin view — all analyses across all users."""
    offset = (page - 1) * per_page
    count_q = select(func.count()).select_from(Analysis)
    total = (await db.execute(count_q)).scalar() or 0

    items_q = (select(Analysis).order_by(Analysis.created_at.desc()).offset(offset).limit(per_page))
    items = (await db.execute(items_q)).scalars().all()

    return total, items


# ── Audit ──────────────────────────────────────────────────────────────

async def add_audit_log(db: AsyncSession, **kwargs) -> None:
    db.add(AuditLog(**kwargs))
    # Don't flush here — let it batch with the next commit
