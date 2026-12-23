"""Admin API: who may use SecureSight, and with which role."""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.db import crud
from app.db.models import User
from app.deps import require_min_role
from app.security import Role, has_2fa, reset_credentials

router = APIRouter(prefix="/api/v1/admin/users", tags=["admin"])


class UserResponse(BaseModel):
    user_id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    has_2fa: bool
    created_at: datetime
    temporary_password: Optional[str] = None  # only in the reply that created it


class UserCreate(BaseModel):
    email: str = Field(max_length=255, pattern=r"^[^@\s]+@[^@\s]+$")
    full_name: str = Field("", max_length=255)
    role: Role = Role.EXAMINER


class UserUpdate(BaseModel):
    role: Optional[Role] = None
    is_active: Optional[bool] = None


def _response(user: User, password: str | None = None) -> UserResponse:
    return UserResponse(
        user_id=user.uid, email=user.email, full_name=user.full_name, role=user.role, is_active=user.is_active,
        has_2fa=has_2fa(user), created_at=user.created_at, temporary_password=password,
    )


async def _record(db: AsyncSession, admin: User, what: str) -> None:
    """The request log only has the address called, not what was changed."""
    await crud.add_audit_log(db, user_id=admin.id, user_email=admin.email, method="ADMIN", endpoint=what[:255])


async def _other_user(uid: str, db: AsyncSession, admin: User) -> User:
    user = await crud.get_user_by_uid(db, uid)
    if not user:
        raise HTTPException(404, "User not found")
    if user.id == admin.id:  # so there is always an admin left
        raise HTTPException(400, "You cannot change your own account here")
    return user


@router.get("", response_model=list[UserResponse])
async def list_users(
    db: AsyncSession = Depends(get_db, scope="function"),
    admin: User = Depends(require_min_role("admin")),
):
    # shortcut: sends every user at once, add paging above a few hundred
    return [_response(u) for u in await db.scalars(select(User).order_by(User.email))]


@router.post("", response_model=UserResponse, status_code=201)
async def add_user(
    req: UserCreate,
    db: AsyncSession = Depends(get_db, scope="function"),
    admin: User = Depends(require_min_role("admin")),
):
    if await crud.get_user_by_email(db, req.email):
        raise HTTPException(400, "Email already registered")
    user = User(email=req.email, full_name=req.full_name, role=req.role.value)
    password = reset_credentials(user)
    db.add(user)
    await _record(db, admin, f"added as {user.role}: {user.email}")
    await db.flush()
    return _response(user, password)


@router.patch("/{uid}", response_model=UserResponse)
async def update_user(
    uid: str,
    req: UserUpdate,
    db: AsyncSession = Depends(get_db, scope="function"),
    admin: User = Depends(require_min_role("admin")),
):
    """Works at once: the role and status are read from the database on every request."""
    user = await _other_user(uid, db, admin)
    if req.role is not None and req.role.value != user.role:
        await _record(db, admin, f"role {user.role} to {req.role.value}: {user.email}")
        user.role = req.role.value
    if req.is_active is not None and req.is_active != user.is_active:
        await _record(db, admin, f"{'enabled' if req.is_active else 'disabled'}: {user.email}")
        user.is_active = req.is_active
    await db.flush()
    return _response(user)


@router.post("/{uid}/reset", response_model=UserResponse)
async def reset_user(
    uid: str,
    db: AsyncSession = Depends(get_db, scope="function"),
    admin: User = Depends(require_min_role("admin")),
):
    """For a forgotten password or a lost phone: new temporary password, 2FA off, signed out everywhere."""
    user = await _other_user(uid, db, admin)
    password = reset_credentials(user)
    await _record(db, admin, f"sign-in reset: {user.email}")
    await db.flush()
    return _response(user, password)
