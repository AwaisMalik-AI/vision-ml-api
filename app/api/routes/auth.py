from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.deps import get_current_user
from app.core.security import create_access_token, generate_api_key_raw, hash_api_key, hash_password, verify_password
from app.models.ml_models import APIKey
from app.models.user import User, UserRole
from app.schemas.api_key import APIKeyCreate, APIKeyRead, APIKeyWithSecret
from app.schemas.auth import Token, UserCreate, UserRead

router = APIRouter()


@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def register(
    body: UserCreate,
    db: Annotated[AsyncSession, Depends(get_session)],
):
    existing = await db.execute(select(User).where(User.email == body.email))
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Email already registered")
    user = User(
        email=body.email,
        hashed_password=hash_password(body.password),
        full_name=body.full_name,
        role=body.role,
    )
    db.add(user)
    await db.flush()
    await db.refresh(user)
    return user


@router.post("/token", response_model=Token)
async def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[AsyncSession, Depends(get_session)],
):
    result = await db.execute(select(User).where(User.email == form.username))
    user = result.scalar_one_or_none()
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="User inactive")
    token = create_access_token(user.id, extra={"role": user.role.value})
    return Token(access_token=token)


@router.get("/me", response_model=UserRead)
async def me(user: Annotated[User, Depends(get_current_user)]):
    return user


@router.post("/api-keys", response_model=APIKeyWithSecret, status_code=201)
async def create_api_key(
    body: APIKeyCreate,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_session)],
):
    raw = generate_api_key_raw()
    row = APIKey(
        key_hash=hash_api_key(raw),
        name=body.name,
        user_id=user.id,
    )
    db.add(row)
    await db.flush()
    await db.refresh(row)
    return APIKeyWithSecret(
        id=row.id,
        name=row.name,
        user_id=row.user_id,
        rate_limit_per_min=row.rate_limit_per_min,
        total_requests=row.total_requests,
        is_active=row.is_active,
        created_at=row.created_at,
        key=raw,
    )


@router.get("/api-keys", response_model=list[APIKeyRead])
async def list_api_keys(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_session)],
):
    result = await db.execute(select(APIKey).where(APIKey.user_id == user.id))
    return list(result.scalars().all())
