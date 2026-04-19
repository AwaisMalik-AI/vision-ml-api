from typing import Annotated, Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer, OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.security import decode_token, hash_api_key
from app.models.ml_models import APIKey as APIKeyModel
from app.models.user import User, UserRole

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)
http_bearer = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def get_db(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> AsyncSession:
    return session


async def get_current_user_optional(
    db: Annotated[AsyncSession, Depends(get_db)],
    token: Annotated[Optional[str], Depends(oauth2_scheme)],
    bearer: Annotated[Optional[HTTPAuthorizationCredentials], Depends(http_bearer)],
) -> Optional[User]:
    raw = token
    if not raw and bearer:
        raw = bearer.credentials
    if not raw:
        return None
    try:
        payload = decode_token(raw)
        user_id = int(payload.get("sub", 0))
    except Exception:
        return None
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    return user


async def get_current_user(
    user: Annotated[Optional[User], Depends(get_current_user_optional)],
) -> User:
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(*roles: UserRole):
    """Return a dependency that enforces one of the given roles (sync factory for Depends(...))."""

    async def _dep(user: Annotated[User, Depends(get_current_user)]) -> User:
        if user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions",
            )
        return user

    return _dep


async def get_api_key_record(
    db: Annotated[AsyncSession, Depends(get_db)],
    x_api_key: Annotated[Optional[str], Security(api_key_header)],
) -> Optional[APIKeyModel]:
    if not x_api_key:
        return None
    key_hash = hash_api_key(x_api_key)
    result = await db.execute(
        select(APIKeyModel).where(
            APIKeyModel.key_hash == key_hash,
            APIKeyModel.is_active.is_(True),
        )
    )
    return result.scalar_one_or_none()


async def get_current_principal(
    db: Annotated[AsyncSession, Depends(get_db)],
    user: Annotated[Optional[User], Depends(get_current_user_optional)],
    api_key: Annotated[Optional[APIKeyModel], Depends(get_api_key_record)],
) -> tuple[Optional[User], Optional[APIKeyModel]]:
    if user:
        return user, api_key
    if api_key:
        ures = await db.execute(select(User).where(User.id == api_key.user_id))
        u = ures.scalar_one_or_none()
        return u, api_key
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required (Bearer token or X-API-Key)",
    )


async def get_principal_optional(
    user: Annotated[Optional[User], Depends(get_current_user_optional)],
    api_key: Annotated[Optional[APIKeyModel], Depends(get_api_key_record)],
) -> tuple[Optional[User], Optional[APIKeyModel]]:
    return user, api_key
