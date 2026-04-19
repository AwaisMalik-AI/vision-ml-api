from datetime import datetime

from pydantic import BaseModel, Field


class APIKeyCreate(BaseModel):
    name: str = Field(..., max_length=255)


class APIKeyRead(BaseModel):
    id: int
    name: str
    user_id: int
    rate_limit_per_min: int
    total_requests: int
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class APIKeyWithSecret(APIKeyRead):
    """Returned once at creation — includes raw key."""

    key: str
