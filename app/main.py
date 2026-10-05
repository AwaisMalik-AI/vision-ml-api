import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from app import __version__
from app.api.routes import ab_tests, agents, auth, datasets, drift, models, monitoring, predict
from app.core.config import settings
from app.core.database import AsyncSessionLocal, init_db
from app.models.ml_models import MLModel
from app.services.ml.model_registry import registry_singleton

logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))
logger = logging.getLogger(__name__)

MAX_STARTUP_PRELOAD = 4


async def _preload_active_models() -> None:
    """Warm LRU cache with default/active models (best-effort; failures are non-fatal)."""
    async with AsyncSessionLocal() as session:
        try:
            q = (
                select(MLModel)
                .where(MLModel.is_active.is_(True))
                .order_by(MLModel.is_default.desc(), MLModel.id)
                .limit(MAX_STARTUP_PRELOAD)
            )
            rows = (await session.execute(q)).scalars().all()
            for row in rows:
                try:
                    await registry_singleton.load_model(session, row.id)
                    logger.info("Preloaded model id=%s name=%s", row.id, row.name)
                except Exception as exc:
                    logger.warning("Startup preload skipped model id=%s: %s", row.id, exc)
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(settings.MODEL_REGISTRY_PATH).mkdir(parents=True, exist_ok=True)
    Path(settings.STORAGE_PATH).mkdir(parents=True, exist_ok=True)
    await init_db()
    await _preload_active_models()
    logger.info("VisionML API started (registry=%s storage=%s)", settings.MODEL_REGISTRY_PATH, settings.STORAGE_PATH)
    yield
    logger.info("Shutting down VisionML API")


app = FastAPI(
    title="VisionML API",
    description="Production ML model serving, computer vision, and vision-language explain agents",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(models.router, prefix="/api/models", tags=["models"])
app.include_router(predict.router, prefix="/api", tags=["predict"])
app.include_router(ab_tests.router, prefix="/api/ab-tests", tags=["ab-tests"])
app.include_router(datasets.router, prefix="/api/datasets", tags=["datasets"])
app.include_router(monitoring.router, prefix="/api/monitoring", tags=["monitoring"])
app.include_router(agents.router, prefix="/api/agents", tags=["agents"])
app.include_router(drift.router, prefix="/api/drift", tags=["drift"])


@app.get("/")
async def root():
    return {
        "service": "VisionML API",
        "version": __version__,
        "docs": "/docs",
        "health": "/api/monitoring/health",
    }
