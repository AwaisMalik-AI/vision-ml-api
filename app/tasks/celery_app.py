from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "vision_ml",
    broker=settings.celery_broker,
    backend=settings.celery_backend,
    include=["app.tasks.ml_tasks", "app.tasks.agent_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,
)
