from app.services.vision_agent import VisionExplainAgent
from app.tasks.celery_app import celery_app


@celery_app.task(name="vision.run_explain_agent")
def run_vision_explain_task(predictions: list[dict], task: str = "classification") -> dict:
    result = VisionExplainAgent().run(predictions, task)
    return {
        "agent": result.agent,
        "used_llm": result.used_llm,
        "explanation": result.explanation,
        "labels": result.labels,
        "extras": result.extras,
    }
