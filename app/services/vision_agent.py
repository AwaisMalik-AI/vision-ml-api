"""Vision-language explain agent with optional LLM narrative."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import settings


@dataclass
class AgentResult:
    agent: str = "vision_explain"
    used_llm: bool = False
    explanation: str = ""
    labels: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


def _llm(system: str, user: str) -> str | None:
    key = getattr(settings, "LLM_API_KEY", None)
    if not key:
        return None
    url = (getattr(settings, "LLM_BASE_URL", None) or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    model = getattr(settings, "LLM_MODEL", "gpt-4o-mini")
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


class VisionExplainAgent:
    def run(self, predictions: list[dict[str, Any]], task: str = "classification") -> AgentResult:
        labels = [str(p.get("label") or p.get("class") or p.get("name") or "unknown") for p in predictions[:8]]
        scores = [float(p.get("score") or p.get("confidence") or 0) for p in predictions[:8]]
        top = labels[0] if labels else "unknown"
        narrative = _llm(
            "You explain computer-vision predictions for an operator. Be concise.",
            f"Task={task} labels={labels} scores={scores}",
        ) or (
            f"{task.title()} result: top label '{top}' "
            f"with {scores[0]:.2f} confidence." if scores else f"{task}: no detections."
        )
        return AgentResult(
            used_llm=bool(getattr(settings, "LLM_API_KEY", None)),
            explanation=narrative,
            labels=labels,
            extras={"task": task, "scores": scores},
        )
