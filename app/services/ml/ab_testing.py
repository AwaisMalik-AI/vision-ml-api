"""A/B test routing, result recording, evaluation, and live metrics."""

from __future__ import annotations

import logging
import math
import random
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ml_models import ABTest, ABTestStatus, MLModel

logger = logging.getLogger(__name__)


def two_proportion_z_test(wins_a: int, n_a: int, wins_b: int, n_b: int) -> Dict[str, Any]:
    """Normal approximation for difference in proportions (portfolio-friendly, no scipy)."""
    if n_a < 1 or n_b < 1:
        return {"z": None, "p_value_approx": None, "note": "insufficient samples"}
    p_a = wins_a / n_a
    p_b = wins_b / n_b
    p_pool = (wins_a + wins_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se < 1e-12:
        return {"z": 0.0, "p_value_approx": 1.0}
    z = (p_a - p_b) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return {"z": float(z), "p_value_approx": float(p), "p_a": p_a, "p_b": p_b}


class ABTestService:
    async def route_request(self, db: AsyncSession, test_id: int) -> int:
        """
        Choose model_a or model_b based on traffic_split_percent (probability of model A).
        Increments total_requests.
        """
        result = await db.execute(select(ABTest).where(ABTest.id == test_id))
        test = result.scalar_one_or_none()
        if test is None:
            raise ValueError("A/B test not found")
        if test.status != ABTestStatus.RUNNING:
            raise ValueError("A/B test is not running")

        use_a = random.uniform(0, 100) < test.traffic_split_percent
        chosen = test.model_a_id if use_a else test.model_b_id
        test.total_requests += 1
        await db.flush()
        return chosen

    async def record_result(
        self,
        db: AsyncSession,
        test_id: int,
        model_id: int,
        prediction: Optional[Dict[str, Any]] = None,
        feedback: Optional[str] = None,
    ) -> None:
        """
        Track wins from explicit feedback: prefer 'a', 'b', 'model_a', 'model_b',
        or high-confidence heuristic tied to the model that served the request.
        """
        result = await db.execute(select(ABTest).where(ABTest.id == test_id))
        test = result.scalar_one_or_none()
        if test is None:
            raise ValueError("A/B test not found")

        fb = (feedback or "").lower().strip()
        won_a = fb in ("a", "model_a", "prefer_a", "1")
        won_b = fb in ("b", "model_b", "prefer_b", "2")

        if not won_a and not won_b and prediction:
            conf = prediction.get("confidence") or prediction.get("top_confidence")
            if isinstance(conf, (int, float)) and conf >= 0.9:
                if model_id == test.model_a_id:
                    won_a = True
                elif model_id == test.model_b_id:
                    won_b = True

        if won_a:
            test.model_a_wins += 1
        elif won_b:
            test.model_b_wins += 1
        await db.flush()

    async def evaluate_test(self, db: AsyncSession, test_id: int) -> ABTest:
        """Statistical comparison; declare winner if significant and stop test."""
        result = await db.execute(select(ABTest).where(ABTest.id == test_id))
        test = result.scalar_one_or_none()
        if test is None:
            raise ValueError("A/B test not found")

        trials_a = max(1, int(test.total_requests * test.traffic_split_percent / 100))
        trials_b = max(1, test.total_requests - trials_a)
        stats = two_proportion_z_test(test.model_a_wins, trials_a, test.model_b_wins, trials_b)

        winner: Optional[int] = None
        if stats.get("p_value_approx") is not None and stats["p_value_approx"] < 0.05:
            if stats.get("p_a", 0) > stats.get("p_b", 0):
                winner = test.model_a_id
            elif stats.get("p_b", 0) > stats.get("p_a", 0):
                winner = test.model_b_id

        test.winner_model_id = winner
        test.status = ABTestStatus.COMPLETED
        test.ended_at = datetime.now(timezone.utc)
        await db.flush()
        await db.refresh(test)
        return test

    async def get_test_metrics(self, db: AsyncSession, test_id: int) -> Dict[str, Any]:
        result = await db.execute(select(ABTest).where(ABTest.id == test_id))
        test = result.scalar_one_or_none()
        if test is None:
            raise ValueError("A/B test not found")

        trials_a = max(1, int(test.total_requests * test.traffic_split_percent / 100))
        trials_b = max(1, test.total_requests - trials_a)
        stats = two_proportion_z_test(test.model_a_wins, trials_a, test.model_b_wins, trials_b)

        ma = await db.execute(select(MLModel).where(MLModel.id == test.model_a_id))
        mb = await db.execute(select(MLModel).where(MLModel.id == test.model_b_id))
        model_a = ma.scalar_one_or_none()
        model_b = mb.scalar_one_or_none()

        return {
            "test_id": test.id,
            "name": test.name,
            "status": test.status.value,
            "total_requests": test.total_requests,
            "model_a": {"id": test.model_a_id, "name": model_a.name if model_a else None},
            "model_b": {"id": test.model_b_id, "name": model_b.name if model_b else None},
            "model_a_wins": test.model_a_wins,
            "model_b_wins": test.model_b_wins,
            "winner_model_id": test.winner_model_id,
            "statistics": stats,
        }


ab_test_service = ABTestService()
