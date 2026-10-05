from app.services.vision_agent import VisionExplainAgent


def test_explain_fallback():
    result = VisionExplainAgent().run([{"label": "cat", "score": 0.91}], "classification")
    assert result.agent == "vision_explain"
    assert "cat" in result.explanation.lower() or result.labels == ["cat"]
