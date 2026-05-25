import pytest
from typing import Dict, Any, Tuple
from src.core.models import ModelConfig
from src.core.interfaces import BaseInferenceEngine
from src.core.config import EvaluatorConfig
from src.evaluation.metrics import LLMEvaluator

class MockInferenceEngine(BaseInferenceEngine):
    def __init__(self, mock_response: str):
        self.mock_response = mock_response
        self.call_count = 0

    async def generate(self, messages: list, config: ModelConfig) -> Tuple[str, Dict[str, Any], float]:
        self.call_count += 1
        return self.mock_response, {"total_tokens": 10}, 15.0

@pytest.fixture
def eval_config():
    return EvaluatorConfig(
        judge_model="mock-model",
        temperature=0.0,
        metrics=["faithfulness", "relevance"],
        system_prompt="Test prompt"
    )

@pytest.mark.asyncio
async def test_llm_evaluator_valid_json(eval_config):
    mock_json = '{"faithfulness": 0.9, "relevance": 1.0, "failure_category": null, "reasoning": "Good."}'
    engine = MockInferenceEngine(mock_json)
    evaluator = LLMEvaluator(engine, eval_config)
    
    result = await evaluator.evaluate("query", "context", "response")
    
    assert result["faithfulness"] == 0.9
    assert result["relevance"] == 1.0
    assert result["failure_category"] is None
    assert engine.call_count == 1

@pytest.mark.asyncio
async def test_llm_evaluator_markdown_json(eval_config):
    mock_json = '```json\n{"faithfulness": 0.5, "relevance": 0.5, "failure_category": "partial", "reasoning": "..."}\n```'
    engine = MockInferenceEngine(mock_json)
    evaluator = LLMEvaluator(engine, eval_config)
    
    result = await evaluator.evaluate("query", "context", "response")
    assert result["faithfulness"] == 0.5
    assert result["failure_category"] == "partial"

@pytest.mark.asyncio
async def test_llm_evaluator_invalid_json(eval_config):
    mock_json = 'This is not json!'
    engine = MockInferenceEngine(mock_json)
    evaluator = LLMEvaluator(engine, eval_config)
    
    result = await evaluator.evaluate("query", "context", "response")
    assert result["faithfulness"] == 0.0
    assert result["relevance"] == 0.0
    assert result["failure_category"] == "evaluation_error"
