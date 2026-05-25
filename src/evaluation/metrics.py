import json
import re
from typing import Dict, Any
from src.core.interfaces import BaseInferenceEngine
from src.core.config import EvaluatorConfig
from src.core.models import ModelConfig
from src.core.logger import get_logger

logger = get_logger(__name__)

class LLMEvaluator:
    """LLM-as-a-judge implementation using the centralized evaluator config."""
    
    def __init__(self, inference_engine: BaseInferenceEngine, config: EvaluatorConfig):
        self.engine = inference_engine
        self.eval_config = config
        self.judge_model_config = ModelConfig(
            model_name=config.judge_model,
            temperature=config.temperature,
            seed=42,
            response_format={"type": "json_object"}
        )

    async def evaluate(self, user_query: str, context: str, response: str) -> Dict[str, Any]:
        """Evaluates the response using configured criteria."""
        user_prompt = (
            f"User Query: {user_query}\n"
            f"Context: {context}\n"
            f"System Response: {response}\n\n"
            f"Evaluate the following metrics: {', '.join(self.eval_config.metrics)}"
        )

        messages = [
            {"role": "system", "content": self.eval_config.system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            eval_text, _, _ = await self.engine.generate(messages, self.judge_model_config)
            return self._parse_json_response(eval_text)
        except Exception as e:
            logger.error(f"Error during LLM evaluation: {e}")
            return self._get_fallback_scores(str(e))
            
    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        clean_text = text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
        clean_text = clean_text.strip()
        
        try:
            result = json.loads(clean_text)
            # Validate metrics exist
            extracted = {m: float(result.get(m, 0.0)) for m in self.eval_config.metrics}
            extracted["failure_category"] = result.get("failure_category")
            extracted["reasoning"] = result.get("reasoning", "")
            return extracted
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM evaluator output as JSON: {e}\nRaw output: {text}")
            return self._get_fallback_scores("JSON parse error")
            
    def _get_fallback_scores(self, reason: str) -> Dict[str, Any]:
        fallback = {m: 0.0 for m in self.eval_config.metrics}
        fallback["failure_category"] = "evaluation_error"
        fallback["reasoning"] = reason
        return fallback
