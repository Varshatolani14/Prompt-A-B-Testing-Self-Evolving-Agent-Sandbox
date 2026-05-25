from typing import List, Dict, Any
from src.core.models import RunRecord, EvaluationScores
from src.evaluation.metrics import LLMEvaluator
from src.core.interfaces import BaseInferenceEngine
from src.core.config import EvaluatorConfig

class EvaluatorOrchestrator:
    def __init__(self, engine: BaseInferenceEngine, config: EvaluatorConfig):
        self.llm_evaluator = LLMEvaluator(engine, config)
        self.metrics = config.metrics

    async def evaluate_run(self, run: RunRecord) -> RunRecord:
        """Takes a RunRecord, evaluates its output, and updates the record."""
        user_query = run.input_variables.get("user_query", "")
        context = run.input_variables.get("context", "")
        
        eval_result = await self.llm_evaluator.evaluate(
            user_query=user_query,
            context=context,
            response=run.response_text
        )
        
        scores = [eval_result.get(m, 0.0) for m in self.metrics]
        overall = sum(scores) / len(scores) if scores else 0.0
        
        is_failure = overall < 0.8 or eval_result.get("failure_category") is not None
        
        run.evaluation = EvaluationScores(
            faithfulness=eval_result.get("faithfulness", 0.0),
            relevance=eval_result.get("relevance", 0.0),
            tone_adherence=eval_result.get("tone_adherence", 0.0),
            overall_score=overall,
            failure_category=eval_result.get("failure_category"),
            is_failure=is_failure,
            details={"reasoning": eval_result.get("reasoning", "")}
        )
        return run
