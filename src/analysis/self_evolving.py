import asyncio
from typing import List, Dict, Any
from src.core.models import FailureCluster, ModelConfig
from src.core.interfaces import BaseInferenceEngine
from src.core.logger import get_logger
from src.runner.inference import OpenAIInferenceEngine
from src.analysis.learning_store import LearningStore
import json

logger = get_logger(__name__)

class PromptImprover:
    def __init__(self, inference_engine: BaseInferenceEngine = None):
        self.engine = inference_engine or OpenAIInferenceEngine()
        self.config = ModelConfig(
            model_name="gpt-4o", 
            temperature=0.7,
            response_format={"type": "json_object"}
        )
        self.learning_store = LearningStore()
        
    async def generate_suggestions(self, cluster: FailureCluster, original_prompt_text: str) -> FailureCluster:
        """
        Generates prompt improvement suggestions, avoiding historical mistakes,
        and ranks them using an LLM-as-a-judge mechanism.
        """
        if not cluster.sample_runs:
            return cluster
            
        samples = cluster.sample_runs[:3]
        failure_examples = ""
        for i, r in enumerate(samples):
            failure_examples += f"\nExample {i+1}:\n"
            failure_examples += f"Query: {r.input_variables.get('user_query', '')}\n"
            failure_examples += f"Response: {r.response_text}\n"
            failure_examples += f"Reasoning: {r.evaluation.details.get('reasoning', '')}\n"

        historical_context = self.learning_store.get_past_failures_for_context()

        system_prompt = (
            "You are an expert Meta-Prompt Engineer. Analyze a cluster of AI agent failures and suggest "
            "exact, concrete prompt modifications to prevent these specific failures.\n"
            "Respond ONLY with a JSON array of objects, where each object has:\n"
            "- 'suggestion': the exact text to add/change in the prompt.\n"
            "- 'rationale': why this will fix the issue.\n"
            "- 'confidence': float between 0.0 and 1.0 indicating your confidence in this fix.\n\n"
            f"{historical_context}"
        )
        
        user_prompt = (
            f"Original Prompt:\n{original_prompt_text}\n\n"
            f"Failure Cluster Name: {cluster.name}\n"
            f"Failure Examples:{failure_examples}\n\n"
            "Generate JSON array of candidate improvements."
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            response_text, _, _ = await self.engine.generate(messages, self.config)
            
            # Clean JSON
            clean_text = response_text.strip()
            if clean_text.startswith("```json"): clean_text = clean_text[7:]
            if clean_text.endswith("```"): clean_text = clean_text[:-3]
            
            candidates = json.loads(clean_text.strip())
            
            # Rank candidates by confidence
            candidates.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
            
            cluster.suggested_improvements = [
                f"{c['suggestion']} (Confidence: {c.get('confidence', 0.0)}) - {c.get('rationale', '')}" 
                for c in candidates
            ]
            logger.info(f"Generated {len(candidates)} ranked suggestions for cluster: {cluster.name}")
            
        except Exception as e:
            logger.error(f"Error generating suggestions: {e}")
            cluster.suggested_improvements = ["Error generating suggestions."]
            
        return cluster
