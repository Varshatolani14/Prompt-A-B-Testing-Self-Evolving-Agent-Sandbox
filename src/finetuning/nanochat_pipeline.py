import json
from pathlib import Path
from typing import List
from src.core.models import RunRecord
from src.core.logger import get_logger

logger = get_logger(__name__)

class NanochatPipeline:
    """Simulates a lightweight data preparation pipeline for fine-tuning."""
    def __init__(self, output_dir: str = "data/finetune"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def prepare_dataset(self, runs: List[RunRecord], threshold: float = 0.9, filename: str = "sft_data.jsonl") -> Path:
        """Filters runs for high-quality responses and formats them into SFT data."""
        high_quality_runs = [
            r for r in runs 
            if r.evaluation and r.evaluation.overall_score >= threshold and not r.evaluation.is_failure
        ]
        
        dataset = []
        for r in high_quality_runs:
            system_msg = next((m["content"] for m in r.raw_prompt if m["role"] == "system"), "")
            user_msg = next((m["content"] for m in r.raw_prompt if m["role"] == "user"), "")
            
            chatml_format = {
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": r.response_text}
                ]
            }
            dataset.append(chatml_format)
            
        out_path = self.output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item) + "\n")
                
        logger.info(f"Exported {len(dataset)} high-quality interactions to {out_path} for fine-tuning.")
        return out_path

    def estimate_cost_reduction(self, old_model_cost_per_1k: float, new_model_cost_per_1k: float, volume_per_month: int) -> float:
        """Calculates estimated monthly savings."""
        old_cost = (volume_per_month / 1000) * old_model_cost_per_1k
        new_cost = (volume_per_month / 1000) * new_model_cost_per_1k
        savings = old_cost - new_cost
        logger.info(f"Estimated Monthly Savings: ${savings:.2f}")
        return savings
