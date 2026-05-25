import wandb
import os
from typing import Dict, Any, List
from src.core.models import RunRecord
from src.core.config import ExperimentConfig

class WandbLogger:
    def __init__(self, project: str = None, entity: str = None):
        self.project = project or os.getenv("WANDB_PROJECT", "prompt-ab-testing-sandbox")
        self.entity = entity or os.getenv("WANDB_ENTITY")
        self.run = None

    def init_experiment(self, config: ExperimentConfig):
        self.run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=config.experiment_name,
            config=config.model_dump(),
            job_type="evaluation"
        )

    def log_run_records(self, records: List[RunRecord]):
        if not self.run:
            return
            
        # Create a Weights & Biases Table for detailed run comparison
        columns = [
            "run_id", "prompt_variant_id", "sample_id", "user_query", 
            "response", "faithfulness", "relevance", "tone_adherence", 
            "overall_score", "is_failure", "failure_category"
        ]
        table = wandb.Table(columns=columns)
        
        for r in records:
            eval_scores = r.evaluation
            if eval_scores:
                table.add_data(
                    r.run_id,
                    r.prompt_variant_id,
                    r.sample_id,
                    r.input_variables.get("user_query", ""),
                    r.response_text,
                    eval_scores.faithfulness,
                    eval_scores.relevance,
                    eval_scores.tone_adherence,
                    eval_scores.overall_score,
                    eval_scores.is_failure,
                    eval_scores.failure_category or ""
                )
                
        wandb.log({"evaluation_results": table})

    def log_metrics(self, metrics: Dict[str, Any]):
        if self.run:
            wandb.log(metrics)

    def finish(self):
        if self.run:
            wandb.finish()
