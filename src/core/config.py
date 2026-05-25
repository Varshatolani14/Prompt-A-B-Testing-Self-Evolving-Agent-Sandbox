import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from src.core.models import ModelConfig

class EvaluatorConfig(BaseModel):
    judge_model: str
    temperature: float = 0.0
    metrics: List[str]
    system_prompt: str

class ExperimentConfig(BaseModel):
    experiment_name: str
    description: str
    dataset_path: str
    model_config: ModelConfig
    evaluator_config: EvaluatorConfig
    variants: List[str]
    parallel_execution: bool = True
    max_concurrency: int = 10
    num_samples: int = -1 # -1 for all
    batch_size: int = 50 # For streaming saves
    
    @classmethod
    def load_from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)
