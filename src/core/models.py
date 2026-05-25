import json
from enum import Enum
from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field

class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"

class Message(BaseModel):
    role: Role
    content: str

class PromptVariant(BaseModel):
    id: str = Field(..., description="Unique identifier for the prompt variant")
    version: str = Field(..., description="Version string, e.g., '1.0.0'")
    messages: List[Message] = Field(..., description="The prompt template messages")
    description: Optional[str] = None
    
class ModelConfig(BaseModel):
    model_name: str
    temperature: float = 0.0
    max_tokens: int = 1000
    top_p: float = 1.0
    seed: Optional[int] = None
    response_format: Optional[Dict[str, str]] = None

class EvaluationScores(BaseModel):
    faithfulness: float = Field(0.0, ge=0.0, le=1.0)
    relevance: float = Field(0.0, ge=0.0, le=1.0)
    tone_adherence: float = Field(0.0, ge=0.0, le=1.0)
    overall_score: float = Field(0.0, ge=0.0, le=1.0)
    failure_category: Optional[str] = None
    is_failure: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)

class RunRecord(BaseModel):
    run_id: str
    experiment_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Input
    dataset_id: str
    sample_id: str
    input_variables: Dict[str, str]
    
    # Config
    prompt_variant_id: str
    model_config: ModelConfig
    
    # Output
    raw_prompt: List[Dict[str, str]]
    response_text: str
    latency_ms: float
    usage: Dict[str, int]
    
    # Evaluation
    evaluation: Optional[EvaluationScores] = None

class FailureCluster(BaseModel):
    cluster_id: int
    name: str
    description: str
    sample_runs: List[RunRecord]
    suggested_improvements: List[str]
