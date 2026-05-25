from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
from src.core.models import ModelConfig, RunRecord, PromptVariant

class BaseInferenceEngine(ABC):
    @abstractmethod
    async def generate(self, messages: List[Dict[str, str]], config: ModelConfig) -> Tuple[str, Dict[str, Any], float]:
        """Generate response given messages and config."""
        pass

    @abstractmethod
    async def get_embeddings(self, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
        """Generate dense vector embeddings for a list of texts."""
        pass

class BaseStorage(ABC):
    @abstractmethod
    def save_runs(self, records: List[RunRecord]) -> None:
        """Save a batch of run records."""
        pass
        
    @abstractmethod
    def get_runs_by_experiment(self, experiment_id: str) -> List[RunRecord]:
        """Retrieve all runs for a given experiment."""
        pass

class BaseRegistry(ABC):
    @abstractmethod
    def register(self, variant: PromptVariant) -> None:
        """Register a new prompt variant."""
        pass

    @abstractmethod
    def get(self, variant_id: str) -> PromptVariant:
        """Retrieve a prompt variant by ID."""
        pass

    @abstractmethod
    def render(self, variant_id: str, variables: Dict[str, str]) -> List[Dict[str, str]]:
        """Render a prompt variant into message format."""
        pass
