import json
from pathlib import Path
from typing import List, Dict, Any
from src.core.logger import get_logger

logger = get_logger(__name__)

class LearningStore:
    """Stores historical failures and applied prompt improvements to avoid repeating mistakes."""
    def __init__(self, db_path: str = "data/learning_history.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self):
        if self.db_path.exists():
            with open(self.db_path, "r", encoding="utf-8") as f:
                self.history = json.load(f)
        else:
            self.history = {"failed_suggestions": [], "successful_suggestions": []}

    def _save(self):
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=4)

    def log_failed_suggestion(self, variant_id: str, suggestion: str, reason: str):
        self.history["failed_suggestions"].append({
            "variant_id": variant_id,
            "suggestion": suggestion,
            "reason": reason
        })
        self._save()

    def log_successful_suggestion(self, variant_id: str, suggestion: str):
        self.history["successful_suggestions"].append({
            "variant_id": variant_id,
            "suggestion": suggestion
        })
        self._save()

    def get_past_failures_for_context(self) -> str:
        if not self.history["failed_suggestions"]:
            return "No historical failures recorded."
        
        context = "Past suggestions that FAILED (DO NOT SUGGEST THESE):\n"
        for item in self.history["failed_suggestions"][-5:]: # Last 5
            context += f"- {item['suggestion']} (Reason: {item['reason']})\n"
        return context
