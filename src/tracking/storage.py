import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any
from src.core.models import RunRecord, ModelConfig, EvaluationScores
from src.core.interfaces import BaseStorage
from src.core.logger import get_logger

logger = get_logger(__name__)

class SQLiteStorage(BaseStorage):
    def __init__(self, db_path: str = "data/runs.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    timestamp TEXT,
                    dataset_id TEXT,
                    sample_id TEXT,
                    input_variables TEXT,
                    prompt_variant_id TEXT,
                    model_config TEXT,
                    raw_prompt TEXT,
                    response_text TEXT,
                    latency_ms REAL,
                    usage TEXT,
                    evaluation_scores TEXT
                )
            ''')
            conn.commit()

    def save_runs(self, records: List[RunRecord]) -> None:
        if not records:
            return
            
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            for r in records:
                cursor.execute('''
                    INSERT OR REPLACE INTO runs 
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    r.run_id, r.experiment_id, r.timestamp.isoformat(),
                    r.dataset_id, r.sample_id,
                    json.dumps(r.input_variables),
                    r.prompt_variant_id,
                    json.dumps(r.model_config.model_dump()),
                    json.dumps(r.raw_prompt),
                    r.response_text,
                    r.latency_ms,
                    json.dumps(r.usage),
                    json.dumps(r.evaluation.model_dump()) if r.evaluation else None
                ))
            conn.commit()
            logger.debug(f"Saved {len(records)} runs to DB.")
            
    def get_runs_by_experiment(self, experiment_id: str) -> List[RunRecord]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM runs WHERE experiment_id = ?", (experiment_id,))
            rows = cursor.fetchall()
            
        records = []
        for row in rows:
            eval_data = json.loads(row["evaluation_scores"]) if row["evaluation_scores"] else None
            evaluation = EvaluationScores(**eval_data) if eval_data else None
            
            record = RunRecord(
                run_id=row["run_id"],
                experiment_id=row["experiment_id"],
                timestamp=row["timestamp"],
                dataset_id=row["dataset_id"],
                sample_id=row["sample_id"],
                input_variables=json.loads(row["input_variables"]),
                prompt_variant_id=row["prompt_variant_id"],
                model_config=ModelConfig(**json.loads(row["model_config"])),
                raw_prompt=json.loads(row["raw_prompt"]),
                response_text=row["response_text"],
                latency_ms=row["latency_ms"],
                usage=json.loads(row["usage"]),
                evaluation=evaluation
            )
            records.append(record)
        return records
