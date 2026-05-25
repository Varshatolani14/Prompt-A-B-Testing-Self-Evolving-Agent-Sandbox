import pytest
import numpy as np
from src.stats.testing import SignificanceTester
from src.core.models import RunRecord, EvaluationScores, ModelConfig

def test_significance_tester_basic():
    # Mock data
    config = ModelConfig(model_name="test")
    runs = []
    
    # 5 samples where V2 is strictly better
    for i in range(5):
        sample_id = f"s{i}"
        runs.append(RunRecord(
            run_id=f"r1_{i}", experiment_id="exp1", dataset_id="ds1", sample_id=sample_id,
            input_variables={}, prompt_variant_id="v1", model_config=config,
            raw_prompt=[], response_text="", latency_ms=10, usage={},
            evaluation=EvaluationScores(overall_score=0.5)
        ))
        runs.append(RunRecord(
            run_id=f"r2_{i}", experiment_id="exp1", dataset_id="ds1", sample_id=sample_id,
            input_variables={}, prompt_variant_id="v2", model_config=config,
            raw_prompt=[], response_text="", latency_ms=10, usage={},
            evaluation=EvaluationScores(overall_score=0.9)
        ))
        
    result = SignificanceTester.compare_variants(runs, "v1", "v2", "overall_score")
    
    assert result["winner"] == "v2"
    assert result["n_samples"] == 5
    assert result["mean_a"] == 0.5
    assert result["mean_b"] == 0.9
    assert result["is_significant"] == True
