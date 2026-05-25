import numpy as np
from scipy import stats
from typing import List, Dict, Any, Tuple
from src.core.models import RunRecord
from src.core.logger import get_logger

logger = get_logger(__name__)

class SignificanceTester:
    @staticmethod
    def compare_variants(runs: List[RunRecord], variant_a: str, variant_b: str, metric: str = "overall_score") -> Dict[str, Any]:
        """
        Compares two variants on a specific metric using Wilcoxon signed-rank test.
        Ideal for bounded metrics [0.0, 1.0].
        """
        a_scores, b_scores = {}, {}
        
        for r in runs:
            if not r.evaluation:
                continue
            val = getattr(r.evaluation, metric, None)
            if val is None:
                continue
                
            if r.prompt_variant_id == variant_a:
                a_scores[r.sample_id] = val
            elif r.prompt_variant_id == variant_b:
                b_scores[r.sample_id] = val
                
        common_samples = set(a_scores.keys()).intersection(set(b_scores.keys()))
        
        if len(common_samples) < 2:
            return {"error": "Not enough common samples for significance testing."}
            
        a_vals = np.array([a_scores[s] for s in common_samples])
        b_vals = np.array([b_scores[s] for s in common_samples])
        
        mean_a = float(np.mean(a_vals))
        mean_b = float(np.mean(b_vals))
        
        diffs = a_vals - b_vals
        
        # Calculate Cohen's d (effect size)
        std_diff = np.std(diffs, ddof=1) if len(diffs) > 1 else 0
        cohens_d = float(np.mean(diffs) / std_diff) if std_diff > 0 else 0.0
        
        # Wilcoxon test for bounded scores
        try:
            if np.all(diffs == 0):
                p_value = 1.0
            else:
                stat, p_value = stats.wilcoxon(diffs, zero_method='zsplit')
        except Exception as e:
            logger.warning(f"Wilcoxon test failed ({e}), falling back to t-test")
            stat, p_value = stats.ttest_rel(a_vals, b_vals)
            
        p_value = float(p_value)
        is_significant = p_value < 0.05
        
        if mean_a > mean_b:
            winner = variant_a
        elif mean_b > mean_a:
            winner = variant_b
        else:
            winner = "tie"
            
        if not is_significant:
            winner = "tie"
            
        return {
            "metric": metric,
            "variant_a": variant_a,
            "variant_b": variant_b,
            "n_samples": len(common_samples),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "p_value": p_value,
            "is_significant": is_significant,
            "cohens_d": cohens_d,
            "winner": winner
        }
