import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Any, Tuple, Optional
from statsmodels.stats.multitest import multipletests
from src.core.models import RunRecord
from src.core.logger import get_logger

logger = get_logger(__name__)

class AdvancedStatsEngine:
    """
    Advanced statistical engine for prompt evaluation including Bootstrapping,
    Effect Sizes, Multiple Comparison Correction, and Robustness scoring.
    """

    @staticmethod
    def bootstrap_ci(data: np.ndarray, n_bootstrap: int = 2000, ci: float = 0.95) -> Tuple[float, float]:
        """Calculates bootstrap confidence intervals for the mean."""
        if len(data) == 0:
            return (0.0, 0.0)
        boot_means = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(data, size=len(data), replace=True)
            boot_means.append(np.mean(sample))
        
        lower_bound = (1 - ci) / 2
        upper_bound = 1 - lower_bound
        return (float(np.quantile(boot_means, lower_bound)), float(np.quantile(boot_means, upper_bound)))

    def compare_variants_rigorous(
        self, 
        runs: List[RunRecord], 
        variants: List[str], 
        metrics: List[str]
    ) -> Dict[str, Any]:
        """
        Performs pairwise comparisons across multiple variants and metrics
        with Holm-Bonferroni correction for multiple comparisons.
        """
        raw_results = []
        
        # 1. Pairwise comparisons
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                var_a, var_b = variants[i], variants[j]
                for metric in metrics:
                    comp = self._compare_pair(runs, var_a, var_b, metric)
                    if "error" not in comp:
                        raw_results.append(comp)

        # 2. Multiple comparison correction (Holm-Bonferroni)
        if not raw_results:
            return {"comparisons": []}

        p_values = [r["p_value"] for r in raw_results]
        reject, pvals_corrected, _, _ = multipletests(p_values, alpha=0.05, method='holm')

        for idx, res in enumerate(raw_results):
            res["p_value_corrected"] = float(pvals_corrected[idx])
            res["is_significant_corrected"] = bool(reject[idx])
            
            # Determine Win/Loss/Tie based on corrected significance
            if not res["is_significant_corrected"]:
                res["outcome"] = "TIE"
            else:
                res["outcome"] = "WIN" if res["mean_a"] > res["mean_b"] else "LOSS"

        return {"comparisons": raw_results}

    def _compare_pair(self, runs: List[RunRecord], var_a: str, var_b: str, metric: str) -> Dict[str, Any]:
        """Internal helper for pairwise comparison."""
        a_scores = {r.sample_id: getattr(r.evaluation, metric) for r in runs if r.prompt_variant_id == var_a and r.evaluation}
        b_scores = {r.sample_id: getattr(r.evaluation, metric) for r in runs if r.prompt_variant_id == var_b and r.evaluation}
        
        common = set(a_scores.keys()).intersection(b_scores.keys())
        if len(common) < 2:
            return {"error": "Insufficient common samples"}
            
        a_vals = np.array([a_scores[s] for s in common])
        b_vals = np.array([b_scores[s] for s in common])
        
        diffs = a_vals - b_vals
        mean_a, mean_b = np.mean(a_vals), np.mean(b_vals)
        
        # Wilcoxon signed-rank test
        if np.all(diffs == 0):
            p_val = 1.0
        else:
            _, p_val = stats.wilcoxon(a_vals, b_vals)
            
        # Effect size (Cohen's d)
        std_diff = np.std(diffs, ddof=1)
        cohens_d = np.mean(diffs) / std_diff if std_diff > 0 else 0.0
        
        # Confidence Intervals for the Difference
        ci_low, ci_high = self.bootstrap_ci(diffs)
        
        return {
            "variant_a": var_a,
            "variant_b": var_b,
            "metric": metric,
            "n": len(common),
            "mean_a": float(mean_a),
            "mean_b": float(mean_b),
            "mean_diff": float(np.mean(diffs)),
            "p_value": float(p_val),
            "cohens_d": float(cohens_d),
            "ci_95": (float(ci_low), float(ci_high))
        }

    def calculate_robustness(self, runs: List[RunRecord]) -> Dict[str, Any]:
        """
        Calculates prompt stability metrics:
        - Variance across temperatures (if multiple runs per sample exist)
        - Robustness score (1 - coefficient of variation)
        """
        df = pd.DataFrame([
            {
                "variant": r.prompt_variant_id,
                "sample": r.sample_id,
                "score": r.evaluation.overall_score if r.evaluation else 0.0
            } for r in runs
        ])
        
        if df.empty:
            return {}

        results = {}
        for variant in df["variant"].unique():
            v_df = df[df["variant"] == variant]
            
            # Per-sample variance (measures instability across repeated trials)
            sample_variances = v_df.groupby("sample")["score"].var().fillna(0)
            avg_instability = sample_variances.mean()
            
            # Overall variant coefficient of variation
            v_mean = v_df["score"].mean()
            v_std = v_df["score"].std()
            cv = (v_std / v_mean) if v_mean > 0 else 1.0
            
            # Robustness: 1 - CV (higher is better/more stable)
            robustness_score = max(0, 1 - cv)
            
            results[variant] = {
                "avg_instability": float(avg_instability),
                "robustness_score": float(robustness_score),
                "standard_deviation": float(v_std),
                "mean_score": float(v_mean)
            }
            
        return results
