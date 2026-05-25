import pandas as pd
from typing import List, Dict, Any
from src.core.models import RunRecord
from src.stats.advanced_stats import AdvancedStatsEngine
from src.core.logger import get_logger

logger = get_logger(__name__)

class ExperimentReporter:
    def __init__(self):
        self.stats_engine = AdvancedStatsEngine()

    def generate_summary_report(self, runs: List[RunRecord], variants: List[str], metrics: List[str]) -> str:
        """Generates a markdown report summarizing the experiment rigor."""
        
        # 1. Statistical Significance Table
        stats_results = self.stats_engine.compare_variants_rigorous(runs, variants, metrics)
        
        # 2. Robustness Table
        robustness_results = self.stats_engine.calculate_robustness(runs)
        
        lines = []
        lines.append("# Experiment Rigor Report")
        lines.append(f"\n**Total Runs:** {len(runs)}")
        lines.append(f"**Variants:** {', '.join(variants)}")
        lines.append(f"**Metrics:** {', '.join(metrics)}")
        
        lines.append("\n## 1. Statistical Significance (Pairwise Comparisons)")
        lines.append("\n*Corrected for multiple comparisons using Holm-Bonferroni.*")
        
        header = "| Metric | Var A | Var B | Mean A | Mean B | Diff | P-Value (Corr) | Cohen's d | Outcome |"
        sep = "|---|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)
        
        for comp in stats_results.get("comparisons", []):
            ci_str = f"[{comp['ci_95'][0]:.3f}, {comp['ci_95'][1]:.3f}]"
            lines.append(
                f"| {comp['metric']} | {comp['variant_a']} | {comp['variant_b']} | "
                f"{comp['mean_a']:.3f} | {comp['mean_b']:.3f} | {comp['mean_diff']:.3f} | "
                f"{comp['p_value_corrected']:.4f} | {comp['cohens_d']:.3f} | **{comp['outcome']}** |"
            )

        lines.append("\n## 2. Prompt Robustness & Stability")
        lines.append("\n*Measures sensitivity to temperature and variance across the evaluation set.*")
        
        rob_header = "| Variant | Mean Score | Std Dev | Robustness Score | Instability |"
        rob_sep = "|---|---|---|---|---|"
        lines.append(rob_header)
        lines.append(rob_sep)
        
        for var, rob in robustness_results.items():
            lines.append(
                f"| {var} | {rob['mean_score']:.3f} | {rob['standard_deviation']:.3f} | "
                f"{rob['robustness_score']:.3f} | {rob['avg_instability']:.3f} |"
            )

        lines.append("\n## 3. Regression Analysis")
        # Simple regression check: Compare current mean to a "baseline" (first variant in list)
        baseline_var = variants[0]
        baseline_mean = robustness_results[baseline_var]["mean_score"]
        
        for var in variants[1:]:
            current_mean = robustness_results[var]["mean_score"]
            diff_pct = ((current_mean - baseline_mean) / baseline_mean * 100) if baseline_mean > 0 else 0
            status = "🚨 REGRESSION" if diff_pct < -5 else "✅ IMPROVEMENT" if diff_pct > 5 else "➖ STABLE"
            lines.append(f"- **{var} vs {baseline_var}**: {diff_pct:+.2f}% ({status})")

        report = "\n".join(lines)
        return report

    def save_report(self, report: str, file_path: str = "reports/latest_experiment.md"):
        import os
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"Report saved to {file_path}")
