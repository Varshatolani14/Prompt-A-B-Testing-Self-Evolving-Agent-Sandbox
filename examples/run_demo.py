import asyncio
import os
from dotenv import load_dotenv
from src.core.config import ExperimentConfig
from src.core.logger import get_logger
from src.runner.experiment import ExperimentRunner
from src.stats.testing import SignificanceTester
from src.analysis.failure_analyzer import FailureAnalyzer
from src.analysis.self_evolving import PromptImprover
from src.finetuning.nanochat_pipeline import NanochatPipeline
from src.registry.prompt_registry import InMemoryRegistry

logger = get_logger(__name__)

async def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Please set OPENAI_API_KEY in .env file.")
        return

    logger.info("--- Phase 1: Running A/B Test ---")
    config = ExperimentConfig.load_from_yaml("configs/example_experiment.yaml")
    runner = ExperimentRunner()
    runs = await runner.run(config)
    
    logger.info("--- Phase 2: Statistical Significance Testing ---")
    from src.stats.advanced_stats import AdvancedStatsEngine
    from src.reporting.reporter import ExperimentReporter
    
    metrics = ["overall_score", "faithfulness", "relevance", "tone_adherence"]
    stats_engine = AdvancedStatsEngine()
    reporter = ExperimentReporter()
    
    # Generate rigorous report
    report = reporter.generate_summary_report(runs, config.variants, metrics)
    reporter.save_report(report, "reports/demo_experiment_report.md")
    
    logger.info("Rigor Report generated and saved to reports/demo_experiment_report.md")
    
    # Print a snippet of the report for visibility
    logger.info("\n" + "\n".join(report.split("\n")[:20])) # First 20 lines

    logger.info("\n--- Phase 3: Failure Analysis & Self-Evolving Loop ---")
    analyzer = FailureAnalyzer(distance_threshold=0.3)
    clusters = await analyzer.analyze_failures(runs, "support_v1")
    
    if not clusters:
        logger.info("No failures detected to cluster!")
    else:
        improver = PromptImprover()
        registry = InMemoryRegistry()
        v1_prompt_text = str(registry.get("support_v1").messages)
        
        for cluster in clusters:
            logger.info(f"Analyzing {cluster.name} - {cluster.description}")
            cluster = await improver.generate_suggestions(cluster, v1_prompt_text)
            logger.info("Suggested Prompt Improvements:")
            for suggestion in cluster.suggested_improvements:
                logger.info(f"  * {suggestion}")
                
    logger.info("--- Phase 4: Lightweight Fine-Tuning Exploration ---")
    pipeline = NanochatPipeline()
    pipeline.prepare_dataset(runs, threshold=0.9)
    pipeline.estimate_cost_reduction(old_model_cost_per_1k=0.01, new_model_cost_per_1k=0.004, volume_per_month=1_000_000)
    
    logger.info("Demo completed successfully!")

if __name__ == "__main__":
    asyncio.run(main())
