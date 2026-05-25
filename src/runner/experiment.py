import asyncio
import uuid
from typing import List
from datetime import datetime

from src.core.config import ExperimentConfig
from src.core.models import RunRecord
from src.core.logger import get_logger
from src.registry.prompt_registry import InMemoryRegistry
from src.registry.dataset_loader import DatasetLoader
from src.runner.inference import OpenAIInferenceEngine
from src.evaluation.evaluator import EvaluatorOrchestrator
from src.tracking.wandb_logger import WandbLogger
from src.tracking.storage import SQLiteStorage

logger = get_logger(__name__)

class ExperimentRunner:
    def __init__(self, api_key: str = None):
        self.registry = InMemoryRegistry()
        self.inference = OpenAIInferenceEngine(api_key=api_key)
        self.storage = SQLiteStorage()
        self.wandb_logger = WandbLogger()

    async def _process_sample(self, sample: dict, variant_id: str, config: ExperimentConfig, experiment_id: str, evaluator: EvaluatorOrchestrator) -> RunRecord:
        rendered_prompt = self.registry.render(variant_id, sample)
        
        response_text, usage, latency = await self.inference.generate(
            messages=rendered_prompt,
            config=config.model_config
        )
        
        run = RunRecord(
            run_id=str(uuid.uuid4()),
            experiment_id=experiment_id,
            dataset_id=config.dataset_path,
            sample_id=sample.get("id", str(uuid.uuid4())),
            input_variables=sample,
            prompt_variant_id=variant_id,
            model_config=config.model_config,
            raw_prompt=rendered_prompt,
            response_text=response_text,
            latency_ms=latency,
            usage=usage
        )
        
        run = await evaluator.evaluate_run(run)
        return run

    async def run(self, config: ExperimentConfig) -> List[RunRecord]:
        experiment_id = f"{config.experiment_name}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"Starting experiment: {experiment_id}")
        
        evaluator = EvaluatorOrchestrator(self.inference, config.evaluator_config)
        self.wandb_logger.init_experiment(config)
        
        dataset = DatasetLoader.load_jsonl(config.dataset_path)
        if config.num_samples > 0:
            dataset = dataset[:config.num_samples]
            
        all_runs = []
        
        for variant_id in config.variants:
            logger.info(f"Running variant: {variant_id}")
            
            variant_runs = []
            
            if config.parallel_execution:
                semaphore = asyncio.Semaphore(config.max_concurrency)
                
                async def sem_process(sample):
                    async with semaphore:
                        return await self._process_sample(sample, variant_id, config, experiment_id, evaluator)
                        
                tasks = [sem_process(sample) for sample in dataset]
                
                # Use as_completed for streaming to DB
                for coro in asyncio.as_completed(tasks):
                    run = await coro
                    variant_runs.append(run)
                    all_runs.append(run)
                    
                    # Streaming save to DB
                    if len(all_runs) % config.batch_size == 0:
                        logger.info(f"Streaming batch to storage... ({len(all_runs)} runs)")
                        self.storage.save_runs(all_runs[-config.batch_size:])
            else:
                for sample in dataset:
                    run = await self._process_sample(sample, variant_id, config, experiment_id, evaluator)
                    variant_runs.append(run)
                    all_runs.append(run)
                    
                    if len(all_runs) % config.batch_size == 0:
                        self.storage.save_runs(all_runs[-config.batch_size:])
                        
            # Save remainder
            remainder = len(all_runs) % config.batch_size
            if remainder > 0:
                self.storage.save_runs(all_runs[-remainder:])
            
        logger.info("Logging to Weights & Biases...")
        self.wandb_logger.log_run_records(all_runs)
        self.wandb_logger.finish()
        
        logger.info("Experiment completed.")
        return all_runs
