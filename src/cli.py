import argparse
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from src.core.config import ExperimentConfig
from src.core.logger import get_logger
from src.runner.experiment import ExperimentRunner

logger = get_logger(__name__)

def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Prompt A/B Testing Sandbox CLI")
    parser.add_argument("--config", type=str, required=True, help="Path to the experiment YAML config")
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found at {config_path}")
        return
        
    config = ExperimentConfig.load_from_yaml(config_path)
    runner = ExperimentRunner()
    
    try:
        asyncio.run(runner.run(config))
    except Exception as e:
        logger.critical(f"Experiment execution failed: {e}", exc_info=True)

if __name__ == "__main__":
    main()
