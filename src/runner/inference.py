import time
import json
import hashlib
from typing import List, Dict, Any, Tuple, Optional
from openai import AsyncOpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from cachetools import LRUCache
from src.core.models import ModelConfig
from src.core.interfaces import BaseInferenceEngine
from src.core.logger import get_logger
import os
import openai

logger = get_logger(__name__)

class OpenAIInferenceEngine(BaseInferenceEngine):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY must be provided.")
        self.client = AsyncOpenAI(api_key=self.api_key)
        # Bounded LRU Cache to prevent OOM errors on large datasets
        self._cache = LRUCache(maxsize=2000)

    def _hash_request(self, messages: List[Dict[str, str]], config: ModelConfig) -> str:
        req_repr = json.dumps({"msgs": messages, "config": config.model_dump()}, sort_keys=True)
        return hashlib.sha256(req_repr.encode()).hexdigest()

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError))
    )
    async def _call_api(self, messages: List[Dict[str, str]], config: ModelConfig) -> Tuple[str, Dict[str, Any], float]:
        start_time = time.perf_counter()
        
        kwargs = {
            "model": config.model_name,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "top_p": config.top_p,
        }
        if config.seed is not None:
            kwargs["seed"] = config.seed
        if config.response_format is not None:
            kwargs["response_format"] = config.response_format

        response = await self.client.chat.completions.create(**kwargs)
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        response_text = response.choices[0].message.content or ""
        usage = response.usage.model_dump() if response.usage else {}
        
        return response_text, usage, latency_ms

    async def generate(self, messages: List[Dict[str, str]], config: ModelConfig) -> Tuple[str, Dict[str, Any], float]:
        """Generates a response using OpenAI with bounded caching and backoff."""
        req_hash = self._hash_request(messages, config)
        if req_hash in self._cache:
            logger.debug("Cache hit for generation request.")
            return self._cache[req_hash]

        try:
            result = await self._call_api(messages, config)
            self._cache[req_hash] = result
            return result
        except Exception as e:
            logger.error(f"Inference generation failed after retries: {e}")
            raise

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError))
    )
    async def get_embeddings(self, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
        """Fetches dense semantic embeddings for a list of strings."""
        if not texts:
            return []
        # OpenAI recommends batching, max 2048 arrays at once
        response = await self.client.embeddings.create(input=texts, model=model)
        return [data.embedding for data in response.data]
