import pytest
import os
from typing import Dict, Any, Tuple
from unittest.mock import patch, MagicMock
from src.runner.inference import OpenAIInferenceEngine
from src.core.models import ModelConfig

@pytest.mark.asyncio
async def test_inference_engine_caching():
    # Setup mock
    engine = OpenAIInferenceEngine(api_key="mock_key")
    
    messages = [{"role": "user", "content": "Hello"}]
    config = ModelConfig(model_name="test-model", temperature=0.0)
    
    # Mock the internal API call
    mock_response = ("Hello World", {"total_tokens": 5}, 10.0)
    
    with patch.object(engine, '_call_api', return_value=mock_response) as mock_api:
        # First call should hit API
        res1 = await engine.generate(messages, config)
        assert mock_api.call_count == 1
        
        # Second identical call should hit cache
        res2 = await engine.generate(messages, config)
        assert mock_api.call_count == 1
        assert res1 == res2
        
        # Different config should hit API
        config2 = ModelConfig(model_name="test-model", temperature=0.5)
        res3 = await engine.generate(messages, config2)
        assert mock_api.call_count == 2

def test_inference_engine_missing_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            OpenAIInferenceEngine()
