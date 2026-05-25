import pytest
from src.registry.prompt_registry import InMemoryRegistry
from src.core.models import PromptVariant, Message, Role

def test_registry_registration():
    registry = InMemoryRegistry()
    variant = PromptVariant(
        id="test_v1",
        version="1.0.0",
        messages=[Message(role=Role.USER, content="Hello")]
    )
    registry.register(variant)
    
    retrieved = registry.get("test_v1")
    assert retrieved.id == "test_v1"

def test_registry_safe_substitution():
    registry = InMemoryRegistry()
    
    # Using python string templates
    variant = PromptVariant(
        id="safe_v1",
        version="1.0.0",
        messages=[Message(role=Role.USER, content="Query: ${user_query}")]
    )
    registry.register(variant)
    
    # If the user query contains `{}` characters (e.g. JSON), normal format() crashes. 
    # safe_substitute should pass.
    variables = {"user_query": '{"json_key": "json_value"}'}
    
    rendered = registry.render("safe_v1", variables)
    assert rendered[0]["content"] == 'Query: {"json_key": "json_value"}'

def test_registry_missing_variable_handling():
    registry = InMemoryRegistry()
    
    variant = PromptVariant(
        id="miss_v1",
        version="1.0.0",
        messages=[Message(role=Role.USER, content="Query: ${user_query}")]
    )
    registry.register(variant)
    
    # Missing variable should be left as the placeholder, rather than crashing
    variables = {}
    
    rendered = registry.render("miss_v1", variables)
    assert rendered[0]["content"] == "Query: ${user_query}"
