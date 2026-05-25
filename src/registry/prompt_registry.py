import string
from typing import Dict, List
from src.core.models import PromptVariant, Message, Role
from src.core.interfaces import BaseRegistry
from src.core.logger import get_logger

logger = get_logger(__name__)

class InMemoryRegistry(BaseRegistry):
    def __init__(self) -> None:
        self._prompts: Dict[str, PromptVariant] = {}
        self._load_defaults()

    def _load_defaults(self) -> None:
        v1 = PromptVariant(
            id="support_v1",
            version="1.0.0",
            description="Standard customer support prompt.",
            messages=[
                Message(role=Role.SYSTEM, content="You are a helpful customer support agent. Answer the user's query based on the context provided. Be polite and professional."),
                Message(role=Role.USER, content="Context: ${context}\n\nQuery: ${user_query}")
            ]
        )
        
        v2 = PromptVariant(
            id="support_v2",
            version="2.0.0",
            description="Empathetic customer support prompt with stricter constraint handling.",
            messages=[
                Message(role=Role.SYSTEM, content="You are a highly empathetic and effective customer support agent. "
                                                  "Solve the user's problem using only the provided context. "
                                                  "If the context doesn't contain the answer, politely state that you don't have that information. "
                                                  "Always validate the user's feelings if they are frustrated."),
                Message(role=Role.USER, content="Context: ${context}\n\nQuery: ${user_query}")
            ]
        )
        self.register(v1)
        self.register(v2)

    def register(self, variant: PromptVariant) -> None:
        self._prompts[variant.id] = variant
        logger.info(f"Registered prompt variant: {variant.id} (v{variant.version})")

    def get(self, variant_id: str) -> PromptVariant:
        if variant_id not in self._prompts:
            logger.error(f"Variant {variant_id} not found.")
            raise ValueError(f"Prompt variant '{variant_id}' not found in registry.")
        return self._prompts[variant_id]

    def render(self, variant_id: str, variables: Dict[str, str]) -> List[Dict[str, str]]:
        variant = self.get(variant_id)
        rendered_messages = []
        for msg in variant.messages:
            # Using safe_substitute to prevent crashes on `{` or missing vars
            template = string.Template(msg.content)
            content = template.safe_substitute(**variables)
            rendered_messages.append({"role": msg.role.value, "content": content})
            
        return rendered_messages
