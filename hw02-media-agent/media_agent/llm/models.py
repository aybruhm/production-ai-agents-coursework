from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from media_agent.core.settings import FALLBACK_NAMES, MODEL_NAME, TOKEN_FACTORY_URL, require_env


def token_factory_model(model_name: str) -> OpenAIChatModel:
    """
    Create one Token Factory model with no fallback.

    Args:
        model_name: The model's name on Token Factory.

    Returns:
        OpenAIChatModel: The model.

    Exceptions:
        SystemExit: If NEBIUS_API_KEY isn't set.
    """
    return OpenAIChatModel(
        model_name=model_name,
        provider=OpenAIProvider(
            base_url=TOKEN_FACTORY_URL,
            api_key=require_env("NEBIUS_API_KEY"),
        ),
    )


def agent_model() -> FallbackModel:
    """
    Create the agents' model: MODEL_NAME, with two fallbacks for when it's overloaded.

    Returns:
        FallbackModel: The model.
    """
    return FallbackModel(*(token_factory_model(name) for name in (MODEL_NAME, *FALLBACK_NAMES)))
