import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import nebius_serverless as ns
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

from media_agent.core.settings import H100_SPOT_USD_PER_HOUR, NAME_PREFIX, SANA_SERVE_IMAGE
from media_agent.llm.events import ToolCallPrinter
from media_agent.llm.models import agent_model
from media_agent.services.sana import SanaImageClient


@dataclass
class EndpointSession:
    endpoints: dict[str, ns.Endpoint] = field(default_factory=dict)
    running_since: dict[str, float] = field(default_factory=dict)
    running_s: float = 0.0
    images: list[tuple[str, str]] = field(default_factory=list)

    def stop(self, model: str) -> None:
        """
        Stop one Endpoint, wait until it has stopped and add its running time.

        Args:
            model: Model whose Endpoint to stop.
        """
        self.endpoints[model].stop()
        self.endpoints[model].wait("10m", until="stopped")
        self.running_s += time.monotonic() - self.running_since.pop(model)

    def stop_all(self) -> None:
        """
        Stop every Endpoint of this session that is still running.
        """
        for model in list(self.running_since):
            self.stop(model)

    def delete_all(self) -> None:
        """
        Delete every Endpoint this session created, running or stopped.
        """
        for model in list(self.endpoints):
            self.endpoints.pop(model).delete()


def start_endpoint(ctx: RunContext[EndpointSession], model: Literal["sana"]) -> str:
    """
    Start a GPU endpoint for the model and wait until it's ready.
    sana generates images. It takes several minutes. A running endpoint is reused.

    Args:
        ctx: Run context holding the endpoint session.
        model: Model to serve. Only sana is available.

    Returns:
        str: A message saying the endpoint is ready.

    Exceptions:
        RuntimeError: If the endpoint isn't RUNNING once it has started.
    """
    session = ctx.deps
    endpoint = session.endpoints.get(model)
    if endpoint is None:
        name = f"{NAME_PREFIX}sana-{datetime.now():%Y%m%d-%H%M%S}"
        endpoint = ns.Endpoint(
            name=name,
            image=SANA_SERVE_IMAGE,
            port=8000,
            gpu="h100",
            pricing="spot",
            disk="500Gi",
            shm="16Gi",
        ).create()

        # recorded before the model is ready, so a broken run still stops and deletes it
        session.endpoints[model] = endpoint
        session.running_since[model] = time.monotonic()
        print(f"Created {name}: {endpoint.id}")
    elif model not in session.running_since:
        endpoint.start()
        session.running_since[model] = time.monotonic()

    endpoint.wait("30m", probe="/v1/models")
    if endpoint.status != "RUNNING":
        raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
    return f"The {model} endpoint is ready"


def stop_endpoint(ctx: RunContext[EndpointSession], model: Literal["sana"]) -> str:
    """
    Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
    start_endpoint starts it again.

    Args:
        ctx: Run context holding the endpoint session.
        model: Model whose endpoint to stop.

    Returns:
        str: A message saying whether the endpoint was stopped.
    """
    if model not in ctx.deps.running_since:
        return f"The {model} endpoint isn't running"

    ctx.deps.stop(model)
    return f"The {model} endpoint is stopped"


def generate_image(ctx: RunContext[EndpointSession], prompt: str) -> str:
    """
    Generate an image with the sana endpoint, save it and return the path.

    Args:
        ctx: Run context holding the endpoint session.
        prompt: The image prompt.

    Returns:
        str: Path of the saved image.

    Exceptions:
        ModelRetry: If the sana endpoint isn't running.
    """
    session = ctx.deps
    if "sana" not in session.running_since:
        raise ModelRetry("The sana endpoint isn't running. Call start_endpoint('sana') first.")

    endpoint = session.endpoints["sana"]
    if not endpoint.url:
        raise ModelRetry("The sana endpoint URL is None. Call start_endpoint('sana') first.")

    path = SanaImageClient(
        endpoint.url,
        token=endpoint.token,
    ).generate_to_file(prompt)
    session.images.append((path, prompt))
    return path


INSTRUCTIONS = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()


def build_agent() -> Agent[EndpointSession, str]:
    """
    Create the media agent with the Endpoint tools.

    Returns:
        Agent[EndpointSession, str]: The agent. Its output is the keyframe path.
    """
    return Agent(
        name="media_agent",
        model=agent_model(),
        deps_type=EndpointSession,
        tools=[start_endpoint, stop_endpoint, generate_image],
        instructions=INSTRUCTIONS,
        capabilities=[Instrumentation(InstrumentationSettings(version=5))],
    )


async def run(idea: str) -> tuple[str | None, EndpointSession]:
    """
    Run the media agent on an idea, then stop and delete its Endpoints.

    Args:
        idea: The card idea.

    Returns:
        tuple[str | None, EndpointSession]: The agent's answer, and the session with its
            images and GPU time.
    """
    agent = build_agent()
    session = EndpointSession()
    try:
        result = await agent.run(
            idea,
            deps=session,
            event_stream_handler=ToolCallPrinter(agent),
        )
    finally:
        try:
            session.stop_all()
        finally:
            session.delete_all()

    print(
        f"Endpoint ran {session.running_s:.0f} s from create to stop: "
        f"about ${session.running_s / 3600 * H100_SPOT_USD_PER_HOUR:.3f} at "
        f"${H100_SPOT_USD_PER_HOUR}/h"
    )
    return result.output, session
