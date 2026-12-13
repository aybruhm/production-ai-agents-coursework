import json
import time
from dataclasses import dataclass, field
from datetime import datetime

import nebius_serverless as ns
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

from media_agent.core.settings import (
    H100_SPOT_USD_PER_HOUR,
    KEYFRAME_SIZE,
    MAX_OPTIONS,
    NAME_PREFIX,
    OUT,
    WORKER_IMAGE,
    WORKER_SCRIPT,
)
from media_agent.llm.events import ToolCallPrinter
from media_agent.llm.models import agent_model
from media_agent.services.nebius import FINAL
from media_agent.services.storage import s3


@dataclass
class JobRun:
    name: str
    seconds: float  # includes a preempted first Job: both are billed
    images: int
    load_s: float
    latency_s: list[float]

    @property
    def cost_usd(self) -> float:
        """
        GPU cost of this run at the H100 spot price.

        Returns:
            float: Cost in USD.
        """
        return self.seconds / 3600 * H100_SPOT_USD_PER_HOUR

    @property
    def cost_per_image_usd(self) -> float:
        """
        GPU cost of one image from this run.

        Returns:
            float: Cost in USD.
        """
        return self.cost_usd / self.images


@dataclass
class JobSession:
    bucket: str
    jobs: list = field(default_factory=list)
    options: list[tuple[str, str]] = field(default_factory=list)
    runs: list[JobRun] = field(default_factory=list)

    def cancel_unfinished(self) -> None:
        """
        Cancel every Job of this session that hasn't ended.
        """
        for job in self.jobs:
            job.get(quiet=True)
            if job.status not in FINAL:
                job.cancel()
                print(f"Cancelled Job {job.id}")


def preempted(job) -> bool:
    """
    Check whether a Job ended because Nebius took the spot GPU back.

    Args:
        job: The Job that ended.

    Returns:
        bool: True if it ended in ERROR with the code Preempted.
    """
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"


def generate_keyframe_options(ctx: RunContext[JobSession], prompts: list[str]) -> list[str]:
    """
    Generate one image per prompt with sana, all in one GPU Job, and return their paths.

    Args:
        ctx: Run context holding the Job session.
        prompts: One prompt per keyframe option.

    Returns:
        list[str]: Local paths of the images, in the order of the prompts.

    Exceptions:
        ModelRetry: If there are no prompts or more than 4.
        RuntimeError: If the Job ends in any state other than COMPLETED.
    """
    session = ctx.deps
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")

    name = f"{NAME_PREFIX}images-{datetime.now():%Y%m%d-%H%M%S}"
    local = OUT / "jobs" / name
    local.mkdir(parents=True, exist_ok=True)
    request = local / "request.json"
    width, height = KEYFRAME_SIZE
    request.write_text(
        json.dumps(
            {
                "kind": "images",
                "prompts": prompts,
                "width": width,
                "height": height,
                "out": f"/data/jobs/{name}",
            }
        )
    )

    started = time.monotonic()
    for attempt in (1, 2):  # a second Job only after a preemption
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/keyframe_job.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{session.bucket}:/data"],
            inject_files=[
                f"{WORKER_SCRIPT}:/job/keyframe_job.py",
                f"{request.resolve()}:/job/request.json",
            ],
        ).create()
        session.jobs.append(job)
        job.wait()
        if not preempted(job):
            break
        print(f"Job {job.id} was preempted: creating it once more")

    seconds = time.monotonic() - started
    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")

    files = [f"image-{i}.png" for i in range(len(prompts))]
    for f in [*files, "metrics.json"]:
        s3("cp", f"s3://{session.bucket}/jobs/{name}/{f}", str(local / f))

    metrics = json.loads((local / "metrics.json").read_text())
    paths = [str(local / f) for f in files]
    session.options.extend(zip(paths, prompts, strict=True))
    session.runs.append(JobRun(name, seconds, len(paths), metrics["load_s"], metrics["latency_s"]))
    return paths


def instructions(n_prompts: int = 4) -> str:
    """
    Build the Job agent's instructions.

    Args:
        n_prompts: How many prompts the agent is told to write.

    Returns:
        str: The instructions.
    """
    return f"""
You make keyframe options for an animated Christmas card, based on the idea the user gives you.

Write {n_prompts} different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()


def build_agent(n_prompts: int = 4) -> Agent[JobSession, list[str]]:
    """
    Create the Job agent.

    Args:
        n_prompts: How many prompts its instructions ask for.

    Returns:
        Agent[JobSession, list[str]]: The agent. Its output is the image paths.
    """
    return Agent(
        name="job_agent",
        model=agent_model(),
        deps_type=JobSession,
        tools=[generate_keyframe_options],
        output_type=list[str],
        instructions=instructions(n_prompts),
        capabilities=[Instrumentation(InstrumentationSettings(version=5))],
    )


async def run(idea: str, bucket: str, n_prompts: int = 4) -> tuple[list[str] | None, JobSession]:
    """
    Run the Job agent on an idea, then cancel any of its Jobs that haven't ended.

    Args:
        idea: The card idea.
        bucket: Name of the bucket the Jobs write their images to.
        n_prompts: How many prompts the agent's instructions ask for.

    Returns:
        tuple[list[str] | None, JobSession]: The agent's answer, and the session with its
            Jobs, options and runs.
    """
    agent = build_agent(n_prompts)
    session = JobSession(bucket=bucket)
    try:
        result = await agent.run(
            idea,
            deps=session,
            event_stream_handler=ToolCallPrinter(agent),
        )
    finally:
        session.cancel_unfinished()
    return result.output, session
