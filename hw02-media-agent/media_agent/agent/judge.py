from pathlib import Path

from pydantic_ai import Agent, BinaryContent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

from media_agent.core.models import Review
from media_agent.core.settings import FIXTURES

CASES = {
    "02-first-image.png": "PASS",  # 1.2: the telescope on snow under the stars
    "2b_gift_under_stars.webp": "RETRY",  # 1.1: everything the brief asks for, and Emma
    "h100_k01_illustration.png": "RETRY",  # 1.4: a signature in the bottom-right corner
}


def judge_instructions(brief: str) -> str:
    """
    Build the judge's instructions around a brief.

    Args:
        brief: The brief to check images against.

    Returns:
        str: The instructions.
    """
    return f"""
You review keyframes for an animated Christmas card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()


def build_judge(model, brief: str) -> Agent[None, Review]:
    """
    Create an image judge on one pinned model.

    Args:
        model: The judge's model, with no fallback.
        brief: The brief to check images against.

    Returns:
        Agent[None, Review]: The judge.
    """
    return Agent(
        model=model,
        name="image_judge",
        output_type=Review,
        instructions=judge_instructions(brief),
        capabilities=[Instrumentation(InstrumentationSettings(version=5))],
    )


def image_content(path: Path) -> BinaryContent:
    """
    Load an image to send to a model.

    Args:
        path: The image file.

    Returns:
        BinaryContent: The image's bytes with its media type.
    """
    return BinaryContent(
        data=path.read_bytes(),
        media_type=f"image/{path.suffix[1:]}",
    )


async def judge(agent: Agent[None, Review], image: Path, **kwargs):
    """
    Ask the judge to review one image.

    Args:
        agent: The image judge.
        image: The image to review.
        **kwargs: Passed on to Agent.run, for example usage.

    Returns:
        AgentRunResult[Review]: The run. Its output is the Review.
    """
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


async def try_judge(agent: Agent[None, Review], case: str) -> dict:
    """
    Review one test image and return the result as a table row.

    Args:
        agent: The image judge.
        case: File name of a test image in CASES.

    Returns:
        dict: The case, verdict, problems, fix and tokens. A failed call has the verdict
            "error".
    """
    try:
        result = await judge(agent, FIXTURES / case)
    except Exception as exc:  # no image input, a timeout, or not a Review
        return {
            "case": case,
            "verdict": "error",
            "problems": [str(exc)[:100]],
            "fix": "",
            "tokens": 0,
        }
    return {
        "case": case,
        "verdict": result.output.verdict,
        "problems": result.output.problems,
        "fix": result.output.fix,
        "tokens": result.usage.total_tokens,
    }
