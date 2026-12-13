from dataclasses import dataclass, field

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

from media_agent.agent.judge import judge
from media_agent.core.models import Review
from media_agent.core.settings import FIXTURES, MAX_OPTIONS
from media_agent.llm.models import agent_model

KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # a person; a signature
    ["02-first-image.png"],  # meets the brief
]
CLIP = "h100_k01_clip.mp4"


@dataclass
class Card:
    max_options: int = MAX_OPTIONS
    max_batches: int = 2
    batches: dict[tuple, list[str]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)
    clips: list[str] | None = None
    judge: Agent[None, Review] | None = field(default=None, repr=False)

    def options(self) -> list[str]:
        """
        List every keyframe option this card's batches returned.

        Returns:
            list[str]: The images' file names.
        """
        return [name for batch in self.batches.values() for name in batch]


def gate(card: Card, keyframe: str) -> str | None:
    """
    Check whether a keyframe may become the card's video.

    Args:
        card: The card.
        keyframe: File name of a keyframe option.

    Returns:
        str | None: Why it can't, or None if it can.
    """
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        return (
            f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
        )
    return None


def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """
    Generate one image per prompt as keyframe options for the card, and return their file names.
    Send different prompts for the same brief, then check each image with review_image.

    Args:
        ctx: Run context holding the card.
        prompts: One prompt per keyframe option.

    Returns:
        list[str] | str: The images' file names, or a message to stop when no batches are left.

    Exceptions:
        ModelRetry: If there are no prompts or more than the card allows.
    """
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:  # same prompts: same images, and the batch counts once
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return (
            "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, "
            "or tell the user none did."
        )
    # replay: a real tool would start a GPU Job here
    card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
    return card.batches[key]


async def review_image(ctx: RunContext[Card], image: str) -> Review:
    """
    Check a keyframe option against the brief before making a video from it.

    Args:
        ctx: Run context holding the card.
        image: One of the file names generate_keyframe_options returned.

    Returns:
        Review: PASS, or RETRY with the problems and a fix for the prompt.

    Exceptions:
        ModelRetry: If the image isn't one of this card's options.
    """
    card = ctx.deps
    if image not in card.options():
        raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
    # one verdict per image, so the agent can't re-ask until it gets PASS
    if image not in card.reviews:
        assert card.judge is not None, "Card.judge isn't set"
        result = await judge(card.judge, FIXTURES / image, usage=ctx.usage)
        card.reviews[image] = result.output
    return card.reviews[image]


def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
    """
    Make a 5-second clip from a keyframe that got PASS from review_image,
    and return the clip's name.

    Args:
        ctx: Run context holding the card.
        prompt: What moves in the clip.
        keyframe: A keyframe option that got PASS.

    Returns:
        str: The clip's file name.

    Exceptions:
        ModelRetry: If the keyframe can't become the video, with the reason.
    """
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    card.clips = [CLIP]
    return CLIP


INSTRUCTIONS = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()


def build_agent() -> Agent[Card, str]:
    """
    Create the media agent with the keyframe, review and video tools.

    Returns:
        Agent[Card, str]: The agent. Its output is its answer to the user.
    """
    return Agent(
        name="media_agent",
        model=agent_model(),
        deps_type=Card,
        tools=[generate_keyframe_options, review_image, generate_video],
        instructions=INSTRUCTIONS,
        capabilities=[Instrumentation(InstrumentationSettings(version=5))],
    )
