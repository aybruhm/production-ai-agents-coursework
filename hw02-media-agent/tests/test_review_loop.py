import pytest
from pydantic import ValidationError

from media_agent.agent.review_loop import CLIP, KEYFRAME_BATCHES, Card, gate
from media_agent.core.models import Review
from media_agent.core.settings import FIXTURES

FIRST, SECOND = KEYFRAME_BATCHES


@pytest.fixture
def card() -> Card:
    card = Card()
    card.batches[("first prompts",)] = FIRST
    card.reviews["2b_gift_under_stars.webp"] = Review(
        verdict="RETRY", problems=["Emma is in the frame"], fix="no people, only the telescope"
    )
    card.reviews["02-first-image.png"] = Review(verdict="PASS", problems=[], fix="")
    return card


def test_replay_fixtures_exist():
    for name in [*FIRST, *SECOND, CLIP]:
        assert (FIXTURES / name).is_file(), name


def test_unreviewed_keyframe_is_refused(card):
    assert "hasn't been reviewed" in gate(card, "h100_k01_illustration.png")


def test_retry_is_refused_with_the_fix(card):
    refusal = gate(card, "2b_gift_under_stars.webp")
    assert "got RETRY" in refusal and "no people, only the telescope" in refusal


def test_pass_from_another_card_is_refused(card):
    assert "isn't one of this card's" in gate(card, "02-first-image.png")


def test_pass_from_this_card_goes_through(card):
    card.batches[("second prompts",)] = SECOND
    assert gate(card, "02-first-image.png") is None


def test_second_video_is_refused(card):
    card.batches[("second prompts",)] = SECOND
    card.clips = [CLIP]
    assert "already has its video" in gate(card, "02-first-image.png")


def test_retry_without_a_fix_is_not_a_valid_review():
    with pytest.raises(ValidationError):
        Review(verdict="RETRY", problems=[], fix="")
