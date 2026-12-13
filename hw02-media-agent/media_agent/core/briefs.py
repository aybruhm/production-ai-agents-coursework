IDEAS = {
    "leo": (
        "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
        "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
        "behind it, in a whimsical children's-book style. "
        "No people, no faces, no text, no logos."
    ),
    "emma": (
        "Emma's Christmas card. Emma, 7, wished for a telescope. Show the telescope, glowing "
        "softly, on snow under a starry night sky, with a small decorated Christmas tree, wrapped "
        "presents and twinkling lights, in a whimsical children's-book style. "
        "No people, no faces, no text, no logos."
    ),
}

FULL_MUST_NOT_SHOW = "people or faces, readable text or letters, logos or brand names"
SHORT_MUST_NOT_SHOW = "people or faces"


def emma_brief(must_not_show: str = FULL_MUST_NOT_SHOW) -> str:
    """
    Build Emma's card brief as items the judge can check in one image.

    Args:
        must_not_show: The "Must not show" line.

    Returns:
        str: The brief.
    """
    return f"""
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: {must_not_show}
""".strip()
