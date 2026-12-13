import base64
import html
import mimetypes
from datetime import datetime
from pathlib import Path

from media_agent.core.settings import OUT


def save_gallery(name: str, items: list[tuple[str | Path, str]], width: int = 240) -> Path | None:
    """
    Save images with their captions side by side to one HTML page in out/galleries/.

    Args:
        name: Start of the page's file name.
        items: (image path, caption) pairs.
        width: Width of each image, in pixels.

    Returns:
        Path | None: The page, or None when there are no items.
    """
    if not items:
        return None
    cells = []
    for path, caption in items:
        path = Path(path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode()
        cells.append(
            f'<figure style="margin:4px;width:{width}px">'
            f'<img src="data:{mime};base64,{data}" style="width:100%">'
            f'<figcaption style="font-size:12px;white-space:pre-line">{html.escape(caption)}'
            "</figcaption></figure>"
        )
    page = OUT / "galleries" / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        f"<!doctype html><title>{html.escape(name)}</title>"
        f'<div style="display:flex;flex-wrap:wrap">{"".join(cells)}</div>\n'
    )
    print(f"Gallery: {page}")
    return page
