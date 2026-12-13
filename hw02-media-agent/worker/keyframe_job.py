import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")  # the worker's own code: common.py, models.py


def now() -> str:
    """
    Get the current time.

    Returns:
        str: The current UTC time in ISO 8601.
    """
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def log(message: str) -> None:
    """
    Print a timestamped line to the Job's logs.

    Args:
        message: The message.
    """
    print(f"{now()} {message}", flush=True)


def make_images(
    prompts: list[str], out: Path, width: int, height: int
) -> tuple[float, list[float]]:
    """
    Load Sana once, then make one image per prompt.

    Args:
        prompts: One prompt per image.
        out: Folder to write the images to.
        width: Image width, in pixels.
        height: Image height, in pixels.

    Returns:
        tuple[float, list[float]]: The model load time, and each image's generation time,
            in seconds.
    """
    import torch
    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(width=width, height=height)  # Sana needs multiples of 32

    start = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - start
    log(f"image model loaded in {load_s:.1f} s")

    gen_s = []
    for i, prompt in enumerate(prompts):
        start = time.monotonic()
        # a different seed per image, so two similar prompts still give two different options
        generator = torch.Generator(device="cuda").manual_seed(spec.seed + i)
        image = pipe(prompt=prompt, **spec.params, generator=generator).images[0]
        gen_s.append(time.monotonic() - start)
        image.save(out / f"image-{i}.png")
        log(f"image-{i}.png in {gen_s[-1]:.1f} s")
    return load_s, gen_s


def main(request_path: str) -> None:
    """
    Make the images a request asks for and write them with metrics.json.

    Args:
        request_path: Path of the request JSON file.

    Exceptions:
        ValueError: If the request's kind isn't "images".
    """
    request = json.loads(Path(request_path).read_text())
    if request["kind"] != "images":
        raise ValueError(f"unknown kind: {request['kind']}")
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    log(f"images: {str(request['prompts'])[:80]}")
    load_s, gen_s = make_images(request["prompts"], out, request["width"], request["height"])
    log(f"generated in {sum(gen_s):.1f} s")

    metrics = {
        "kind": request["kind"],
        "started_at": started_at,
        "finished_at": now(),
        "load_s": round(load_s, 1),
        "latency_s": [round(s, 1) for s in gen_s],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"finished: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
