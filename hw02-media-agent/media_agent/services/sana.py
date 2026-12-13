import base64
import io
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image

from media_agent.core.settings import KEYFRAME_SIZE, OUT, SANA_MODEL


class SanaImageClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        model: str = SANA_MODEL,
        size: tuple[int, int] = KEYFRAME_SIZE,
        seed: int = 7,
        steps: int = 20,
    ):
        """
        Create a client for one Sana Endpoint.

        Args:
            base_url: The Endpoint's URL.
            token: The Endpoint's auth token, if it has one.
            model: The model name to request.
            size: Width and height of each image, in pixels.
            seed: Generation seed.
            steps: Number of inference steps.
        """
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.model = model
        self.size = f"{size[0]}x{size[1]}"
        self.seed = seed
        self.steps = steps

    def generate(self, prompt: str) -> Image.Image:
        """
        Generate one image.

        Args:
            prompt: The image prompt.

        Returns:
            Image.Image: The image.

        Exceptions:
            requests.HTTPError: If the Endpoint answers with an error status.
        """
        response = requests.post(
            f"{self.base_url}/v1/images/generations",
            headers={"Authorization": f"Bearer {self.token}"} if self.token else {},
            json={
                "model": self.model,
                "prompt": prompt,
                "size": self.size,
                "seed": self.seed,
                "response_format": "b64_json",
                "num_inference_steps": self.steps,
            },
            timeout=600,
        )
        response.raise_for_status()
        png = base64.b64decode(response.json()["data"][0]["b64_json"])
        return Image.open(io.BytesIO(png))

    def generate_to_file(self, prompt: str, out_dir: Path = OUT / "endpoint") -> str:
        """
        Generate one image and save it as a PNG.

        Args:
            prompt: The image prompt.
            out_dir: Folder to save it in.

        Returns:
            str: Path of the saved image.

        Exceptions:
            requests.HTTPError: If the Endpoint answers with an error status.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"sana-{datetime.now():%Y%m%d-%H%M%S-%f}.png"
        self.generate(prompt).save(path)
        return str(path)
