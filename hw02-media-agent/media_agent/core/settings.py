import os
from pathlib import Path

import dotenv

HW_DIR = Path(__file__).resolve().parents[2]
FIXTURES = HW_DIR / "fixtures"
OUT = HW_DIR / "out"
WORKER_SCRIPT = HW_DIR / "worker" / "keyframe_job.py"

dotenv.load_dotenv(HW_DIR / ".env", override=True)

TOKEN_FACTORY_URL = "https://api.tokenfactory.nebius.com/v1/"
MODEL_NAME = "zai-org/GLM-5.3-Flash"
FALLBACK_NAMES = ("MiniMaxAI/MiniMax-M3.1-Flash", "nvidia/Nemotron-3.5-Super-VL")

SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
SANA_SERVE_IMAGE = "cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
KEYFRAME_SIZE = (832, 480)
MAX_OPTIONS = 4
H100_SPOT_USD_PER_HOUR = 2.07

# every Endpoint and Job the agent creates; cleanup finds leftovers by it
NAME_PREFIX = "agent-"


def require_env(name: str) -> str:
    """
    Read a required setting from the environment.

    Args:
        name: The setting's name in .env.

    Returns:
        str: Its value.

    Exceptions:
        SystemExit: If it's missing or still the "..." placeholder.
    """
    value = os.environ.get(name, "").strip()
    if not value or value == "...":
        raise SystemExit(f"Set {name} in {HW_DIR / '.env'} (see .env.example)")
    return value


def s3_endpoint() -> str:
    """
    Get the Object Storage endpoint.

    Returns:
        str: S3_ENDPOINT_URL, or the eu-north1 endpoint when it isn't set.
    """
    return os.environ.get("S3_ENDPOINT_URL") or "https://storage.eu-north1.nebius.cloud"
