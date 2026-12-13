import subprocess

from media_agent.core.settings import s3_endpoint


def s3(*args: str) -> None:
    """
    Run an `aws s3` command against Nebius Object Storage.

    Args:
        *args: Arguments after `aws s3`.

    Exceptions:
        RuntimeError: If the command fails, with the AWS CLI's error message.
    """
    result = subprocess.run(
        ["aws", "s3", *args, "--endpoint-url", s3_endpoint()],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"aws s3 {' '.join(args)} failed: {result.stderr.strip()}")
