import json
import subprocess
import time

from media_agent.core.settings import NAME_PREFIX

FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}


def nebius(*args: str) -> dict:
    """
    Run a nebius CLI command.

    Args:
        *args: Arguments after `nebius`.

    Returns:
        dict: The JSON output, or {"output": text} when the output isn't JSON.

    Exceptions:
        RuntimeError: If the command fails.
    """
    result = subprocess.run(["nebius", *args, "--format", "json"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:  # with --async, some commands print an operation ID, not JSON
        return {"output": result.stdout.strip()}


def _refused(name: str, action: str, error: RuntimeError) -> None:
    """
    Print why Nebius refused a request.

    Args:
        name: The Endpoint's name or the Job's ID.
        action: The refused request, for example delete.
        error: The error from the CLI.
    """
    if "conflict" in str(error).lower():  # Nebius runs one operation at a time on a resource
        print(f"{name}: another operation is still running on it, asking to {action} again later")
    else:
        print(f"{name}: {action} refused, asking again later: {error}")


def _agent_resources(kind: str) -> list[tuple[str, str, str]]:
    """
    List every agent-... Endpoint or Job in the project.

    Args:
        kind: "endpoint" or "job".

    Returns:
        list[tuple[str, str, str]]: The ID, name and state of each one.

    Exceptions:
        RuntimeError: If the CLI can't list them.
    """
    items = nebius("ai", kind, "list").get("items", [])
    return [
        (r["metadata"]["id"], r["metadata"]["name"], r.get("status", {}).get("state", "?"))
        for r in items
        if r["metadata"]["name"].startswith(NAME_PREFIX)
    ]


def agent_endpoints() -> list[tuple[str, str, str]]:
    """
    List every agent-... Endpoint, whichever run created it.

    Returns:
        list[tuple[str, str, str]]: The ID, name and state of each one.

    Exceptions:
        RuntimeError: If the CLI can't list them.
    """
    return _agent_resources("endpoint")


def delete_agent_endpoints(timeout_s: int = 600, every_s: int = 15) -> None:
    """
    Delete every agent-... Endpoint and wait until none is left. Never raises.

    Args:
        timeout_s: How long to wait before giving up.
        every_s: Seconds between checks.
    """
    deadline = time.monotonic() + timeout_s
    asked: set[str] = set()
    last = None
    while True:
        try:
            left = agent_endpoints()
        except RuntimeError as e:
            print(f"couldn't list the Endpoints, checking again: {e}")
            left = last
        if left == []:
            print("no agent-... Endpoint left")
            return
        for endpoint_id, name, state in left or []:
            if state == "DELETING" or endpoint_id in asked:
                continue
            try:
                nebius("ai", "endpoint", "delete", "--id", endpoint_id, "--async")
                asked.add(endpoint_id)
                print(f"deleting {name}")
            except RuntimeError as e:
                _refused(name, "delete", e)
        states = ", ".join(f"{name} {state}" for _, name, state in left or [])
        if time.monotonic() > deadline:
            print(f"still there after {timeout_s} s: {states}. Run this again in a few minutes")
            return
        if left != last:
            print(f"waiting: {states}")
        last = left
        time.sleep(every_s)


def unfinished_agent_jobs() -> list[str]:
    """
    List the agent-... Jobs that haven't ended, whichever run created them.

    Returns:
        list[str]: Their IDs.

    Exceptions:
        RuntimeError: If the CLI can't list them.
    """
    return [job_id for job_id, _, state in _agent_resources("job") if state not in FINAL]


def job_state(job_id: str) -> str:
    """
    Get a Job's state now.

    Args:
        job_id: The Job's ID.

    Returns:
        str: The state, or DELETED once Nebius no longer knows the Job.

    Exceptions:
        RuntimeError: If the CLI fails for any other reason.
    """
    try:
        return nebius("ai", "job", "get", "--id", job_id)["status"]["state"]
    except RuntimeError as e:
        if "NotFound" in str(e):
            return "DELETED"
        raise


def delete_unfinished_jobs(job_ids, timeout_s: int = 600, every_s: int = 15) -> list[str]:
    """
    Cancel and delete every Job that hasn't ended, and wait until they're gone. Never raises.
    Jobs that have ended are kept: they don't bill, and their logs stay available.

    Args:
        job_ids: IDs of the Jobs to check.
        timeout_s: How long to wait before giving up.
        every_s: Seconds between checks.

    Returns:
        list[str]: IDs of the Jobs it deleted.
    """
    left = {}
    for job_id in job_ids:
        try:
            state = job_state(job_id)
        except RuntimeError as e:
            print(f"{job_id}: couldn't get its state, deleting it anyway: {e}")
            state = "?"
        if state not in FINAL | {"DELETED"}:
            left[job_id] = state
    unfinished = list(left)
    if not unfinished:
        print("no unfinished Job")
        return []

    deadline = time.monotonic() + timeout_s
    asked: dict[str, str] = {}
    last = None
    while True:
        for job_id in list(left):
            try:
                left[job_id] = state = job_state(job_id)
            except RuntimeError as e:
                print(f"{job_id}: couldn't get its state, checking again: {e}")
                continue
            if state == "DELETED":
                del left[job_id]
                print(f"deleted {job_id}")
                continue
            # ended: delete it; not ended and not cancelling yet: cancel it first
            action = "delete" if state in FINAL else None if state == "CANCELLING" else "cancel"
            if action is None or asked.get(job_id) == action or state == "DELETING":
                continue
            try:
                nebius("ai", "job", action, "--id", job_id, "--async")
                asked[job_id] = action
            except RuntimeError as e:
                _refused(job_id, action, e)
        if not left:
            return unfinished
        states = ", ".join(f"{job_id} {state}" for job_id, state in left.items())
        if time.monotonic() > deadline:
            print(f"still there after {timeout_s} s: {states}. Run this again in a few minutes")
            return [job_id for job_id in unfinished if job_id not in left]
        if left != last:
            print(f"waiting: {states}")
        last = dict(left)
        time.sleep(every_s)
