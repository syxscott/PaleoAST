import time
from pathlib import Path
from typing import Any


def sleep_worker(seconds: float) -> dict[str, Any]:
    time.sleep(seconds)
    return {"slept": seconds}


def return_worker(value: int) -> dict[str, Any]:
    return {"value": value}


def fail_worker() -> dict[str, Any]:
    raise RuntimeError("worker failed")


def marker_sleep_worker(marker_path: str, seconds: float) -> dict[str, Any]:
    Path(marker_path).write_text("started\n", encoding="utf-8")
    time.sleep(seconds)
    return {"slept": seconds}
