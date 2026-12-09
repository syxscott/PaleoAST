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


def final_result_then_sleep_worker(result: dict[str, Any], seconds: float, output: Any) -> None:
    output.put(result)
    time.sleep(seconds)


def snapshot_marker_sleep_worker(marker_path: str, seconds: float, output: Any) -> None:
    Path(marker_path).write_text("started\n", encoding="utf-8")
    time.sleep(seconds)
    output.put({"status": "succeeded", "result": {"slept": seconds}})
