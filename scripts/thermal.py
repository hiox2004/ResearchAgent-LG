"""Keep a laptop GPU from overheating during long local runs.

What: `make_cooler(max_temp_c)` returns a function that blocks until the GPU is cooler than
the limit (it asks `nvidia-smi` for the temperature and sleeps in short steps). Why: a 3B
model grading chunks keeps a laptop GPU near 100% for an hour; throttling and heat soak slow
the run and are hard on the hardware. Waiting only changes wall-clock time, never an answer,
so results are identical. How it fits: scripts/run_eval.py passes the function to the loop
retriever as a before-question hook. It lives in scripts/ (not the package) on purpose: it
shells out to nvidia-smi, and the package forbids subprocess outside one reviewed spot.
"""

import subprocess
import sys
import time
from collections.abc import Callable


def gpu_temp_c() -> int | None:
    """Current GPU temperature in Celsius, or None if nvidia-smi is not available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def make_cooler(
    max_temp_c: int,
    resume_margin_c: int = 8,
    poll_seconds: float = 15.0,
    max_wait_seconds: float = 900.0,
) -> Callable[[], None]:
    """Return a function that waits until the GPU is below max_temp_c.

    Concept: hysteresis. Once the limit is hit we wait until the temperature falls
    `resume_margin_c` BELOW it, not just under it. Otherwise the run would stop and start
    every few seconds right at the threshold. `max_wait_seconds` is a safety valve so a
    broken sensor can never hang a run forever.
    """

    def wait_until_cool() -> None:
        temp = gpu_temp_c()
        if temp is None or temp < max_temp_c:
            return
        target = max_temp_c - resume_margin_c
        waited = 0.0
        print(f"[thermal] GPU {temp} C >= {max_temp_c} C: cooling to {target} C", file=sys.stderr)
        while waited < max_wait_seconds:
            time.sleep(poll_seconds)
            waited += poll_seconds
            temp = gpu_temp_c()
            if temp is None or temp <= target:
                break
        print(f"[thermal] resuming at {temp} C after {waited:.0f}s", file=sys.stderr)

    return wait_until_cool
