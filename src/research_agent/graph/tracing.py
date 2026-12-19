"""Write one JSON line per graph step, so a run can be replayed and debugged afterwards.

What: `Tracer`, a tiny appender that writes {ts, request_id, node, ...fields} to a JSONL
file (one JSON object per line). Why: a LangGraph run is several steps (retrieve, grade,
rewrite, ...) and the loop's behaviour only makes sense when you can see each step's
numbers in order. A plain log line is hard to join; a JSON line with a shared request_id
can be filtered with one command. How it fits: graph/nodes.py calls `emit` once per node;
graph/build.py creates the Tracer and passes the same request_id through the whole run.

Design choices:
- JSONL (JSON Lines), not one big JSON array: each line is complete on its own, so a
  crashed run still leaves readable lines and the file can be appended to forever.
- path=None is a no-op: tests and evals can switch tracing off without `if` checks
  scattered through the nodes.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: Path | None) -> None:
        self._path = path
        if path is not None:
            # Concept: parents=True, exist_ok=True makes the folder if it is missing and
            # does nothing if it already exists, so the constructor is safe to call twice.
            path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, request_id: str, node: str, **fields: Any) -> None:
        """Append one trace line for `node` of the run `request_id`."""
        if self._path is None:
            return
        # Concept: the three fixed keys come first in the record so every line starts the
        # same way, which makes the file easy to scan by eye.
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "node": node,
        }
        # Concept: fail loudly on a key clash. Letting a field silently overwrite "ts" or
        # "request_id" would make the trace lie about when or for which run a step ran.
        clashes = record.keys() & fields.keys()
        if clashes:
            raise ValueError(f"trace fields clash with reserved keys: {sorted(clashes)}")
        record.update(fields)
        # Concept: default=str turns values JSON cannot store (such as a Path) into text
        # instead of crashing the run in the middle of a trace write.
        line = json.dumps(record, ensure_ascii=False, default=str)
        # Concept: mode "a" appends. Opening and closing the file on each call is slower
        # than keeping it open, but it means no handle is left open if the run crashes.
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
