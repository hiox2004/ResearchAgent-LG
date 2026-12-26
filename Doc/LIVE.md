# Live corpus: running the cycle by hand and on a schedule

The live corpus holds recent arXiv papers. It lives in `data/live/` and never touches the frozen
evaluation corpus (ADR 001). One **cycle** does two things in order:

1. **Feed**: asks arXiv for papers updated in the last N days in the chosen categories and adds
   the new ones to the live manifest (`data/live/corpus_manifest.json`).
2. **Index**: chunks and embeds the live papers into their own Qdrant collection (`live__...`).
   The index step is skipped when the feed found nothing new and the index already covers every
   paper in the manifest.

After an index step that changes the vectors, the cycle writes `data/live/index_stamp.txt`, for
example:

```
2026-12-27T07:00:12+00:00 chunks=812 papers=41
```

A running API or MCP server reads this file on each live search. When the text changes, it
rebuilds its live service on the next request, so **new papers show up without a restart**.
The frozen `/search` and `search_papers` are never rebuilt because of the live stamp.

## Run the cycle by hand

From the repository root:

```powershell
uv run python scripts/live_cycle.py
```

Options (all optional):

| Flag | Default | Meaning |
|------|---------|---------|
| `--categories` | `cs.CL cs.IR cs.LG` | arXiv categories to search |
| `--days` | `7` | look back this many days |
| `--max-results` | `25` | cap on papers fetched per run |
| `--dry-run` | off | list the papers that would be added; no downloads, no writes, no indexing |

Example: a wider look-back for a catch-up run:

```powershell
uv run python scripts/live_cycle.py --categories cs.CL cs.AI --days 14 --max-results 50
```

The script prints one summary line, for example
`feed: 3 added, 0 skipped, 0 failed | index: ...`, then any failed paper keys and the stamp.

Re-running is safe. A paper already in the manifest is never added twice, and a quiet run makes
no model or database calls.

The older steps still work on their own, for debugging: `scripts/update_live.py` (feed only) and
`scripts/index_live.py` (index only).

## Schedule it daily on Windows (Task Scheduler)

Create a task that runs the cycle every day at 07:00:

```powershell
schtasks /Create /TN "ResearchAgent Live Cycle" /TR "uv run --directory C:\Users\hiox2\Desktop\PROJECTS\ResearchAgent-LG python scripts/live_cycle.py" /SC DAILY /ST 07:00 /F
```

- `/F` replaces the task if it already exists.
- Scheduled tasks run with the PATH of the account, and `uv` must be on that PATH. If the task
  fails with "uv is not recognized", put the full path to `uv.exe` in `/TR` (find it with
  `where uv` in a terminal).
- A task only runs while the user is logged on, unless you change its "Run whether user is logged
  on or not" setting in Task Scheduler.

Useful follow-up commands:

```powershell
schtasks /Query /TN "ResearchAgent Live Cycle" /V /FO LIST   # status, last run, last result
schtasks /Run /TN "ResearchAgent Live Cycle"                 # run it now, to test
schtasks /Delete /TN "ResearchAgent Live Cycle" /F           # remove the task
```

To keep a log of each run, use a `cmd` wrapper in `/TR`:

```powershell
schtasks /Create /TN "ResearchAgent Live Cycle" /TR "cmd /c cd /d C:\Users\hiox2\Desktop\PROJECTS\ResearchAgent-LG && uv run python scripts/live_cycle.py >> data\live\cycle.log 2>&1" /SC DAILY /ST 07:00 /F
```

## One process at a time: the embedded Qdrant lock

By default the vector store is embedded: it is a folder, `data/qdrant`, and it allows **one
process at a time**. The index step opens it, and so does every running API or MCP server (when
it builds its live or frozen service).

So, while an API or MCP server is running on the same machine, the index step of a scheduled run
can fail with an error saying the storage folder is already in use. Two ways to deal with it:

1. **Stop the servers before the run** (simplest for a local setup). Start them again after.
2. **Run a Qdrant server** and point every process at it with the `QDRANT_URL` setting. Several
   processes can then share the index. The cycle, the API and the MCP server all honour it.

A failed index step is not lost. The feed step has already saved the new papers to the manifest,
but the stamp still covers the old count. The next run sees that the stamp does not cover every
paper, and it indexes them even if arXiv has nothing new that day.

## Where things are

| Path | What it is |
|------|------------|
| `data/live/corpus_manifest.json` | the live manifest (the only list of live papers) |
| `data/live/pdfs/`, `data/live/metadata/` | downloaded PDFs and paper metadata |
| `data/live/chunks/` | chunk files for the live papers |
| `data/live/index_stamp.txt` | time, chunk count and paper count of the last index change |
| `data/qdrant/` | embedded vector store (collections `live__...` for live papers) |

Code: `src/research_agent/live/cycle.py` (the cycle and the stamp),
`src/research_agent/live/feed.py` and `src/research_agent/live/index.py` (the two steps),
`src/research_agent/jobs/handlers.py` (the same cycle as a queued job, `live_cycle` kind),
`scripts/live_cycle.py` (the command line).
