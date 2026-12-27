# What the workers were told (experiment-v1)

`baseline.md` and `harness.md` are the exact instruction files each Haiku worker was told to read.
The per-turn task prompt was one short paragraph: the config path, the question (from
`../../threads.json`), and, for turn 2 and later, either the earlier turns' answers pasted as
text (baseline) or "call open_session with resume_session_id <id>" (harness).

Not kept: the worker transcripts and the server's ledger (the ledger was deleted after the run).
In `../results/` the findings (arxiv id, page, quote) are the workers' own; the `answer` and `claim`
fields were shortened to placeholders by the experiment runner, so only the findings are
auditable, not what a worker wrote in prose.
