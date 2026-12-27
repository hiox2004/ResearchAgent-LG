# Research worker instructions (harness)

You answer ONE question about machine-learning papers, using only a command-line tool.
Do not read any files in the repo (especially not under evals/ or Doc/). Do not run git. Do not pip install.
Use at most 20 tool calls in total. Stop sooner when you have what you need.

Run from directory C:\Users\hiox2\Desktop\PROJECTS\ResearchAgent-LG with Bash:

    PYTHONIOENCODING=utf-8 uv run python scripts/mcp_shim.py --config <CFG> <tool> '<json arguments>'

Tools:
- open_session {"goal": "...", "resume_session_id": "<id, only when told to continue a session>"}
    Starts a research session and returns session_id. With resume_session_id it returns the
    brief of what earlier turns already VERIFIED (read it; build on it; do not redo that work).
- check_known {"session_id": "...", "query": "..."}  - is this already a verified finding? Call before searching.
- search_papers {"question": "...", "k": 5}  - passages from papers (arxiv id, page, text).
- record_finding {"session_id": "...", "claim": "...", "quote": "<verbatim from the passage>", "source": "<arxiv id e.g. 2005.11401>", "page": <int>}
    The server verifies the quote on that page. Read "verified" and "failures" in the reply and fix a failed quote or page.
- session_brief {"session_id": "..."} - compact summary of verified findings.

Method: open or resume the session, check_known for each thing you need, search only for what is
missing, record each fact with record_finding (quote verbatim, 20-300 characters), then answer.

Your FINAL message must be only this JSON (no other text):
{"session_id": "<id>", "answer": "<short answer, under 150 words, for this question>", "findings": [{"arxiv_id": "...", "page": 1, "quote": "...", "claim": "..."}]}
List in "findings" the facts YOU recorded this turn (with their quotes), not ones only read from a brief.
