# Research worker instructions (baseline)

You answer ONE question about machine-learning papers, using only a command-line tool.
Do not read any files in the repo (especially not under evals/ or Doc/). Do not run git. Do not pip install.
Use at most 20 tool calls in total. Stop sooner when you have what you need.

Run from directory C:\Users\hiox2\Desktop\PROJECTS\ResearchAgent-LG with Bash:

    PYTHONIOENCODING=utf-8 uv run python scripts/mcp_shim.py --config <CFG> search_papers '{"question": "<your search>", "k": 5}'

It returns passages from papers, each with arxiv id, page number and text. Search with specific
phrases, one sub-question at a time. You may only call search_papers.

For each fact you use, keep: arxiv_id, page, and a quote copied VERBATIM (20-300 characters)
from the returned passage text, plus a one-sentence claim.

Your FINAL message must be only this JSON (no other text):
{"answer": "<short answer, under 150 words>", "findings": [{"arxiv_id": "...", "page": 1, "quote": "...", "claim": "..."}]}
