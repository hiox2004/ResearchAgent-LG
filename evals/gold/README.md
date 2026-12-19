# Gold sets (the answer keys every retrieval score is measured against)

| file | version | questions | status |
|---|---|---|---|
| `gold_v1.json` | gold-v1 | 33 | Frozen; kept so old runs stay reproducible. Known flaws are listed in `AUDIT_v2.md`. |
| `gold_v2.json` | gold-v2 | 90 (dev 58, test 32) | Current. Drafted and audited by agents, blind cross-checked, mechanically verified. **Not human-reviewed.** |

Inputs: gold-v1 is built from `draft_*.jsonl` and `review_g.jsonl` in this folder; gold-v2 from `v2/draft_v2.jsonl` and `v2/review_v2.jsonl`. Rebuild gold-v2 with:

```
uv run python scripts/build_gold.py --version gold-v2 --subdir v2 --assign-splits --min-questions 70 --review-status "<honest status>"
```

The command is deterministic: the same inputs and the same `--split-seed` give the same file.

## Reading an answer key

- Each question lists `expected` passages as (paper, page, quote). Every quote is verified to appear on its PDF page, and is checked to land in a chunk on that page.
- **Passages with no `group`** are all required. A cross-paper comparison needs every paper.
- **Passages that share a `group`** are alternatives: the same fact is stated in two or more places, and finding any one of them counts. Without this, a retriever that found the abstract's statement instead of the results section's would be scored as wrong.
- `names_source` says whether the question names its paper or method. Named questions are easier for keyword search, so compare scores on the two kinds before trusting an average.

## The dev/test rule (read before running experiments)

1. **Tune on dev.** Any choice made by looking at scores goes through `--split dev` only. That covers picking a model, a threshold, a prompt, k, fusion weights, or whether a change "helped".
2. **Report final claims on test.** Score the test split once a configuration is frozen, and quote that number in RESULTS.md / README.
3. **Never tune on test.** If a test number leads to a change, the test split has become dev data. Say so, and write fresh test questions (a new gold version) before making new claims.
4. `--split all` (the default) is fine for sanity checks (oracle 1.0, empty 0.0) and for comparing against older all-question runs. It is not a held-out number.

The split was assigned by `gold_build.assign_splits` (seed `20261220`). It is a greedy stratified assignment that keeps question type, source paper, cross-paper questions and paper-naming questions each close to a 2:1 dev:test ratio. Run manifests record `gold_split` and a version such as `gold-v2:test`.

**Caveat:** with 32 test questions, a 95% interval on recall is about ±0.12. Use paired comparisons on the same questions, as in RESULTS.md, rather than eyeballing two means.
