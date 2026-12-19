# Human spot-check: the 15 gold-v2 questions we are least sure about

**Why this exists:** gold-v2 was drafted and audited by agents and cross-checked by blind agent reviewers, but no human has read it. These are the questions where an agent's judgement is most likely to be wrong. They are listed so a person can confirm or fix them in about 10 minutes. Open a page with `uv run python scripts/show_pages.py <arxiv_id> --pages <n> --order blocks`.

For each one, mark **ok**, **fix** (and how), or **drop**. Record the outcome in `AUDIT_v2.md`. If anything is changed, rebuild with `scripts/build_gold.py` and bump the version (gold-v2.1). Never edit gold_v2.json in place.

## 1. n060 (numeric, split: test)

**Q:** What state-of-the-art pass@1 numbers did MetaGPT report on its two code generation benchmarks?

- `2308.00352` p2: "we use publicly available HumanEval (Chen et al., 2021a) and MBPP (Austin et al., 2021) for evaluations. Notably, in code generation benchmarks, MetaGPT achieves a new state-of-the-art (SoTA) with 85.9% and 87.7% in Pass@1."

**Doubt:** The passage lists HumanEval then MBPP and then gives "85.9% and 87.7%" without saying "respectively". Check Table 1 (p7) to confirm 85.9 is HumanEval.

## 2. qd01 (single-fact, split: dev)

**Q:** In the 2020 retrieval-augmented models that pair a DPR retriever with a seq2seq generator, which pre-trained model is used as the generator and how many parameters does it have?

- `2005.11401` p3: "We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters."

**Doubt:** The paper says 400M on p3 but 406M in an appendix table. The question asks for "how many parameters": is 400M an acceptable key?

## 3. n009 (single-fact, split: test)

**Q:** In the corrective retrieval method's inference algorithm, what knowledge is passed to the generator when the evaluator's confidence is ambiguous?

- `2401.15884` p5: "else if Confidence == [AMBIGUOUS] then 10 Internal_Knowledge = Knowledge_Refine(x, D) 11 External_Knowledge = Web_Search(W Rewrites x for searching) 12 k = Internal_Knowledge + External_Knowledge"

**Doubt:** The answer is an algorithm box (lines 9-12 of Algorithm 1, p5), not prose. Is a pseudo-code quote fair evidence, and does it read as "ambiguous -> internal + web knowledge"?

## 4. n043 (numeric, split: dev)

**Q:** When used to re-rank, how much faster than BERT-based rankers is the BERT ranker that encodes query and document separately and matches tokens with MaxSim?

- `2004.12832` p2 [alternative group a]: "it delivers over 170× speedup (and requires 14,000× fewer FLOPs) relative to existing BERT-based models"
- `2004.12832` p7 [alternative group a]: "by over 170× in latency and 13,900× in FLOPs"

**Doubt:** The paper gives two FLOPs figures (14,000x on p2, 13,900x on p7). Both are accepted as alternatives. Check that 170x refers to re-ranking latency in both places.

## 5. n012 (comparison, split: test)

**Q:** Two retrieval-augmented models keep the document side of their retriever frozen: the 2020 BART-based generator and DeepMind's trillion-token chunk retriever. What reason does each give?

- `2005.11401` p4: "Updating the document encoder BERTd during training is costly as it requires the document index to be periodically updated as REALM does during pre-training [20]."
- `2112.04426` p2: "We use a frozen model to avoid having to periodically re-compute embeddings over the entire database during training."

**Doubt:** Cross-paper. The RAG quote states the *cost* of updating the document encoder (index refresh). The reason for freezing is implied, not stated outright. Is that enough?

## 6. n067 (comparison, split: test)

**Q:** Which earlier finding about long contexts does the Ragas paper cite to motivate penalizing long retrieved contexts, and where is that finding stated originally?

- `2309.15217` p3: "when context passages are too long, LLMs are often less effective in exploiting that context, especially for information that is provided in the middle of the context passage (Liu et al., 2023)."
- `2307.03172` p1: "performance degrades significantly when models must access and use information located in the middle of its input context."

**Doubt:** Cross-paper. The Ragas passage cites "(Liu et al., 2023)", and The Ragas reference list (p6) does list Liu et al. 2023, "Lost in the middle", so the link was checked by agents. Still open: does the question's wording ("motivate penalizing long retrieved contexts") match what Ragas actually says?

## 7. n065 (comparison, split: dev)

**Q:** Self-RAG and CRAG both judge whether retrieved passages are relevant. Where does that judgment come from in each at inference time?

- `2310.11511` p3: "SELF-RAG processes passages in parallel and filters out irrelevant ones through self-reflection, without relying on external models at inference."
- `2401.15884` p4: "A retrieval evaluator is constructed to evaluate the relevance of the retrieved documents to the input"

**Doubt:** Cross-paper. The CRAG fragment says a retrieval evaluator is constructed, but not that it is a separate fine-tuned T5-large model (that sentence is broken by two-column extraction). Is the contrast with Self-RAG still answerable?

## 8. n028 (limitation, split: dev)

**Q:** What limits how much an LLM agent can keep in short-term memory?

- `2308.11432` p6: "In practice, implementing short-term memory is straightforward and can enhance an agent’s ability to perceive recent or contextually sensitive behaviors and observations. However, the limited context window of LLMs restricts incorporating comprehensive"

**Doubt:** The quote is cut at "restricts incorporating comprehensive" (the sentence continues "memories into short-term memory"). Check that the meaning is not distorted.

## 9. n034 (numeric, split: dev)

**Q:** How many Wikipedia pages was the WikiEval dataset built from?

- `2309.15217` p4: "we first selected 50 Wikipedia pages covering events that have happened since the start of"

**Doubt:** The quote stops before the year ("since the start of 2022", where the PDF fuses the footnote digit into "20225"). The question was narrowed to the page count only.

## 10. n029 (limitation, split: test)

**Q:** At roughly what model size does adding step-by-step reasoning to few-shot exemplars start to help, and what goes wrong with smaller models?

- `2201.11903` p4: "chain-of-thought prompting does not positively impact performance for small models, and only yields performance gains when used with models of ∼100B parameters. We qualitatively found that models of smaller scale produced fluent but illogical chains of thought, leading to lower performance than standard prompting."

**Doubt:** "~100B parameters" is approximate, and the paper elsewhere gives per-model scales. Is the question's "roughly what model size" fair?

## 11. n019 (comparison, split: dev)

**Q:** Compared with pure chain-of-thought, what does an agent that interleaves reasoning, actions and observations gain and lose, according to its HotpotQA error analysis?

- `2210.03629` p6: "while interleaving reasoning, action and observation steps improves ReAct’s groundedness and trustworthiness, such a structural constraint also reduces its flexibility in formulating reasoning steps, leading to more reasoning error rate than CoT."

**Doubt:** n019 and n020 both come from the same ReAct p6 error-analysis paragraph. Are they distinct enough, or is one a near-duplicate?

## 12. qe12 (limitation, split: dev)

**Q:** What limitation does the Reflexion paper acknowledge about its core optimization approach?

- `2303.11366` p9: "At its core, Reflexion is an optimization technique that uses natural language to do policy optimization. Policy optimization is a powerful approach to improve action choice through experience, but it may still succumb to non-optimal local minima solutions."

**Doubt:** Reflexion restates this limitation on p14 (appendix), but appendix pages are not chunked, so p14 is not an alternative. If the chunker is fixed, add p14 as an alternative.

## 13. qf04 (definition, split: dev)

**Q:** What does 'late interaction' mean when scoring a query against a passage with BERT encoders?

- `2004.12832` p2 [alternative group a]: "Under late interaction, q and d are separately encoded into two sets of contextual embeddings, and relevance is evaluated using cheap and pruning-friendly computations between both sets"
- `2112.01488` p1 [alternative group a]: "late interaction models produce multi-vector representations at the granularity of each token and decompose relevance modeling into scalable token-level computations."

**Doubt:** Cross-paper any-of group: the ColBERT p2 definition or the ColBERTv2 p1 sentence. One reviewer called the ColBERTv2 one "looser". Should it count as a full answer?

## 14. n041 (limitation, split: test)

**Q:** Why might a zero-shot retrieval benchmark assembled from 18 existing datasets unfairly favour BM25-style lexical retrievers?

- `2104.08663` p2 [alternative group a]: "there can be a strong lexical bias present in datasets included within the benchmark, likely as lexical models are pre-dominantly used during the annotation or creation of datasets."
- `2104.08663` p8 [alternative group a]: "Many BEIR datasets are found to be subject to a lexical bias, i.e. a lexical based retrieval system like TF-IDF or BM25 has been used to retrieve the candidates for annotation."

**Doubt:** BEIR says lexical bias is "likely" (hedged). The question asks "why might" a benchmark favour BM25. Check that the framing does not overstate the claim.

## 15. qe08 (single-fact, split: test)

**Q:** When a reasoning-and-acting agent queries its simple Wikipedia API with a search action, what does it get back if the entity has a page?

- `2210.03629` p4: "which returns the ﬁrst 5 sentences from the corresponding entity wiki page if it exists"

**Doubt:** The question no longer names ReAct, but "a reasoning-and-acting agent" paraphrases the title closely. Is it really anonymous? (It is marked names_source=false.)

| # | id | ok / fix / drop | note |
|---|---|---|---|
| 1 | n060 | | |
| 2 | qd01 | | |
| 3 | n009 | | |
| 4 | n043 | | |
| 5 | n012 | | |
| 6 | n067 | | |
| 7 | n065 | | |
| 8 | n028 | | |
| 9 | n034 | | |
| 10 | n029 | | |
| 11 | n019 | | |
| 12 | qe12 | | |
| 13 | qf04 | | |
| 14 | n041 | | |
| 15 | qe08 | | |
