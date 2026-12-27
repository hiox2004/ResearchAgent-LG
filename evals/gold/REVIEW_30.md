# Gold-v2 human review: 30 questions

Read this first. Allow about 3 hours (about 6 minutes per question).

For each question:
1. Read the question and the expected passage(s).
2. Open the page with the command under the question. It prints the paper's page as text.
   Check that the quote is really on that page and really answers the question.
3. Tick the four checks: change `[ ]` to `[x]` when the statement is true.
4. Tick exactly one verdict box:
   - ok: the question and passage are right as they stand.
   - fix: the question or passage needs a change. Say what in Notes.
   - drop: the question cannot be answered from one paper, or the answer is wrong.
   A question with no verdict, or with two verdicts ticked, counts as not reviewed.
5. Write anything useful in Notes.

Nothing in gold_v2.json is edited in place. Record the outcomes here. When the review is
done, run `uv run python scripts/score_review.py` to count the results. Fixes are made by
building a new gold version (see HUMAN_SPOT_CHECK.md and scripts/build_gold.py).

## 1. n060 (numeric, split: test)

**Question:** What state-of-the-art pass@1 numbers did MetaGPT report on its two code generation benchmarks?

**Passage 1:** `2308.00352` page 2

> we use publicly available HumanEval (Chen et al., 2021a) and MBPP (Austin et al., 2021) for evaluations. Notably, in code generation benchmarks, MetaGPT achieves a new state-of-the-art (SoTA) with 85.9% and 87.7% in Pass@1.

Open: `uv run python scripts/show_pages.py 2308.00352 --pages 2 --order blocks`

**Doubt:** The passage lists HumanEval then MBPP and then gives "85.9% and 87.7%" without saying "respectively". Check Table 1 (p7) to confirm 85.9 is HumanEval.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 2. qd01 (single-fact, split: dev)

**Question:** In the 2020 retrieval-augmented models that pair a DPR retriever with a seq2seq generator, which pre-trained model is used as the generator and how many parameters does it have?

**Passage 1:** `2005.11401` page 3

> We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters.

Open: `uv run python scripts/show_pages.py 2005.11401 --pages 3 --order blocks`

**Doubt:** The paper says 400M on p3 but 406M in an appendix table. The question asks for "how many parameters": is 400M an acceptable key?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 3. n009 (single-fact, split: test)

**Question:** In the corrective retrieval method's inference algorithm, what knowledge is passed to the generator when the evaluator's confidence is ambiguous?

**Passage 1:** `2401.15884` page 5

> else if Confidence == [AMBIGUOUS] then 10 Internal_Knowledge = Knowledge_Refine(x, D) 11 External_Knowledge = Web_Search(W Rewrites x for searching) 12 k = Internal_Knowledge + External_Knowledge

Open: `uv run python scripts/show_pages.py 2401.15884 --pages 5 --order blocks`

**Doubt:** The answer is an algorithm box (lines 9-12 of Algorithm 1, p5), not prose. Is a pseudo-code quote fair evidence, and does it read as "ambiguous -> internal + web knowledge"?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 4. n043 (numeric, split: dev)

**Question:** When used to re-rank, how much faster than BERT-based rankers is the BERT ranker that encodes query and document separately and matches tokens with MaxSim?

**Passage 1:** `2004.12832` page 2, group a

> it delivers over 170× speedup (and requires 14,000× fewer FLOPs) relative to existing BERT-based models

Open: `uv run python scripts/show_pages.py 2004.12832 --pages 2 --order blocks`

**Passage 2:** `2004.12832` page 7, group a

> by over 170× in latency and 13,900× in FLOPs

Open: `uv run python scripts/show_pages.py 2004.12832 --pages 7 --order blocks`

**Doubt:** The paper gives two FLOPs figures (14,000x on p2, 13,900x on p7). Both are accepted as alternatives. Check that 170x refers to re-ranking latency in both places.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 5. n012 (comparison, split: test)

**Question:** Two retrieval-augmented models keep the document side of their retriever frozen: the 2020 BART-based generator and DeepMind's trillion-token chunk retriever. What reason does each give?

**Passage 1:** `2005.11401` page 4

> Updating the document encoder BERTd during training is costly as it requires the document index to be periodically updated as REALM does during pre-training [20].

Open: `uv run python scripts/show_pages.py 2005.11401 --pages 4 --order blocks`

**Passage 2:** `2112.04426` page 2

> We use a frozen model to avoid having to periodically re-compute embeddings over the entire database during training.

Open: `uv run python scripts/show_pages.py 2112.04426 --pages 2 --order blocks`

**Doubt:** Cross-paper. The RAG quote states the *cost* of updating the document encoder (index refresh). The reason for freezing is implied, not stated outright. Is that enough?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 6. n067 (comparison, split: test)

**Question:** Which earlier finding about long contexts does the Ragas paper cite to motivate penalizing long retrieved contexts, and where is that finding stated originally?

**Passage 1:** `2309.15217` page 3

> when context passages are too long, LLMs are often less effective in exploiting that context, especially for information that is provided in the middle of the context passage (Liu et al., 2023).

Open: `uv run python scripts/show_pages.py 2309.15217 --pages 3 --order blocks`

**Passage 2:** `2307.03172` page 1

> performance degrades significantly when models must access and use information located in the middle of its input context.

Open: `uv run python scripts/show_pages.py 2307.03172 --pages 1 --order blocks`

**Doubt:** Cross-paper. The Ragas passage cites "(Liu et al., 2023)", and The Ragas reference list (p6) does list Liu et al. 2023, "Lost in the middle", so the link was checked by agents. Still open: does the question's wording ("motivate penalizing long retrieved contexts") match what Ragas actually says?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 7. n065 (comparison, split: dev)

**Question:** Self-RAG and CRAG both judge whether retrieved passages are relevant. Where does that judgment come from in each at inference time?

**Passage 1:** `2310.11511` page 3

> SELF-RAG processes passages in parallel and filters out irrelevant ones through self-reflection, without relying on external models at inference.

Open: `uv run python scripts/show_pages.py 2310.11511 --pages 3 --order blocks`

**Passage 2:** `2401.15884` page 4

> A retrieval evaluator is constructed to evaluate the relevance of the retrieved documents to the input

Open: `uv run python scripts/show_pages.py 2401.15884 --pages 4 --order blocks`

**Doubt:** Cross-paper. The CRAG fragment says a retrieval evaluator is constructed, but not that it is a separate fine-tuned T5-large model (that sentence is broken by two-column extraction). Is the contrast with Self-RAG still answerable?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 8. n028 (limitation, split: dev)

**Question:** What limits how much an LLM agent can keep in short-term memory?

**Passage 1:** `2308.11432` page 6

> In practice, implementing short-term memory is straightforward and can enhance an agent’s ability to perceive recent or contextually sensitive behaviors and observations. However, the limited context window of LLMs restricts incorporating comprehensive

Open: `uv run python scripts/show_pages.py 2308.11432 --pages 6 --order blocks`

**Doubt:** The quote is cut at "restricts incorporating comprehensive" (the sentence continues "memories into short-term memory"). Check that the meaning is not distorted.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 9. n034 (numeric, split: dev)

**Question:** How many Wikipedia pages was the WikiEval dataset built from?

**Passage 1:** `2309.15217` page 4

> we first selected 50 Wikipedia pages covering events that have happened since the start of

Open: `uv run python scripts/show_pages.py 2309.15217 --pages 4 --order blocks`

**Doubt:** The quote stops before the year ("since the start of 2022", where the PDF fuses the footnote digit into "20225"). The question was narrowed to the page count only.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 10. n029 (limitation, split: test)

**Question:** At roughly what model size does adding step-by-step reasoning to few-shot exemplars start to help, and what goes wrong with smaller models?

**Passage 1:** `2201.11903` page 4

> chain-of-thought prompting does not positively impact performance for small models, and only yields performance gains when used with models of ∼100B parameters. We qualitatively found that models of smaller scale produced fluent but illogical chains of thought, leading to lower performance than standard prompting.

Open: `uv run python scripts/show_pages.py 2201.11903 --pages 4 --order blocks`

**Doubt:** "~100B parameters" is approximate, and the paper elsewhere gives per-model scales. Is the question's "roughly what model size" fair?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 11. n019 (comparison, split: dev)

**Question:** Compared with pure chain-of-thought, what does an agent that interleaves reasoning, actions and observations gain and lose, according to its HotpotQA error analysis?

**Passage 1:** `2210.03629` page 6

> while interleaving reasoning, action and observation steps improves ReAct’s groundedness and trustworthiness, such a structural constraint also reduces its flexibility in formulating reasoning steps, leading to more reasoning error rate than CoT.

Open: `uv run python scripts/show_pages.py 2210.03629 --pages 6 --order blocks`

**Doubt:** n019 and n020 both come from the same ReAct p6 error-analysis paragraph. Are they distinct enough, or is one a near-duplicate?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 12. qe12 (limitation, split: dev)

**Question:** What limitation does the Reflexion paper acknowledge about its core optimization approach?

**Passage 1:** `2303.11366` page 9

> At its core, Reflexion is an optimization technique that uses natural language to do policy optimization. Policy optimization is a powerful approach to improve action choice through experience, but it may still succumb to non-optimal local minima solutions.

Open: `uv run python scripts/show_pages.py 2303.11366 --pages 9 --order blocks`

**Doubt:** Reflexion restates this limitation on p14 (appendix), but appendix pages are not chunked, so p14 is not an alternative. If the chunker is fixed, add p14 as an alternative.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 13. qf04 (definition, split: dev)

**Question:** What does 'late interaction' mean when scoring a query against a passage with BERT encoders?

**Passage 1:** `2004.12832` page 2, group a

> Under late interaction, q and d are separately encoded into two sets of contextual embeddings, and relevance is evaluated using cheap and pruning-friendly computations between both sets

Open: `uv run python scripts/show_pages.py 2004.12832 --pages 2 --order blocks`

**Passage 2:** `2112.01488` page 1, group a

> late interaction models produce multi-vector representations at the granularity of each token and decompose relevance modeling into scalable token-level computations.

Open: `uv run python scripts/show_pages.py 2112.01488 --pages 1 --order blocks`

**Doubt:** Cross-paper any-of group: the ColBERT p2 definition or the ColBERTv2 p1 sentence. One reviewer called the ColBERTv2 one "looser". Should it count as a full answer?

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 14. n041 (limitation, split: test)

**Question:** Why might a zero-shot retrieval benchmark assembled from 18 existing datasets unfairly favour BM25-style lexical retrievers?

**Passage 1:** `2104.08663` page 2, group a

> there can be a strong lexical bias present in datasets included within the benchmark, likely as lexical models are pre-dominantly used during the annotation or creation of datasets.

Open: `uv run python scripts/show_pages.py 2104.08663 --pages 2 --order blocks`

**Passage 2:** `2104.08663` page 8, group a

> Many BEIR datasets are found to be subject to a lexical bias, i.e. a lexical based retrieval system like TF-IDF or BM25 has been used to retrieve the candidates for annotation.

Open: `uv run python scripts/show_pages.py 2104.08663 --pages 8 --order blocks`

**Doubt:** BEIR says lexical bias is "likely" (hedged). The question asks "why might" a benchmark favour BM25. Check that the framing does not overstate the claim.

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 15. qe08 (single-fact, split: test)

**Question:** When a reasoning-and-acting agent queries its simple Wikipedia API with a search action, what does it get back if the entity has a page?

**Passage 1:** `2210.03629` page 4

> which returns the ﬁrst 5 sentences from the corresponding entity wiki page if it exists

Open: `uv run python scripts/show_pages.py 2210.03629 --pages 4 --order blocks`

**Doubt:** The question no longer names ReAct, but "a reasoning-and-acting agent" paraphrases the title closely. Is it really anonymous? (It is marked names_source=false.)

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 16. n008 (comparison, split: test)

**Question:** When the number of attention heads was varied at constant computation, how did a single head and a very large number of heads compare with the best setting?

**Passage 1:** `1706.03762` page 9

> While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads.

Open: `uv run python scripts/show_pages.py 1706.03762 --pages 9 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 17. n027 (definition, split: test)

**Question:** According to the 2023 survey of LLM-based autonomous agents, which four modules make up an agent, and what is the profiling module for?

**Passage 1:** `2308.11432` page 4

> which is composed of a profiling module, a memory module, a planning module, and an action module. The purpose of the profiling module is to identify the role of the agent.

Open: `uv run python scripts/show_pages.py 2308.11432 --pages 4 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 18. n010 (limitation, split: test)

**Question:** How did the chunk-retrieval language model with a 2-trillion-token database limit test set leakage between its training data and evaluation documents?

**Passage 1:** `2112.04426` page 3

> To limit test set leakage, we compute the 13-gram Jaccard similarity between train and test documents using the MinHash scheme and remove all training documents with high similarity (0.8 or higher) to a validation or test set document.

Open: `uv run python scripts/show_pages.py 2112.04426 --pages 3 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 19. n002 (numeric, split: test)

**Question:** When the Wikipedia index was swapped between a 2016 and a 2018 dump to answer questions about world leaders, what accuracy did the model reach with each matching index?

**Passage 1:** `2005.11401` page 8

> RAG answers 70% correctly using the 2016 index for 2016 world leaders and 68% using the 2018 index for 2018 world leaders.

Open: `uv run python scripts/show_pages.py 2005.11401 --pages 8 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 20. n004 (single-fact, split: test)

**Question:** How are the critique labels put into the generator's training data in the approach that trains one LM to emit retrieval and critique tokens, and what overhead does this avoid?

**Passage 1:** `2310.11511` page 2

> are inserted offline into the original corpus by a trained critic model. This eliminates the need to host a critic model during training, reducing overhead.

Open: `uv run python scripts/show_pages.py 2310.11511 --pages 2 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 21. n066 (comparison, split: test)

**Question:** How do the DPR paper and the BEIR benchmark differ in their verdict on dense retrievers versus BM25?

**Passage 1:** `2004.04906` page 5

> With the exception of SQuAD, DPR performs consistently better than BM25 on all datasets.

Open: `uv run python scripts/show_pages.py 2004.04906 --pages 5 --order blocks`

**Passage 2:** `2104.08663` page 2

> More efficient approaches e.g. based on dense or sparse embeddings can substantially underperform traditional lexical models like BM25.

Open: `uv run python scripts/show_pages.py 2104.08663 --pages 2 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 22. n032 (definition, split: test)

**Question:** In Ragas, what is the context relevance dimension meant to capture?

**Passage 1:** `2309.15217` page 3

> context relevance refers to the idea that the retrieved context should be focused, containing as little irrelevant information as possible.

Open: `uv run python scripts/show_pages.py 2309.15217 --pages 3 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 23. n040 (limitation, split: test)

**Question:** In the MT-Bench study, why do LLM judges struggle to grade math and reasoning answers?

**Passage 1:** `2306.05685` page 6

> LLMs are known to have limited math and reasoning capability [10], which results in its failure of grading such questions because they do not know the correct answers.

Open: `uv run python scripts/show_pages.py 2306.05685 --pages 6 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 24. n006 (numeric, split: test)

**Question:** How was the learning rate scheduled when training the original attention-only translation model, and how many warmup steps were used?

**Passage 1:** `1706.03762` page 7

> This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000.

Open: `uv run python scripts/show_pages.py 1706.03762 --pages 7 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 25. n018 (single-fact, split: test)

**Question:** In REALM, how does the model handle masked tokens that do not need any retrieved knowledge to be predicted?

**Passage 1:** `2002.08909` page 5

> We model this by adding an empty null document ∅to the top k retrieved documents, allowing appropriate credit to be assigned to a consistent sink when no retrieval is necessary.

Open: `uv run python scripts/show_pages.py 2002.08909 --pages 5 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 26. qd04 (definition, split: test)

**Question:** In Self-RAG, what is the job of the special tokens the model generates?

**Passage 1:** `2310.11511` page 3, group a

> These reflection tokens (Table 1) signal the need for retrieval or confirm the output’s relevance, support, or completeness.

Open: `uv run python scripts/show_pages.py 2310.11511 --pages 3 --order blocks`

**Passage 2:** `2310.11511` page 1, group a

> Reflection tokens are categorized into retrieval and critique tokens to indicate the need for retrieval and its generation quality respectively

Open: `uv run python scripts/show_pages.py 2310.11511 --pages 1 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 27. n055 (limitation, split: test)

**Question:** With which underlying model did the self-managing-memory LLM system perform much worse, and why?

**Passage 1:** `2310.08560` page 7

> MemGPT has significantly degraded performance using GPT-3.5, due to its limited function calling capabilities, and performs best using GPT-4.

Open: `uv run python scripts/show_pages.py 2310.08560 --pages 7 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 28. n013 (numeric, split: test)

**Question:** How few labeled training examples did a BERT dual-encoder retriever need to beat BM25 on the Natural Questions development set?

**Passage 1:** `2004.04906` page 6, group a

> As is shown, a dense passage retriever trained using only 1,000 examples already outperforms BM25.

Open: `uv run python scripts/show_pages.py 2004.04906 --pages 6 --order blocks`

**Passage 2:** `2004.04906` page 5, group a

> Our DPR trained using 1,000 examples already outperforms BM25.

Open: `uv run python scripts/show_pages.py 2004.04906 --pages 5 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 29. n021 (single-fact, split: test)

**Question:** A language model that teaches itself to call APIs from a handful of demonstrations was given which set of tools?

**Passage 1:** `2302.04761` page 1

> We incorporate a range of tools, including a calculator, a Q&A system, a search engine, a translation system, and a calendar.

Open: `uv run python scripts/show_pages.py 2302.04761 --pages 1 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 30. qe09 (definition, split: test)

**Question:** What three models make up the verbal-reinforcement agent framework, and what does each one do?

**Passage 1:** `2303.11366` page 3

> utilizing three distinct models: an actor, denoted as Ma, which generates text and actions; an evaluator model, represented by Me, that scores the outputs produced by Ma; and a self-reflection model, denoted as Msr, which generates verbal reinforcement cues to assist the actor in self-improvement.

Open: `uv run python scripts/show_pages.py 2303.11366 --pages 3 --order blocks`

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place (no equally good passage elsewhere that is not listed).
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:
