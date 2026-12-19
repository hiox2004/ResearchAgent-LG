"""Which papers go into the frozen eval corpus.

What: a hand-picked list of landmark arXiv papers (the "seeds") plus the topic
searches that fill the remaining slots up to the target corpus size. Why: a
search result changes over time, so a corpus built only from searches would not
be reproducible. arXiv IDs never change, so a fixed seed list is. Landmark papers
are also well understood, which makes it practical to write gold questions whose
answers you can verify by hand (see Doc/decisions/001-frozen-vs-live-corpus.md).
How it fits: scripts/fetch_papers.py reads SEEDS first, then runs TOPIC_QUERIES.
Once a paper is accepted it is recorded by id in the corpus manifest, and the
manifest (not these searches) is the source of truth from then on.
"""

# Concept: the corpus size. The plan asks for about 100 papers: enough variety to
# write 30-50 questions, small enough to read and verify by hand.
TARGET_SIZE = 100

# Concept: snapshot version. Bumping this string means a new, separate frozen
# corpus with its own manifest and its own results table.
SNAPSHOT_VERSION = "eval-snapshot-v1"

# (arxiv_id, topic, short note). The note is for humans; titles come from arXiv.
SEEDS: list[tuple[str, str, str]] = [
    # --- RAG ---
    ("2005.11401", "rag", "Retrieval-Augmented Generation (Lewis et al.)"),
    ("2310.11511", "rag", "Self-RAG"),
    ("2312.10997", "rag", "RAG for LLMs: a survey"),
    ("2004.04906", "rag", "Dense Passage Retrieval"),
    ("2002.08909", "rag", "REALM"),
    ("2112.04426", "rag", "RETRO"),
    ("2401.15884", "rag", "Corrective RAG"),
    ("2212.10496", "rag", "HyDE"),
    # --- Agents ---
    ("2210.03629", "agents", "ReAct"),
    ("2302.04761", "agents", "Toolformer"),
    ("2303.11366", "agents", "Reflexion"),
    ("2308.11432", "agents", "Survey on LLM-based autonomous agents"),
    ("2201.11903", "agents", "Chain-of-Thought prompting"),
    # --- Evaluation ---
    ("2309.15217", "evaluation", "RAGAS"),
    ("2306.05685", "evaluation", "LLM-as-a-judge (MT-Bench)"),
    ("2311.09476", "evaluation", "ARES"),
    ("2104.08663", "evaluation", "BEIR benchmark"),
    # --- Reranking and retrieval models ---
    ("2004.12832", "reranking", "ColBERT"),
    ("2112.01488", "reranking", "ColBERTv2"),
    ("1910.14424", "reranking", "Multi-stage document ranking with BERT"),
    ("2402.03216", "reranking", "BGE M3-Embedding"),
    # --- Memory ---
    ("2310.08560", "memory", "MemGPT"),
    ("2304.03442", "memory", "Generative Agents"),
    ("2307.03172", "memory", "Lost in the Middle"),
    # --- Orchestration ---
    ("2308.08155", "orchestration", "AutoGen"),
    ("2308.00352", "orchestration", "MetaGPT"),
    # --- Foundations ---
    ("1706.03762", "foundations", "Attention Is All You Need"),
]

# Concept: arXiv query syntax. "abs:" searches the abstract, "cat:" restricts to a
# category, and AND combines them. Each entry is (topic, query).
TOPIC_QUERIES: list[tuple[str, str]] = [
    ("rag", 'abs:"retrieval-augmented generation" AND cat:cs.CL'),
    ("agents", 'abs:"LLM agents" AND cat:cs.AI'),
    ("evaluation", 'abs:"evaluation" AND abs:"retrieval-augmented" AND cat:cs.CL'),
    ("reranking", 'abs:"reranking" AND cat:cs.IR'),
    ("memory", 'abs:"long-term memory" AND abs:"language model" AND cat:cs.CL'),
    ("orchestration", 'abs:"multi-agent" AND abs:"language model" AND cat:cs.AI'),
]
