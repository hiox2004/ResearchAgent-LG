"""Scoring a retriever from its hit flags: recall, reciprocal rank, nDCG, and intervals.

What: pure functions that turn the 0/1 flags from matching.relevance_flags() into
numbers. Why: keeping the maths free of I/O means every formula can be checked by hand
in tests/test_evals_metrics.py. How it fits: the eval runner calls these per question,
then averages across questions and reports a bootstrap interval for each metric.

Vocabulary used below:
- flags: one entry per rank, 1 if that rank found a new correct target, else 0.
- n_relevant: how many distinct correct targets the question has.
- k: the cut-off. Only the top k ranks count ("recall@5" means k=5).
"""

import math
import random


def recall_at_k(flags: list[int], n_relevant: int, k: int) -> float:
    # Concept: recall is the share of correct targets that appear in the top k.
    # Because matching.relevance_flags() counts each target only once, sum(flags)
    # can never exceed n_relevant, so the result stays within [0, 1].
    if n_relevant == 0:
        # Concept: a question with no targets has nothing to find. We return 0.0
        # rather than dividing by zero, and the test suite pins this behaviour.
        return 0.0
    return sum(flags[:k]) / n_relevant


def reciprocal_rank(flags: list[int], k: int | None = None) -> float:
    # Concept: reciprocal rank (RR) rewards getting the FIRST hit early. A hit at rank
    # 1 scores 1.0, rank 2 scores 0.5, rank 3 scores 1/3, and so on. Averaged over
    # questions this is MRR (mean reciprocal rank).
    # Later hits are ignored on purpose: once the user has one good source, the
    # rest of the list matters less.
    # k=None means "look at the whole list"; otherwise only the first k ranks count.
    window = flags if k is None else flags[:k]
    for rank, flag in enumerate(window, start=1):
        if flag == 1:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: list[int], n_relevant: int, k: int) -> float:
    # Concept: nDCG (normalised discounted cumulative gain). Each hit is worth
    # 1 / log2(rank + 1), so a hit at rank 2 is worth 1/log2(3) and a hit at rank 4 is
    # worth 1/log2(5). The discount is gentle, so hits deeper in the list still count,
    # just less than hits near the top.
    #
    # DCG is the score of the list we actually got. IDCG is the best score any list
    # could get with the same number of targets: all of the targets at the top. Dividing
    # DCG by IDCG scales the result to [0, 1], where 1.0 means "as good as possible".
    #
    # Index arithmetic: enumerate gives i = 0 for the first rank, so the discount is
    # log2(i + 2), which equals log2(rank + 1) for rank = i + 1.
    dcg = sum(flag / math.log2(i + 2) for i, flag in enumerate(flags[:k]))

    # The ideal list has min(n_relevant, k) hits packed at the top. A cut-off k smaller
    # than the number of targets caps how many hits an ideal list could show.
    ideal_hits = min(n_relevant, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        # Concept: IDCG is 0 when there are no targets (or k is 0). We have no ideal
        # to compare against, so the score is 0.0 instead of a division by zero.
        return 0.0
    return dcg / idcg


def mean(values: list[float]) -> float:
    # The plain average. An empty list returns 0.0 so the report never crashes
    # on a run that produced no questions.
    if not values:
        return 0.0
    return sum(values) / len(values)


def bootstrap_ci(
    values: list[float], n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Return (mean, low, high): the mean plus a (1 - alpha) confidence interval.

    Concept: the bootstrap. We have only ~30 questions, so a single average is noisy:
    re-running with a different set of questions would move it. The bootstrap estimates
    that wobble from the data itself. We build many fake "new" datasets by drawing
    len(values) items WITH replacement from the original, take the mean of each, and
    read the middle (1 - alpha) of those means as the interval. Reporting "0.62 (95% CI
    0.48 to 0.75)" tells the reader how much to trust the number.

    Why a fixed seed: random.Random(seed) makes the resampling repeatable, so two runs
    on the same results print the same interval. Without it, the report would change
    each time you ran it, even with no code change.
    """
    if not values:
        return 0.0, 0.0, 0.0

    # Concept: a private Random instance, not the global random module. It is seeded
    # once and does not affect any other code that uses randomness.
    rng = random.Random(seed)
    n = len(values)
    resample_means = sorted(
        # choices() draws WITH replacement, which is the defining step of the bootstrap.
        sum(rng.choices(values, k=n)) / n
        for _ in range(n_resamples)
    )

    # Concept: percentiles. The lower edge is the alpha/2 point and the upper edge is
    # the 1 - alpha/2 point. With alpha=0.05 that is the 2.5th and 97.5th percentiles,
    # which gives a 95% interval. The min/max guard keeps the index inside the list.
    low_idx = int((alpha / 2) * n_resamples)
    high_idx = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return mean(values), resample_means[low_idx], resample_means[high_idx]
