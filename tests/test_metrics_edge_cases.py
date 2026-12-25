"""Edge-case tests for the metric library, with hand-computed values.

These cover inputs the main metric tests do not: empty retrieval,
empty relevant sets for MRR and nDCG, k=0, duplicate retrieved ids,
one-sided empty answers, repeated tokens, and the mean helper.
"""

import pytest

from rag_eval.metrics import (
    exact_match,
    hit_rate,
    mean,
    mrr,
    ndcg_at_k,
    recall_at_k,
    rouge_l,
    token_f1,
)


def test_empty_retrieval_scores_zero():
    # Nothing retrieved, so no relevant id can be found at any rank.
    assert recall_at_k([], [1], k=5) == pytest.approx(0.0)
    assert hit_rate([], [1], k=5) == pytest.approx(0.0)
    assert mrr([], [1]) == pytest.approx(0.0)
    assert ndcg_at_k([], [1], k=5) == pytest.approx(0.0)


def test_empty_relevant_set_scores_zero_for_mrr_and_ndcg():
    # Recall and hit rate already cover this case in test_metrics.py.
    assert mrr([1, 2], []) == pytest.approx(0.0)
    assert ndcg_at_k([1, 2], [], k=2) == pytest.approx(0.0)


def test_k_zero_scores_zero():
    # A top-0 window contains nothing, even when rank 1 is relevant.
    assert recall_at_k([1], [1], k=0) == pytest.approx(0.0)
    assert hit_rate([1], [1], k=0) == pytest.approx(0.0)
    assert ndcg_at_k([1], [1], k=0) == pytest.approx(0.0)


def test_duplicate_retrieved_ids_count_once():
    # Recall counts distinct relevant ids: 1 of {1, 5} found.
    assert recall_at_k([1, 1, 1], [1, 5], k=3) == pytest.approx(0.5)
    assert hit_rate([1, 1], [1, 5], k=2) == pytest.approx(1.0)
    # First relevant id is at rank 2; the repeat at rank 3 adds nothing.
    assert mrr([2, 1, 1], [1]) == pytest.approx(0.5)
    # nDCG must stay at or below 1.0: the repeat of id 1 earns no gain.
    assert ndcg_at_k([1, 1], [1], k=2) == pytest.approx(1.0)
    # DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5 (repeat at rank 2
    # earns nothing, id 5 sits at rank 3). IDCG = 1 + 1/log2(3) =
    # 1.63093. nDCG = 1.5 / 1.63093 = 0.91972.
    assert ndcg_at_k([1, 1, 5], [1, 5], k=3) == pytest.approx(0.91972, abs=1e-4)


def test_ndcg_k_larger_than_retrieved_and_relevant():
    # Retrieved [2, 1], relevant {1, 5}, k=10: only id 1 is found, at
    # rank 2, so DCG = 1/log2(3) = 0.63093. IDCG uses both relevant
    # ids: 1 + 1/log2(3) = 1.63093. nDCG = 0.63093 / 1.63093 = 0.38685.
    assert ndcg_at_k([2, 1], [1, 5], k=10) == pytest.approx(0.38685, abs=1e-4)


def test_token_f1_empty_prediction_and_repeated_tokens():
    assert token_f1("", "cat") == pytest.approx(0.0)
    # Multiset overlap is 1 token: precision 1/3, recall 1/1, F1 = 0.5.
    assert token_f1("cat cat cat", "cat") == pytest.approx(0.5)
    # Precision 1/1, recall 1/2, F1 = 2/3.
    assert token_f1("cat", "cat cat") == pytest.approx(2 / 3)


def test_exact_match_empty_answers():
    assert exact_match("", "") == pytest.approx(1.0)
    assert exact_match("", "cat") == pytest.approx(0.0)
    assert exact_match("cat", "") == pytest.approx(0.0)
    # Punctuation is stripped during normalisation, so both sides
    # normalise to the empty string and match.
    assert exact_match("!!!", "???") == pytest.approx(1.0)


def test_rouge_l_one_side_empty():
    assert rouge_l("", "cat") == pytest.approx(0.0)
    assert rouge_l("cat", "") == pytest.approx(0.0)


def test_mean_empty_and_values():
    assert mean([]) == pytest.approx(0.0)
    assert mean([1.0]) == pytest.approx(1.0)
    assert mean([0.5, 1.0]) == pytest.approx(0.75)
    assert mean([0.0, 0.0]) == pytest.approx(0.0)
