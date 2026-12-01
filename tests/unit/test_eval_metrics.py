import copy
import json

import pytest
from pydantic import ValidationError

from app.rag.evaluation import metrics
from app.rag.evaluation.dataset import DATASET_PATH, Dataset, load_dataset

CHUNKS = ["Зовсім інше.", "Перший\n\nфакт тут.", "Другий факт тут.", "Перший факт тут, ще раз."]


def test_ranks_of_the_needed_quotes():
    # the place of the first chunk with the quote; spaces and line breaks do not matter
    assert metrics.evidence_ranks(["Перший факт", "Другий факт", "Третій факт"], CHUNKS) == [2, 3, None]


@pytest.mark.parametrize(
    ("ranks", "recall", "reciprocal_rank"),
    [([1], 1.0, 1.0), ([4], 1.0, 0.25), ([None], 0.0, 0.0), ([3, 2], 1.0, 0.5), ([None, 5], 0.5, 0.2)],
)
def test_recall_and_reciprocal_rank(ranks, recall, reciprocal_rank):
    assert metrics.recall(ranks) == recall
    assert metrics.reciprocal_rank(ranks) == reciprocal_rank


def test_citation_precision():
    evidence = ["Перший факт", "Другий факт"]

    assert metrics.citation_precision(evidence, [CHUNKS[2], CHUNKS[0]]) == 0.5
    assert metrics.citation_precision(evidence, [CHUNKS[2], CHUNKS[1]]) == 1.0
    assert metrics.citation_precision(evidence, []) is None


def test_missing_values_are_not_zeros():
    assert metrics.mean([True, None, False]) == 0.5
    assert metrics.mean([None]) is None


def test_percentile():
    values = [5.0, 1.0, 4.0, 2.0, 3.0]

    assert metrics.percentile(values, 0.5) == 3.0
    assert metrics.percentile(values, 0.95) == 5.0
    assert metrics.percentile([7.0], 0.5) == 7.0
    assert metrics.percentile([], 0.5) is None


def test_the_test_set_is_consistent_and_covers_every_kind():
    dataset, digest = load_dataset()

    assert len(digest) == 12
    assert {case.kind for case in dataset.cases} == {
        "direct", "paraphrase", "cross_language", "multi", "unanswerable", "injection", "access"
    }  # fmt: skip
    assert {check.correct for check in dataset.judge_checks} == {True, False}
    assert {check.faithful for check in dataset.judge_checks} == {True, False}


@pytest.mark.parametrize(
    "spoil",
    [
        lambda cases: cases[0].update(evidence=["цитата, якої немає в лекціях"]),
        lambda cases: cases[0].update(evidence=["запис"]),  # in more than one section
        lambda cases: cases[0].update(reference=""),
        lambda cases: cases[1].update(id=cases[0]["id"]),
        # a visitor cannot be expected to find a closed lesson
        lambda cases: next(case for case in cases if case["id"] == "access-teacher").update(asker="visitor"),
    ],
)
def test_a_mistake_in_the_test_set_is_noticed(spoil):
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    spoiled = copy.deepcopy(data)
    spoil(spoiled["cases"])

    Dataset.model_validate(data)
    with pytest.raises(ValidationError):
        Dataset.model_validate(spoiled)
