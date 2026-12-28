import random

import numpy as np

from iomt_ids.config import GA_27_FEATURES, SHAP_43_FEATURES
from iomt_ids.ga_select import bit_flip_mutation, random_chromosome, single_point_crossover
from iomt_ids.metrics import summarize_predictions, to_jsonable


def test_feature_lists():
    assert len(SHAP_43_FEATURES) == 43
    assert len(set(SHAP_43_FEATURES)) == 43
    assert len(GA_27_FEATURES) == 27
    assert len(set(GA_27_FEATURES)) == 27


def test_ga_determinism():
    rng_a = random.Random(42)
    rng_b = random.Random(42)
    a = random_chromosome(16, rng_a)
    assert a == random_chromosome(16, rng_b)
    c1, c2 = single_point_crossover(a, [1 - x for x in a], rng_a)
    assert len(c1) == len(c2) == 16
    assert sum(bit_flip_mutation([0] * 8, 1.0, rng_a)) == 8


def test_metrics_serialization():
    payload = to_jsonable(summarize_predictions(np.array([0, 1, 1]), np.array([0, 1, 0])))
    assert payload["confusion_labels"] == [0, 1]