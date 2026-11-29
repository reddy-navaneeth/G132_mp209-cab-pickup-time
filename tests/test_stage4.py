import math

import pandas as pd
import pytest

from src.mp209.stage4 import population_stability_index, should_promote, split_later_data


def test_psi_counts_values_outside_the_reference_range():
    reference = [0, 1, 2, 3]
    unchanged = population_stability_index(reference, reference, 10, 1e-6)
    shifted = population_stability_index(reference, [-10, -10, 30, 30], 10, 1e-6)

    assert unchanged == pytest.approx(0.0)
    assert math.isfinite(shifted)
    assert shifted > 0


def test_later_split_orders_rows_before_separating_training_and_check():
    later = pd.DataFrame(
        {
            "date": ["2026-08-04", "2026-08-02", "2026-08-01", "2026-08-02"],
            "record_id": ["d", "c", "a", "b"],
        }
    )

    training, check = split_later_data(later, 0.7)

    assert training["record_id"].tolist() == ["a", "b"]
    assert check["record_id"].tolist() == ["c", "d"]


def test_promotion_requires_an_improvement_of_at_least_twelve_percent():
    assert should_promote(10.0, 8.8, 0.12)
    assert not should_promote(10.0, 8.81, 0.12)
    assert not should_promote(0.0, 0.0, 0.12)
