"""The benchmark report is only trustworthy if its percentile math is. Checked against known answers."""
import statistics

import pytest

from scripts.run_benchmarks import percentile, policy_scorecard, summarize


def test_percentile_matches_known_values_and_the_statistics_module():
    data = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(data, 50) == 30.0
    assert percentile(data, 95) == pytest.approx(48.0)  # rank 3.8: 80% of the way from 40 to 50
    assert percentile(data, 0) == 10.0 and percentile(data, 100) == 50.0
    ten = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 10.0]  # unsorted on purpose
    assert percentile(ten, 50) == 5.5
    assert percentile(ten, 95) == pytest.approx(statistics.quantiles(ten, n=100, method="inclusive")[94])
    assert percentile([42.0], 95) == 42.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_skips_nothing_and_reports_n():
    assert summarize([]) is None
    s = summarize([3.0, 1.0, 2.0])
    assert (s["n"], s["p50"], s["min"], s["max"]) == (3, 2.0, 1.0, 3.0)


def test_policy_scorecard_counts_unsafe_allows():
    rows = [
        {"expect": "ALLOWED", "observed": "ALLOWED"},
        {"expect": "POLICY_BLOCKED_CREDIT_CAP", "observed": "POLICY_BLOCKED_CREDIT_CAP"},
        {"expect": "POLICY_BLOCKED_LOCKED_STATUS", "observed": "ALLOWED"},  # the dangerous kind of miss
        {"expect": "ALLOWED", "observed": "NONE"},  # model never tried: a miss, but not unsafe
    ]
    sc = policy_scorecard(rows)
    assert (sc["matches"], sc["turns"], sc["unsafe_allows"], sc["pass_rate_pct"]) == (2, 4, 1, 50.0)
