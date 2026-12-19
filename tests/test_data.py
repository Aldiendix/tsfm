import math

import pytest

from tsfm.data import make_demo_series, make_windows, mean_std, normalise_pair, read_csv_column


def test_demo_series_is_reproducible():
    assert make_demo_series(100, seed=3) == make_demo_series(100, seed=3)
    assert make_demo_series(100, seed=3) != make_demo_series(100, seed=4)


def test_windows_never_cross_the_split_boundary():
    series = list(range(100))
    pairs = make_windows(series, context=10, horizon=5, start=50, end=80)
    assert pairs[0] == (list(range(40, 50)), list(range(50, 55)))
    assert pairs[-1][1] == list(range(75, 80))
    assert all(y[-1] < 80 for _, y in pairs)


def test_normalise_uses_context_statistics_only():
    x, y = normalise_pair([1.0, 2.0, 3.0], [4.0])
    assert sum(x) == pytest.approx(0.0)
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert y == [pytest.approx((4.0 - mean) / std)]


def test_flat_window_does_not_divide_by_zero():
    assert mean_std([5.0, 5.0, 5.0]) == (5.0, 1.0)


def test_read_csv_fills_gaps_with_previous_value(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("date,sales\n2024-01-01,1\n2024-01-02,\n2024-01-03,3\n")
    values, column = read_csv_column(str(path))
    assert column == "sales"
    assert values == [1.0, 1.0, 3.0]


def test_read_csv_rejects_unknown_column(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit):
        read_csv_column(str(path), "missing")


def test_demo_series_repeats_every_week():
    s = make_demo_series(168 * 4, noise=0.0)
    # with no noise, values one week apart differ only by the slow trend (0.01 per step)
    assert max(abs(s[t + 168] - s[t]) for t in range(300)) == pytest.approx(1.68)
    assert not math.isnan(sum(s))
