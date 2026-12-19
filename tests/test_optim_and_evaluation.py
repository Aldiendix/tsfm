import math

import pytest

from tsfm.data import make_demo_series, make_windows, normalise_pair
from tsfm.evaluation import naive_forecast, score, seasonal_naive_forecast
from tsfm.model import Model
from tsfm.optim import Adam, clip_gradients


def test_adam_reduces_training_loss():
    series = make_demo_series(400, noise=0.2)
    data = [normalise_pair(x, y) for x, y in make_windows(series, 24, 6, 0, 400)]
    X, Y = zip(*data)
    model = Model(24, 6, hidden=8, seed=0)
    opt = Adam(model.params, lr=5e-3)
    first = model.loss_and_grads(X, Y)[0]
    for _ in range(30):
        _, grads = model.loss_and_grads(X, Y)
        opt.step(model.params, grads)
    assert model.loss_and_grads(X, Y)[0] < 0.5 * first


def test_clip_gradients_limits_the_norm():
    grads = {"w": [[3.0, 4.0]]}
    clip_gradients(grads, max_norm=1.0)
    assert math.hypot(*grads["w"][0]) == pytest.approx(1.0)


def test_baselines():
    assert naive_forecast([1, 2, 3], 2) == [3, 3]
    assert seasonal_naive_forecast([1, 2, 3, 4], 3, season=2) == [3, 4, 3]


def test_perfect_forecast_scores_zero():
    pairs = [([1.0, 2.0], [3.0, 4.0])]
    s = score(pairs, lambda x: [3.0, 4.0], horizon=2)
    assert s["mae"] == 0 and s["rmse"] == 0 and s["wape"] == 0
