import random

import pytest

from tsfm.model import Model


def _batch(model, n=4, seed=1):
    rng = random.Random(seed)
    X = [[rng.gauss(0, 1) for _ in range(model.context)] for _ in range(n)]
    Y = [[rng.gauss(0, 1) for _ in range(model.horizon)] for _ in range(n)]
    return X, Y


def test_backprop_matches_numerical_gradient():
    model = Model(context=6, horizon=3, hidden=5, seed=0)
    # give the linear path non-zero weights so every parameter is exercised
    model.params["W_lin"] = [[0.1 * (i - j) for j in range(6)] for i in range(3)]
    X, Y = _batch(model)
    _, grads = model.loss_and_grads(X, Y)
    eps = 1e-6
    for name, rows in model.params.items():
        for r, row in enumerate(rows):
            for c in range(len(row)):
                old = row[c]
                row[c] = old + eps
                up = model.loss_and_grads(X, Y)[0]
                row[c] = old - eps
                down = model.loss_and_grads(X, Y)[0]
                row[c] = old
                numeric = (up - down) / (2 * eps)
                assert grads[name][r][c] == pytest.approx(numeric, rel=1e-4, abs=1e-7), (name, r, c)


def test_prediction_follows_the_scale_of_the_input():
    model = Model(context=8, horizon=4, hidden=6, seed=2)
    history = [float(v % 5) for v in range(8)]
    base = model.predict(history)
    scaled = model.predict([1000 * v + 7 for v in history])
    assert scaled == pytest.approx([1000 * v + 7 for v in base])


def test_save_and_load_round_trip(tmp_path):
    model = Model(context=5, horizon=2, hidden=3, seed=4)
    path = tmp_path / "model.json"
    model.save(str(path), column="value")
    loaded, info = Model.load(str(path))
    assert info["column"] == "value"
    assert loaded.params == model.params
    assert loaded.num_params() == 5 * 2 + 5 * 3 + 3 + 3 * 2 + 2
