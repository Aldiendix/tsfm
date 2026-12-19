"""The forecasting network:  forecast = W_lin @ x  +  W2 @ relu(W1 @ x + b1)  +  b2"""

import json
import math
import random
from operator import mul

from .data import mean_std


def columns(matrix):
    """Transpose a list of rows into a list of columns."""
    return list(zip(*matrix))


def batch_outer(a_cols, b_cols):
    """Sum over the batch of outer products: result[i][j] = sum_b a[b][i] * b[b][j]."""
    return [[sum(map(mul, a, b)) for b in b_cols] for a in a_cols]


class Model:
    def __init__(self, context, horizon, hidden, seed=0):
        rng = random.Random(seed)
        self.context, self.horizon, self.hidden = context, horizon, hidden
        # Every parameter is a list of rows (biases are a single row).
        self.params = {
            "W_lin": [[0.0] * context for _ in range(horizon)],
            "W1": [[rng.gauss(0, math.sqrt(2 / context)) for _ in range(context)]
                   for _ in range(hidden)],
            "b1": [[0.0] * hidden],
            "W2": [[rng.gauss(0, math.sqrt(1 / hidden)) for _ in range(hidden)]
                   for _ in range(horizon)],
            "b2": [[0.0] * horizon],
        }

    def num_params(self):
        return sum(len(row) for rows in self.params.values() for row in rows)

    def forward(self, X):
        """X: list of normalised context windows. Returns (forecasts, hidden activations)."""
        p = self.params
        W1, b1, W2, b2, W_lin = p["W1"], p["b1"][0], p["W2"], p["b2"][0], p["W_lin"]
        out, hidden = [], []
        for x in X:
            h = [max(0.0, sum(map(mul, w, x)) + b) for w, b in zip(W1, b1)]
            y = [sum(map(mul, wl, x)) + sum(map(mul, w, h)) + b
                 for wl, w, b in zip(W_lin, W2, b2)]
            hidden.append(h)
            out.append(y)
        return out, hidden

    def loss_and_grads(self, X, Y):
        """Mean squared error and its gradient for every parameter (backpropagation)."""
        out, H = self.forward(X)
        n = len(X) * self.horizon
        loss, dY = 0.0, []
        for o, y in zip(out, Y):
            err = [a - b for a, b in zip(o, y)]
            loss += sum(map(mul, err, err))
            dY.append([2.0 * e / n for e in err])

        # Push the error back through W2 and the ReLU (ReLU passes gradient only where h > 0).
        W2_cols = columns(self.params["W2"])
        dZ = [[sum(map(mul, dy, w)) if hv > 0 else 0.0 for w, hv in zip(W2_cols, h)]
              for dy, h in zip(dY, H)]

        X_cols, H_cols, dY_cols, dZ_cols = columns(X), columns(H), columns(dY), columns(dZ)
        grads = {
            "W_lin": batch_outer(dY_cols, X_cols),
            "W2": batch_outer(dY_cols, H_cols),
            "b2": [[sum(c) for c in dY_cols]],
            "W1": batch_outer(dZ_cols, X_cols),
            "b1": [[sum(c) for c in dZ_cols]],
        }
        return loss / n, grads

    def predict(self, context_values):
        """Raw values in -> raw forecast out (normalise, run the network, undo normalisation)."""
        mean, std = mean_std(context_values)
        x = [(v - mean) / std for v in context_values]
        y = self.forward([x])[0][0]
        return [v * std + mean for v in y]

    def save(self, path, **extra):
        with open(path, "w") as f:
            json.dump({"context": self.context, "horizon": self.horizon,
                       "hidden": self.hidden, **extra, "params": self.params}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        model = cls(data["context"], data["horizon"], data["hidden"])
        model.params = data["params"]
        return model, data
