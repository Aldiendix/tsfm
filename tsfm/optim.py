"""Adam optimiser and gradient clipping, written for plain Python lists."""

import math
from operator import mul


class Adam:
    """Adam: gradient descent with a per-weight adaptive step size."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps, self.t = lr, beta1, beta2, eps, 0
        self.m = {k: [[0.0] * len(r) for r in rows] for k, rows in params.items()}
        self.v = {k: [[0.0] * len(r) for r in rows] for k, rows in params.items()}

    def step(self, params, grads):
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        lr_t = self.lr * math.sqrt(1 - b2 ** self.t) / (1 - b1 ** self.t)  # bias correction
        for name, rows in params.items():
            G, M, V = grads[name], self.m[name], self.v[name]
            for r in range(len(rows)):
                M[r] = [b1 * m + (1 - b1) * g for m, g in zip(M[r], G[r])]
                V[r] = [b2 * v + (1 - b2) * g * g for v, g in zip(V[r], G[r])]
                rows[r] = [p - lr_t * m / (math.sqrt(v) + eps)
                           for p, m, v in zip(rows[r], M[r], V[r])]


def clip_gradients(grads, max_norm):
    """Scale gradients down if they are too large (protects against unusual batches)."""
    norm = math.sqrt(sum(sum(map(mul, row, row)) for rows in grads.values() for row in rows))
    if norm > max_norm:
        scale = max_norm / norm
        for rows in grads.values():
            rows[:] = [[g * scale for g in row] for row in rows]
