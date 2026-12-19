"""tsfm: a small time-series forecasting model in pure Python.

Only the standard library is used: no numpy, no PyTorch, no internet.

    >>> from tsfm import Model, make_demo_series
    >>> series = make_demo_series(500)
    >>> model = Model(context=48, horizon=12, hidden=16)
    >>> len(model.predict(series[-48:]))
    12
"""

from .data import make_demo_series, make_windows, mean_std, normalise_pair, read_csv_column
from .evaluation import naive_forecast, score, seasonal_naive_forecast
from .model import Model
from .optim import Adam, clip_gradients

__version__ = "1.0.0"

__all__ = [
    "Adam",
    "Model",
    "clip_gradients",
    "make_demo_series",
    "make_windows",
    "mean_std",
    "naive_forecast",
    "normalise_pair",
    "read_csv_column",
    "score",
    "seasonal_naive_forecast",
]
