"""Data loading, windowing and per-window normalisation."""

import csv
import math
import random

# Chronological split of the series (never shuffle time series before splitting!).
TRAIN_FRACTION = 0.70  # oldest 70% -> learn the weights
VAL_FRACTION = 0.15    # next 15%   -> decide when to stop training
                       # newest 15% -> final test, touched only once at the end


def make_demo_series(n=3000, seed=0, noise=1.5, scale=1.0):
    """Hourly-style data: slow trend + daily cycle (24) + weekly cycle (168) + noise."""
    rng = random.Random(seed)
    series = []
    for t in range(n):
        trend = 0.01 * t
        daily = 10 * math.sin(2 * math.pi * t / 24)
        weekly = 5 * math.sin(2 * math.pi * t / 168)
        series.append(scale * (50 + trend + daily + weekly + rng.gauss(0, noise)))
    return series


def read_csv_column(path, column=None):
    """Read one column of a CSV as floats. Default column: the last one.
    Empty or non-numeric cells are filled with the previous value."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"{path} is empty.")
        column = column or reader.fieldnames[-1]
        if column not in reader.fieldnames:
            raise SystemExit(f"Column '{column}' not found. Columns in {path}: {reader.fieldnames}")
        values, missing = [], 0
        for row in reader:
            try:
                values.append(float(row[column]))
            except (TypeError, ValueError):
                missing += 1
                if values:
                    values.append(values[-1])
    if missing > len(values) / 2:
        raise SystemExit(f"Column '{column}' is mostly not numbers. Choose another with --column.")
    if missing:
        print(f"Note: filled {missing} empty/non-numeric cells with the previous value.")
    return values, column


def make_windows(series, context, horizon, start, end):
    """All (context, target) pairs whose target lies inside series[start:end]."""
    return [(series[t - context:t], series[t:t + horizon])
            for t in range(max(start, context), end - horizon + 1)]


def mean_std(values):
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    return mean, (std if std > 1e-8 else 1.0)  # flat window: avoid dividing by zero


def normalise_pair(x, y):
    mean, std = mean_std(x)  # statistics of the context only: the future is unknown
    return [(v - mean) / std for v in x], [(v - mean) / std for v in y]
