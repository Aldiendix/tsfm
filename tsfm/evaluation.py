"""Baselines, error metrics, reports and text charts."""

import math


def naive_forecast(x, horizon):
    return [x[-1]] * horizon  # "tomorrow = today"


def seasonal_naive_forecast(x, horizon, season):
    return [x[len(x) - season + (k % season)] for k in range(horizon)]  # "same as last cycle"


def score(pairs, forecast_fn, horizon):
    """Errors of one forecasting method, in the original units of the data."""
    step_abs, sq_sum, actual_sum, window_mae = [0.0] * horizon, 0.0, 0.0, []
    for x, y in pairs:
        errors = [p - a for p, a in zip(forecast_fn(x), y)]
        for k, e in enumerate(errors):
            step_abs[k] += abs(e)
        sq_sum += sum(e * e for e in errors)
        actual_sum += sum(abs(a) for a in y)
        window_mae.append(sum(abs(e) for e in errors) / horizon)
    count = len(pairs) * horizon
    return {
        "mae": sum(step_abs) / count,                      # average size of a miss
        "rmse": math.sqrt(sq_sum / count),                 # like MAE, punishes big misses more
        "wape": 100 * sum(step_abs) / actual_sum if actual_sum else float("nan"),  # miss as % of data
        "step_mae": [s / len(pairs) for s in step_abs],    # MAE at t+1, t+2, ...
        "window_mae": window_mae,                          # MAE of every single forecast
    }


def report(pairs, model, season, detail=False, charts=1):
    """Print how the model compares with simple baselines on (context, target) pairs."""
    H = model.horizon
    methods = [("model", model.predict),
               ("naive (repeat last value)", lambda x: naive_forecast(x, H))]
    if season:
        methods.append((f"seasonal naive (season={season})",
                        lambda x: seasonal_naive_forecast(x, H, season)))
    scores = {name: score(pairs, fn, H) for name, fn in methods}

    print(f"  {'method':32s} {'MAE':>10s} {'RMSE':>10s} {'error %':>8s}")
    for name, s in scores.items():
        print(f"  {name:32s} {s['mae']:10.4f} {s['rmse']:10.4f} {s['wape']:7.1f}%")
    model_s = scores["model"]
    best_name = min((n for n in scores if n != "model"), key=lambda n: scores[n]["mae"])
    best_s = scores[best_name]
    gain = 100 * (1 - model_s["mae"] / best_s["mae"])
    print(f"  -> model MAE is {abs(gain):.1f}% {'better' if gain > 0 else 'WORSE'} "
          "than the best baseline")

    if detail:
        wins = sum(m < b for m, b in zip(model_s["window_mae"], best_s["window_mae"]))
        print(f"  -> model beats {best_name.split(' (')[0]} in {wins} of {len(pairs)} "
              f"forecasts ({100 * wins / len(pairs):.0f}%)")
        print("\nModel error by how far ahead it forecasts (MAE):")
        steps = range(H) if H <= 24 else sorted({round(i * (H - 1) / 11) for i in range(12)})
        top = max(model_s["step_mae"]) or 1.0
        for k in steps:
            mae = model_s["step_mae"][k]
            print(f"  t+{k + 1:<4d} {mae:10.4f}  {'#' * round(40 * mae / top)}")

    # Example charts, spread evenly over the data (newest first).
    picks = sorted({len(pairs) - 1 - round(j * (len(pairs) - 1) / max(charts - 1, 1))
                    for j in range(charts)})
    for i in picks:
        x, y = pairs[i]
        print(f"\nForecast {i + 1} of {len(pairs)}:")
        ascii_chart(x[-60:], model.predict(x), actual=y)
    return scores


def ascii_chart(history, forecast, actual=None, height=14):
    """Text chart: '.' = history, 'o' = what really happened, '*' = model forecast."""
    future = actual or []
    values = history + forecast + future
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    grid = [[" "] * (len(history) + len(forecast)) for _ in range(height)]

    def put(i, v, ch):
        grid[height - 1 - round((v - lo) / span * (height - 1))][i] = ch

    for i, v in enumerate(history):
        put(i, v, ".")
    for k, v in enumerate(future):
        put(len(history) + k, v, "o")
    for k, v in enumerate(forecast):
        put(len(history) + k, v, "*")
    for r, row in enumerate(grid):
        print(f"{hi - span * r / (height - 1):10.2f} |{''.join(row)}")
    print(" " * 11 + "+" + "-" * len(history) + "|" + "-" * (len(forecast) - 1))
    legend = "'.' history   '*' forecast" + ("   'o' actual" if actual else "")
    print(" " * 12 + legend)
