"""Command-line interface: make-data, train, evaluate, forecast."""

import argparse
import csv
import os
import random
import time

from .data import (
    TRAIN_FRACTION,
    VAL_FRACTION,
    make_demo_series,
    make_windows,
    normalise_pair,
    read_csv_column,
)
from .evaluation import ascii_chart, report
from .model import Model
from .optim import Adam, clip_gradients


def cmd_make_data(args):
    series = make_demo_series(args.length, args.seed, args.noise, args.scale)
    with open(args.path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "value"])
        writer.writerows([t, round(v, 4)] for t, v in enumerate(series))
    print(f"Wrote {len(series)} rows to {args.path}")


def cmd_train(args):
    rng = random.Random(args.seed)
    series, column = read_csv_column(args.csv, args.column)
    C, H = args.context, args.horizon
    if args.season and args.season > C:
        raise SystemExit("--season must be <= --context")

    n = len(series)
    train_end, val_end = int(n * TRAIN_FRACTION), int(n * (TRAIN_FRACTION + VAL_FRACTION))
    train_pairs = make_windows(series, C, H, 0, train_end)
    val_pairs = make_windows(series, C, H, train_end, val_end)
    test_pairs = make_windows(series, C, H, val_end, n)
    if not (train_pairs and val_pairs and test_pairs):
        raise SystemExit(f"Series too short ({n} points) for context={C}, horizon={H}. "
                         "Use smaller --context/--horizon or more data.")

    train_data = [normalise_pair(x, y) for x, y in train_pairs]
    val_X, val_Y = map(list, zip(*[normalise_pair(x, y) for x, y in val_pairs]))

    model = Model(C, H, args.hidden, seed=args.seed)
    opt = Adam(model.params, lr=args.lr)
    print(f"Data: {n} points from '{column}' | windows: train {len(train_pairs)}, "
          f"val {len(val_pairs)}, test {len(test_pairs)}")
    print(f"Model: context {C} -> horizon {H}, hidden {args.hidden}, "
          f"{model.num_params():,} parameters\n")

    best_val, best_params, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        rng.shuffle(train_data)  # shuffling windows is fine; the split itself stays in time order
        total = 0.0
        for i in range(0, len(train_data), args.batch_size):
            X, Y = zip(*train_data[i:i + args.batch_size])
            loss, grads = model.loss_and_grads(X, Y)
            clip_gradients(grads, max_norm=1.0)
            opt.step(model.params, grads)
            total += loss * len(X)
        train_loss = total / len(train_data)
        val_loss = model.loss_and_grads(val_X, val_Y)[0]

        improved = val_loss < best_val
        if improved:
            best_val, bad_epochs = val_loss, 0
            best_params = {k: [row[:] for row in rows] for k, rows in model.params.items()}
        else:
            bad_epochs += 1
        print(f"epoch {epoch:3d}  train loss {train_loss:.4f}  val loss {val_loss:.4f}"
              f"  ({time.time() - t0:.1f}s){'  <- best' if improved else ''}")
        if bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs: early stopping.")
            break
    model.params = best_params

    print("\nTest results (unseen data, original units, lower is better):")
    scores = report(test_pairs, model, args.season)

    # Remember where the unseen test part starts, so `evaluate` can avoid training rows.
    model.save(args.out, column=column, season=args.season, trained_on=os.path.abspath(args.csv),
               test_start=val_end, test_mae=scores["model"]["mae"])
    print(f"\nSaved model to {args.out}")


def cmd_evaluate(args):
    model, info = Model.load(args.model)
    series, column = read_csv_column(args.csv, args.column or info.get("column"))
    season = info.get("season", 0) if args.season is None else args.season
    if season > model.context:
        raise SystemExit(f"--season must be <= the model's context ({model.context})")

    start = 0
    if args.last:
        start = max(0, len(series) - args.last)
    elif os.path.abspath(args.csv) == info.get("trained_on") and column == info.get("column"):
        start = info["test_start"]
        print(f"Note: {args.csv} is the training file, so only rows from {start} on are scored "
              "(the model never saw them). Testing on training data would look too good.\n")
    pairs = make_windows(series, model.context, model.horizon, start, len(series))
    if not pairs:
        raise SystemExit(f"Not enough data: need at least {model.context + model.horizon} values.")

    print(f"Testing on {len(pairs)} forecasts of '{column}' ({model.horizon} steps each), "
          "original units, lower is better:")
    report(pairs, model, season, detail=True, charts=args.charts)


def cmd_forecast(args):
    model, info = Model.load(args.model)
    series, column = read_csv_column(args.csv, args.column or info.get("column"))
    if len(series) < model.context:
        raise SystemExit(f"Need at least {model.context} values, got {len(series)}.")
    history = series[-model.context:]
    forecast = model.predict(history)

    print(f"Forecast for the next {model.horizon} steps of '{column}':")
    for k, v in enumerate(forecast, 1):
        print(f"  t+{k:<4d} {v:.4f}")
    print()
    ascii_chart(history[-60:], forecast)
    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "forecast"])
            writer.writerows([k, round(v, 6)] for k, v in enumerate(forecast, 1))
        print(f"\nSaved forecast to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tsfm", description="Train a small time series forecasting model.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-data", help="write an example CSV to practise with")
    p.add_argument("path")
    p.add_argument("--length", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0, help="change it to get new, different noise")
    p.add_argument("--noise", type=float, default=1.5, help="std of the random noise")
    p.add_argument("--scale", type=float, default=1.0, help="multiply all values by this")
    p.set_defaults(func=cmd_make_data)

    p = sub.add_parser("train", help="train a model on a CSV column")
    p.add_argument("--csv", required=True, help="CSV file, rows in time order (oldest first)")
    p.add_argument("--column", help="column to forecast (default: last column)")
    p.add_argument("--context", type=int, default=96, help="how many past steps the model sees")
    p.add_argument("--horizon", type=int, default=24, help="how many future steps to predict")
    p.add_argument("--season", type=int, default=0,
                   help="cycle length for the seasonal baseline, e.g. 24 hourly, 7 daily (0 = none)")
    p.add_argument("--hidden", type=int, default=64, help="hidden layer size")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    p.add_argument("--patience", type=int, default=8, help="epochs without improvement before stopping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="model.json")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="test a saved model on a CSV and compare with baselines")
    p.add_argument("--csv", required=True)
    p.add_argument("--column", help="default: the column the model was trained on")
    p.add_argument("--model", default="model.json")
    p.add_argument("--season", type=int, help="seasonal baseline cycle (default: the training one)")
    p.add_argument("--last", type=int, help="only score the last N rows (default: all unseen rows)")
    p.add_argument("--charts", type=int, default=3, help="how many example charts to show")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("forecast", help="forecast the steps after the end of a CSV")
    p.add_argument("--csv", required=True)
    p.add_argument("--column", help="default: the column the model was trained on")
    p.add_argument("--model", default="model.json")
    p.add_argument("--out", help="optional CSV file to save the forecast")
    p.set_defaults(func=cmd_forecast)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
