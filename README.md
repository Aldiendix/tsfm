# tsfm

**A time-series forecasting neural network in pure Python, with no NumPy, no PyTorch and no internet needed.**

[![CI](https://github.com/Aldiendix/tsfm/actions/workflows/ci.yml/badge.svg)](https://github.com/Aldiendix/tsfm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

tsfm trains a small forecasting model (a linear path plus an MLP, with hand-written backpropagation and Adam) on any CSV column.
It then tests the model honestly against simple baselines on data it never saw.
It runs anywhere Python runs: air-gapped machines, factory PCs, a Raspberry Pi.

```
$ python -m tsfm train --csv demo.csv --season 24
...
Test results (unseen data, original units, lower is better):
  method                                  MAE       RMSE  error %
  model                                1.3709     1.7447     1.8%
  naive (repeat last value)            8.5332    10.4341    11.0%
  seasonal naive (season=24)           3.1296     3.7181     4.0%
  -> model MAE is 56.2% better than the best baseline
```

## Features

- **Zero dependencies.** Standard library only, so you can copy the folder and run it.
- **Learns shapes, not levels.** Every window is normalised by its own mean and std (the RevIN idea used by Chronos and TimesFM), so one model handles values of any size.
- **Honest evaluation.** The split is chronological (70 / 15 / 15), validation drives early stopping, the test set is touched once, and the model is always compared with naive and seasonal-naive baselines.
- **Readable model files.** The model is saved as plain JSON: its settings and five weight matrices.
- **Tested.** 15 unit tests, including a numerical gradient check of the backpropagation.

## Quick start

```bash
git clone https://github.com/Aldiendix/tsfm.git && cd tsfm

python -m tsfm make-data demo.csv                  # example hourly data (trend + daily + weekly cycles)
python -m tsfm train    --csv demo.csv --season 24 # train -> model.json, then test on unseen data
python -m tsfm forecast --csv demo.csv             # forecast the next 24 steps
```

You can also install it, which adds a `tsfm` command: `pip install .` then `tsfm train --csv demo.csv`.

## Use your own data

Use any CSV file with a header row, with the oldest row first. Empty or non-numeric cells are filled with the previous value.

```csv
date,sales
2024-01-01,120
2024-01-02,135
```

```bash
python -m tsfm train    --csv mydata.csv --column sales --context 60 --horizon 7 --season 7
python -m tsfm forecast --csv mydata.csv --out forecast.csv
```

## Evaluate a saved model

```bash
python -m tsfm evaluate --csv demo.csv                        # training file: scores only the unseen tail
python -m tsfm evaluate --csv new_data.csv --last 500 --charts 5
```

The report covers the model and both baselines:

- **MAE**: the average size of a miss, in the data's own units.
- **RMSE**: like MAE, but big misses count more.
- **error %**: the total miss as a percentage of the data (WAPE).
- **Head-to-head**: how often the model beats the best baseline, forecast by forecast.
- **By horizon**: the error at each step ahead (t+1, t+2, …).
- **Charts**: text charts of forecast vs. actual.

Stress-test it on fresh data: `make-data fresh.csv --seed 7`, `--scale 1000` (bigger numbers), `--noise 4` (noisier).

## Options (`train`)

| Option | Default | Meaning |
|---|---|---|
| `--column` | last column | column to forecast |
| `--context` | 96 | past steps the model sees |
| `--horizon` | 24 | future steps it predicts (all at once) |
| `--season` | 0 (off) | cycle length for the seasonal baseline (24 = hourly, 7 = daily) |
| `--hidden` | 64 | hidden layer size |
| `--epochs` | 50 | maximum training epochs |
| `--batch-size` | 32 | windows per optimiser step |
| `--lr` | 0.001 | Adam learning rate |
| `--patience` | 8 | early-stopping patience (epochs) |
| `--out` | model.json | where to save the model |

## How it works

```
last CONTEXT values
   │  normalise (subtract window mean, divide by window std)
   ├── linear:  W_lin ───────────────────────┐
   └── MLP:     W1, b1 → ReLU → W2, b2 ──────┤ add
                                             ▼
          HORIZON values → undo normalisation → forecast
```

1. **Sliding windows:** the series is cut into pairs of the past `context` values and the next `horizon` values.
2. **Per-window normalisation:** the model learns shapes rather than levels.
3. **Model:** a linear path catches trends and cycles (like DLinear and NLinear), and a one-hidden-layer MLP adds non-linear patterns.
4. **Training:** mean squared error, backpropagation written by hand, Adam with bias correction, and gradient clipping.
5. **Selection:** the epoch with the best validation loss is kept (early stopping).

## Project structure

```
tsfm/
├── tsfm/
│   ├── data.py         # CSV loading, sliding windows, per-window normalisation
│   ├── model.py        # linear + MLP network, forward/backward pass, JSON save/load
│   ├── optim.py        # Adam optimiser, gradient clipping
│   ├── evaluation.py   # baselines, metrics (MAE/RMSE/WAPE), reports, text charts
│   └── cli.py          # make-data / train / evaluate / forecast commands
├── tests/              # unit tests + end-to-end CLI test
└── pyproject.toml
```

## Results on the demo data

| Method | Test MAE |
|---|---|
| **tsfm** | **1.37** |
| seasonal naive (season 24) | 3.13 |
| naive (repeat last value) | 8.53 |

The demo series has noise with a standard deviation of 1.5, so the best MAE any model can reach is about 1.2.
Training takes about a minute on one CPU core.

## Development

```bash
pip install pytest ruff
pytest -q        # 15 tests
ruff check .
```
