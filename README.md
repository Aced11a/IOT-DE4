# Desk Activity Monitor

Coursework for DESE71003 Sensing & Internet of Things. The system records keyboard, mouse
and camera signals on one Windows computer, turns them into per-minute features, classifies
each minute as study or play with a small neural network, and reminds the user when play
runs too long. Everything runs locally.

## Contents

| Path | What it is |
| --- | --- |
| `src/collect/` | Collector: keyboard and mouse listeners, one camera frame per minute, foreground process, all written to SQLite |
| `src/features/` | Raw tables to one row of features per minute |
| `src/model/` | Training, evaluation and per-minute prediction (MLP on 3-minute windows) |
| `src/dashboard/` | Local web dashboard: Sense, Store, Features, Model, Act |
| `validation/` | Code for the analyses and figures in the report |
| `tools/export_public_dataset.py` | How the public copy of the data set was made |
| `data/iot_public.sqlite3` | The 7 recorded sessions (4 days, 416 whole minutes) |
| `data/models/` | Trained models; the dashboard uses `mlp_all.pt` |

## Data and privacy

`data/iot_public.sqlite3` is a copy of the recorded database with the typing made
unreadable:

- `key_events` keeps which keys were pressed in each minute and how long each was held.
  The press and release times are removed and the rows of each minute are in random order,
  so the order of typing cannot be read back.
- Camera frames are not published. `camera_obs` holds only numbers (face box, emotion scores).
- All other tables are unchanged. `features_1min` and `predictions` were computed from the
  raw recording, so they match the report. Recomputing features from the public copy
  reproduces the keyboard counts and ratios but not `kb_idle_ratio`, which needs press times.
  For the same reason the key-interval figure of `validation/timeseries_figures.py` cannot be
  reproduced from the public copy; its other figures can.

The weekly overview of the dashboard fills three days without recordings with simulated
data; these days are hatched and labelled "Simulated".

## Setup

Windows, Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install hsemotion-onnx==0.3.1 --no-deps
pip install torch
```

## Run

Dashboard on the recorded data (open http://127.0.0.1:8000):

```
python -m src.dashboard.server --db data/iot_public.sqlite3
```

The Sense page has a `Start collecting` button; what it records goes to `data/live/`, never
into the data set. The `Demo | Live` switch chooses between the recorded data and the
session being collected.

Model:

```
python -m src.model.evaluate --db data/iot_public.sqlite3
python -m src.model.train --db data/iot_public.sqlite3
```

Figures and analyses (written to `validation/figures/` and `validation/results/`):

```
python -m validation.timeseries_figures --db data/iot_public.sqlite3
python -m validation.feature_ablation --db data/iot_public.sqlite3
python -m validation.window_length --db data/iot_public.sqlite3
python -m validation.label_agreement --db data/iot_public.sqlite3
```

Collecting a new labelled session (writes to `data/iot.sqlite3`):

```
python -m src.collect.collector study
```
