# Brazilian Checkers — Adversarial Search Agent

Brazilian Checkers (Damas Brasileiras) AI for MC906 using adversarial search with a modernized engine:

- Iterative-deepening Alpha-Beta
- Multi-level move ordering (PV/TT, captures, killer, history)
- Quiescence search
- Transposition table with Zobrist hashing
- Four heuristic levels (`H1` to `H4`)
- GUI play and headless experiment pipeline

# Authors
- Adriano Ribeiro Franulovic Campos
- Andrei Quaresma Pinto
- Matheus Ferracciú Scatolin
- Pietro Fernandes Magaldi
- Tiago Perrupato Antunes

## Documentation

Detailed project documentation:

- Experiment usage details: [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md)

## Project Structure

```bash
project-1-checkers/
├── main.py
├── board.py
├── move.py
├── game.py
├── ai/
│   ├── alphabeta.py
│   ├── minimax.py
│   ├── heuristics.py
│   ├── stats.py
│   └── transposition.py
├── gui/
│   ├── renderer.py
│   └── input_handler.py
├── experiments/
│   ├── runner.py
│   ├── analysis.py
│   ├── EXPERIMENTS.md
│   └── results/
└── docs/
    ├── Current-Agent-Architecture.md
    └── Heuristics-and-Search-Deep-Dive.md
```

## Setup

Prerequisites:

- Python 3.10+
- pip

Install dependencies:

```bash
pip install -r requirements.txt
```

If your system Python is externally managed, use the project venv:

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Run the Application

From `project-1-checkers/`:

```bash
python3 main.py
```

### GUI Modes

- `human_vs_ai`
- `ai_vs_ai`
- `human_vs_human`

Examples:

```bash
python3 main.py --mode human_vs_ai --heuristic h3 --time 1.0
python3 main.py --mode ai_vs_ai --white-heuristic h2 --black-heuristic h4 --time 0.5
python3 main.py --mode human_vs_human
```

### Search Toggles

```bash
python3 main.py --mode human_vs_ai --heuristic h4 --quiescence --tt
python3 main.py --mode human_vs_ai --heuristic h4 --no-quiescence --no-tt
```

### Controls

- Left click: select piece then destination
- `R`: restart
- `Q`: quit

## CLI Reference (`main.py`)

| Argument | Values | Default | Description |
| --- | --- | --- | --- |
| `--mode` | `human_vs_ai`, `ai_vs_ai`, `human_vs_human` | menu | Game mode |
| `--heuristic` | `h1`, `h2`, `h3`, `h4` | `h3` | AI heuristic for `human_vs_ai` |
| `--white-heuristic` | `h1`, `h2`, `h3`, `h4` | `h1` | White heuristic in `ai_vs_ai` |
| `--black-heuristic` | `h1`, `h2`, `h3`, `h4` | `h3` | Black heuristic in `ai_vs_ai` |
| `--time` | float | `1.0` | Time budget per AI move (seconds) |
| `--quiescence` / `--no-quiescence` | flag | on | Enable/disable quiescence search |
| `--tt` / `--no-tt` | flag | on | Enable/disable transposition table |

## Rules and Engine Notes

- Captures are mandatory.
- Maximum-capture filtering is enforced.
- Men capture forward and backward.
- Kings are flying kings.
- Draw by no capture uses **40 half-moves** (20 per player).

## Heuristics Summary

- `H1`: material baseline
- `H2`: material + piece-square tables
- `H3`: positional (mobility, back rank, advancement)
- `H4`: structural + phase-aware (support/threat/sieve/edge + dynamic weighting + endgame chase)

See deep dive in [`docs/Heuristics-and-Search-Deep-Dive.md`](docs/Heuristics-and-Search-Deep-Dive.md).

## Experiments

Headless benchmarks live under `experiments/`. Full detail: [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md).

### CLI Reference (`python3 -m experiments.runner`)

| Argument | Values | Default | Description |
| --- | --- | --- | --- |
| `--experiment` | `heuristics_competition`, `minimax_vs_ab`, `depth_vs_time`, `heuristic_depth_profile`, `all` | `all` | Which benchmark to run |
| `--configs` | int | `20` | Board configs for **competition**; minimum position count for **heuristic_depth_profile** |
| `--time` | float (repeatable) | `1.0` (once) | Seconds per move; pass multiple times for several runs (**competition** + **profile** only). Ignored by **depth_vs_time** (fixed sweep) and **minimax_vs_ab** |
| `--games` | int | `5` | Self-play games per step in **depth_vs_time** |
| `--depth` | int | `4` | Fixed search depth for **minimax_vs_ab** |
| `--quiescence` / `--no-quiescence` | flag | on | Enable/disable quiescence in any experiment that uses alpha-beta |
| `--tt` / `--no-tt` | flag | on | Enable/disable transposition table in those experiments |

Run all experiments (default time budget **1.0s** per move where applicable):

```bash
python3 -m experiments.runner --experiment all
```

Run only the heuristics tournament, or several time budgets (one CSV pair per `--time`):

```bash
python3 -m experiments.runner --experiment heuristics_competition --configs 20 --time 1.0
python3 -m experiments.runner --experiment heuristics_competition --time 0.5 --time 1.0 --time 2.0
```

Match the GUI: disable quiescence and/or the transposition table for any experiment that uses alpha-beta:

```bash
python3 -m experiments.runner --experiment heuristics_competition --no-quiescence --no-tt
```

Generate plots from whatever CSVs are in `experiments/results/` (slotted names preferred; legacy fixed names still work):

```bash
MPLBACKEND=Agg python3 -m experiments.analysis
```

**Outputs:** CSVs and PNGs go to `experiments/results/`. New runs use **slotted filenames** (e.g. `heuristics_competition_time1p0_q1_tt1_c20.csv`) so settings do not overwrite each other; each row includes run metadata (`experiment`, `use_quiescence`, `use_tt`, etc.). Plots use the same basename as their CSV and show a config **suptitle** when metadata columns exist.
