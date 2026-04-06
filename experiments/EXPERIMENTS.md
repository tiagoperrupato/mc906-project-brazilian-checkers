# Experiments Guide

This document describes the current experimental pipeline, output files, and interpretation.

## Available Experiments

The runner currently supports four experiments:

1. `heuristics_competition`
2. `minimax_vs_ab`
3. `depth_vs_time`
4. `heuristic_depth_profile`

## Run Experiments

From `project-1-checkers/`:

```bash
python3 -m experiments.runner
```

With `--experiment all`, every experiment that applies runs in one invocation: **competition** and **heuristic_depth_profile** each use the same resolved `--time` list (default a single `1.0s` step); **depth_vs_time** still uses its built-in time sweep; **minimax_vs_ab** ignores `--time`.

Run a specific experiment:

```bash
python3 -m experiments.runner --experiment heuristics_competition --configs 20 --time 1.0
python3 -m experiments.runner --experiment heuristics_competition --time 0.5 --time 1.0 --time 2.0
python3 -m experiments.runner --experiment heuristics_competition --no-tt --no-quiescence
python3 -m experiments.runner --experiment minimax_vs_ab --depth 4
python3 -m experiments.runner --experiment depth_vs_time --games 5
python3 -m experiments.runner --experiment heuristic_depth_profile --time 0.5 --configs 12
```

## CLI Arguments

- `--experiment`: `heuristics_competition` | `minimax_vs_ab` | `depth_vs_time` | `heuristic_depth_profile` | `all`
- `--games`: games per time limit step for `depth_vs_time` (default: `5`)
- `--configs`: total board configs for competitions and minimum position count for `heuristic_depth_profile` (default: `20`)
- `--time SEC`: time budget per move (seconds). **Repeat** for several runs: applies to `heuristics_competition` and `heuristic_depth_profile` (one CSV pair / profile file per value). Default if omitted: `1.0`. Ignored by `depth_vs_time` (fixed sweep) and `minimax_vs_ab`.
- `--depth`: fixed depth for `minimax_vs_ab` (default: `4`)
- `--quiescence` / `--no-quiescence`: enable or disable quiescence in all experiments that use alpha-beta (default: on)
- `--tt` / `--no-tt`: enable or disable the transposition table (default: on)

## Output CSV Files

Generated in `experiments/results/`. Filenames include a **slug** with run settings so runs do not overwrite each other.

| Pattern | Contents |
|---------|----------|
| `heuristics_competition_time{t}_q{0\|1}_tt{0\|1}_c{n}.csv` | One row per game |
| `heuristics_competition_summary_time{t}_q{0\|1}_tt{0\|1}_c{n}.csv` | Wins / losses / draws / score per heuristic |
| `minimax_vs_alphabeta_d{d}_q{0\|1}_tt{0\|1}.csv` | Per sampled position |
| `depth_vs_time_q{0\|1}_tt{0\|1}_g{g}.csv` | One row per swept time limit |
| `heuristic_depth_profile_time{t}_q{0\|1}_tt{0\|1}_n{n}.csv` | One row per heuristic |

`time` in filenames uses `p` instead of `.` (e.g. `1p0` = 1.0s).

**Row metadata (repeated on every row where applicable):** `experiment`, `use_quiescence`, `use_tt`, plus experiment-specific fields such as `time_limit_s`, `num_configs`, `num_positions`, `depth`, `num_games`.

Legacy fixed names (`heuristics_competition.csv`, etc.) are no longer written by the runner; `experiments.analysis` still loads them if present for plotting.

## Analysis Plots

Generate plots for available CSV files:

```bash
MPLBACKEND=Agg python3 -m experiments.analysis
```

The analysis script **globs** slotted CSVs and writes **one PNG per matching CSV** (same basename). It also falls back to legacy filenames when no slotted file exists.

Typical outputs:

- `heuristics_competition_*.png` — tournament score and win rate; suptitle shows config when columns exist
- `heuristics_competition_score_vs_time_q*_tt*_c*.png` — optional, only when **two or more** summary CSVs share the same `q`, `tt`, and `num_configs` but different `time_limit_s`
- `minimax_vs_alphabeta_*.png`
- `depth_vs_time_*.png`
- `heuristic_depth_profile_*.png` — 2×2 panel: leaf eval µs, avg depth, main vs quiescence nodes, TT hits

## Heuristics Competition Details

- Discovers all callables named `heuristic_*` from `ai/heuristics.py`
- Builds all pairwise matchups
- Plays 2 games per matchup per configuration (color swap fairness)
- **One starting position per config:** For each `(num_men, num_kings)` configuration, the runner samples a single board (standard start for `12 men, 0 kings`, otherwise one random valid layout). That same position is reused for every pairwise matchup in that config so all heuristics are compared on identical setups. Each game still begins from a **copy** of that template so play does not mutate the shared layout.
- If no valid random board can be sampled after many attempts, the entire config is skipped (logged once; no rows for those scheduled games).
- Uses scoring `3/1/0` (win/draw/loss)
- Uses game draw logic from `Game` (currently 40 half-moves without capture)
- Uses one standard opening plus random valid generated boards (piece counts chosen by `generate_board_configurations`)

### Extra telemetry now exported

Each game row includes additional search diagnostics:

- `white_q_nodes`, `black_q_nodes`
- `white_tt_hits`, `black_tt_hits`
- `white_tt_cutoffs`, `black_tt_cutoffs`

## Minimax vs Alpha-Beta Details

- Samples positions from an H3 self-play game (respects `--tt` / `--quiescence`).
- Compares fixed-depth Minimax vs fixed-cap Alpha-Beta.
- Reports node counts, runtime, and reduction percent.
- Also reports Alpha-Beta quiescence and TT activity columns.

## Depth vs Time Details

- Uses time limits `[0.1, 0.25, 0.5, 1.0, 2.0]` (not the `--time` list).
- Reports average depth and average nodes over `--games`.
- Respects `--tt` / `--quiescence`.
- Useful for speed scaling under fixed budget.

## Heuristic Depth Profile Details

This experiment isolates heuristic cost vs search behavior:

- Measures average raw evaluation time per heuristic (microseconds).
- Runs alpha-beta under the same time budget for each heuristic (per `--time` value when repeated).
- Reports average depth, nodes, quiescence nodes, and TT hits.
- Respects `--tt` / `--quiescence`.

This is the best place to compare the speed-vs-complexity tradeoff across `H1`..`H4`.
