"""Analysis and plotting for experiment results.

Usage:
    python3 -m experiments.analysis
"""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load_csv_path(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_csv(filename: str) -> list[dict]:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        print(f"[skip] {filename} not found")
        return []
    return load_csv_path(path)


def config_suptitle(sample_row: dict) -> str:
    """Build a short config line from the first data row (metadata columns)."""
    parts: list[str] = []
    if sample_row.get("time_limit_s") not in (None, ""):
        parts.append(f"time={sample_row['time_limit_s']}s")
    if sample_row.get("num_configs") not in (None, ""):
        parts.append(f"configs={sample_row['num_configs']}")
    if sample_row.get("num_positions") not in (None, ""):
        parts.append(f"positions={sample_row['num_positions']}")
    if sample_row.get("use_quiescence") not in (None, ""):
        parts.append(f"quiescence={sample_row['use_quiescence']}")
    if sample_row.get("use_tt") not in (None, ""):
        parts.append(f"tt={sample_row['use_tt']}")
    if sample_row.get("depth") not in (None, ""):
        parts.append(f"depth={sample_row['depth']}")
    if sample_row.get("num_games") not in (None, ""):
        parts.append(f"games/step={sample_row['num_games']}")
    return " | ".join(parts)


def _aggregate_competition_games(data: list[dict]):
    wins = defaultdict(int)
    draws = defaultdict(int)
    losses = defaultdict(int)
    scores = defaultdict(int)
    games = defaultdict(int)

    for row in data:
        white = row["white"]
        black = row["black"]
        winner = row["winner_heuristic"]

        games[white] += 1
        games[black] += 1

        if winner == "Draw":
            draws[white] += 1
            draws[black] += 1
            scores[white] += 1
            scores[black] += 1
        else:
            wins[winner] += 1
            loser = black if winner == white else white
            losses[loser] += 1
            scores[winner] += 3

    heuristics = sorted(games.keys())
    if not heuristics:
        return None
    win_rate = [100.0 * wins[h] / games[h] if games[h] else 0.0 for h in heuristics]
    score_vals = [scores[h] for h in heuristics]
    return heuristics, win_rate, score_vals


def plot_heuristics_competition() -> None:
    """One PNG per per-game competition CSV (excludes summary files)."""
    import matplotlib.pyplot as plt
    import numpy as np

    paths = sorted(
        p
        for p in glob.glob(os.path.join(RESULTS_DIR, "heuristics_competition_*.csv"))
        if "summary" not in os.path.basename(p)
    )
    if not paths:
        legacy = os.path.join(RESULTS_DIR, "heuristics_competition.csv")
        if os.path.isfile(legacy):
            paths = [legacy]
        else:
            print("[skip] no heuristics_competition*.csv")
            return

    for path in paths:
        data = load_csv_path(path)
        if not data:
            continue
        agg = _aggregate_competition_games(data)
        if agg is None:
            continue
        heuristics, win_rate, score_vals = agg
        st = config_suptitle(data[0])

        x = np.arange(len(heuristics))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].bar(x, score_vals, color="#16a085")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(heuristics)
        axes[0].set_title("Tournament Score (3/1/0)")
        axes[0].set_ylabel("Score")
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(x, win_rate, color="#8e44ad")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(heuristics)
        axes[1].set_title("Win Rate")
        axes[1].set_ylabel("Win Rate (%)")
        axes[1].set_ylim(0, 100)
        axes[1].grid(axis="y", alpha=0.3)

        if st:
            fig.suptitle(st, fontsize=10, y=1.02)
        fig.tight_layout()
        base, _ = os.path.splitext(os.path.basename(path))
        out = os.path.join(RESULTS_DIR, f"{base}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close(fig)


def plot_minimax_vs_alphabeta() -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "minimax_vs_alphabeta_*.csv")))
    if not paths:
        legacy = os.path.join(RESULTS_DIR, "minimax_vs_alphabeta.csv")
        paths = [legacy] if os.path.isfile(legacy) else []

    if not paths:
        print("[skip] no minimax_vs_alphabeta*.csv")
        return

    for path in paths:
        data = load_csv_path(path)
        if not data:
            continue

        positions = [int(r["position"]) for r in data]
        mm_nodes = [int(float(r["minimax_nodes"])) for r in data]
        ab_nodes = [int(float(r["alphabeta_nodes"])) for r in data]

        x = np.arange(len(positions))
        width = 0.36
        st = config_suptitle(data[0])

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar(x - width / 2, mm_nodes, width, label="Minimax", color="#d35400")
        ax.bar(x + width / 2, ab_nodes, width, label="Alpha-Beta", color="#1f77b4")

        ax.set_xlabel("Sampled Position")
        ax.set_ylabel("Nodes Expanded")
        ax.set_title("Minimax vs Alpha-Beta: Nodes Expanded")
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{p}" for p in positions])
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        for i, (mm, ab) in enumerate(zip(mm_nodes, ab_nodes)):
            if mm > 0:
                reduction = (1 - ab / mm) * 100
                ax.text(i, max(mm, ab) * 1.02, f"-{reduction:.0f}%", ha="center", fontsize=9)

        if st:
            fig.suptitle(st, fontsize=10, y=1.03)
        fig.tight_layout()
        base, _ = os.path.splitext(os.path.basename(path))
        out = os.path.join(RESULTS_DIR, f"{base}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close(fig)


def plot_depth_vs_time() -> None:
    import matplotlib.pyplot as plt

    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "depth_vs_time_*.csv")))
    if not paths:
        legacy = os.path.join(RESULTS_DIR, "depth_vs_time.csv")
        paths = [legacy] if os.path.isfile(legacy) else []

    if not paths:
        print("[skip] no depth_vs_time*.csv")
        return

    for path in paths:
        data = load_csv_path(path)
        if not data:
            continue

        time_limits = [float(r["time_limit_s"]) for r in data]
        avg_depth = [float(r["avg_depth"]) for r in data]
        avg_nodes = [float(r["avg_nodes"]) for r in data]
        st = config_suptitle(data[0])

        fig, ax1 = plt.subplots(figsize=(10, 6))

        ax1.plot(time_limits, avg_depth, "o-", color="#2e86de", linewidth=2, markersize=7)
        ax1.set_xlabel("Time Limit (s)")
        ax1.set_ylabel("Average Depth", color="#2e86de")
        ax1.tick_params(axis="y", labelcolor="#2e86de")
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(time_limits, avg_nodes, "s--", color="#e67e22", linewidth=2, markersize=6)
        ax2.set_ylabel("Average Nodes", color="#e67e22")
        ax2.tick_params(axis="y", labelcolor="#e67e22")

        ax1.set_title("Depth and Nodes vs Time Limit")
        if st:
            fig.suptitle(st, fontsize=10, y=1.03)
        fig.tight_layout()
        base, _ = os.path.splitext(os.path.basename(path))
        out = os.path.join(RESULTS_DIR, f"{base}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close(fig)


def plot_heuristic_depth_profile() -> None:
    """2x2 bar charts: eval cost, depth, main vs Q nodes, TT hits."""
    import matplotlib.pyplot as plt
    import numpy as np

    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "heuristic_depth_profile_*.csv")))
    if not paths:
        legacy = os.path.join(RESULTS_DIR, "heuristic_depth_profile.csv")
        paths = [legacy] if os.path.isfile(legacy) else []

    if not paths:
        print("[skip] no heuristic_depth_profile*.csv")
        return

    for path in paths:
        data = load_csv_path(path)
        if not data:
            continue

        labels = [r["heuristic"] for r in data]
        eval_us = [float(r["avg_eval_us"]) for r in data]
        depths = [float(r["avg_depth"]) for r in data]
        nodes = [float(r["avg_nodes"]) for r in data]
        qnodes = [float(r.get("avg_quiescence_nodes", 0)) for r in data]
        tt_hits = [float(r.get("avg_tt_hits", 0)) for r in data]
        st = config_suptitle(data[0])

        x = np.arange(len(labels))
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        axes[0, 0].bar(x, eval_us, color="#2980b9")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(labels)
        axes[0, 0].set_title("Leaf eval time (µs)")
        axes[0, 0].set_ylabel("µs")
        axes[0, 0].grid(axis="y", alpha=0.3)

        axes[0, 1].bar(x, depths, color="#27ae60")
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(labels)
        axes[0, 1].set_title("Avg depth reached (ID)")
        axes[0, 1].set_ylabel("Depth")
        axes[0, 1].grid(axis="y", alpha=0.3)

        w = 0.35
        axes[1, 0].bar(x - w / 2, nodes, w, label="main nodes", color="#e67e22")
        axes[1, 0].bar(x + w / 2, qnodes, w, label="quiescence", color="#9b59b6")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(labels)
        axes[1, 0].set_title("Avg nodes (main vs quiescence)")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(axis="y", alpha=0.3)

        axes[1, 1].bar(x, tt_hits, color="#16a085")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(labels)
        axes[1, 1].set_title("Avg TT hits per run")
        axes[1, 1].set_ylabel("Hits")
        axes[1, 1].grid(axis="y", alpha=0.3)

        if st:
            fig.suptitle(st, fontsize=10, y=1.01)
        fig.tight_layout()
        base, _ = os.path.splitext(os.path.basename(path))
        out = os.path.join(RESULTS_DIR, f"{base}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close(fig)


def plot_competition_score_vs_time() -> None:
    """If multiple summary CSVs share q/tt/configs, plot score vs time_limit per heuristic."""
    import matplotlib.pyplot as plt

    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "heuristics_competition_summary_*.csv")))
    if len(paths) < 2:
        return

    by_group: dict[tuple[str, str, str], list[tuple[str, list[dict]]]] = defaultdict(list)
    for path in paths:
        rows = load_csv_path(path)
        if not rows:
            continue
        r0 = rows[0]
        q = str(r0.get("use_quiescence", ""))
        tt = str(r0.get("use_tt", ""))
        nc = str(r0.get("num_configs", ""))
        key = (q, tt, nc)
        by_group[key].append((path, rows))

    for (q, tt, nc), file_rows in by_group.items():
        if len(file_rows) < 2:
            continue

        series: dict[str, dict[float, int]] = defaultdict(dict)
        times_set: set[float] = set()
        for _path, rows in file_rows:
            tl = float(rows[0].get("time_limit_s", 0))
            times_set.add(tl)
            for row in rows:
                h = row["heuristic"]
                series[h][tl] = int(float(row["score"]))

        times = sorted(times_set)
        if len(times) < 2:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))
        for h in sorted(series.keys()):
            ys = [series[h].get(t, 0) for t in times]
            ax.plot(times, ys, "o-", linewidth=2, markersize=6, label=h)

        ax.set_xlabel("Time limit (s)")
        ax.set_ylabel("Tournament score (3/1/0)")
        ax.set_title(f"Score vs time (quiescence={q}, tt={tt}, configs={nc})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.join(RESULTS_DIR, f"heuristics_competition_score_vs_time_q{q}_tt{tt}_c{nc}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close(fig)


def generate_all() -> None:
    print("\nGenerating analysis plots...")
    plot_heuristics_competition()
    plot_competition_score_vs_time()
    plot_minimax_vs_alphabeta()
    plot_depth_vs_time()
    plot_heuristic_depth_profile()
    print("\nAnalysis complete.")


if __name__ == "__main__":
    generate_all()
