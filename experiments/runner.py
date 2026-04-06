"""Headless experiment runner for comparative evaluation.

Supported experiments:
- heuristics_competition: all-vs-all (slotted CSVs per time / TT / quiescence / configs)
- minimax_vs_ab: node comparison at fixed depth
- depth_vs_time: depth/nodes vs time sweep (slotted by TT / quiescence / games)
- heuristic_depth_profile: eval cost vs search stats (slotted per time / flags / positions)

Usage examples:
    python3 -m experiments.runner
    python3 -m experiments.runner --experiment heuristics_competition --configs 12 --time 1.0
    python3 -m experiments.runner --experiment heuristics_competition --time 0.5 --time 1.0
    python3 -m experiments.runner --experiment heuristics_competition --no-tt
    python3 -m experiments.runner --experiment minimax_vs_ab --depth 4
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import random
import sys
import time
from collections import defaultdict

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from board import (
    BLACK,
    BLACK_KING,
    BLACK_MAN,
    BOARD_SIZE,
    EMPTY,
    WHITE,
    WHITE_KING,
    WHITE_MAN,
    Board,
)
from game import Game
from ai.alphabeta import alphabeta_iterative_deepening
from ai.heuristics import heuristic_h3
import ai.heuristics as heuristics_module
from ai.minimax import minimax_decision
from ai.stats import SearchStats

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ------------------------------------------------------------------ #
#  Run metadata and filename slugs                                    #
# ------------------------------------------------------------------ #


def time_slug(t: float) -> str:
    """Stable token for filenames, e.g. 1.0 -> 1p0, 0.25 -> 0p25."""
    s = f"{t:.6f}".rstrip("0").rstrip(".")
    if not s:
        s = "0"
    return s.replace(".", "p")


def add_run_metadata(
    row: dict,
    *,
    experiment: str,
    use_quiescence: bool,
    use_tt: bool,
    **extra: float | int | str | None,
) -> dict:
    """Merge standard experiment config into a CSV row (extra keys skip None)."""
    out = {
        **row,
        "experiment": experiment,
        "use_quiescence": int(use_quiescence),
        "use_tt": int(use_tt),
    }
    for k, v in extra.items():
        if v is not None:
            out[k] = v
    return out


def slug_heuristics_competition(time_limit_s: float, use_quiescence: bool, use_tt: bool, num_configs: int) -> str:
    return f"time{time_slug(time_limit_s)}_q{int(use_quiescence)}_tt{int(use_tt)}_c{num_configs}"


def slug_depth_vs_time(use_quiescence: bool, use_tt: bool, num_games: int) -> str:
    return f"q{int(use_quiescence)}_tt{int(use_tt)}_g{num_games}"


def slug_heuristic_depth_profile(
    time_limit_s: float, use_quiescence: bool, use_tt: bool, num_positions: int
) -> str:
    return f"time{time_slug(time_limit_s)}_q{int(use_quiescence)}_tt{int(use_tt)}_n{num_positions}"


def slug_minimax_vs_alphabeta(depth: int, use_quiescence: bool, use_tt: bool) -> str:
    return f"d{depth}_q{int(use_quiescence)}_tt{int(use_tt)}"


# ------------------------------------------------------------------ #
#  Random board generation and configuration selection                #
# ------------------------------------------------------------------ #

def generate_random_board(num_men: int = 6, num_kings: int = 1) -> Board | None:
    """Generate a random valid board with balanced pieces for both sides."""
    dark_squares = [
        (r, c)
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if (r + c) % 2 == 0
    ]

    for _ in range(100):
        grid = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        random.shuffle(dark_squares)

        white_men_placed = 0
        white_kings_placed = 0
        for r, c in dark_squares:
            if white_men_placed < num_men and r < BOARD_SIZE - 1:
                grid[r][c] = WHITE_MAN
                white_men_placed += 1
        for r, c in dark_squares:
            if white_kings_placed < num_kings and grid[r][c] == EMPTY:
                grid[r][c] = WHITE_KING
                white_kings_placed += 1

        if white_men_placed < num_men or white_kings_placed < num_kings:
            continue

        black_men_placed = 0
        black_kings_placed = 0
        for r, c in dark_squares:
            if black_men_placed < num_men and r > 0 and grid[r][c] == EMPTY:
                grid[r][c] = BLACK_MAN
                black_men_placed += 1
        for r, c in dark_squares:
            if black_kings_placed < num_kings and grid[r][c] == EMPTY:
                grid[r][c] = BLACK_KING
                black_kings_placed += 1

        if black_men_placed < num_men or black_kings_placed < num_kings:
            continue

        board = Board(grid)
        if is_valid_board(board):
            return board

    return None


def is_valid_board(board: Board) -> bool:
    """Check if a board state is valid and playable."""
    if not board.has_pieces(WHITE) or not board.has_pieces(BLACK):
        return False

    white_moves = board.get_all_moves(WHITE)
    black_moves = board.get_all_moves(BLACK)
    return bool(white_moves and black_moves)


def generate_board_configurations(
    total_configs: int = 12,
    include_standard: bool = True,
    piece_ranges: list[tuple[int, int]] | None = None,
) -> list[tuple[str, int, int]]:
    """Generate board configurations.

    Args:
        total_configs: total number of starting configurations to generate
        include_standard: include standard opening position as one configuration
        piece_ranges: optional candidate list of (num_men, num_kings)

    Returns:
        List of tuples: (description, num_men, num_kings)
    """
    configs: list[tuple[str, int, int]] = []

    if total_configs <= 0:
        return configs

    if include_standard:
        configs.append(("Standard (12 men, 0 kings)", 12, 0))

    if piece_ranges is None:
        piece_ranges = [
            (12, 1), (12, 2), (11, 1), (11, 2),
            (10, 1), (10, 2), (10, 3),
            (9, 1), (9, 2), (9, 3),
            (8, 1), (8, 2), (8, 3), (8, 4),
            (7, 2), (7, 3),
            (6, 1), (6, 2), (6, 3), (6, 4),
            (5, 2), (5, 3), (5, 4), (5, 5),
            (4, 2), (4, 3), (4, 4), (4, 5),
            (3, 3), (3, 4), (3, 5),
            (2, 2), (2, 3), (2, 4),
            (1, 2), (1, 3),
        ]

    random_needed = total_configs - len(configs)
    if random_needed <= 0:
        return configs[:total_configs]

    if random_needed <= len(piece_ranges):
        selected = random.sample(piece_ranges, k=random_needed)
    else:
        selected = list(piece_ranges)
        selected.extend(random.choices(piece_ranges, k=random_needed - len(piece_ranges)))

    for num_men, num_kings in selected:
        configs.append((f"Random ({num_men} men, {num_kings} kings)", num_men, num_kings))

    return configs


def get_board_for_config(num_men: int, num_kings: int) -> Board | None:
    if num_men == 12 and num_kings == 0:
        return Board()
    return generate_random_board(num_men=num_men, num_kings=num_kings)


# ------------------------------------------------------------------ #
#  Common gameplay helpers                                            #
# ------------------------------------------------------------------ #

def run_single_game(
    white_agent,
    black_agent,
    initial_board: Board | None = None,
) -> dict:
    """Run a single game and return result metadata."""
    game = Game(board=initial_board)
    move_count = 0

    while not game.is_over:
        if game.current_player == WHITE:
            move = white_agent(game.board, WHITE)
        else:
            move = black_agent(game.board, BLACK)

        if move is None:
            break

        game.make_move(move)
        move_count += 1

    return {
        "result": game.result_str(),
        "winner": game.winner,
        "total_moves": move_count,
        "is_draw": game.is_draw,
    }


def make_alphabeta_agent(
    heuristic,
    time_limit: float,
    stats: SearchStats,
    *,
    use_quiescence: bool = True,
    use_tt: bool = True,
):
    """Create an alpha-beta agent callable."""

    def agent(board: Board, player: int):
        move, _ = alphabeta_iterative_deepening(
            board,
            player,
            heuristic,
            time_limit,
            stats,
            use_quiescence=use_quiescence,
            use_tt=use_tt,
        )
        return move

    return agent


def discover_heuristics() -> list[tuple[str, callable]]:
    """Discover all heuristic_* callables from ai.heuristics."""
    discovered: list[tuple[str, callable]] = []
    for name, func in sorted(vars(heuristics_module).items()):
        if not name.startswith("heuristic_"):
            continue
        if not callable(func):
            continue
        label = name.replace("heuristic_", "").upper()
        discovered.append((label, func))

    if not discovered:
        raise RuntimeError("No heuristic_* functions found in ai.heuristics")

    return discovered


# ------------------------------------------------------------------ #
#  Experiment: Heuristics competition                                 #
# ------------------------------------------------------------------ #

def experiment_heuristics_competition(
    num_configs: int = 12,
    time_limits: list[float] | None = None,
    *,
    use_quiescence: bool = True,
    use_tt: bool = True,
) -> list[str]:
    """Run all-vs-all heuristic competition for each board configuration.

    For each time limit in ``time_limits``, writes a separate pair of CSV files.
    For each board configuration:
    - One template position per (num_men, num_kings); reused for all matchups.
    - Two games per matchup (color swap).

    Returns:
        Paths to per-game CSVs written (one path per time limit run).
    """
    if time_limits is None:
        time_limits = [1.0]

    heuristics = discover_heuristics()
    heuristic_labels = [h[0] for h in heuristics]
    matchups = list(itertools.combinations(heuristics, 2))
    configs = generate_board_configurations(total_configs=num_configs, include_standard=True)

    out_paths: list[str] = []

    for time_limit in time_limits:
        print(f"\n{'=' * 64}")
        print("Experiment: Heuristics Competition (All-vs-All)")
        print(
            f"Total configs: {num_configs} | Matchups/config: 2 games | "
            f"Time/move: {time_limit}s | quiescence={use_quiescence} | tt={use_tt}"
        )
        print(f"{'=' * 64}")

        slug = slug_heuristics_competition(time_limit, use_quiescence, use_tt, num_configs)
        csv_path = os.path.join(RESULTS_DIR, f"heuristics_competition_{slug}.csv")
        summary_csv_path = os.path.join(RESULTS_DIR, f"heuristics_competition_summary_{slug}.csv")

        results: list[dict] = []
        game_id = 1
        wins = defaultdict(int)
        losses = defaultdict(int)
        draws = defaultdict(int)
        score = defaultdict(int)

        print(f"Detected heuristics: {', '.join(heuristic_labels)}")
        print(f"Total matchups per config: {len(matchups)}")

        for cfg_idx, (cfg_desc, num_men, num_kings) in enumerate(configs):
            print(f"\nConfig {cfg_idx + 1}/{len(configs)}: {cfg_desc}")

            template: Board | None = None
            for _ in range(100):
                template = get_board_for_config(num_men, num_kings)
                if template is not None:
                    break
            if template is None:
                skipped = len(matchups) * 2
                print(f"  SKIPPED config ({skipped} games): could not sample a valid board")
                game_id += skipped
                continue

            for (name_a, h_a), (name_b, h_b) in matchups:
                for game_idx in range(2):
                    initial_board = template.copy()

                    stats_w = SearchStats()
                    stats_b = SearchStats()

                    if game_idx % 2 == 0:
                        white_name, white_h = name_a, h_a
                        black_name, black_h = name_b, h_b
                    else:
                        white_name, white_h = name_b, h_b
                        black_name, black_h = name_a, h_a

                    white_agent = make_alphabeta_agent(
                        white_h, time_limit, stats_w,
                        use_quiescence=use_quiescence, use_tt=use_tt,
                    )
                    black_agent = make_alphabeta_agent(
                        black_h, time_limit, stats_b,
                        use_quiescence=use_quiescence, use_tt=use_tt,
                    )

                    start = time.time()
                    result = run_single_game(white_agent, black_agent, initial_board=initial_board)
                    elapsed = time.time() - start

                    if result["winner"] == WHITE:
                        winner_h = white_name
                        loser_h = black_name
                    elif result["winner"] == BLACK:
                        winner_h = black_name
                        loser_h = white_name
                    else:
                        winner_h = "Draw"
                        loser_h = None

                    if winner_h == "Draw":
                        draws[white_name] += 1
                        draws[black_name] += 1
                        score[white_name] += 1
                        score[black_name] += 1
                    else:
                        wins[winner_h] += 1
                        losses[loser_h] += 1
                        score[winner_h] += 3

                    result_str = f"{winner_h} wins" if winner_h != "Draw" else "Draw"
                    print(
                        f"  Game {game_id}: {white_name:>4} vs {black_name:<4} -> "
                        f"{result_str:<11} ({result['total_moves']:>3} moves, {elapsed:>4.1f}s)"
                    )

                    row = {
                        "game": game_id,
                        "config": cfg_desc,
                        "matchup": f"{name_a} vs {name_b}",
                        "white": white_name,
                        "black": black_name,
                        "winner_heuristic": winner_h,
                        "result": result["result"],
                        "total_moves": result["total_moves"],
                        "white_avg_nodes": round(stats_w.avg_nodes, 1),
                        "black_avg_nodes": round(stats_b.avg_nodes, 1),
                        "white_avg_depth": round(stats_w.avg_depth, 2),
                        "black_avg_depth": round(stats_b.avg_depth, 2),
                        "white_avg_time_ms": round(stats_w.avg_time * 1000, 1),
                        "black_avg_time_ms": round(stats_b.avg_time * 1000, 1),
                        "white_q_nodes": sum(ms.quiescence_nodes for ms in stats_w.move_stats),
                        "black_q_nodes": sum(ms.quiescence_nodes for ms in stats_b.move_stats),
                        "white_tt_hits": sum(ms.tt_hits for ms in stats_w.move_stats),
                        "black_tt_hits": sum(ms.tt_hits for ms in stats_b.move_stats),
                        "white_tt_cutoffs": sum(ms.tt_cutoffs for ms in stats_w.move_stats),
                        "black_tt_cutoffs": sum(ms.tt_cutoffs for ms in stats_b.move_stats),
                        "elapsed_s": round(elapsed, 1),
                    }
                    results.append(
                        add_run_metadata(
                            row,
                            experiment="heuristics_competition",
                            use_quiescence=use_quiescence,
                            use_tt=use_tt,
                            time_limit_s=time_limit,
                            num_configs=num_configs,
                        )
                    )
                    game_id += 1

        if results:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"\nResults saved to {csv_path}")
            out_paths.append(csv_path)

        summary_rows = [
            add_run_metadata(
                {
                    "heuristic": h,
                    "wins": wins[h],
                    "losses": losses[h],
                    "draws": draws[h],
                    "score": score[h],
                },
                experiment="heuristics_competition",
                use_quiescence=use_quiescence,
                use_tt=use_tt,
                time_limit_s=time_limit,
                num_configs=num_configs,
            )
            for h in heuristic_labels
        ]
        with open(summary_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Summary saved to {summary_csv_path}")

        print(f"\n{'=' * 64}")
        print(f"HEURISTICS COMPETITION SUMMARY (time={time_limit}s)")
        print(f"{'=' * 64}")
        print(f"{'Heuristic':<12} {'Wins':<8} {'Losses':<8} {'Draws':<8} {'Score':<8}")
        print(f"{'-' * 64}")
        for h in heuristic_labels:
            print(f"{h:<12} {wins[h]:<8} {losses[h]:<8} {draws[h]:<8} {score[h]:<8}")
        print(f"{'=' * 64}")

    return out_paths


# ------------------------------------------------------------------ #
#  Experiment: Minimax vs Alpha-Beta                                 #
# ------------------------------------------------------------------ #

def experiment_minimax_vs_alphabeta(
    depth: int = 4,
    num_positions: int = 5,
    *,
    use_quiescence: bool = True,
    use_tt: bool = True,
) -> str:
    """Compare nodes expanded by Minimax vs Alpha-Beta at a fixed depth."""
    print(f"\n{'=' * 64}")
    print(
        f"Experiment: Minimax vs Alpha-Beta (depth={depth}, "
        f"quiescence={use_quiescence}, tt={use_tt})"
    )
    print(f"{'=' * 64}")

    slug = slug_minimax_vs_alphabeta(depth, use_quiescence, use_tt)
    csv_path = os.path.join(RESULTS_DIR, f"minimax_vs_alphabeta_{slug}.csv")
    results = []

    game = Game()
    stats_ab = SearchStats()
    sampling_agent = make_alphabeta_agent(
        heuristic_h3, 2.0, stats_ab,
        use_quiescence=use_quiescence, use_tt=use_tt,
    )

    positions: list[Board] = []
    move_count = 0
    while not game.is_over and len(positions) < num_positions:
        if move_count % 5 == 0:
            positions.append(game.board.copy())
        move = sampling_agent(game.board, game.current_player)
        if move is None:
            break
        game.make_move(move)
        move_count += 1

    print(f"Sampled {len(positions)} positions from a {move_count}-move game")

    for idx, board in enumerate(positions):
        stats_mm = SearchStats()
        minimax_decision(board, WHITE, heuristic_h3, depth, stats_mm)
        mm_nodes = stats_mm.total_nodes
        mm_time = stats_mm.avg_time * 1000

        stats_ab2 = SearchStats()
        alphabeta_iterative_deepening(
            board,
            WHITE,
            heuristic_h3,
            60.0,
            stats_ab2,
            max_depth_cap=depth,
            use_quiescence=use_quiescence,
            use_tt=use_tt,
        )
        ab_nodes = stats_ab2.total_nodes
        ab_time = stats_ab2.avg_time * 1000

        reduction = (1 - ab_nodes / mm_nodes) * 100 if mm_nodes > 0 else 0

        print(
            f"  Position {idx + 1}: Minimax={mm_nodes:,} ({mm_time:.0f}ms), "
            f"AlphaBeta={ab_nodes:,} ({ab_time:.0f}ms), Reduction={reduction:.1f}%"
        )

        row = {
            "position": idx + 1,
            "depth": depth,
            "minimax_nodes": mm_nodes,
            "alphabeta_nodes": ab_nodes,
            "reduction_pct": round(reduction, 1),
            "minimax_time_ms": round(mm_time, 1),
            "alphabeta_time_ms": round(ab_time, 1),
            "alphabeta_q_nodes": sum(ms.quiescence_nodes for ms in stats_ab2.move_stats),
            "alphabeta_tt_hits": sum(ms.tt_hits for ms in stats_ab2.move_stats),
        }
        results.append(
            add_run_metadata(
                row,
                experiment="minimax_vs_alphabeta",
                use_quiescence=use_quiescence,
                use_tt=use_tt,
            )
        )

    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print(f"Results saved to {csv_path}")
    return csv_path


def experiment_heuristic_depth_profile(
    time_limits: list[float] | None = None,
    num_positions: int = 12,
    *,
    use_quiescence: bool = True,
    use_tt: bool = True,
) -> list[str]:
    """Measure per-heuristic eval cost and depth profile under each time budget."""
    if time_limits is None:
        time_limits = [1.0]

    heuristics = discover_heuristics()
    positions = [Board()]
    while len(positions) < num_positions:
        b = generate_random_board(num_men=random.randint(5, 12), num_kings=random.randint(0, 4))
        if b is not None:
            positions.append(b)

    out_paths: list[str] = []

    for time_limit in time_limits:
        print(f"\n{'=' * 64}")
        print(
            f"Experiment: Heuristic Depth Profile (time={time_limit}s, "
            f"quiescence={use_quiescence}, tt={use_tt})"
        )
        print(f"{'=' * 64}")

        slug = slug_heuristic_depth_profile(time_limit, use_quiescence, use_tt, num_positions)
        csv_path = os.path.join(RESULTS_DIR, f"heuristic_depth_profile_{slug}.csv")
        rows: list[dict] = []

        for label, h in heuristics:
            eval_times = []
            avg_depths = []
            avg_nodes = []
            avg_q_nodes = []
            avg_tt_hits = []
            for b in positions:
                t0 = time.perf_counter()
                _ = h(b, WHITE)
                eval_times.append((time.perf_counter() - t0) * 1e6)

                stats = SearchStats()
                _ = alphabeta_iterative_deepening(
                    b,
                    WHITE,
                    h,
                    time_limit=time_limit,
                    stats=stats,
                    use_quiescence=use_quiescence,
                    use_tt=use_tt,
                )
                avg_depths.append(stats.avg_depth)
                avg_nodes.append(stats.avg_nodes)
                avg_q_nodes.append(sum(ms.quiescence_nodes for ms in stats.move_stats))
                avg_tt_hits.append(sum(ms.tt_hits for ms in stats.move_stats))

            row = {
                "heuristic": label,
                "avg_eval_us": round(sum(eval_times) / len(eval_times), 2),
                "avg_depth": round(sum(avg_depths) / len(avg_depths), 2),
                "avg_nodes": round(sum(avg_nodes) / len(avg_nodes), 1),
                "avg_quiescence_nodes": round(sum(avg_q_nodes) / len(avg_q_nodes), 1),
                "avg_tt_hits": round(sum(avg_tt_hits) / len(avg_tt_hits), 1),
                "time_limit_s": time_limit,
                "num_positions": num_positions,
            }
            rows.append(
                add_run_metadata(
                    row,
                    experiment="heuristic_depth_profile",
                    use_quiescence=use_quiescence,
                    use_tt=use_tt,
                )
            )
            print(
                f"  {label:<8} eval={rows[-1]['avg_eval_us']:>8.2f}us "
                f"depth={rows[-1]['avg_depth']:>5.2f} nodes={rows[-1]['avg_nodes']:>8.1f}"
            )

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Results saved to {csv_path}")
        out_paths.append(csv_path)

    return out_paths


# ------------------------------------------------------------------ #
#  Experiment: Depth vs Time                                          #
# ------------------------------------------------------------------ #

def experiment_depth_vs_time(
    time_limits: list[float] | None = None,
    num_games: int = 5,
    *,
    use_quiescence: bool = True,
    use_tt: bool = True,
) -> str:
    """Measure average depth reached for different time limits."""
    if time_limits is None:
        time_limits = [0.1, 0.25, 0.5, 1.0, 2.0]

    print(f"\n{'=' * 64}")
    print(
        f"Experiment: Depth vs Time Limit ({num_games} games per step; "
        f"quiescence={use_quiescence}, tt={use_tt})"
    )
    print(f"{'=' * 64}")

    slug = slug_depth_vs_time(use_quiescence, use_tt, num_games)
    csv_path = os.path.join(RESULTS_DIR, f"depth_vs_time_{slug}.csv")
    results = []

    for time_limit in time_limits:
        depths = []
        nodes = []

        for _ in range(num_games):
            stats_w = SearchStats()
            stats_b = SearchStats()

            white_agent = make_alphabeta_agent(
                heuristic_h3, time_limit, stats_w,
                use_quiescence=use_quiescence, use_tt=use_tt,
            )
            black_agent = make_alphabeta_agent(
                heuristic_h3, time_limit, stats_b,
                use_quiescence=use_quiescence, use_tt=use_tt,
            )

            run_single_game(white_agent, black_agent)

            depths.extend([stats_w.avg_depth, stats_b.avg_depth])
            nodes.extend([stats_w.avg_nodes, stats_b.avg_nodes])

        avg_depth = sum(depths) / len(depths) if depths else 0.0
        avg_nodes = sum(nodes) / len(nodes) if nodes else 0.0

        print(f"  Time={time_limit:>4.2f}s -> avg_depth={avg_depth:.2f}, avg_nodes={avg_nodes:.0f}")

        row = {
            "time_limit_s": time_limit,
            "avg_depth": round(avg_depth, 2),
            "avg_nodes": round(avg_nodes, 0),
            "num_games": num_games,
        }
        results.append(
            add_run_metadata(
                row,
                experiment="depth_vs_time",
                use_quiescence=use_quiescence,
                use_tt=use_tt,
            )
        )

    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print(f"Results saved to {csv_path}")
    return csv_path


# ------------------------------------------------------------------ #
#  CLI entry point                                                    #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run checkers AI experiments with configurable parameters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m experiments.runner
  python -m experiments.runner --experiment heuristics_competition --configs 12 --time 1.0
  python -m experiments.runner --experiment heuristics_competition --time 0.5 --time 1.0
  python -m experiments.runner --experiment heuristics_competition --no-tt --no-quiescence
  python -m experiments.runner --experiment minimax_vs_ab --depth 4
  python -m experiments.runner --experiment depth_vs_time --games 5
        """,
    )

    parser.add_argument(
        "--experiment",
        choices=["heuristics_competition", "minimax_vs_ab", "depth_vs_time", "heuristic_depth_profile", "all"],
        default="all",
        help="Experiment to run (default: all)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=5,
        help="Games per time limit for depth_vs_time experiment (default: 5)",
    )
    parser.add_argument(
        "--configs",
        type=int,
        default=20,
        help="Total number of board configurations for heuristics competition (default: 20)",
    )
    parser.add_argument(
        "--time",
        type=float,
        action="append",
        dest="time_limits",
        metavar="SEC",
        help=(
            "Time limit per move (seconds). Repeat for multiple runs (competition + depth profile). "
            "Default: 1.0 if omitted. Ignored by depth_vs_time (fixed sweep) and minimax_vs_ab."
        ),
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=4,
        help="Fixed depth for minimax vs alpha-beta comparison (default: 4)",
    )
    parser.set_defaults(quiescence=True, tt=True)
    parser.add_argument(
        "--quiescence",
        dest="quiescence",
        action="store_true",
        help="Enable quiescence search (default: on)",
    )
    parser.add_argument(
        "--no-quiescence",
        dest="quiescence",
        action="store_false",
        help="Disable quiescence search",
    )
    parser.add_argument(
        "--tt",
        dest="tt",
        action="store_true",
        help="Enable transposition table (default: on)",
    )
    parser.add_argument(
        "--no-tt",
        dest="tt",
        action="store_false",
        help="Disable transposition table",
    )

    args = parser.parse_args()

    time_limits = [max(0.01, t) for t in (args.time_limits if args.time_limits else [1.0])]

    ensure_results_dir()

    if args.experiment in ("heuristics_competition", "all"):
        experiment_heuristics_competition(
            num_configs=max(1, args.configs),
            time_limits=time_limits,
            use_quiescence=args.quiescence,
            use_tt=args.tt,
        )

    if args.experiment in ("minimax_vs_ab", "all"):
        experiment_minimax_vs_alphabeta(
            depth=max(1, args.depth),
            use_quiescence=args.quiescence,
            use_tt=args.tt,
        )

    if args.experiment in ("depth_vs_time", "all"):
        experiment_depth_vs_time(
            num_games=max(1, args.games),
            use_quiescence=args.quiescence,
            use_tt=args.tt,
        )

    if args.experiment in ("heuristic_depth_profile", "all"):
        experiment_heuristic_depth_profile(
            time_limits=time_limits,
            num_positions=max(4, args.configs),
            use_quiescence=args.quiescence,
            use_tt=args.tt,
        )

    print("\nAll experiments complete.")


if __name__ == "__main__":
    main()
