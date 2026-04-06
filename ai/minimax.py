from __future__ import annotations
from typing import Callable

from board import Board
from move import Move
from ai.stats import SearchStats


def minimax_decision(
    board: Board,
    player: int,
    heuristic: Callable[[Board, int], float],
    max_depth: int,
    stats: SearchStats | None = None,
) -> tuple[Move | None, float]:
    """Pure Minimax without pruning. Used as baseline for comparison.
    Returns (best_move, best_score)."""
    if stats:
        stats.begin_move()

    moves = board.get_all_moves(player)
    if not moves:
        if stats:
            stats.end_move()
        return None, -1000.0

    best_move = moves[0]
    best_score = float('-inf')

    for move in moves:
        new_board = board.apply_move(move)
        score = _minimax(new_board, max_depth - 1, False, player, heuristic, stats)
        if score > best_score:
            best_score = score
            best_move = move

    if stats:
        stats.update_depth(max_depth)
        stats.end_move()

    return best_move, best_score


def _minimax(
    board: Board,
    depth: int,
    is_maximizing: bool,
    player: int,
    heuristic: Callable[[Board, int], float],
    stats: SearchStats | None,
) -> float:
    if stats:
        stats.increment_nodes()

    current = player if is_maximizing else -player

    if depth == 0 or board.is_terminal(current):
        if board.is_terminal(current):
            return board.utility(player)
        return heuristic(board, player)

    moves = board.get_all_moves(current)
    if not moves:
        return board.utility(player)

    if is_maximizing:
        best = float('-inf')
        for move in moves:
            new_board = board.apply_move(move)
            score = _minimax(new_board, depth - 1, False, player, heuristic, stats)
            if score > best:
                best = score
        return best
    else:
        best = float('inf')
        for move in moves:
            new_board = board.apply_move(move)
            score = _minimax(new_board, depth - 1, True, player, heuristic, stats)
            if score < best:
                best = score
        return best
