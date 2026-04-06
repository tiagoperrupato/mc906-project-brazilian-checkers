"""Alpha-beta search with iterative deepening, move ordering, TT, and quiescence.

Used by ``main`` and experiments via ``alphabeta_iterative_deepening``.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable

from board import BOARD_SIZE, Board
from move import Move
from ai.stats import SearchStats
from ai.transposition import BoundType, TTEntry, TranspositionTable


class TimeUp(Exception):
    """Raised when ``time.perf_counter()`` passes the search deadline.

    Caught in iterative deepening to return the best move from the last
    completed depth.
    """
    pass


class KillerTable:
    """Two quiet killer moves per ply (moves that caused a beta cutoff).

    Used only for move ordering; entries are not validity-checked later.
    """

    def __init__(self, max_ply: int = 128):
        """
        Args:
            max_ply: Number of plies to allocate killer slots for.
        """
        self.slots: list[list[Move | None]] = [[None, None] for _ in range(max_ply)]

    def get(self, ply: int) -> tuple[Move | None, Move | None]:
        """Return first and second killer at ``ply``, or ``(None, None)`` if out of range."""
        if ply >= len(self.slots):
            return None, None
        return self.slots[ply][0], self.slots[ply][1]

    def add(self, ply: int, move: Move) -> None:
        """Push a new killer for ``ply``; ignores captures and duplicate first slot."""
        if move.is_capture or ply >= len(self.slots):
            return
        first, _ = self.slots[ply]
        if move == first:
            return
        self.slots[ply] = [move, first]


class HistoryTable:
    """History heuristic scores for quiet moves (side, start, end).

    Bumped on beta cutoffs with ``depth ** 2`` to favor historically good moves.
    """

    def __init__(self):
        self.table: dict[tuple[int, tuple[int, int], tuple[int, int]], int] = {}

    def score(self, side: int, move: Move) -> int:
        """Return accumulated history score for ``move`` when ``side`` plays it."""
        return self.table.get((side, move.start, move.end), 0)

    def update(self, side: int, move: Move, depth: int) -> None:
        """Increase history for a quiet move that produced a cutoff at ``depth``."""
        if move.is_capture:
            return
        key = (side, move.start, move.end)
        self.table[key] = self.table.get(key, 0) + depth * depth


@dataclass
class SearchContext:
    """Per-root-search state: TT, ordering heuristics, feature flags.

    Built once per ``alphabeta_iterative_deepening`` call and passed through
    ``_alphabeta`` / ``order_moves``.
    """
    tt: TranspositionTable
    killers: KillerTable
    history: HistoryTable
    use_quiescence: bool
    use_tt: bool


def _center_priority(move: Move) -> int:
    """Tie-break: prefer destinations closer to board center (more negative = closer)."""
    cr = abs(move.end[0] - (BOARD_SIZE - 1) / 2)
    cc = abs(move.end[1] - (BOARD_SIZE - 1) / 2)
    return -int(cr + cc)


def order_moves(
    moves: list[Move],
    side: int,
    ply: int,
    ctx: SearchContext,
    pv_move: Move | None = None,
) -> list[Move]:
    """Order moves for alpha-beta: PV/TT, captures, killers, history, then center tie-break.

    Args:
        moves: Legal moves at this node for ``side``.
        side: Player to move (``WHITE`` / ``BLACK``).
        ply: Distance from root; indexes killer table.
        ctx: Shared TT, killers, history.
        pv_move: Optional first-move hint (e.g. from TT at root).

    Returns:
        New list of the same moves in preferred search order (``moves`` is not
        modified; a copy is reordered).
    """
    remaining = list(moves)
    ordered: list[Move] = []

    if pv_move and pv_move in remaining:
        ordered.append(pv_move)
        remaining.remove(pv_move)

    captures = [m for m in remaining if m.is_capture]
    captures.sort(key=lambda m: (m.num_captures, 1 if m.is_promotion else 0, _center_priority(m)), reverse=True)
    for m in captures:
        remaining.remove(m)
    ordered.extend(captures)

    k1, k2 = ctx.killers.get(ply)
    for km in (k1, k2):
        if km and km in remaining:
            ordered.append(km)
            remaining.remove(km)

    remaining.sort(key=lambda m: (ctx.history.score(side, m), _center_priority(m)), reverse=True)
    ordered.extend(remaining)
    return ordered


def alphabeta_iterative_deepening(
    board: Board,
    player: int,
    heuristic: Callable[[Board, int], float],
    time_limit: float = 1.0,
    stats: SearchStats | None = None,
    max_depth_cap: int = 50,
    use_quiescence: bool = True,
    use_tt: bool = True,
) -> tuple[Move | None, float]:
    """Choose a move for ``player`` using iterative deepening alpha-beta.

    Deepens from 1 toward ``max_depth_cap`` until time runs out or a winning
    score is found. Fresh TT/killers/history each call.

    Args:
        board: Position before the move.
        player: Side to move at root.
        heuristic: ``(Board, int) -> float`` static eval from root player's view.
        time_limit: Seconds for this decision (wall clock).
        stats: Optional ``SearchStats``; records depth/nodes per move if given.
        max_depth_cap: Upper bound on ID depth.
        use_quiescence: If True, at depth 0 run capture-only quiescence.
        use_tt: If True, probe/store transposition table entries.

    Returns:
        ``(best_move, score)`` from root's perspective; ``(None, -1000)`` if no moves.

    Raises:
        Does not propagate ``TimeUp``; stops deepening and returns last good move.
    """
    if stats:
        stats.begin_move()

    deadline = time.perf_counter() + time_limit
    moves = board.get_all_moves(player)
    if not moves:
        if stats:
            stats.end_move()
        return None, -1000.0
    if len(moves) == 1:
        if stats:
            stats.update_depth(0)
            stats.end_move()
        return moves[0], 0.0

    ctx = SearchContext(
        tt=TranspositionTable(),
        killers=KillerTable(max_depth_cap + 32),
        history=HistoryTable(),
        use_quiescence=use_quiescence,
        use_tt=use_tt,
    )

    best_move = moves[0]
    best_score = float("-inf")

    for depth in range(1, max_depth_cap + 1):
        try:
            entry = ctx.tt.probe(board.zobrist_hash) if ctx.use_tt else None
            pv_move = entry.best_move if entry else None
            ordered = order_moves(moves, player, 0, ctx, pv_move)
            current_best_move = ordered[0]
            current_best_score = float("-inf")
            alpha = float("-inf")
            beta = float("inf")

            for move in ordered:
                score = _alphabeta(
                    board.apply_move(move),
                    depth - 1,
                    alpha,
                    beta,
                    False,
                    player,
                    heuristic,
                    stats,
                    deadline,
                    ctx,
                    ply=1,
                )
                if score > current_best_score:
                    current_best_score = score
                    current_best_move = move
                alpha = max(alpha, current_best_score)

            best_move = current_best_move
            best_score = current_best_score
            if ctx.use_tt:
                ctx.tt.store(board.zobrist_hash, TTEntry(depth=depth, score=best_score, bound=BoundType.EXACT, best_move=best_move))

            if stats:
                stats.update_depth(depth)
            if best_score >= 900:
                break
        except TimeUp:
            break
        if time.perf_counter() >= deadline:
            break

    if stats:
        stats.end_move()
    return best_move, best_score


def _alphabeta(
    board: Board,
    depth: int,
    alpha: float,
    beta: float,
    is_maximizing: bool,
    player: int,
    heuristic: Callable[[Board, int], float],
    stats: SearchStats | None,
    deadline: float,
    ctx: SearchContext,
    ply: int,
) -> float:
    """Recursive negamax-style alpha-beta node (max/min keyed by ``is_maximizing``).

    ``player`` is always the root player; ``current`` alternates. Counts one
    main-tree node per call. At depth 0, delegates to quiescence or heuristic.

    Args:
        board: Position at this node.
        depth: Full moves remaining to horizon.
        alpha, beta: Window for pruning.
        is_maximizing: True if ``player`` is to move here.
        player: Root player (for eval sign and terminal utility).
        heuristic: Leaf evaluator.
        stats: Optional node/cutoff counters.
        deadline: Abort time for ``TimeUp``.
        ctx: TT and move-ordering state.
        ply: Depth from root for killers / ordering.

    Returns:
        Minimax value for ``player`` from this position.
    """
    if time.perf_counter() >= deadline:
        raise TimeUp()
    if stats:
        stats.increment_nodes()

    current = player if is_maximizing else -player
    if depth == 0:
        if ctx.use_quiescence:
            return _quiescence(board, current, player, alpha, beta, heuristic, stats, deadline, 10)
        return heuristic(board, player)
    if board.is_terminal(current):
        return board.utility(player)

    alpha_orig, beta_orig = alpha, beta
    tt_entry = None
    if ctx.use_tt:
        tt_entry = ctx.tt.probe(board.zobrist_hash)
        if tt_entry and stats:
            stats.record_tt_hit()
        if tt_entry and tt_entry.depth >= depth:
            if tt_entry.bound == BoundType.EXACT:
                return tt_entry.score
            if tt_entry.bound == BoundType.LOWER:
                alpha = max(alpha, tt_entry.score)
            else:
                beta = min(beta, tt_entry.score)
            if alpha >= beta:
                if stats:
                    stats.record_tt_cutoff()
                return tt_entry.score

    moves = board.get_all_moves(current)
    if not moves:
        return board.utility(player)
    pv_move = tt_entry.best_move if tt_entry else None
    moves = order_moves(moves, current, ply, ctx, pv_move)

    best_local_move: Move | None = None
    if is_maximizing:
        value = float("-inf")
        for move in moves:
            score = _alphabeta(
                board.apply_move(move), depth - 1, alpha, beta, False, player,
                heuristic, stats, deadline, ctx, ply + 1
            )
            if score > value:
                value = score
                best_local_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                if stats:
                    stats.record_beta_cutoff()
                ctx.killers.add(ply, move)
                ctx.history.update(current, move, depth)
                break
        final = value
    else:
        value = float("inf")
        for move in moves:
            score = _alphabeta(
                board.apply_move(move), depth - 1, alpha, beta, True, player,
                heuristic, stats, deadline, ctx, ply + 1
            )
            if score < value:
                value = score
                best_local_move = move
            beta = min(beta, value)
            if alpha >= beta:
                if stats:
                    stats.record_alpha_cutoff()
                ctx.killers.add(ply, move)
                ctx.history.update(current, move, depth)
                break
        final = value

    if ctx.use_tt:
        if final <= alpha_orig:
            bound = BoundType.UPPER
        elif final >= beta_orig:
            bound = BoundType.LOWER
        else:
            bound = BoundType.EXACT
        ctx.tt.store(board.zobrist_hash, TTEntry(depth=depth, score=final, bound=bound, best_move=best_local_move))
    return final


def _quiescence(
    board: Board,
    side_to_move: int,
    player: int,
    alpha: float,
    beta: float,
    heuristic: Callable[[Board, int], float],
    stats: SearchStats | None,
    deadline: float,
    qs_depth: int,
) -> float:
    """Capture-only extension below the main horizon with alpha-beta.

    Alternates sides; only ``get_capture_moves(side_to_move)`` are expanded.
    ``qs_depth`` limits capture plies along each line. Stand-pat uses the same
    heuristic as the main search, always from ``player``'s perspective.

    Args:
        board: Position (quiet or tactical).
        side_to_move: Player to move in this subtree.
        player: Root player for ``heuristic(board, player)`` sign.
        alpha, beta: Pruning window.
        heuristic: Static evaluation.
        stats: Counts each quiescence node visit.
        deadline: Time limit.
        qs_depth: Remaining capture half-moves allowed on this path.

    Returns:
        Backed-up value for ``player`` from this quiescence node.
    """
    if time.perf_counter() >= deadline:
        raise TimeUp()
    if stats:
        stats.increment_quiescence_nodes()

    stand_pat = heuristic(board, player)
    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat
    if qs_depth <= 0:
        return stand_pat

    captures = board.get_capture_moves(side_to_move)
    if not captures:
        return stand_pat
    captures.sort(key=lambda m: (m.num_captures, 1 if m.is_promotion else 0), reverse=True)

    if side_to_move == player:
        value = alpha
        for move in captures:
            score = _quiescence(board.apply_move(move), -side_to_move, player, alpha, beta, heuristic, stats, deadline, qs_depth - 1)
            if score > value:
                value = score
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value
    value = beta
    for move in captures:
        score = _quiescence(board.apply_move(move), -side_to_move, player, alpha, beta, heuristic, stats, deadline, qs_depth - 1)
        if score < value:
            value = score
        if value < beta:
            beta = value
        if alpha >= beta:
            break
    return value
