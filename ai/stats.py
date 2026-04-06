"""Search instrumentation for one move and aggregated game-level summaries.

Hooked from ``alphabeta_iterative_deepening`` / ``_alphabeta`` / ``_quiescence``;
``main`` and experiments pass ``SearchStats`` to collect averages and CSV fields.
"""
from __future__ import annotations
import time
from dataclasses import dataclass


@dataclass
class MoveStats:
    """Counters for a single root search (one AI move).

    Attributes:
        nodes_expanded: Calls to ``_alphabeta`` (main tree only, not quiescence).
        depth_reached: Deepest completed iterative-deepening depth this move.
        time_elapsed: Wall time for the whole move decision (seconds).
        alpha_cutoffs / beta_cutoffs: Pruning events at minimizing / maximizing nodes.
        quiescence_nodes: Visits to ``_quiescence`` (including nested calls).
        tt_hits: Successful TT probes with a stored entry.
        tt_cutoffs: TT probes that produced an immediate cutoff.
    """
    nodes_expanded: int = 0
    depth_reached: int = 0
    time_elapsed: float = 0.0
    alpha_cutoffs: int = 0
    beta_cutoffs: int = 0
    quiescence_nodes: int = 0
    tt_hits: int = 0
    tt_cutoffs: int = 0


class SearchStats:
    """Per-agent accumulator: list of ``MoveStats`` plus rolling ``_current`` move.

    Usage: ``begin_move()`` before search, then counters update during search,
    then ``end_move()`` appends the finished ``MoveStats``.
    """

    def __init__(self):
        self.move_stats: list[MoveStats] = []
        self._current: MoveStats | None = None
        self._start_time: float = 0.0

    def begin_move(self) -> None:
        """Start timing and allocate a fresh ``MoveStats`` for the next root search."""
        self._current = MoveStats()
        self._start_time = time.perf_counter()

    def end_move(self) -> MoveStats:
        """Finalize elapsed time, append ``_current`` to ``move_stats``, return it."""
        assert self._current is not None
        self._current.time_elapsed = time.perf_counter() - self._start_time
        stats = self._current
        self.move_stats.append(stats)
        self._current = None
        return stats

    def increment_nodes(self, n: int = 1) -> None:
        """Add ``n`` to main-tree node count for the active move (no-op if idle)."""
        if self._current:
            self._current.nodes_expanded += n

    def update_depth(self, depth: int) -> None:
        """Record a new maximum ID depth for this move if ``depth`` is larger."""
        if self._current and depth > self._current.depth_reached:
            self._current.depth_reached = depth

    def record_alpha_cutoff(self) -> None:
        """Min-node beta pruning event."""
        if self._current:
            self._current.alpha_cutoffs += 1

    def record_beta_cutoff(self) -> None:
        """Max-node alpha pruning event."""
        if self._current:
            self._current.beta_cutoffs += 1

    def increment_quiescence_nodes(self, n: int = 1) -> None:
        """Add ``n`` quiescence node visits for the active move."""
        if self._current:
            self._current.quiescence_nodes += n

    def record_tt_hit(self) -> None:
        """TT probe found an existing entry."""
        if self._current:
            self._current.tt_hits += 1

    def record_tt_cutoff(self) -> None:
        """TT entry caused immediate return (cutoff)."""
        if self._current:
            self._current.tt_cutoffs += 1

    # ---- Aggregates ---- #

    @property
    def total_moves(self) -> int:
        """Number of completed root searches recorded."""
        return len(self.move_stats)

    @property
    def avg_nodes(self) -> float:
        """Mean ``nodes_expanded`` per completed move."""
        if not self.move_stats:
            return 0.0
        return sum(s.nodes_expanded for s in self.move_stats) / len(self.move_stats)

    @property
    def avg_depth(self) -> float:
        """Mean ``depth_reached`` per completed move."""
        if not self.move_stats:
            return 0.0
        return sum(s.depth_reached for s in self.move_stats) / len(self.move_stats)

    @property
    def avg_time(self) -> float:
        """Mean wall time per move (seconds)."""
        if not self.move_stats:
            return 0.0
        return sum(s.time_elapsed for s in self.move_stats) / len(self.move_stats)

    @property
    def total_nodes(self) -> int:
        """Sum of ``nodes_expanded`` over all moves."""
        return sum(s.nodes_expanded for s in self.move_stats)

    @property
    def total_cutoffs(self) -> tuple[int, int]:
        """``(total alpha cutoffs, total beta cutoffs)`` across all moves."""
        a = sum(s.alpha_cutoffs for s in self.move_stats)
        b = sum(s.beta_cutoffs for s in self.move_stats)
        return a, b

    def summary(self) -> dict:
        """Compact dict for logging or UI (rounded floats, summed TT/quiescence)."""
        return {
            "total_moves": self.total_moves,
            "avg_nodes": round(self.avg_nodes, 1),
            "avg_depth": round(self.avg_depth, 2),
            "avg_time_ms": round(self.avg_time * 1000, 1),
            "total_nodes": self.total_nodes,
            "alpha_cutoffs": self.total_cutoffs[0],
            "beta_cutoffs": self.total_cutoffs[1],
            "quiescence_nodes": sum(s.quiescence_nodes for s in self.move_stats),
            "tt_hits": sum(s.tt_hits for s in self.move_stats),
            "tt_cutoffs": sum(s.tt_cutoffs for s in self.move_stats),
        }
