"""Zobrist hashing and transposition table for alpha-beta.

``compute_zobrist`` xor-combines per-square piece keys; ``Board.zobrist_hash``
uses the same table for incremental updates during search.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
from typing import TYPE_CHECKING

from move import Move

if TYPE_CHECKING:
    from board import Board

BOARD_SIZE = 8
WHITE_MAN = 1
WHITE_KING = 2
BLACK_MAN = -1
BLACK_KING = -2


_RNG = random.Random(906)
_PIECES = (WHITE_MAN, WHITE_KING, BLACK_MAN, BLACK_KING)
_PIECE_INDEX = {p: i for i, p in enumerate(_PIECES)}
_ZOBRIST = [
    [[_RNG.getrandbits(64) for _ in _PIECES] for _ in range(BOARD_SIZE)]
    for _ in range(BOARD_SIZE)
]


def compute_zobrist(board: Board) -> int:
    """Full-board Zobrist key from scratch (for validation or cold start).

    Args:
        board: Position whose ``grid`` is read.

    Returns:
        64-bit xor hash over occupied squares and piece types.
    """
    h = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = board.grid[r][c]
            if p in _PIECE_INDEX:
                h ^= _ZOBRIST[r][c][_PIECE_INDEX[p]]
    return h


class BoundType(Enum):
    """TT entry bound: exact value, fail-low (lower), or fail-high (upper)."""
    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"


@dataclass
class TTEntry:
    """Cached search result for one Zobrist key.

    Attributes:
        depth: Remaining depth at which ``score`` was computed.
        score: Backed-up value from root player's perspective in the storing search.
        bound: Whether ``score`` is exact or a cutoff-induced bound.
        best_move: Best reply from this node, if known (move ordering).
    """
    depth: int
    score: float
    bound: BoundType
    best_move: Move | None


class TranspositionTable:
    """Simple dict TT: replace entry only if new ``depth`` >= stored ``depth``."""

    def __init__(self):
        """Create an empty table (unbounded size; one entry per distinct key)."""
        self._table: dict[int, TTEntry] = {}

    def clear(self) -> None:
        """Remove all entries (e.g. between games)."""
        self._table.clear()

    def probe(self, key: int) -> TTEntry | None:
        """Look up ``key``; returns ``None`` if missing."""
        return self._table.get(key)

    def store(self, key: int, entry: TTEntry) -> None:
        """Insert or replace if ``entry.depth`` is at least as deep as any prior value."""
        prev = self._table.get(key)
        if prev is None or entry.depth >= prev.depth:
            self._table[key] = entry
