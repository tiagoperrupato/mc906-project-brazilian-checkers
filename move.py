from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    """Represents a single move (simple or capture chain) in checkers."""
    start: tuple[int, int]
    end: tuple[int, int]
    captures: tuple[tuple[int, int], ...] = ()
    path: tuple[tuple[int, int], ...] = ()  # intermediate landing squares for multi-jump
    is_promotion: bool = False

    @property
    def is_capture(self) -> bool:
        return len(self.captures) > 0

    @property
    def num_captures(self) -> int:
        return len(self.captures)

    def __repr__(self) -> str:
        cap = f" x{self.num_captures}" if self.is_capture else ""
        promo = " ♛" if self.is_promotion else ""
        return f"Move({self.start}->{self.end}{cap}{promo})"
