from __future__ import annotations
from board import Board
from move import Move
from gui.renderer import Renderer


class InputHandler:
    """Handles human player input via mouse clicks."""

    def __init__(self, renderer: Renderer):
        self.renderer = renderer
        self.selected: tuple[int, int] | None = None
        self.valid_moves: list[Move] = []

    def reset(self) -> None:
        self.selected = None
        self.valid_moves = []

    def handle_click(
        self, mx: int, my: int, board: Board, legal_moves: list[Move], player: int
    ) -> Move | None:
        """Process a mouse click. Returns a Move if one was completed, else None."""
        pos = self.renderer.pixel_to_board(mx, my)
        if pos is None:
            self.reset()
            return None

        r, c = pos

        # If a piece is selected, check if click is a valid destination
        if self.selected is not None:
            for move in self.valid_moves:
                if move.end == (r, c):
                    self.reset()
                    return move

            # Clicked elsewhere — try selecting a new piece
            self.selected = None
            self.valid_moves = []

        # Try to select a piece
        piece = board.get(r, c)
        if piece != 0 and board.owner(piece) == player:
            self.selected = (r, c)
            self.valid_moves = [m for m in legal_moves if m.start == (r, c)]
            if not self.valid_moves:
                # This piece has no legal moves
                self.selected = None
        return None
