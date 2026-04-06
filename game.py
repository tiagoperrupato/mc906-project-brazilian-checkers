from __future__ import annotations
from board import Board, WHITE


class Game:
    """Game controller for Brazilian Checkers."""

    def __init__(self, board: Board | None = None, first_player: int = WHITE):
        self.board = board if board is not None else Board()
        self.current_player = first_player
        self.move_history: list = []
        self.moves_without_capture = 0
        self.max_moves_without_capture = 40  # Brazilian rule: 40 half-moves (20 per player)
        self.winner: int | None = None
        self.is_over = False
        self.is_draw = False

    def get_legal_moves(self):
        return self.board.get_all_moves(self.current_player)

    def make_move(self, move) -> None:
        """Apply a move, switch turns, check for game end."""
        self.board = self.board.apply_move(move)
        self.move_history.append((self.current_player, move))

        # Track moves without capture for draw detection
        if move.is_capture:
            self.moves_without_capture = 0
        else:
            self.moves_without_capture += 1

        # Switch player
        self.current_player = -self.current_player

        # Check terminal
        self._check_game_over()

    def _check_game_over(self) -> None:
        # Current player has no pieces or no moves → previous player wins
        if self.board.is_terminal(self.current_player):
            self.is_over = True
            self.winner = -self.current_player
            return

        # Draw by move limit
        if self.moves_without_capture >= self.max_moves_without_capture:
            self.is_over = True
            self.is_draw = True
            self.winner = None

    def result_str(self) -> str:
        if not self.is_over:
            return "In progress"
        if self.is_draw:
            return "Draw"
        return "White wins" if self.winner == WHITE else "Black wins"

    @staticmethod
    def player_name(player: int) -> str:
        return "White" if player == WHITE else "Black"
