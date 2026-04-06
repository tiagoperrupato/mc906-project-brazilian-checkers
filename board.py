from __future__ import annotations
from move import Move
from ai.transposition import compute_zobrist

# Piece constants
EMPTY = 0
WHITE_MAN = 1
WHITE_KING = 2
BLACK_MAN = -1
BLACK_KING = -2

WHITE = 1
BLACK = -1

BOARD_SIZE = 8


class Board:
    """8x8 Brazilian Checkers board with full move generation."""

    def __init__(self, grid: list[list[int]] | None = None):
        if grid is not None:
            self.grid = [row[:] for row in grid]
        else:
            self.grid = self._initial_board()
        self._zobrist_hash: int | None = None

    # ------------------------------------------------------------------ #
    #  Setup                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _initial_board() -> list[list[int]]:
        """Standard 8x8 Brazilian checkers starting position.
        Black (negative) at top rows 0-2, White (positive) at bottom rows 5-7.
        Pieces only on dark squares (where (r+c) is even)."""
        grid = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if (r + c) % 2 == 0:  # dark square
                    if r < 3:
                        grid[r][c] = BLACK_MAN
                    elif r > 4:
                        grid[r][c] = WHITE_MAN
        return grid

    # ------------------------------------------------------------------ #
    #  Utilities                                                          #
    # ------------------------------------------------------------------ #

    def copy(self) -> Board:
        return Board(self.grid)

    def get(self, r: int, c: int) -> int:
        return self.grid[r][c]

    def set(self, r: int, c: int, piece: int) -> None:
        self.grid[r][c] = piece
        self._zobrist_hash = None

    @staticmethod
    def in_bounds(r: int, c: int) -> bool:
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    @staticmethod
    def owner(piece: int) -> int:
        """Return WHITE (1) or BLACK (-1) or 0 for empty."""
        if piece > 0:
            return WHITE
        if piece < 0:
            return BLACK
        return 0
    
    @staticmethod
    def is_white(piece: int) -> bool:
        return piece > 0

    @staticmethod
    def is_king(piece: int) -> bool:
        return piece == WHITE_KING or piece == BLACK_KING

    @staticmethod
    def is_man(piece: int) -> bool:
        return piece == WHITE_MAN or piece == BLACK_MAN
    
    @staticmethod
    def is_between(start: tuple[int, int], end: tuple[int, int], mid: tuple[int, int]) -> bool:
        """Check if mid is on the line segment from start to end."""
        (r1, c1), (r2, c2), (rm, cm) = start, end, mid
        # Check collinearity using cross product
        if (c2 - c1) * (rm - r1) != (r2 - r1) * (cm - c1):
            return False
        # Check if mid is within bounding box of start and end
        if not (min(r1, r2) <= rm <= max(r1, r2) and min(c1, c2) <= cm <= max(c1, c2)):
            return False
        return True

    def to_tuple(self) -> tuple:
        return tuple(tuple(row) for row in self.grid)

    def __hash__(self) -> int:
        return hash(self.to_tuple())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Board):
            return NotImplemented
        return self.grid == other.grid

    @property
    def zobrist_hash(self) -> int:
        if self._zobrist_hash is None:
            self._zobrist_hash = compute_zobrist(self)
        return self._zobrist_hash

    # ------------------------------------------------------------------ #
    #  Piece queries                                                      #
    # ------------------------------------------------------------------ #

    def pieces(self, player: int) -> list[tuple[int, int, int]]:
        """Return list of (row, col, piece) for a player."""
        result = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                p = self.grid[r][c]
                if p != EMPTY and self.owner(p) == player:
                    result.append((r, c, p))
        return result

    def count_pieces(self, player: int) -> tuple[int, int]:
        """Return (men_count, king_count) for player."""
        men = kings = 0
        for r in range(BOARD_SIZE):
            start_c = 0 if r % 2 == 0 else 1
            for c in range(start_c, BOARD_SIZE, 2):
                p = self.grid[r][c]
                if self.owner(p) == player:
                    if self.is_man(p):
                        men += 1
                    elif self.is_king(p):
                        kings += 1
        return men, kings

    def total_pieces(self) -> int:
        total = 0
        for r in range(BOARD_SIZE):
            start_c = 0 if r % 2 == 0 else 1
            for c in range(start_c, BOARD_SIZE, 2):
                if self.grid[r][c] != EMPTY:
                    total += 1
        return total

    # ------------------------------------------------------------------ #
    #  Move application                                                   #
    # ------------------------------------------------------------------ #

    def apply_move(self, move: Move) -> Board:
        """Apply a move and return a NEW board. Handles captures and promotion."""
        new_board = self.copy()
        piece = new_board.grid[move.start[0]][move.start[1]]
        # Clear start
        new_board.grid[move.start[0]][move.start[1]] = EMPTY
        # Remove captured pieces
        for cr, cc in move.captures:
            new_board.grid[cr][cc] = EMPTY
        # Place piece at destination
        # Check promotion
        if self.is_man(piece):
            promo_row = 0 if self.owner(piece) == WHITE else BOARD_SIZE - 1
            if move.end[0] == promo_row:
                piece = WHITE_KING if self.owner(piece) == WHITE else BLACK_KING
        new_board.grid[move.end[0]][move.end[1]] = piece
        return new_board

    # ------------------------------------------------------------------ #
    #  Move generation                                                    #
    # ------------------------------------------------------------------ #

    def get_all_moves(self, player: int) -> list[Move]:
        """Get all legal moves for a player.
        Brazilian rules: captures are mandatory, and the longest capture chain must be chosen."""
        capture_moves: list[Move] = []
        simple_moves: list[Move] = []

        for r, c, piece in self.pieces(player):
            if self.is_king(piece):
                captures = self._king_capture_chains(r, c, player)
                if captures:
                    capture_moves.extend(captures)
                else:
                    simple_moves.extend(self._king_simple_moves(r, c))
            else:
                captures = self._man_capture_chains(r, c, player)
                if captures:
                    capture_moves.extend(captures)
                else:
                    simple_moves.extend(self._man_simple_moves(r, c, player))

        # Mandatory capture rule
        if capture_moves:
            # Maximum capture rule: keep only moves with the most captures
            max_cap = max(m.num_captures for m in capture_moves)
            capture_moves = [m for m in capture_moves if m.num_captures == max_cap]
            return capture_moves

        return simple_moves

    def get_capture_moves(self, player: int) -> list[Move]:
        """Return legal capture moves only (already filtered by maximum-capture rule)."""
        moves = self.get_all_moves(player)
        if not moves:
            return []
        return [m for m in moves if m.is_capture]

    # ---------- Man simple moves ---------- #

    def _man_simple_moves(self, r: int, c: int, player: int) -> list[Move]:
        """Non-capture diagonal moves for a regular piece (forward only)."""
        moves = []
        direction = -1 if player == WHITE else 1  # white moves up, black moves down
        for dc in (-1, 1):
            nr, nc = r + direction, c + dc
            if self.in_bounds(nr, nc) and self.grid[nr][nc] == EMPTY:
                promo = (nr == 0 and player == WHITE) or (nr == BOARD_SIZE - 1 and player == BLACK)
                moves.append(Move(start=(r, c), end=(nr, nc), is_promotion=promo))
        return moves

    # ---------- Man capture chains ---------- #

    def _man_capture_chains(self, r: int, c: int, player: int) -> list[Move]:
        """Find all capture chains for a man piece. Men capture forward and backward."""
        chains: list[Move] = []
        self._man_capture_dfs(r, c, r, c, player, frozenset(), [], chains)
        return chains

    def _man_capture_dfs(
        self,
        r: int, c: int,
        start_r: int, start_c: int,
        player: int,
        captured: frozenset[tuple[int, int]],
        path: list[tuple[int, int]],
        results: list[Move],
    ) -> None:
        """DFS to find all maximum-length capture sequences for a man."""
        found_further = False
        for dr in (-1, 1):
            for dc in (-1, 1):
                mr, mc = r + dr, c + dc  # mid square (enemy)
                lr, lc = r + 2 * dr, c + 2 * dc  # landing square
                if (
                    self.in_bounds(lr, lc)
                    and (mr, mc) not in captured
                    and self.grid[lr][lc] == EMPTY
                    and self.owner(self.grid[mr][mc]) == -player
                ):
                    # Check that landing square is either empty or our start (passing through)
                    if (lr, lc) == (start_r, start_c) or self.grid[lr][lc] == EMPTY:
                        found_further = True
                        new_captured = captured | {(mr, mc)}
                        new_path = path + [(lr, lc)]
                        self._man_capture_dfs(
                            lr, lc, start_r, start_c, player,
                            new_captured, new_path, results
                        )

        if not found_further and captured:
            end = path[-1] if path else (r, c)
            promo = (end[0] == 0 and player == WHITE) or (end[0] == BOARD_SIZE - 1 and player == BLACK)
            results.append(Move(
                start=(start_r, start_c),
                end=end,
                captures=tuple(captured),
                path=tuple(path),
                is_promotion=promo,
            ))

    # ---------- King simple moves ---------- #

    def _king_simple_moves(self, r: int, c: int) -> list[Move]:
        """Flying king: move any number of squares along a diagonal."""
        moves = []
        for dr in (-1, 1):
            for dc in (-1, 1):
                nr, nc = r + dr, c + dc
                while self.in_bounds(nr, nc) and self.grid[nr][nc] == EMPTY:
                    moves.append(Move(start=(r, c), end=(nr, nc)))
                    nr += dr
                    nc += dc
        return moves

    # ---------- King capture chains ---------- #

    def _king_capture_chains(self, r: int, c: int, player: int) -> list[Move]:
        """Find all capture chains for a flying king."""
        chains: list[Move] = []
        self._king_capture_dfs(r, c, r, c, player, frozenset(), [], chains)
        return chains

    def _king_capture_dfs(
        self,
        r: int, c: int,
        start_r: int, start_c: int,
        player: int,
        captured: frozenset[tuple[int, int]],
        path: list[tuple[int, int]],
        results: list[Move],
    ) -> None:
        """DFS for flying king capture chains.
        King flies along diagonal, jumps over exactly one enemy, lands on any empty square beyond."""
        found_further = False
        for dr in (-1, 1):
            for dc in (-1, 1):
                # Scan along diagonal for an enemy piece
                nr, nc = r + dr, c + dc
                while self.in_bounds(nr, nc) and self.grid[nr][nc] == EMPTY:
                    nr += dr
                    nc += dc

                if not self.in_bounds(nr, nc):
                    continue
                enemy_r, enemy_c = nr, nc

                # Must be an enemy and not already captured
                if self.owner(self.grid[enemy_r][enemy_c]) != -player:
                    continue
                if (enemy_r, enemy_c) in captured:
                    continue

                # Land on any empty square beyond the enemy
                lr, lc = enemy_r + dr, enemy_c + dc
                while self.in_bounds(lr, lc) and self.grid[lr][lc] == EMPTY:
                    found_further = True
                    new_captured = captured | {(enemy_r, enemy_c)}
                    new_path = path + [(lr, lc)]
                    self._king_capture_dfs(
                        lr, lc, start_r, start_c, player,
                        new_captured, new_path, results
                    )
                    lr += dr
                    lc += dc

                # Stop if we hit another piece after the enemy (can't jump two)
                # (the while loop above already handles this)

        if not found_further and captured:
            end = path[-1] if path else (r, c)
            results.append(Move(
                start=(start_r, start_c),
                end=end,
                captures=tuple(captured),
                path=tuple(path),
            ))

    # ------------------------------------------------------------------ #
    #  Terminal / utility                                                 #
    # ------------------------------------------------------------------ #

    def has_pieces(self, player: int) -> bool:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self.owner(self.grid[r][c]) == player:
                    return True
        return False

    def is_terminal(self, current_player: int) -> bool:
        """Game is over if current player has no pieces or no legal moves."""
        if not self.has_pieces(current_player):
            return True
        if not self.get_all_moves(current_player):
            return True
        return False

    def utility(self, player: int) -> float:
        """Returns +1000 if player wins, -1000 if player loses, 0 otherwise.
        Should only be called on terminal states."""
        if not self.has_pieces(-player) or not self.get_all_moves(-player):
            return 1000.0
        if not self.has_pieces(player) or not self.get_all_moves(player):
            return -1000.0
        return 0.0

    # ------------------------------------------------------------------ #
    #  Display                                                            #
    # ------------------------------------------------------------------ #

    def __str__(self) -> str:
        symbols = {
            EMPTY: '·', WHITE_MAN: '⚪', WHITE_KING: '♔',
            BLACK_MAN: '⚫', BLACK_KING: '♚',
        }
        lines = ['  0 1 2 3 4 5 6 7']
        for r in range(BOARD_SIZE):
            row_str = f"{r} " + ' '.join(symbols[self.grid[r][c]] for c in range(BOARD_SIZE))
            lines.append(row_str)
        return '\n'.join(lines)
