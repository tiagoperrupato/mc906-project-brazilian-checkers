from __future__ import annotations
import pygame
from board import Board, WHITE, EMPTY, BOARD_SIZE
from move import Move

# Colors
COLOR_LIGHT_SQ = (240, 217, 181)
COLOR_DARK_SQ = (181, 136, 99)
COLOR_HIGHLIGHT = (255, 255, 100, 150)
COLOR_VALID_MOVE = (100, 200, 100, 180)
COLOR_LAST_MOVE = (200, 200, 100, 100)
COLOR_WHITE_PIECE = (255, 255, 255)
COLOR_BLACK_PIECE = (30, 30, 30)
COLOR_KING_CROWN = (218, 165, 32)
COLOR_BG_PANEL = (45, 45, 55)
COLOR_TEXT = (220, 220, 220)
COLOR_TEXT_LABEL = (160, 160, 180)

SQUARE_SIZE = 80
BOARD_PX = SQUARE_SIZE * BOARD_SIZE
PANEL_WIDTH = 280
WINDOW_WIDTH = BOARD_PX + PANEL_WIDTH
WINDOW_HEIGHT = BOARD_PX
PIECE_RADIUS = SQUARE_SIZE // 2 - 8
PIECE_OUTLINE = 3


class Renderer:
    """Renders the checkers board and UI using Pygame."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.font = pygame.font.SysFont("Segoe UI", 18)
        self.font_big = pygame.font.SysFont("Segoe UI", 24, bold=True)
        self.font_small = pygame.font.SysFont("Segoe UI", 14)
        self.font_crown = pygame.font.SysFont("Segoe UI", 28, bold=True)

    # ------------------------------------------------------------------ #
    #  Board drawing                                                      #
    # ------------------------------------------------------------------ #


    # Generator that yields frames of the move animation. Caller should call next() on it each frame until it raises StopIteration.
    def animate_move(
        self,
        board: Board,
        move: Move | None = None,
        frames_per_step: int = 12,
        lerp: bool = True,
    ):
        full_path = [move.start] + list(move.path) if move.is_capture else [move.start, move.end]
        affected_squares = full_path + list(move.captures)
        # deep copy grid:
        grid = [row[:] for row in board.grid]
        steps = len(full_path)
        moving_piece = grid[move.start[0]][move.start[1]]
        captured_positions = list(move.captures)
        captured_pieces = [grid[cap[0]][cap[1]] for cap in move.captures]
        total_frames = frames_per_step * (steps - 1)
        ellapsed_frames = 0
        current_pos = full_path[0]
    
        i = 0
        while(ellapsed_frames < total_frames):
            if ellapsed_frames >= frames_per_step * i:
                i += 1
                prev_pos = full_path[i-1]
                current_pos = full_path[i]
                delta_y = current_pos[0] - prev_pos[0]
                to_capture = None
                for j, pos in enumerate(captured_positions):
                    if Board.is_between(prev_pos, current_pos, pos):
                        if not lerp:
                            captured_positions.pop(j)
                            captured_pieces.pop(j)
                        else:
                            to_capture = j
                        break
            
        # Draw the board with pieces in their original positions moving and captured pieces
            self._draw_squares(None, None, last_move=move)
            self._draw_pieces_except(grid, exclude=affected_squares)
            
            if lerp:
                mid_y = (prev_pos[0] * (frames_per_step * i - ellapsed_frames) + current_pos[0] * (ellapsed_frames - frames_per_step * (i-1))) / (frames_per_step)
                mid_x = (prev_pos[1] * (frames_per_step * i - ellapsed_frames) + current_pos[1] * (ellapsed_frames - frames_per_step * (i-1))) / (frames_per_step)
                new_pos = (mid_y, mid_x)
                if to_capture is not None and (captured_positions[to_capture][0] - mid_y) * (delta_y) >= -0.3 * delta_y:  # Passed the captured piece
                    captured_pieces.pop(to_capture)
                    captured_positions.pop(to_capture)
                    to_capture = None
            else:
                new_pos = current_pos        
            self._draw_piece_at(new_pos[0], new_pos[1], Board.is_white(moving_piece), Board.is_king(moving_piece))
            for pos, piece in zip(captured_positions, captured_pieces):
                self._draw_piece_at(pos[0], pos[1], Board.is_white(piece), Board.is_king(piece))
            ellapsed_frames += 1
            yield  # Pause here to render the frame
        
        # Wait a moment on the final position before finishing the animation
        for _ in range(frames_per_step // 2):
            self._draw_squares(None, None, last_move=move)
            self._draw_pieces_except(grid, exclude=affected_squares)
            self._draw_piece_at(full_path[-1][0], full_path[-1][1], Board.is_white(moving_piece), Board.is_king(moving_piece))
            yield
        return
        

    def draw_board(
        self,
        board: Board,
        selected: tuple[int, int] | None = None,
        valid_moves: list[Move] | None = None,
        last_move: Move | None = None,
    ) -> None:
        self._draw_squares(selected, valid_moves, last_move)
        self._draw_pieces(board)

    def _draw_squares(
        self,
        selected: tuple[int, int] | None,
        valid_moves: list[Move] | None,
        last_move: Move | None,
    ) -> None:
        valid_ends = set()
        if valid_moves:
            for m in valid_moves:
                valid_ends.add(m.end)

        last_squares = set()
        if last_move:
            last_squares.add(last_move.start)
            last_squares.add(last_move.end)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x = c * SQUARE_SIZE
                y = r * SQUARE_SIZE
                is_dark = (r + c) % 2 == 0
                color = COLOR_DARK_SQ if is_dark else COLOR_LIGHT_SQ
                pygame.draw.rect(self.screen, color, (x, y, SQUARE_SIZE, SQUARE_SIZE))

                # Last move highlight
                if (r, c) in last_squares:
                    s = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
                    s.fill(COLOR_LAST_MOVE)
                    self.screen.blit(s, (x, y))

                # Selected highlight
                if selected and (r, c) == selected:
                    s = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
                    s.fill(COLOR_HIGHLIGHT)
                    self.screen.blit(s, (x, y))

                # Valid move dots
                if (r, c) in valid_ends:
                    cx = x + SQUARE_SIZE // 2
                    cy = y + SQUARE_SIZE // 2
                    pygame.draw.circle(self.screen, (100, 200, 100), (cx, cy), 12)
                    pygame.draw.circle(self.screen, (60, 150, 60), (cx, cy), 12, 2)

    def _draw_pieces(self, board: Board) -> None:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                piece = board.grid[r][c]
                if piece == EMPTY:
                    continue
                self._draw_piece_at(r, c, Board.is_white(piece), Board.is_king(piece))


    def _draw_pieces_except(self, grid: list[list[int]], exclude: list[tuple[int, int]]
                                                              ) -> None:
        # Draw pieces in their original positions except the specified squares
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if (r, c) in exclude:
                    continue
                piece = grid[r][c]
                if piece != EMPTY:
                    self._draw_piece_at(r, c, Board.is_white(piece), Board.is_king(piece))
    
    def _draw_piece_at(self, r: int, c: int, is_white: bool, is_king: bool) -> None:
        cx = c * SQUARE_SIZE + SQUARE_SIZE // 2
        cy = r * SQUARE_SIZE + SQUARE_SIZE // 2
        if is_white:  # White
            color = COLOR_WHITE_PIECE
            outline = (180, 180, 180)
        else:  # Black
            color = COLOR_BLACK_PIECE
            outline = (80, 80, 80)

        # Shadow
        pygame.draw.circle(self.screen, (0, 0, 0, 80), (cx + 2, cy + 3), PIECE_RADIUS)
        # Main circle
        pygame.draw.circle(self.screen, color, (cx, cy), PIECE_RADIUS)
        pygame.draw.circle(self.screen, outline, (cx, cy), PIECE_RADIUS, PIECE_OUTLINE)

        # Inner ring for depth effect
        inner_r = PIECE_RADIUS - 6
        if is_white:
            pygame.draw.circle(self.screen, (235, 235, 235), (cx, cy), inner_r, 2)
        else:
            pygame.draw.circle(self.screen, (60, 60, 60), (cx, cy), inner_r, 2)

        # King crown
        if is_king:
            crown_color = COLOR_KING_CROWN
            crown_text = self.font_crown.render("♛", True, crown_color)
            tr = crown_text.get_rect(center=(cx, cy))
            self.screen.blit(crown_text, tr)

    # ------------------------------------------------------------------ #
    #  Side panel                                                         #
    # ------------------------------------------------------------------ #

    def draw_panel(
        self,
        current_player: int,
        move_number: int,
        last_stats: dict | None = None,
        game_result: str | None = None,
        white_label: str = "White",
        black_label: str = "Black",
        thinking: bool = False,
    ) -> None:
        # Panel background
        panel_rect = pygame.Rect(BOARD_PX, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, COLOR_BG_PANEL, panel_rect)
        pygame.draw.line(self.screen, (70, 70, 80), (BOARD_PX, 0), (BOARD_PX, WINDOW_HEIGHT), 2)

        x = BOARD_PX + 20
        y = 20

        # Title
        title = self.font_big.render("Brazilian Checkers", True, COLOR_TEXT)
        self.screen.blit(title, (x, y))
        y += 40

        # Players
        player_name = white_label if current_player == WHITE else black_label
        turn_text = self.font.render(f"Turn: {player_name}", True, COLOR_TEXT)
        self.screen.blit(turn_text, (x, y))
        y += 25

        move_text = self.font.render(f"Move #{move_number}", True, COLOR_TEXT_LABEL)
        self.screen.blit(move_text, (x, y))
        y += 30

        if thinking:
            think_text = self.font.render("AI thinking...", True, (255, 200, 100))
            self.screen.blit(think_text, (x, y))
            y += 30

        # Separator
        pygame.draw.line(self.screen, (80, 80, 90), (x, y), (x + PANEL_WIDTH - 40, y))
        y += 15

        # Last move stats
        if last_stats:
            stats_title = self.font.render("Last Move Stats", True, COLOR_TEXT)
            self.screen.blit(stats_title, (x, y))
            y += 25

            stat_items = [
                ("Depth", str(last_stats.get("depth", "-"))),
                ("Nodes", f"{last_stats.get('nodes', 0):,}"),
                ("Time", f"{last_stats.get('time_ms', 0):.0f} ms"),
                ("α cutoffs", str(last_stats.get("alpha_cutoffs", 0))),
                ("β cutoffs", str(last_stats.get("beta_cutoffs", 0))),
            ]
            for label, value in stat_items:
                lbl = self.font_small.render(f"{label}:", True, COLOR_TEXT_LABEL)
                val = self.font_small.render(value, True, COLOR_TEXT)
                self.screen.blit(lbl, (x + 5, y))
                self.screen.blit(val, (x + 100, y))
                y += 20

        y += 15
        pygame.draw.line(self.screen, (80, 80, 90), (x, y), (x + PANEL_WIDTH - 40, y))
        y += 15

        # Game result
        if game_result:
            result_text = self.font_big.render(game_result, True, (255, 220, 100))
            self.screen.blit(result_text, (x, y))
            y += 35
            hint = self.font_small.render("Press R to restart, Q to quit", True, COLOR_TEXT_LABEL)
            self.screen.blit(hint, (x, y))

        # Controls hint at bottom
        y = WINDOW_HEIGHT - 80
        pygame.draw.line(self.screen, (80, 80, 90), (x, y), (x + PANEL_WIDTH - 40, y))
        y += 10
        hints = [
            "R = Restart  |  Q = Quit",
            "Click piece, then click destination",
        ]
        for h in hints:
            ht = self.font_small.render(h, True, COLOR_TEXT_LABEL)
            self.screen.blit(ht, (x, y))
            y += 18

    # ------------------------------------------------------------------ #
    #  Coordinate helpers                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def pixel_to_board(mx: int, my: int) -> tuple[int, int] | None:
        """Convert pixel coords to board (row, col). Returns None if outside board."""
        if mx < 0 or mx >= BOARD_PX or my < 0 or my >= WINDOW_HEIGHT:
            return None
        c = mx // SQUARE_SIZE
        r = my // SQUARE_SIZE
        if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            return (r, c)
        return None
