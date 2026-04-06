"""Brazilian Checkers — Main entry point.

Usage:
    python main.py                     # Interactive mode selector
    python main.py --mode human_vs_ai  # Human (white) vs AI (black)
    python main.py --mode ai_vs_ai     # AI H1 (white) vs AI H3 (black)
    python main.py --heuristic h1      # Choose heuristic for AI opponent (default: h3)
    python main.py --time 1.0          # Time limit per AI move in seconds
"""
from __future__ import annotations
import sys
import argparse
import threading
import pygame

from board import WHITE, BLACK
from game import Game
from move import Move
from ai.alphabeta import alphabeta_iterative_deepening
from ai.heuristics import heuristic_h1, heuristic_h2, heuristic_h3, heuristic_h4
from ai.stats import SearchStats
from gui.renderer import Renderer, WINDOW_WIDTH, WINDOW_HEIGHT
from gui.input_handler import InputHandler


# ------------------------------------------------------------------ #
#  Configuration                                                      #
# ------------------------------------------------------------------ #

HEURISTICS = {"h1": heuristic_h1, "h2": heuristic_h2, "h3": heuristic_h3, "h4": heuristic_h4}
FPS = 60


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Brazilian Checkers AI")
    p.add_argument("--mode", choices=["human_vs_ai", "ai_vs_ai", "human_vs_human"], default=None)
    p.add_argument("--heuristic", choices=["h1", "h2", "h3", "h4"], default="h3",
                   help="Heuristic for the AI opponent in human_vs_ai mode")
    p.add_argument("--white-heuristic", choices=["h1", "h2", "h3", "h4"], default="h1",
                   help="Heuristic for white AI in ai_vs_ai mode")
    p.add_argument("--black-heuristic", choices=["h1", "h2", "h3", "h4"], default="h3",
                   help="Heuristic for black AI in ai_vs_ai mode")
    p.add_argument("--time", type=float, default=1.0, help="Time limit per AI move (seconds)")
    p.add_argument("--no-animations", action="store_true", help="Disable move animations for faster play")
    p.add_argument("--quiescence", dest="quiescence", action="store_true", default=True,
                   help="Enable quiescence search (default: on)")
    p.add_argument("--no-quiescence", dest="quiescence", action="store_false",
                   help="Disable quiescence search")
    p.add_argument("--tt", dest="tt", action="store_true", default=True,
                   help="Enable transposition table (default: on)")
    p.add_argument("--no-tt", dest="tt", action="store_false",
                   help="Disable transposition table")
    return p.parse_args()    


# ------------------------------------------------------------------ #
#  Mode selection menu                                                #
# ------------------------------------------------------------------ #

def show_menu(screen: pygame.Surface) -> str:
    font_title = pygame.font.SysFont("Segoe UI", 42, bold=True)
    font_opt = pygame.font.SysFont("Segoe UI", 28)
    font_hint = pygame.font.SysFont("Segoe UI", 18)

    options = [
        ("1 — Human  vs  AI", "human_vs_ai"),
        ("2 — AI  vs  AI", "ai_vs_ai"),
        ("3 — Human  vs  Human", "human_vs_human"),
    ]

    while True:
        screen.fill((35, 35, 45))

        title = font_title.render("Brazilian Checkers", True, (255, 220, 100))
        screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 80))

        subtitle = font_hint.render("Adversarial Search — MC906", True, (160, 160, 180))
        screen.blit(subtitle, (WINDOW_WIDTH // 2 - subtitle.get_width() // 2, 135))

        y = 220
        for label, _ in options:
            text = font_opt.render(label, True, (220, 220, 220))
            screen.blit(text, (WINDOW_WIDTH // 2 - text.get_width() // 2, y))
            y += 55

        hint = font_hint.render("Press 1, 2, or 3 to select mode", True, (130, 130, 150))
        screen.blit(hint, (WINDOW_WIDTH // 2 - hint.get_width() // 2, y + 30))

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    return "human_vs_ai"
                if event.key == pygame.K_2:
                    return "ai_vs_ai"
                if event.key == pygame.K_3:
                    return "human_vs_human"
                if event.key == pygame.K_q:
                    pygame.quit()
                    sys.exit()


# ------------------------------------------------------------------ #
#  Main game loop                                                     #
# ------------------------------------------------------------------ #

def run_game(
    screen: pygame.Surface,
    mode: str,
    ai_configs: dict,
    time_limit: float,
    use_quiescence: bool,
    use_tt: bool,
    animations: bool = True,
) -> None:
    renderer = Renderer(screen)
    input_handler = InputHandler(renderer)
    clock = pygame.time.Clock()

    game = Game()
    stats: dict[int, SearchStats] = {}
    last_move_display: dict | None = None
    last_move: Move | None = None

    # Determine which players are human / AI
    if mode == "human_vs_ai":
        human_players = {WHITE}
        ai_players = {BLACK}
        stats[BLACK] = SearchStats()
        white_label = "Human"
        black_label = f"AI ({ai_configs[BLACK]['name']})"
    elif mode == "ai_vs_ai":
        human_players = set()
        ai_players = {WHITE, BLACK}
        stats[WHITE] = SearchStats()
        stats[BLACK] = SearchStats()
        white_label = f"AI ({ai_configs[WHITE]['name']})"
        black_label = f"AI ({ai_configs[BLACK]['name']})"
    else:  # human_vs_human
        human_players = {WHITE, BLACK}
        ai_players = set()
        white_label = "Human (W)"
        black_label = "Human (B)"

    # AI thinking state
    ai_thinking = False
    ai_result: list = []  # [Move, score] set by the thread

    def ai_think(board, player, heuristic, tl, st, result_list):
        move, score = alphabeta_iterative_deepening(
            board, player, heuristic, tl, st, use_quiescence=use_quiescence, use_tt=use_tt
        )
        result_list.clear()
        result_list.append(move)
        result_list.append(score)

    running = True
    move_animator = None
    while running:
        # ---- Events ---- #
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                    break
                if event.key == pygame.K_r:
                    # Restart
                    game = Game()
                    input_handler.reset()
                    last_move_display = None
                    last_move = None
                    ai_thinking = False
                    ai_result.clear()
                    for s in stats.values():
                        s.__init__()
                    continue
        
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not game.is_over and not ai_thinking and game.current_player in human_players:
                    mx, my = event.pos
                    legal = game.get_legal_moves()
                    move = input_handler.handle_click(mx, my, game.board, legal, game.current_player)
                    if move:
                        last_move = move
                        if animations and move_animator is not None:
                            for _ in move_animator:  # Render the ongoing animation before starting the next one
                                pygame.display.flip()
                                clock.tick(FPS)
                        
                        # Animator created before making the move because we need the original board state for the animation
                        move_animator = renderer.animate_move(game.board, move, frames_per_step=12)
                        game.make_move(move)
                        input_handler.reset()

        if not running:
            break

        # ---- AI turn ---- #
        if (
            not game.is_over
            and not ai_thinking
            and game.current_player in ai_players
        ):
            player = game.current_player
            cfg = ai_configs[player]
            ai_thinking = True
            ai_result.clear()
            t = threading.Thread(
                target=ai_think,
                args=(game.board, player, cfg["heuristic"], time_limit, stats.get(player), ai_result),
                daemon=True,
            )
            t.start()

        # Check if AI finished
        if ai_thinking and len(ai_result) == 2:
            ai_thinking = False
            ai_move = ai_result[0]
            if ai_move:
                last_move = ai_move
                player = game.current_player
                st = stats.get(player)
                if st and st.move_stats:
                    ms = st.move_stats[-1]
                    last_move_display = {
                        "depth": ms.depth_reached,
                        "nodes": ms.nodes_expanded,
                        "time_ms": ms.time_elapsed * 1000,
                        "alpha_cutoffs": ms.alpha_cutoffs,
                        "beta_cutoffs": ms.beta_cutoffs,
                    }

                if animations and move_animator is not None:
                    for _ in move_animator:  # Render the ongoing animation before starting the next one
                        pygame.display.flip()
                        clock.tick(FPS)
                
                move_animator = renderer.animate_move(game.board, ai_move, frames_per_step=12)
                game.make_move(ai_move) 

        # ---- Render ---- #
        if animations and move_animator is not None:
            try:
                next(move_animator)
            except StopIteration:
                move_animator = None
        else:
            renderer.draw_board(
                game.board,
                selected=input_handler.selected,
                valid_moves=input_handler.valid_moves if input_handler.selected else None,
                last_move=last_move,
            )
        
        game_result = None
        if game.is_over:
            game_result = game.result_str()

        renderer.draw_panel(
            current_player=game.current_player,
            move_number=len(game.move_history) + 1,
            last_stats=last_move_display,
            game_result=game_result,
            white_label=white_label,
            black_label=black_label,
            thinking=ai_thinking,
        )

        pygame.display.flip()
        clock.tick(FPS)


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

def main():
    args = parse_args()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Brazilian Checkers — MC906")

    mode = args.mode
    if mode is None:
        mode = show_menu(screen)

    # Build AI configs
    ai_configs: dict = {}
    if mode == "human_vs_ai":
        h = HEURISTICS[args.heuristic]
        ai_configs[BLACK] = {"heuristic": h, "name": args.heuristic.upper()}
    elif mode == "ai_vs_ai":
        ai_configs[WHITE] = {"heuristic": HEURISTICS[args.white_heuristic], "name": args.white_heuristic.upper()}
        ai_configs[BLACK] = {"heuristic": HEURISTICS[args.black_heuristic], "name": args.black_heuristic.upper()}

    run_game(
        screen,
        mode,
        ai_configs,
        args.time,
        args.quiescence,
        args.tt,
        animations=not args.no_animations,
    )

    pygame.quit()


if __name__ == "__main__":
    main()
