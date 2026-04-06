"""Static evaluation functions for Brazilian checkers (H1–H4 ladder).

Each public ``heuristic_h*`` matches the signature expected by search:
``(board, player) -> float`` with positive scores favoring ``player``.
Internal helpers are side-relative unless noted.
"""
from __future__ import annotations

from board import BOARD_SIZE, EMPTY, WHITE, Board

# Piece-square tables (board row/col index). Men table is for White advancing
# downward; Black men use row mirrored in _pst_score. Kings use fixed coords.
PST_MAN_WHITE = (
    (0, 0, 0, 0, 0, 0, 0, 0),
    (7, 0, 7, 0, 7, 0, 7, 0),
    (0, 3, 0, 5, 0, 5, 0, 3),
    (3, 0, 5, 0, 5, 0, 3, 0),
    (0, 5, 0, 5, 0, 5, 0, 5),
    (5, 0, 3, 0, 3, 0, 5, 0),
    (0, 3, 0, 1, 0, 1, 0, 3),
    (4, 0, 4, 0, 4, 0, 4, 0),
)

PST_KING = (
    (0, 0, 1, 0, 1, 0, 0, 0),
    (0, 2, 0, 3, 0, 3, 0, 0),
    (1, 0, 4, 0, 4, 0, 2, 0),
    (0, 4, 0, 6, 0, 6, 0, 3),
    (3, 0, 6, 0, 6, 0, 4, 0),
    (0, 2, 0, 4, 0, 4, 0, 1),
    (0, 0, 3, 0, 3, 0, 2, 0),
    (0, 0, 1, 0, 1, 0, 0, 0),
)


def _for_each_dark_square(board: Board):
    """Yield ``(row, col, piece)`` for every occupied dark square.

    Args:
        board: Current position.

    Yields:
        Dark-square coordinates and piece code (non-empty).
    """
    for r in range(BOARD_SIZE):
        start_c = 0 if r % 2 == 0 else 1
        for c in range(start_c, BOARD_SIZE, 2):
            p = board.grid[r][c]
            if p != EMPTY:
                yield r, c, p


def _material(board: Board, player: int, man_value: float, king_value: float) -> float:
    """Material balance: own minus opponent men/kings scaled by weights.

    Args:
        board: Position.
        player: Side to evaluate for (``WHITE`` / ``BLACK``).
        man_value: Weight per man difference.
        king_value: Weight per king difference.

    Returns:
        Signed scalar; positive if ``player`` is ahead in weighted material.
    """
    own_men, own_kings = board.count_pieces(player)
    opp_men, opp_kings = board.count_pieces(-player)
    return man_value * (own_men - opp_men) + king_value * (own_kings - opp_kings)


def _pst_score(board: Board, player: int) -> float:
    """Sum piece-square bonuses from ``player``'s perspective.

    White men use ``PST_MAN_WHITE``; Black men use the same table with row
    mirrored. Kings use ``PST_KING`` on absolute coordinates.

    Args:
        board: Position.
        player: Root player for sign of contributions.

    Returns:
        PST total; positive favors ``player``.
    """
    score = 0.0
    for r, c, p in _for_each_dark_square(board):
        owner = board.owner(p)
        rr = r if owner == WHITE else (BOARD_SIZE - 1 - r)
        val = PST_KING[r][c] if board.is_king(p) else PST_MAN_WHITE[rr][c]
        score += val if owner == player else -val
    return score


def _advancement(board: Board, player: int) -> float:
    """Normalize forward progress of men toward promotion (per side), net for ``player``.

    Args:
        board: Position.
        player: Side to maximize for.

    Returns:
        Advancement term; higher means ``player``'s men are closer to crowning.
    """
    score = 0.0
    denom = BOARD_SIZE - 1
    for r, c, p in _for_each_dark_square(board):
        if not board.is_man(p):
            continue
        owner = board.owner(p)
        v = (denom - r) / denom if owner == WHITE else r / denom
        score += v if owner == player else -v
    return score


def _back_rank_integrity(board: Board, player: int) -> float:
    """Count own minus opponent men still on their respective back ranks.

    Args:
        board: Position.
        player: Side to evaluate for.

    Returns:
        Difference in back-rank man counts.
    """
    own_back = BOARD_SIZE - 1 if player == WHITE else 0
    opp_back = BOARD_SIZE - 1 - own_back
    own = sum(1 for c in range(0, BOARD_SIZE, 2) if board.owner(board.grid[own_back][c]) == player and board.is_man(board.grid[own_back][c]))
    opp = sum(1 for c in range(0, BOARD_SIZE, 2) if board.owner(board.grid[opp_back][c]) == -player and board.is_man(board.grid[opp_back][c]))
    return float(own - opp)


def _adjacent_positions(r: int, c: int) -> list[tuple[int, int]]:
    """Diagonal neighbors inside the board (up to four squares).

    Args:
        r, c: Square coordinates.

    Returns:
        List of in-bounds diagonal ``(row, col)``.
    """
    out: list[tuple[int, int]] = []
    for dr in (-1, 1):
        for dc in (-1, 1):
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                out.append((nr, nc))
    return out


def _support_score(board: Board, player: int) -> float:
    """Reward friendly diagonal neighbors; small penalty for isolated pieces.

    Args:
        board: Position.
        player: Side to maximize for.

    Returns:
        Aggregated support term from ``player``'s perspective.
    """
    score = 0.0
    for r, c, p in _for_each_dark_square(board):
        owner = board.owner(p)
        support = 0
        for nr, nc in _adjacent_positions(r, c):
            if board.owner(board.grid[nr][nc]) == owner:
                support += 1
        contrib = support * 0.25 - (0.3 if support == 0 else 0.0)
        score += contrib if owner == player else -contrib
    return score


def _threats_on_piece(board: Board, r: int, c: int, defender: int) -> int:
    """Count enemy men/kings diagonally adjacent that could jump over ``(r,c)``.

    Args:
        board: Position.
        r, c: Square of the defended piece.
        defender: Side that owns the piece at ``(r,c)``.

    Returns:
        Number of immediate jump threats through this square.
    """
    threats = 0
    for er, ec in _adjacent_positions(r, c):
        enemy_piece = board.grid[er][ec]
        if enemy_piece == EMPTY or board.owner(enemy_piece) != -defender:
            continue
        lr, lc = 2 * r - er, 2 * c - ec
        if 0 <= lr < BOARD_SIZE and 0 <= lc < BOARD_SIZE and board.grid[lr][lc] == EMPTY:
            threats += 1
    return threats


def _captureability_score(board: Board, player: int) -> float:
    """Negative score proportional to how exposed ``player``'s pieces are to jumps.

    Args:
        board: Position.
        player: Side to evaluate for.

    Returns:
        Sum of threat penalties (more negative is worse for ``player``).
    """
    score = 0.0
    for r, c, p in _for_each_dark_square(board):
        owner = board.owner(p)
        threats = _threats_on_piece(board, r, c, owner)
        piece_w = 1.4 if board.is_king(p) else 1.0
        contrib = -piece_w * threats
        score += contrib if owner == player else -contrib
    return score


def _sieve_penalty(board: Board, player: int) -> float:
    """Penalize ``player`` for structural 'holes' in the home formation.

    Compares hole counts between sides in each home quadrant (advanced pieces
    without rear support on adjacent rows).

    Args:
        board: Position.
        player: Side to maximize for.

    Returns:
        ``opponent_holes - own_holes`` as float.
    """
    def one_side(side: int) -> int:
        home_rows = range(4, 8) if side == WHITE else range(0, 4)
        holes = 0
        for r in home_rows:
            start_c = 0 if r % 2 == 0 else 1
            for c in range(start_c, BOARD_SIZE, 2):
                if board.grid[r][c] != EMPTY:
                    continue
                behind_r = r + 1 if side == WHITE else r - 1
                adv_r = r - 1 if side == WHITE else r + 1
                has_behind_support = False
                has_advanced_piece = False
                for dc in (-1, 1):
                    bc = c + dc
                    ac = c + dc
                    if 0 <= behind_r < BOARD_SIZE and 0 <= bc < BOARD_SIZE and board.owner(board.grid[behind_r][bc]) == side:
                        has_behind_support = True
                    if 0 <= adv_r < BOARD_SIZE and 0 <= ac < BOARD_SIZE and board.owner(board.grid[adv_r][ac]) == side:
                        has_advanced_piece = True
                if has_advanced_piece and not has_behind_support:
                    holes += 1
        return holes

    return float(one_side(-player) - one_side(player))


def _edge_penalty(board: Board, player: int) -> float:
    """Small penalty for ``player``'s pieces sitting on left/right file edges.

    Args:
        board: Position.
        player: Side to evaluate for.

    Returns:
        Negative contribution when ``player`` has edge pieces.
    """
    score = 0.0
    for r, c, p in _for_each_dark_square(board):
        if c not in (0, BOARD_SIZE - 1):
            continue
        owner = board.owner(p)
        score += (-0.4 if owner == player else 0.4)
    return score


def _phase(board: Board) -> float:
    """Scalar in ``[0, 1]``: opening (1.0) vs endgame (0.0) from piece count.

    Args:
        board: Position.

    Returns:
        1.0 when many pieces remain, 0.0 in very sparse positions, linear between.
    """
    total = board.total_pieces() if hasattr(board, "total_pieces") else sum(1 for _ in _for_each_dark_square(board))
    if total <= 9:
        return 0.0
    if total >= 24:
        return 1.0
    return (total - 9) / 15.0


def _endgame_king_chase(board: Board, player: int) -> float:
    """Encourage own kings to close on enemy material when ahead; deter when behind.

    Uses Manhattan distance to nearest opposite targets when kings exist.

    Args:
        board: Position.
        player: Side to evaluate for.

    Returns:
        Chase term (negative if ``player`` should approach, positive if opponent
        kings should approach ``player``'s army); 0 if not applicable.
    """
    own_targets: list[tuple[int, int]] = []
    opp_targets: list[tuple[int, int]] = []
    own_ks: list[tuple[int, int]] = []
    opp_ks: list[tuple[int, int]] = []
    for r, c, p in _for_each_dark_square(board):
        owner = board.owner(p)
        if owner == player:
            own_targets.append((r, c))
            if board.is_king(p):
                own_ks.append((r, c))
        else:
            opp_targets.append((r, c))
            if board.is_king(p):
                opp_ks.append((r, c))
    if not own_targets or not opp_targets:
        return 0.0
    mat_adv = _material(board, player, 1.0, 1.3)
    if mat_adv >= 0 and own_ks and opp_targets:
        d = 0.0
        for kr, kc in own_ks:
            d += min(abs(kr - tr) + abs(kc - tc) for tr, tc in opp_targets)
        return -d / len(own_ks)
    if opp_ks and own_targets:
        d = 0.0
        for kr, kc in opp_ks:
            d += min(abs(kr - tr) + abs(kc - tc) for tr, tc in own_targets)
        return d / len(opp_ks)
    return 0.0


def heuristic_h1(board: Board, player: int) -> float:
    """H1: pure material baseline.

    Args:
        board: Position to score.
        player: Root player (``WHITE`` / ``BLACK``); positive score is good for them.

    Returns:
        Weighted men/kings difference.
    """
    return _material(board, player, 1.0, 1.3)


def heuristic_h2(board: Board, player: int) -> float:
    """H2: material plus piece-square tables (scaled material + PST).

    Args:
        board: Position to score.
        player: Root player.

    Returns:
        Combined material and positional score from ``player``'s view.
    """
    return _material(board, player, 100.0, 130.0) + _pst_score(board, player)


def heuristic_h3(board: Board, player: int) -> float:
    """H3: H2 plus mobility, back rank, and advancement.

    Args:
        board: Position to score.
        player: Root player.

    Returns:
        Linear combination of material, PST, mobility, back rank, advancement.
    """
    material = _material(board, player, 100.0, 130.0)
    pst = _pst_score(board, player)
    mobility = len(board.get_all_moves(player)) - len(board.get_all_moves(-player))
    back_rank = _back_rank_integrity(board, player)
    advancement = _advancement(board, player)
    return material + pst + 8.0 * mobility + 6.0 * back_rank + 3.0 * advancement


def heuristic_h4(board: Board, player: int) -> float:
    """H4: structural and tactical terms with phase-dependent weights.

    Blends opening vs endgame emphasis using ``_phase``; includes support,
    captureability, sieve, edge, and king-chase components.

    Args:
        board: Position to score.
        player: Root player.

    Returns:
        Weighted sum of all features from ``player``'s perspective.
    """
    phase = _phase(board)  # 1 opening, 0 endgame
    material = _material(board, player, 100.0, 130.0)
    pst = _pst_score(board, player)
    mobility = len(board.get_all_moves(player)) - len(board.get_all_moves(-player))
    back_rank = _back_rank_integrity(board, player)
    advancement = _advancement(board, player)
    support = _support_score(board, player)
    captureability = _captureability_score(board, player)
    sieve = _sieve_penalty(board, player)
    endgame_chase = _endgame_king_chase(board, player)

    w_material = 1.0
    w_pst = 0.8 * phase + 0.3 * (1.0 - phase)
    w_back = 6.0 * phase
    w_mob = 6.0 * phase + 12.0 * (1.0 - phase)
    w_adv = 2.0 * phase + 10.0 * (1.0 - phase)
    w_support = 8.0 * phase + 4.0 * (1.0 - phase)
    w_captureability = 10.0
    w_sieve = 7.0 * phase
    w_edge = 4.0 * phase + 2.0 * (1.0 - phase)
    w_chase = 0.0 * phase + 6.0 * (1.0 - phase)
    return (
        w_material * material
        + w_pst * pst
        + w_back * back_rank
        + w_mob * mobility
        + w_adv * advancement
        + w_support * support
        + w_captureability * captureability
        + w_sieve * sieve
        + w_edge * _edge_penalty(board, player)
        + w_chase * endgame_chase
    )
