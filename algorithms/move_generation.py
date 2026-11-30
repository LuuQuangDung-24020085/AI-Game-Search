
def generate_candidate_moves(board, radius=1):
    """
    Generate empty cells near existing stones.

    Optimized version:
    Use board.history instead of scanning
    the entire board to find occupied cells.
    """

    if radius < 0:
        raise ValueError("Radius must be non-negative")

    if board.is_terminal():
        return []

    if board.size == 3 and board.win_length == 3:
        return board.legal_moves()

    # First move: choose the center
    if not board.history:
        center = board.size // 2
        return [(center, center)]

    candidates = set()

    # Use move history instead of scanning all cells
    for r, c in board.history:

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):

                nr = r + dr
                nc = c + dc

                if (
                    0 <= nr < board.size
                    and 0 <= nc < board.size
                    and board.board[nr][nc] == 0
                ):
                    candidates.add((nr, nc))

    center = board.size // 2

    return sorted(
        candidates,
        key=lambda move: (
            abs(move[0] - center) + abs(move[1] - center),
            move[0],
            move[1]
        )
    )
