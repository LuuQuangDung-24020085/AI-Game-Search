
def generate_candidate_moves(board, radius=1):
    """
    Generate empty cells near existing stones.

    If the board is empty, return the center cell.
    """

    if radius < 0:
        raise ValueError("Radius must be non-negative")

    if board.is_terminal():
        return []

    occupied = [
        (r, c)
        for r in range(board.size)
        for c in range(board.size)
        if board.board[r][c] != 0
    ]

    # First move: choose the center
    if not occupied:
        center = board.size // 2
        return [(center, center)]

    candidates = set()

    for r, c in occupied:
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

    # Deterministic move ordering
    return sorted(
        candidates,
        key=lambda move: (
            abs(move[0] - center) + abs(move[1] - center),
            move[0],
            move[1]
        )
    )
