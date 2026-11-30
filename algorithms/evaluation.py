
WIN_SCORE = 10_000_000

# Scores for consecutive stones in a window
PATTERN_SCORES = {
    1: 10,
    2: 100,
    3: 1_000,
    4: 100_000,
    5: WIN_SCORE
}


def get_windows(board):
    """
    Generate all possible windows of win_length cells.
    Directions: horizontal, vertical, diagonal.
    """

    n = board.size
    k = board.win_length

    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1)
    ]

    for r in range(n):
        for c in range(n):
            for dr, dc in directions:

                end_r = r + (k - 1) * dr
                end_c = c + (k - 1) * dc

                if not (
                    0 <= end_r < n
                    and 0 <= end_c < n
                ):
                    continue

                window = [
                    board.board[r + i * dr][c + i * dc]
                    for i in range(k)
                ]

                yield window


def evaluate(board, player):
    """
    Evaluate board from the perspective of player.

    Positive score: favorable for player.
    Negative score: favorable for opponent.
    """

    if player not in (1, -1):
        raise ValueError("Player must be 1 or -1")

    if board.winner != 0:
        return (
            WIN_SCORE
            if board.winner == player
            else -WIN_SCORE
        )

    if board.is_full():
        return 0

    score = 0

    for window in get_windows(board):

        own = window.count(player)
        opponent = window.count(-player)

        # Mixed windows cannot form five with one side only
        if own > 0 and opponent > 0:
            continue

        if own > 0:
            score += PATTERN_SCORES[own]

        elif opponent > 0:
            score -= PATTERN_SCORES[opponent]

    return score
