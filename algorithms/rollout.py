
from functools import lru_cache

from algorithms.move_generation import generate_candidate_moves


def reference_random_rollout(state, rng, candidate_radius=1):
    """Original rollout used for correctness comparison."""

    while not state.is_terminal():

        moves = generate_candidate_moves(
            state, radius=candidate_radius
        )

        if not moves:
            moves = state.legal_moves()

        state.play(*rng.choice(moves))

    return state.winner


@lru_cache(maxsize=None)
def prepare_masks(size, radius):

    center = size // 2

    positions = sorted(
        [(r, c) for r in range(size)
         for c in range(size)],
        key=lambda p: (
            abs(p[0] - center) + abs(p[1] - center),
            p[0],
            p[1]
        )
    )

    indices = {
        position: i
        for i, position in enumerate(positions)
    }

    masks = []

    for r, c in positions:

        mask = 0

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):

                nr, nc = r + dr, c + dc

                if 0 <= nr < size and 0 <= nc < size:
                    mask |= 1 << indices[(nr, nc)]

        masks.append(mask)

    return positions, indices, masks


def select_nth_bit(mask, k):

    offset = 0
    width = mask.bit_length()

    while width > 1:

        half = width // 2

        lower = mask & ((1 << half) - 1)

        count = lower.bit_count()

        if k < count:
            mask = lower
            width = half
        else:
            mask >>= half
            k -= count
            offset += half
            width -= half

    return offset


def random_rollout(state, rng, candidate_radius=1):

    if state.is_terminal():
        return state.winner

    # Small boards and special configurations
    if state.size <= 3 or candidate_radius == 0:
        return reference_random_rollout(
            state, rng, candidate_radius
        )

    positions, indices, masks = prepare_masks(
        state.size,
        candidate_radius
    )

    # Match the original opening policy
    if not state.history:
        center = state.size // 2
        state.play(*rng.choice([(center, center)]))

    occupied = 0
    frontier = 0

    for move in state.history:

        index = indices[move]

        occupied |= 1 << index
        frontier |= masks[index]

    frontier &= ~occupied

    while not state.is_terminal():

        if frontier:

            k = rng.randrange(frontier.bit_count())
            index = select_nth_bit(frontier, k)
            move = positions[index]

        else:
            move = rng.choice(state.legal_moves())
            index = indices[move]

        state.play(*move)

        occupied |= 1 << index

        frontier = (
            (frontier | masks[index]) & ~occupied
        )

    return state.winner


def _find_winning_moves(state, moves, player):
    """Find moves that immediately win for a player."""
    winning_moves = []

    for row, col in moves:
        if state.board[row][col] != 0:
            continue

        state.board[row][col] = player

        try:
            won = state.check_win(row, col)
        finally:
            state.board[row][col] = 0

        if won:
            winning_moves.append((row, col))

    return winning_moves


def _line_pattern_score(state, row, col, player):
    """
    Evaluate a hypothetical move using contiguous stones
    and the number of open ends.
    """
    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1)
    ]

    score = 0
    size = state.size
    win_length = state.win_length

    for dr, dc in directions:
        count = 1

        # Count stones on the left side
        r = row - dr
        c = col - dc

        while (
            0 <= r < size
            and 0 <= c < size
            and state.board[r][c] == player
        ):
            count += 1
            r -= dr
            c -= dc

        left_open = (
            0 <= r < size
            and 0 <= c < size
            and state.board[r][c] == 0
        )

        # Count stones on the right side
        r = row + dr
        c = col + dc

        while (
            0 <= r < size
            and 0 <= c < size
            and state.board[r][c] == player
        ):
            count += 1
            r += dr
            c += dc

        right_open = (
            0 <= r < size
            and 0 <= c < size
            and state.board[r][c] == 0
        )

        open_ends = int(left_open) + int(right_open)

        # Pattern scoring
        if count >= win_length:
            line_score = 100000

        elif count == win_length - 1:
            line_score = {
                2: 1200,
                1: 450
            }.get(open_ends, 0)

        elif count == win_length - 2:
            line_score = {
                2: 140,
                1: 35
            }.get(open_ends, 0)

        elif count == win_length - 3:
            line_score = {
                2: 18,
                1: 5
            }.get(open_ends, 0)

        else:
            line_score = count if open_ends else 0

        score += line_score

    return score


def select_heuristic_move(state, moves, rng):
    """
    Select a move using tactical priorities and
    local pattern evaluation.
    """
    if not moves:
        return None

    player = state.current_player
    opponent = -player

    # 1. Take an immediate win
    winning_moves = _find_winning_moves(
        state, moves, player
    )

    if winning_moves:
        return rng.choice(winning_moves)

    # 2. Block an opponent's immediate win
    blocking_moves = _find_winning_moves(
        state, moves, opponent
    )

    if blocking_moves:
        return rng.choice(blocking_moves)

    # 3. Preserve some randomness
    if len(moves) > 1 and rng.random() < 0.10:
        return rng.choice(moves)

    # 4. Evaluate offensive and defensive patterns
    center = state.size // 2
    scored_moves = []

    for row, col in moves:
        own_score = _line_pattern_score(
            state, row, col, player
        )

        opponent_score = _line_pattern_score(
            state, row, col, opponent
        )

        center_distance = (
            abs(row - center) + abs(col - center)
        )

        total_score = (
            own_score
            + 0.8 * opponent_score
            - 0.01 * center_distance
        )

        scored_moves.append(
            ((row, col), total_score)
        )

    best_score = max(score for _, score in scored_moves)

    best_moves = [
        move
        for move, score in scored_moves
        if abs(score - best_score) < 1e-9
    ]

    return rng.choice(best_moves)


def _moves_from_mask(frontier, positions):
    """Convert a bitmask frontier into candidate moves."""
    moves = []

    while frontier:
        bit = frontier & -frontier
        index = bit.bit_length() - 1

        moves.append(positions[index])

        frontier ^= bit

    return moves


def heuristic_rollout(state, rng, candidate_radius=1):
    """
    Heuristic-guided rollout for MCTS.

    Priorities:
    1. Immediate win.
    2. Block opponent's immediate win.
    3. Maximize offensive and defensive patterns.
    """

    if candidate_radius < 0:
        raise ValueError("Radius must be non-negative")

    if state.is_terminal():
        return state.winner

    # Handle small boards and radius-zero configurations
    if state.size <= 3 or candidate_radius == 0:

        while not state.is_terminal():

            moves = generate_candidate_moves(
                state,
                radius=candidate_radius
            )

            if not moves:
                moves = state.legal_moves()

            move = select_heuristic_move(
                state, moves, rng
            )

            if move is None:
                break

            state.play(*move)

        return state.winner

    # Match the existing opening policy
    if not state.history:
        center = state.size // 2
        state.play(center, center)

    # Reuse optimized bitmask representation
    positions, indices, masks = prepare_masks(
        state.size,
        candidate_radius
    )

    occupied = 0
    frontier = 0

    for move in state.history:
        index = indices[move]

        occupied |= 1 << index
        frontier |= masks[index]

    frontier &= ~occupied

    while not state.is_terminal():

        if frontier:
            moves = _moves_from_mask(
                frontier, positions
            )
        else:
            moves = state.legal_moves()

        move = select_heuristic_move(
            state, moves, rng
        )

        if move is None:
            break

        state.play(*move)

        index = indices[move]

        occupied |= 1 << index

        frontier = (
            (frontier | masks[index]) & ~occupied
        )

    return state.winner
