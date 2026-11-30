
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
