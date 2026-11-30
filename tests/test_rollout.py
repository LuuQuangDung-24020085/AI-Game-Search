
import random
import pytest

from games.board import Board
from algorithms.rollout import (
    random_rollout,
    reference_random_rollout
)


@pytest.mark.parametrize("seed", range(20))
def test_optimized_rollout_matches_reference(seed):

    board = Board(15, 5)

    for move in [
        (7, 7), (7, 8),
        (8, 8), (6, 7)
    ]:
        board.play(*move)

    old_board = board.clone()
    new_board = board.clone()

    old_winner = reference_random_rollout(
        old_board, random.Random(seed)
    )

    new_winner = random_rollout(
        new_board, random.Random(seed)
    )

    assert old_winner == new_winner
    assert old_board.history == new_board.history
