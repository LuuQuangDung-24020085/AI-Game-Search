
import random
import pytest

from games.board import Board
from algorithms.move_generation import generate_candidate_moves
from algorithms.rollout import (
    random_rollout,
    reference_random_rollout,
    select_heuristic_move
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


def _make_four_in_row_position(player):
    board = Board(size=15, win_length=5)

    winning_stones = [
        (7, c) for c in range(3, 7)
    ]

    filler_stones = [
        (0, 0),
        (2, 2),
        (4, 4),
        (6, 6)
    ]

    for row, col in winning_stones:
        board.board[row][col] = player

    for row, col in filler_stones:
        board.board[row][col] = -player

    board.history = winning_stones + filler_stones
    board.current_player = 1

    return board


def test_heuristic_takes_immediate_win():
    board = _make_four_in_row_position(1)

    moves = generate_candidate_moves(board, radius=1)

    move = select_heuristic_move(
        board, moves, random.Random(42)
    )

    assert move in [(7, 2), (7, 7)]


def test_heuristic_blocks_opponent_win():
    board = _make_four_in_row_position(-1)

    moves = generate_candidate_moves(board, radius=1)

    move = select_heuristic_move(
        board, moves, random.Random(42)
    )

    assert move in [(7, 2), (7, 7)]


def test_heuristic_does_not_modify_board():
    board = _make_four_in_row_position(1)

    original_board = [
        row.copy() for row in board.board
    ]

    original_history = board.history.copy()
    original_player = board.current_player

    moves = generate_candidate_moves(board, radius=1)

    select_heuristic_move(
        board, moves, random.Random(42)
    )

    assert board.board == original_board
    assert board.history == original_history
    assert board.current_player == original_player

