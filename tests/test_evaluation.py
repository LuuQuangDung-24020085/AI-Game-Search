
import pytest

from games.board import Board
from algorithms.evaluation import evaluate, WIN_SCORE


def test_empty_board_score():
    board = Board(15, 5)

    assert evaluate(board, 1) == 0
    assert evaluate(board, -1) == 0


def test_evaluation_favors_four_stones():
    board = Board(15, 5)

    moves = [
        (7, 3), (0, 0),
        (7, 4), (2, 2),
        (7, 5), (4, 4),
        (7, 6), (6, 6)
    ]

    for move in moves:
        board.play(*move)

    assert evaluate(board, 1) > 0


def test_evaluation_is_symmetric():
    board = Board(15, 5)

    board.play(7, 7)
    board.play(8, 8)

    assert evaluate(board, 1) == -evaluate(board, -1)


def test_winner_gets_maximum_score():
    board = Board(3, 3)

    moves = [
        (0, 0), (1, 0),
        (0, 1), (1, 1),
        (0, 2)
    ]

    for move in moves:
        board.play(*move)

    assert evaluate(board, 1) == WIN_SCORE
    assert evaluate(board, -1) == -WIN_SCORE


def test_invalid_player():
    board = Board(15, 5)

    with pytest.raises(ValueError):
        evaluate(board, 0)
