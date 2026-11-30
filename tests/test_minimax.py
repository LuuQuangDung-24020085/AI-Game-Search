
import pytest

from games.board import Board
from algorithms.minimax import minimax_search
from agents.minimax_agent import MinimaxAgent


def test_minimax_takes_immediate_win():

    board = Board(7, 5)

    moves = [
        (3, 1), (0, 0),
        (3, 2), (0, 2),
        (3, 3), (0, 4),
        (3, 4), (1, 0)
    ]

    for move in moves:
        board.play(*move)

    result = minimax_search(board, depth=1)

    assert result["move"] in [(3, 0), (3, 5)]

    test_board = board.clone()
    test_board.play(*result["move"])

    assert test_board.winner == 1


def test_minimax_blocks_opponent_win():

    board = Board(7, 5)

    moves = [
        (3, 0), (3, 1),
        (0, 0), (3, 2),
        (0, 2), (3, 3),
        (1, 0), (3, 4)
    ]

    for move in moves:
        board.play(*move)

    result = minimax_search(board, depth=1)

    assert result["move"] == (3, 5)


def test_minimax_does_not_modify_board():

    board = Board(15, 5)

    board.play(7, 7)
    board.play(7, 8)

    original_board = [
        row.copy() for row in board.board
    ]

    original_history = board.history.copy()
    original_player = board.current_player

    minimax_search(board, depth=2)

    assert board.board == original_board
    assert board.history == original_history
    assert board.current_player == original_player


def test_minimax_agent_returns_legal_move():

    board = Board(15, 5)

    board.play(7, 7)

    agent = MinimaxAgent(depth=2)

    move = agent.choose_move(board)

    assert move in board.legal_moves()


def test_minimax_returns_none_when_terminal():

    board = Board(3, 3)

    moves = [
        (0, 0), (1, 0),
        (0, 1), (1, 1),
        (0, 2)
    ]

    for move in moves:
        board.play(*move)

    result = minimax_search(board, depth=2)

    assert result["move"] is None


def test_minimax_invalid_depth():

    board = Board(15, 5)

    with pytest.raises(ValueError):
        minimax_search(board, depth=0)
