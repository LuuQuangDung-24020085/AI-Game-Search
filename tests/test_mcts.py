
import math
import pytest

from games.board import Board
from algorithms.mcts import (
    MCTSNode,
    uct_value,
    mcts_search
)
from agents.mcts_agent import MCTSAgent


def test_uct_unvisited_node():

    board = Board(5, 5)

    node = MCTSNode(
        board,
        player_just_moved=1
    )

    assert math.isinf(uct_value(node, 10, 1.4))


def test_uct_prefers_higher_win_rate():

    board = Board(5, 5)

    child1 = MCTSNode(
        board,
        player_just_moved=1
    )

    child2 = MCTSNode(
        board,
        player_just_moved=1
    )

    child1.visits = 10
    child1.wins = 8

    child2.visits = 10
    child2.wins = 3

    assert uct_value(child1, 100) > uct_value(child2, 100)


def test_mcts_returns_legal_move():

    board = Board(15, 5)

    board.play(7, 7)
    board.play(7, 8)

    result = mcts_search(
        board,
        iterations=20,
        seed=42
    )

    assert result["move"] in board.legal_moves()


def test_mcts_does_not_modify_board():

    board = Board(15, 5)

    board.play(7, 7)
    board.play(7, 8)

    original = [row.copy() for row in board.board]
    original_history = board.history.copy()
    original_player = board.current_player

    mcts_search(
        board,
        iterations=20,
        seed=42
    )

    assert board.board == original
    assert board.history == original_history
    assert board.current_player == original_player


def test_mcts_reproducibility():

    board = Board(5, 5)

    board.play(2, 2)
    board.play(1, 2)

    result1 = mcts_search(
        board,
        iterations=30,
        c=1.4,
        seed=123
    )

    result2 = mcts_search(
        board,
        iterations=30,
        c=1.4,
        seed=123
    )

    assert result1["move"] == result2["move"]
    assert result1["root_stats"] == result2["root_stats"]


def test_mcts_root_visits_equal_iterations():

    board = Board(5, 5)

    board.play(2, 2)

    iterations = 30

    result = mcts_search(
        board,
        iterations=iterations,
        seed=42
    )

    assert result["root_visits"] == iterations

    assert sum(
        child["visits"]
        for child in result["root_stats"]
    ) == iterations


def test_mcts_returns_none_when_terminal():

    board = Board(3, 3)

    moves = [
        (0, 0), (1, 0),
        (0, 1), (1, 1),
        (0, 2)
    ]

    for move in moves:
        board.play(*move)

    result = mcts_search(board, iterations=20)

    assert result["move"] is None


def test_mcts_invalid_iterations():

    board = Board(5, 5)

    with pytest.raises(ValueError):
        mcts_search(board, iterations=0)


def test_mcts_invalid_c():

    board = Board(5, 5)

    with pytest.raises(ValueError):
        mcts_search(board, c=-1)
