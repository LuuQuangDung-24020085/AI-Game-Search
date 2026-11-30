
import pytest

from games.board import Board
from algorithms.minimax import minimax_search
from algorithms.alpha_beta import alpha_beta_search
from agents.alphabeta_agent import AlphaBetaAgent


def create_position():

    board = Board(7, 5)

    moves = [
        (3, 1), (0, 0),
        (3, 2), (0, 2),
        (3, 3), (0, 4),
        (3, 4), (1, 0)
    ]

    for move in moves:
        board.play(*move)

    return board


def test_alpha_beta_takes_immediate_win():

    board = create_position()

    result = alpha_beta_search(board, depth=1)

    assert result["move"] in [(3, 0), (3, 5)]

    test_board = board.clone()
    test_board.play(*result["move"])

    assert test_board.winner == 1


def test_alpha_beta_matches_minimax_score():

    board = create_position()

    for depth in [1, 2, 3]:

        minimax_result = minimax_search(
            board,
            depth=depth
        )

        alpha_beta_result = alpha_beta_search(
            board,
            depth=depth
        )

        assert alpha_beta_result["score"] == minimax_result["score"]


def test_alpha_beta_does_not_modify_board():

    board = create_position()

    original = [row.copy() for row in board.board]
    original_history = board.history.copy()
    original_player = board.current_player

    alpha_beta_search(board, depth=3)

    assert board.board == original
    assert board.history == original_history
    assert board.current_player == original_player


def test_alpha_beta_visits_no_more_nodes():

    board = create_position()

    minimax_result = minimax_search(
        board,
        depth=3
    )

    alpha_beta_result = alpha_beta_search(
        board,
        depth=3
    )

    assert alpha_beta_result["nodes"] <= minimax_result["nodes"]


def test_alpha_beta_agent_returns_legal_move():

    board = Board(15, 5)
    board.play(7, 7)

    agent = AlphaBetaAgent(depth=2)

    move = agent.choose_move(board)

    assert move in board.legal_moves()


def test_alpha_beta_invalid_depth():

    board = Board(15, 5)

    with pytest.raises(ValueError):
        alpha_beta_search(board, depth=0)
