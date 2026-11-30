
from games.board import Board
from agents.random_agent import RandomAgent


def test_random_agent_returns_legal_move():
    board = Board(15, 5)
    agent = RandomAgent(seed=42)

    move = agent.choose_move(board)

    assert move in board.legal_moves()


def test_random_agent_does_not_modify_board():
    board = Board(15, 5)
    board.play(7, 7)

    original = [row.copy() for row in board.board]

    agent = RandomAgent(seed=42)
    agent.choose_move(board)

    assert board.board == original


def test_random_agent_returns_none_when_game_over():
    board = Board(3, 3)

    moves = [
        (0, 0), (1, 0),
        (0, 1), (1, 1),
        (0, 2)
    ]

    for move in moves:
        board.play(*move)

    agent = RandomAgent(seed=42)

    assert agent.choose_move(board) is None


def test_random_agent_reproducibility():
    board1 = Board(15, 5)
    board2 = Board(15, 5)

    agent1 = RandomAgent(seed=123)
    agent2 = RandomAgent(seed=123)

    move1 = agent1.choose_move(board1)
    move2 = agent2.choose_move(board2)

    assert move1 == move2
