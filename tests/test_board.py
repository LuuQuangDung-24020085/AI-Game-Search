
from games.board import Board


def test_initial_board():
    game = Board(15, 5)

    assert len(game.legal_moves()) == 225
    assert game.winner == 0


def test_horizontal_win():
    game = Board(15, 5)

    moves = [
        (7, 3), (6, 3),
        (7, 4), (6, 4),
        (7, 5), (6, 5),
        (7, 6), (6, 6),
        (7, 7)
    ]

    for move in moves:
        assert game.play(*move)

    assert game.winner == 1


def test_vertical_win():
    game = Board(15, 5)

    moves = [
        (3, 7), (3, 8),
        (4, 7), (4, 8),
        (5, 7), (5, 8),
        (6, 7), (6, 8),
        (7, 7)
    ]

    for move in moves:
        game.play(*move)

    assert game.winner == 1


def test_diagonal_win():
    game = Board(15, 5)

    moves = [
        (3, 3), (3, 4),
        (4, 4), (4, 5),
        (5, 5), (5, 6),
        (6, 6), (6, 7),
        (7, 7)
    ]

    for move in moves:
        game.play(*move)

    assert game.winner == 1


def test_undo():
    game = Board(15, 5)

    game.play(7, 7)
    game.undo()

    assert game.board[7][7] == 0
    assert game.current_player == 1


def test_clone():
    game = Board(15, 5)

    game.play(7, 7)

    copied = game.clone()
    copied.play(7, 8)

    assert game.board[7][8] == 0
    assert copied.board[7][8] == -1
