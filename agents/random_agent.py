
import random


class RandomAgent:
    """
    Agent that selects a random legal move.
    """

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose_move(self, board):
        """
        Select a random legal move.

        Args:
            board: Current game board.

        Returns:
            (row, col) if legal moves exist.
            None if the game has ended.
        """

        moves = board.legal_moves()

        if not moves:
            return None

        return self.rng.choice(moves)
